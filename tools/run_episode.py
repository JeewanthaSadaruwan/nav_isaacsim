#!/usr/bin/env python
"""Run official FantasyVLN inference on selected LH-VLN episodes, with optional step-level logging.

Fidelity rules
--------------
* The navigation loop is the repo's own ``utils.agent.HabitatAgent.validate()`` (unchanged).
* The model is the repo's own ``NavModel.VLMModel.My_VLM_NavModel`` (unchanged), loaded from the
  official checkpoint; generation uses the checkpoint's shipped generation_config.
* The simulator is the repo's own ``habitat_base.simulation.SceneSimulator``. Instrumentation is a
  subclass that only *records* values around ``actor()`` / ``close()`` and then calls the original.
* Args/data/splits come from ``lhvln/configs/infer.yaml`` exactly as in ``lhvln/run.py``
  (EpisodeDataset + create_split_datasets when split_by_scene is True).
* Results are written in run.py's ``*_results.txt`` format, so ``lhvln/compute_metrics.py``
  aggregates them unchanged.

Examples
--------
  # list the official test split (scene-based) and which scenes are installed
  python tools/run_episode.py --list
  # run one episode by its index in the split, with full logging + video
  HAB_GPU_DEVICE=0 python tools/run_episode.py --index 0 --log-steps --video --output-dir results/ep0
  # run every test episode whose scene is installed
  HAB_GPU_DEVICE=0 python tools/run_episode.py --all-available --output-dir results/avail
"""
import argparse
import gzip
import json
import os
import random
import sys
import time
import types

REPO = os.path.expanduser(os.environ.get("FANTASYVLN_REPO", "~/jeewan_space/nav_isaac_sim/fantasy-vln"))
DEFAULT_CKPT = os.path.expanduser("~/jeewan_space/nav_isaac_sim/checkpoints/FantasyVLN")


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--cfg-file", default=os.path.join(REPO, "lhvln/configs/infer.yaml"))
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"],
                    help="split as built by run.py (scene-based when split_by_scene: True)")
    sel = ap.add_mutually_exclusive_group()
    sel.add_argument("--index", type=int, nargs="+", help="episode index/indices within --split")
    sel.add_argument("--episode-id", nargs="+", help="raw dataset id(s) like batch_7/episode_27")
    sel.add_argument("--all-available", action="store_true", help="all episodes whose HM3D scene is installed")
    sel.add_argument("--step-id", nargs="+", help="official step-by-step task(s), e.g. batch_7/episode_27:ST1 "
                     "(runs HabitatAgent.validate(step_task=True))")
    sel.add_argument("--random-step-tasks", type=int, default=None,
                     help="N random step tasks (seeded by --seed) from episodes whose scene is installed")
    ap.add_argument("--limit", type=int, default=None, help="cap number of episodes (after selection)")
    ap.add_argument("--list", action="store_true", help="print the split and exit (no model, no GPU)")
    ap.add_argument("--output-dir", default="results/run")
    ap.add_argument("--seed", type=int, default=0, help="same default as lhvln/run.py")
    ap.add_argument("--max-step", type=int, default=None, help="override infer.yaml Train.max_step (default 500)")
    ap.add_argument("--log-steps", action="store_true", help="write steps.jsonl / model_calls.jsonl / frames")
    ap.add_argument("--save-depth", action="store_true", help="with --log-steps: also save front depth (.npy)")
    ap.add_argument("--video", action="store_true", help="with --log-steps: write episode.mp4")
    ap.add_argument("--no-plot", action="store_true", help="skip trajectory.png")
    return ap.parse_args()


# ----------------------------------------------------------------------------- data (same as run.py)
def build_args(cli):
    import yaml
    from easydict import EasyDict
    g = EasyDict(yaml.safe_load(open(cli.cfg_file)))
    P = lambda p: os.path.join(REPO, p) if not os.path.isabs(p) else p
    a = types.SimpleNamespace(
        scene=P(g.Path.scene).rstrip("/") + "/", scene_dataset=P(g.Path.scene_dataset),
        episode_data=P(g.Path.episode_data), task_data=P(g.Path.task_data), step_task_data=P(g.Path.step_task_data),
        train_batch=g.Path.train_batch, val_batch=g.Path.val_batch, test_batch=g.Path.test_batch,
        split_by_scene=g.Path.split_by_scene, max_step=g.Train.max_step, success_dis=g.Train.success_dis,
        batch_size=g.Train.batch_size, model_name=g.Model.model_name, seed=cli.seed)
    if cli.max_step is not None:
        a.max_step = cli.max_step
    return a, g


def load_split(a, split):
    from utils.dataset import EpisodeDataset, create_split_datasets
    ds = [EpisodeDataset(a, mode=m) for m in ("train", "valid", "test")]
    if a.split_by_scene:
        ds = list(create_split_datasets(ds, a))
    d = ds[("train", "valid", "test").index(split)]
    # raw ids (batch/episode_key) are not kept by EpisodeDataset: recover them by matching content
    ids = {}
    for b in range(1, 9):
        for k, v in json.load(gzip.open(f"{a.episode_data}/batch_{b}.json.gz", "rt")).items():
            ids.setdefault((v["lh_task"]["Task instruction"], v["lh_task"]["Scene"]), []).append(f"batch_{b}/{k}")
    out = []
    for i in range(len(d)):
        t, st = d[i]
        rid = ids.get((t["Task instruction"], t["Scene"]), ["?"])
        out.append(dict(index=i, raw_id=rid[0], task=t, step_tasks=st))
    return out


def scene_installed(a, scene):
    split = "train/" if int(scene[2]) < 8 else "val/"   # same rule as habitat_base.config.make_setting
    sid = scene.split("-")[1]
    return os.path.exists(os.path.join(a.scene, split, scene, f"{sid}.basis.glb"))


# ----------------------------------------------------------------------------- instrumentation
class Recorder:
    """Collects step-level records. Only observes; never changes values passed to the baseline."""

    def __init__(self, out_dir, log_steps, save_depth):
        self.out, self.log_steps, self.save_depth = out_dir, log_steps, save_depth
        self.steps, self.calls, self.frames = [], [], []
        self.last_obs_path = None
        self.last_raw = None
        self.extra = {}
        if log_steps:
            os.makedirs(os.path.join(out_dir, "frames"), exist_ok=True)

    def save_obs(self, obs_imgs, depth_f, tag):
        if not self.log_steps:
            return None
        paths = []
        for name, im in zip(("left", "front", "right"), obs_imgs):
            p = os.path.join("frames", f"{tag}_{name}.png")
            im.save(os.path.join(self.out, p))
            paths.append(p)
        if self.save_depth and depth_f is not None:
            import numpy as np
            np.save(os.path.join(self.out, "frames", f"{tag}_depth_front.npy"), depth_f)
        self.frames.append(paths)
        return paths


def make_instrumented_sim(SceneSimulator, rec):
    import numpy as np
    import quaternion  # noqa: F401  (numpy-quaternion, already a habitat dependency)

    def pose(sim):
        st = sim.agent.get_state()
        q = st.rotation
        # heading about +Y (habitat is Y-up); yaw in degrees
        yaw = float(np.degrees(2 * np.arctan2(q.y, q.w)))
        return [float(x) for x in st.position], [float(q.w), float(q.x), float(q.y), float(q.z)], yaw

    class InstrumentedSceneSimulator(SceneSimulator):
        def actor(self, action):
            step_before, stage_before = self.step, self.stage
            # goal instance the simulator currently measures against (nearest by geodesic distance)
            gc = self.info.get("target coord") if isinstance(self.info, dict) else None
            goal_coord = [float(x) for x in gc] if gc is not None else None
            pos0, rot0, yaw0 = pose(self)
            t0 = time.time()
            obs, done, info = super().actor(action)          # original behaviour
            sim_ms = (time.time() - t0) * 1000
            pos1, rot1, yaw1 = pose(self)
            # habitat_sim.Simulator.step() returns observations["collided"] for the executed action;
            # "stop" is not sent to the simulator (actor() skips sim.step), so there is no collision value
            collided = bool(self.observations.get("collided", False)) if action != "stop" else False
            if action != "stop" and "collided" not in self.observations:
                raise RuntimeError("habitat observations carry no 'collided' flag; cannot log collisions")
            depth_f = self.observations.get("depth_sensor_f") if rec.save_depth else None
            tag = f"{len(rec.frames):04d}"
            obs_paths = rec.save_obs(obs, depth_f, tag)
            if step_before == -1:                              # initial observation (no action executed)
                rec.extra["start_position"], rec.extra["start_rotation_wxyz"] = pos1, rot1
                rec.last_obs_path = obs_paths
                return obs, done, info
            call = rec.calls[-1] if rec.calls else None
            rec.steps.append({
                "step": step_before,                           # simulator step index of this action
                "stage": stage_before,                         # subtask index the agent was working on
                "target": self.target[stage_before] if stage_before < len(self.target) else None,
                "instruction": self.ins,
                "observation_paths": rec.last_obs_path,        # what the model saw before choosing this action
                "predicted_action": action,
                "stop_predicted": action == "stop",
                "model_call_id": call["call_id"] if call else None,
                "action_index_in_call": sum(1 for x in rec.steps if call and x["model_call_id"] == call["call_id"]),
                "position_before": pos0, "rotation_before_wxyz": rot0, "yaw_before_deg": yaw0,
                "position_after": pos1, "rotation_after_wxyz": rot1, "yaw_after_deg": yaw1,
                "collided": collided,
                "goal_coord_used": goal_coord,
                "geodesic_distance_after_m": float(info["geo dis"]) if isinstance(info, dict) else None,
                "successes_so_far": list(self.successes),
                "episode_over": bool(self.episode_over),
                "sim_step_ms": round(sim_ms, 2),
            })
            rec.last_obs_path = obs_paths
            return obs, done, info

        def close(self):
            # navmesh sample for the trajectory plot, taken before the simulator is closed
            try:
                pts = [self.pathfinder.get_random_navigable_point() for _ in range(6000)]
                rec.extra["navmesh_points"] = [[float(p[0]), float(p[1]), float(p[2])] for p in pts]
                rec.extra["target_coords"] = []
            except Exception as e:  # plot is optional
                rec.extra["navmesh_error"] = repr(e)
            rec.extra["final_successes"] = list(self.successes)
            return super().close()

    return InstrumentedSceneSimulator


def instrument_model(nav_model, rec):
    """Wrap My_VLM_NavModel.step to record raw text, parsed actions and latency (pass-through)."""
    from NavModel.VLMModel import extract_substr
    proc = nav_model.processor
    orig_decode = proc.batch_decode

    def decode(*a, **k):
        out = orig_decode(*a, **k)
        rec.last_raw = out[0] if out else None
        return out
    proc.batch_decode = decode

    orig_step = nav_model.step

    def step(batch_inputs):
        n_in = len(nav_model.his_images) + len(batch_inputs[0]["view_feats"])
        import torch
        torch.cuda.synchronize()
        t0 = time.time()
        actions, out = orig_step(batch_inputs)
        torch.cuda.synchronize()
        ms = (time.time() - t0) * 1000
        raw = rec.last_raw or ""
        parsed_answer = bool(extract_substr(raw)) or bool(extract_substr(raw, "<var>", "</answer>"))
        rec.calls.append({
            "call_id": len(rec.calls),
            "sim_step": None,                       # filled below from the next executed action
            "num_input_images": n_in,
            "num_history_images": len(nav_model.his_images),
            "stop_count": batch_inputs[0].get("stop_count"),
            "raw_output": raw,
            "answer_parsed": parsed_answer,          # False => baseline fell back to a random action
            "predicted_actions": list(actions),
            "inference_time_ms": round(ms, 1),
            "max_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        })
        return actions, out
    nav_model.step = step


# ----------------------------------------------------------------------------- outputs
def write_video(out_dir, rec, meta, fps=4):
    import imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import textwrap
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except Exception:
        font = ImageFont.load_default()
    writer = imageio.get_writer(os.path.join(out_dir, "episode.mp4"), fps=fps, codec="libx264", quality=7,
                                macro_block_size=1)
    ins = textwrap.wrap(meta["instruction"], 140)
    for s in rec.steps:
        if not s["observation_paths"]:
            continue
        ims = [Image.open(os.path.join(out_dir, p)).convert("RGB") for p in s["observation_paths"]]
        W, H = ims[0].size
        canvas = Image.new("RGB", (W * 3, H + 24 + 18 * (len(ins) + 3)), (20, 20, 20))
        for i, im in enumerate(ims):
            canvas.paste(im, (i * W, 0))
        d = ImageDraw.Draw(canvas)
        for i, lab in enumerate(("left", "front", "right")):
            d.text((i * W + 6, 4), lab, fill=(255, 255, 0), font=font)
        y = H + 6
        line = (f"{meta['episode_id']}  step {s['step']}  action: {s['predicted_action']}"
                f"{'  (COLLIDED)' if s['collided'] else ''}  stage {s['stage'] + 1}/{meta['num_stages']}"
                f"  target: {s['target']}  geo dist after: {s['geodesic_distance_after_m']:.2f} m")
        d.text((6, y), line, fill=(255, 255, 255), font=font); y += 20
        d.text((6, y), "successes: " + str(s["successes_so_far"]), fill=(150, 255, 150), font=font); y += 20
        for l in ins:
            d.text((6, y), l, fill=(200, 200, 255), font=font); y += 18
        writer.append_data(np.asarray(canvas))
    writer.close()


def write_plot(out_dir, rec, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    if not rec.steps:
        return
    path = np.array([rec.steps[0]["position_before"]] + [s["position_after"] for s in rec.steps])
    fig, ax = plt.subplots(figsize=(8, 8))
    nav = np.array(rec.extra.get("navmesh_points", []))
    if len(nav):
        same_floor = np.abs(nav[:, 1] - path[0, 1]) < 0.5
        ax.scatter(nav[same_floor, 0], nav[same_floor, 2], s=2, c="0.85", label="navmesh (same floor, sampled)")
    stages = np.array([0] + [s["stage"] for s in rec.steps])
    for st in sorted(set(stages)):
        m = stages == st
        ax.plot(path[m, 0], path[m, 2], "-", lw=1.5, label=f"agent path, stage {st + 1}")
    ax.plot(path[0, 0], path[0, 2], "go", ms=10, label="start")
    stops = [s for s in rec.steps if s["predicted_action"] == "stop"]
    if stops:
        sp = np.array([s["position_after"] for s in stops])
        ax.plot(sp[:, 0], sp[:, 2], "rX", ms=12, label="STOP predicted")
    cols = [s for s in rec.steps if s["collided"]]
    if cols:
        cp = np.array([s["position_after"] for s in cols])
        ax.plot(cp[:, 0], cp[:, 2], "k.", ms=4, label="collision")
    # goal per stage = instance the simulator measured against at the end of that stage
    used = {}
    for st_ in rec.steps:
        if st_.get("goal_coord_used") is not None:
            used[st_["stage"]] = st_["goal_coord_used"]
    for i in range(meta["num_stages"]):
        tc = used.get(i)
        if tc is not None:
            ax.plot(tc[0], tc[2], "*", ms=16, label=f"goal {i + 1}: {meta['targets'][i]} (instance used at stage end)")
    ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
    ax.set_title(f"{meta['episode_id']}  {meta['scene']}\nsuccesses={meta['result']['successes']}", fontsize=9)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "trajectory.png"), dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    cli = parse()
    cli.output_dir = os.path.abspath(cli.output_dir)      # relative to the caller's cwd
    cli.checkpoint = os.path.abspath(os.path.expanduser(cli.checkpoint))
    os.chdir(REPO)
    sys.path.insert(0, os.path.join(REPO, "lhvln"))
    a, g = build_args(cli)
    eps = load_split(a, cli.split)

    if cli.list:
        n_ok = 0
        for e in eps:
            ok = scene_installed(a, e["task"]["Scene"]); n_ok += ok
            print(f"{e['index']:4d}  {e['raw_id']:22s} {e['task']['Scene']:20s} stages={len(e['task']['Object'])} "
                  f"robot={e['task']['Robot']:8s} scene={'OK ' if ok else 'missing'}  {e['task']['Task instruction'][:80]}")
        print(f"\n{cli.split}: {len(eps)} episodes, {len({e['task']['Scene'] for e in eps})} scenes; "
              f"{n_ok} episodes have their scene installed")
        return

    if cli.index:
        chosen = [eps[i] for i in cli.index]
    elif cli.episode_id:
        chosen = [e for e in eps if e["raw_id"] in cli.episode_id]
        missing = set(cli.episode_id) - {e["raw_id"] for e in chosen}
        if missing:
            sys.exit(f"not in split '{cli.split}': {sorted(missing)}")
    elif cli.step_id or cli.random_step_tasks:
        pool = []
        for e in eps:
            if not scene_installed(a, e["task"]["Scene"]):
                continue
            for i, st in enumerate(e["step_tasks"]):
                pool.append(dict(index=e["index"], raw_id=f"{e['raw_id']}:ST{i}", task=dict(st), step=True))
        if cli.step_id:
            chosen = [p for p in pool if p["raw_id"] in cli.step_id]
            missing = set(cli.step_id) - {p["raw_id"] for p in chosen}
            if missing:
                sys.exit(f"step tasks not found (or scene not installed): {sorted(missing)}")
        else:
            chosen = random.Random(cli.seed).sample(pool, min(cli.random_step_tasks, len(pool)))
    elif cli.all_available:
        chosen = [e for e in eps if scene_installed(a, e["task"]["Scene"])]
    else:
        sys.exit("choose --index, --episode-id, --all-available or --list")
    if cli.limit:
        chosen = chosen[:cli.limit]
    for e in chosen:
        if not scene_installed(a, e["task"]["Scene"]):
            sys.exit(f"HM3D scene not installed for {e['raw_id']}: {e['task']['Scene']}")

    import numpy as np
    import torch
    from utils.parser import random_seed
    import utils.agent as agent_mod
    from habitat_base.simulation import SceneSimulator
    from NavModel.VLMModel import My_VLM_NavModel
    from utils.metrics import NavigationMetrics

    out_root = os.path.abspath(cli.output_dir)
    os.makedirs(out_root, exist_ok=True)
    random_seed(cli.seed)
    t0 = time.time()
    nav_model = My_VLM_NavModel(cli.checkpoint, torch.device("cuda:0"), use_ddp=False)
    load_s = time.time() - t0
    print(f"MODEL_LOADED {nav_model.model_name} in {load_s:.1f}s on {nav_model.model.device}, "
          f"dtype={nav_model.model.dtype}, GPU mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)

    metrics = {k: NavigationMetrics() for k in ("result", "2", "3", "4", "spot", "stretch", "step")}
    summary = []
    for e in chosen:
        task = e["task"]
        ep_dir = os.path.join(out_root, e["raw_id"].replace("/", "__"))
        os.makedirs(ep_dir, exist_ok=True)
        rec = Recorder(ep_dir, cli.log_steps, cli.save_depth)
        agent_mod.SceneSimulator = make_instrumented_sim(SceneSimulator, rec)   # module-level name used by HabitatAgent
        instrument_model(nav_model, rec)
        meta = {
            "episode_id": e["raw_id"], "split": cli.split, "split_index": e["index"], "scene": task["Scene"],
            "robot": task["Robot"], "instruction": task["Task instruction"], "subtasks": task.get("Subtask list"), "task_type": "step" if e.get("step") else "long_horizon",
            "targets": task["Object"], "target_regions": task.get("Region"), "rooms": task.get("Room"),
            "num_stages": len(task["Object"]), "gt_step": task.get("gt_step", [task["end"] - task["start"] + 1] if "end" in task else None),
            "dataset_start_pos": task.get("Start pos", task.get("start_pos")), "dataset_start_yaw": task.get("start_yaw"),
            "checkpoint": cli.checkpoint, "seed": cli.seed, "max_step": a.max_step, "success_dis_m": a.success_dis,
        }
        print(f"\n=== {e['raw_id']} [{cli.split} #{e['index']}] {task['Scene']} robot={task['Robot']}\n"
              f"    instruction: {task['Task instruction']}\n    targets: {task['Object']}", flush=True)
        # run the official loop; its relative outputs (.cache/, outputs/success_traj) go to ep_dir
        cwd = os.getcwd(); os.chdir(ep_dir)
        t1 = time.time()
        try:
            ag = agent_mod.HabitatAgent(a, task, nav_model, None)
            meta["target_coords"] = []
            # snapped goal coordinate of every stage (read-only queries, before the episode starts)
            for st in range(len(task["Object"])):
                try:
                    cl = ag.task_sim.get_coord(task["Object"][st])
                    snapped = [ag.task_sim.pathfinder.snap_point(c) for c in cl] if cl else []
                    _, c = ag.task_sim.geodesic_distance(snapped) if snapped else (None, None)
                    meta["target_coords"].append([float(x) for x in c] if c is not None else None)
                except Exception:
                    meta["target_coords"].append(None)
            result = ag.validate(step_task=bool(e.get("step")))
        finally:
            os.chdir(cwd)
        wall = time.time() - t1

        # same aggregation as run.py validate_one_epoch
        def add(m):
            m.add_sample(all(result["successes"]), sum(result["gt_step"]), sum(result["navigation_steps"]),
                         all(result["oracle_successes"]),
                         sum(result["navigation_errors"]) / len(result["navigation_errors"]) if result["navigation_errors"] else 0,
                         result["successes"], result["gt_step"], result["gt_path"], result["navigation_errors"])
        for key in (("step",) if e.get("step") else ("result", str(len(result["successes"])), task["Robot"])):
            add(metrics[key])
        ep_m = NavigationMetrics(); add(ep_m)
        lat = [c["inference_time_ms"] for c in rec.calls]
        termination = ("all_stages_stopped" if len(result["navigation_errors"]) >= len(task["Object"]) and
                       sum(result["navigation_steps"]) < a.max_step else "max_step_reached")
        meta["result"] = {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in result.items()}
        meta["result"] = json.loads(json.dumps(meta["result"], default=float))
        meta["episode_metrics"] = ep_m.compute()
        meta["termination"] = termination
        meta["num_actions"] = len(rec.steps)
        meta["num_model_calls"] = len(rec.calls)
        meta["random_fallback_calls"] = sum(1 for c in rec.calls if not c["answer_parsed"])
        meta["mean_inference_ms"] = round(float(np.mean(lat)), 1) if lat else None
        meta["wall_time_s"] = round(wall, 1)
        meta["collisions"] = sum(1 for s in rec.steps if s["collided"])
        meta["start_position"] = rec.steps[0]["position_before"] if rec.steps else rec.extra.get("start_position")
        json.dump(meta, open(os.path.join(ep_dir, "episode.json"), "w"), indent=2)
        if cli.log_steps:
            with open(os.path.join(ep_dir, "steps.jsonl"), "w") as f:
                for s in rec.steps:
                    f.write(json.dumps(s) + "\n")
            with open(os.path.join(ep_dir, "model_calls.jsonl"), "w") as f:
                for c in rec.calls:
                    f.write(json.dumps(c) + "\n")
            if cli.video:
                write_video(ep_dir, rec, meta)
        if not cli.no_plot:
            write_plot(ep_dir, rec, meta)
        summary.append({k: meta[k] for k in ("episode_id", "scene", "num_stages", "termination", "num_actions",
                                             "num_model_calls", "random_fallback_calls", "mean_inference_ms",
                                             "wall_time_s")} | {"successes": result["successes"],
                                                                "nav_errors": meta["result"]["navigation_errors"]})
        print(f"=== DONE {e['raw_id']}: successes={result['successes']} oracle={result['oracle_successes']} "
              f"nav_errors={[round(x, 2) for x in result['navigation_errors']]} actions={len(rec.steps)} "
              f"calls={len(rec.calls)} fallback={meta['random_fallback_calls']} "
              f"mean_infer={meta['mean_inference_ms']} ms  wall={wall:.0f}s", flush=True)

    # run.py-compatible element-wise results -> lhvln/compute_metrics.py --res_dir <output-dir>
    ew = {}
    for key, m in metrics.items():
        ew[key] = {"successes": m.successes, "gt_steps": m.gt_steps, "gt_length": m.gt_length,
                   "error_length": m.error_length, "path_steps": m.path_steps,
                   "oracle_successes": m.oracle_successes, "navigation_errors": m.navigation_errors,
                   "subtask_successes": m.subtask_successes, "subtask_path_steps": m.subtask_path_steps}
    json.dump(json.loads(json.dumps(ew, default=float)), open(os.path.join(out_root, "subset_1_results.txt"), "w"), indent=4)
    agg = {k: m.compute() for k, m in metrics.items() if m.successes}
    json.dump({"episodes": summary, "metrics": agg, "model_load_s": round(load_s, 1),
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)},
              open(os.path.join(out_root, "summary.json"), "w"), indent=2, default=float)
    print("\n=== METRICS (all run episodes)")
    for k, v in agg.get("result", agg.get("step", {})).items():
        print(f"  {k}: {v:.4f}")
    print(f"RESULTS_DIR {out_root}")


if __name__ == "__main__":
    main()
