#!/usr/bin/env python
"""Replay LH-VLN ground-truth (expert) action sequences in Habitat and record videos.

GT actions come from the step-folder names inside the LHPR-VLN batch zips
(``task/batch_N/<n>/<instruction>/success/trial_1/<step>_<action>_for_<target>/``). Only each zip's
central directory is read (tools/remote_zip_names.py), never the images. The actions are executed with
the official ``SceneSimulator.actor()`` from the episode start, and success is judged by the official rule
(STOP within success_dis of the goal). No model is involved.

  python tools/replay_gt.py --episode-id batch_7/episode_27 --output-dir outputs/gt_replay
  python tools/replay_gt.py --random 5 --seed 0 --output-dir outputs/gt_replay
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_episode as R            # reuse args/split/recording/video/plot helpers
from remote_zip_names import names as zip_names

GT_DIR = os.path.expanduser("~/jeewan_space/nav_isaac_sim/downloads/gt_actions")


def gt_actions(batch, n_stages, instruction):
    pre = f"{batch}/{n_stages}/{instruction}/success/trial_1/"
    steps = set()
    for nm in zip_names(batch, GT_DIR):
        if nm.startswith(pre):
            part = nm[len(pre):].split("/")[0]
            if "_for_" in part and part.split("_")[0].lstrip("-").isdigit():
                steps.add(part)
    acts = []
    for p in steps:
        idx = int(p.split("_")[0])
        act, tgt = "_".join(p.split("_")[1:]).split("_for_", 1)
        acts.append((idx, act == "stop", act, tgt))      # within a step index the move comes before the stop
    acts.sort()
    # "-1_stop_for_<first target>" is the folder of the initial observation (README: "step -1 only provides
    # the initial observation"). It is a real STOP only when the first goal is already reached at the start,
    # i.e. when no other STOP exists for that target (a real step -1 STOP shares the same folder name).
    out = []
    for i, is_stop, act, tgt in acts:
        if i == -1 and not is_stop:
            continue      # the move_forward SceneSimulator.__init__ already performs (logged by the generator as step -1)
        if i == -1 and is_stop and any(s and t == tgt and j != -1 for j, s, _, t in acts):
            continue
        out.append((i, act, tgt))
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--episode-id", nargs="+")
    g.add_argument("--random", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test")
    ap.add_argument("--output-dir", default="outputs/gt_replay")
    ap.add_argument("--videos-dir", default=None, help="also copy each episode.mp4 here")
    ap.add_argument("--cfg-file", default=os.path.join(R.REPO, "lhvln/configs/infer.yaml"))
    ap.add_argument("--max-step", type=int, default=None)
    cli = ap.parse_args()
    out_root = os.path.abspath(cli.output_dir)
    vids = os.path.abspath(cli.videos_dir) if cli.videos_dir else None
    os.chdir(R.REPO); sys.path.insert(0, os.path.join(R.REPO, "lhvln"))
    a, _ = R.build_args(cli)
    eps = [e for e in R.load_split(a, cli.split) if R.scene_installed(a, e["task"]["Scene"])]
    if cli.episode_id:
        chosen = [e for e in eps if e["raw_id"] in cli.episode_id]
    else:
        chosen = random.Random(cli.seed).sample(eps, min(cli.random, len(eps)))
    from habitat_base.simulation import SceneSimulator
    import shutil

    summary = []
    for k, e in enumerate(chosen, 1):
        t = e["task"]; batch = e["raw_id"].split("/")[0]
        acts = gt_actions(batch, len(t["Object"]), t["Task instruction"])
        if not acts:
            print(f"SKIP {e['raw_id']}: no GT actions found in {batch}.zip index"); continue
        ep_dir = os.path.join(out_root, e["raw_id"].replace("/", "__")); os.makedirs(ep_dir, exist_ok=True)
        rec = R.Recorder(ep_dir, True, False)
        Sim = R.make_instrumented_sim(SceneSimulator, rec)
        sim = Sim(a, t)
        sim.actor("stop")                                    # initial observation (step -1), as in validate()
        sim.gt_step = sim.count_gt_step(False)
        meta = {"episode_id": e["raw_id"], "mode": "ground_truth_replay", "scene": t["Scene"], "robot": t["Robot"],
                "instruction": t["Task instruction"], "targets": t["Object"], "num_stages": len(t["Object"]),
                "gt_step": t.get("gt_step"), "gt_actions": len(acts), "target_coords": []}
        for st in range(len(t["Object"])):
            cl = sim.get_coord(t["Object"][st])
            sn = [sim.pathfinder.snap_point(c) for c in cl] if cl else []
            _, c = sim.geodesic_distance(sn) if sn else (None, None)
            meta["target_coords"].append([float(x) for x in c] if c is not None else None)
        for idx, act, tgt in acts:
            if sim.episode_over:
                break
            if t["Object"][sim.stage] != tgt:
                print(f"  note: GT step {idx} labelled for '{tgt}' while simulator stage target is '{t['Object'][sim.stage]}'")
            sim.actor(act)
        res = sim.return_results()
        sim.close()
        meta["result"] = json.loads(json.dumps(res, default=float))
        meta["executed_actions"] = len(rec.steps)
        meta["collisions"] = sum(s["collided"] for s in rec.steps)
        json.dump(meta, open(os.path.join(ep_dir, "episode.json"), "w"), indent=2)
        with open(os.path.join(ep_dir, "steps.jsonl"), "w") as f:
            for s in rec.steps:
                f.write(json.dumps(s) + "\n")
        R.write_video(ep_dir, rec, meta); R.write_plot(ep_dir, rec, meta)
        if vids:
            os.makedirs(vids, exist_ok=True)
            shutil.copy(os.path.join(ep_dir, "episode.mp4"), os.path.join(vids, f"{k:02d}_GT__{e['raw_id'].replace('/', '__')}.mp4"))
        summary.append({"episode_id": e["raw_id"], "successes": res["successes"],
                        "nav_errors": meta["result"]["navigation_errors"], "actions": len(rec.steps)})
        print(f"=== GT {e['raw_id']}: successes={res['successes']} nav_errors="
              f"{[round(x, 2) for x in res['navigation_errors']]} actions={len(rec.steps)} (gt_step={t.get('gt_step')})", flush=True)
    json.dump(summary, open(os.path.join(out_root, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
