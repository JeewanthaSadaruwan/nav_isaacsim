#!/usr/bin/env python
"""Build metadata/{ground_truth,fantasyvln,stagevln}.json from the simulator logs of the three runs.

Every number written here comes from a run's own records (videos/source/<run>/steps.jsonl and episode.json):
step index, action, subtask, geodesic distance to the current goal, and the simulator's STOP/success verdicts.
Nothing is estimated.

Each MP4 shows step k at a known source-frame index. This script computes that index from the rendering schedule
of scripts/generate_comparison.py: a 4 s intro card, 1 frame per step, a 2 s hold at every STOP, a 3 s hold at
the conceptual-recovery divergence point, and a 4 s outro card. It then VERIFIES every index by comparing the
decoded video frame with the raw simulator image of that step. It refuses to write the metadata if any frame
does not match, or if the frame totals differ from the files.

  python build_metadata.py            (fantasyvln_eval env: numpy + Pillow; system ffmpeg)
The JSON files can be edited by hand afterwards (event texts, durations, explanations).
"""
import json, os, subprocess
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
CFG = json.load(open(os.path.join(HERE, "config.json")))
SRC_FPS = 8                       # generate_comparison.py FPS
INTRO, STOP_HOLD, EVENT_HOLD = 4 * SRC_FPS, 2 * SRC_FPS, 3 * SRC_FPS


def decode_crop(path, box, w_src=1920, h_src=1080):
    x, y, w, h = box
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"crop={w}:{h}:{x}:{y}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def schedule(n_steps, stop_idx, extra_idx):
    """source-video frame index at which the observation after step idx (idx=-1: initial) first appears"""
    frames, f = {}, INTRO
    for idx in range(-1, n_steps):
        frames[idx] = f
        f += EVENT_HOLD if idx in extra_idx else (STOP_HOLD if idx in stop_idx else 1)
    return frames, f + INTRO      # second value = expected total frame count


def build(key):
    m = CFG["methods"][key]
    run_dir = os.path.join(PROJ, m["source_run"])
    steps = [json.loads(l) for l in open(os.path.join(run_dir, "steps.jsonl"))]
    ep = json.load(open(os.path.join(run_dir, "episode.json")))
    res = ep["result"]
    n_sub = len(ep["targets"])
    stop_idx = [i for i, s in enumerate(steps) if s["predicted_action"] == "stop"]
    fp = ep.get("failure_point", {}).get("step_index")
    extra = {fp - 1} if fp is not None else set()
    frame_of, total = schedule(len(steps), set(stop_idx), extra)

    video = os.path.join(HERE, m["video"])
    cam = decode_crop(video, CFG["source_layout"]["camera_box"])
    if len(cam) != total:
        raise SystemExit(f"{key}: video has {len(cam)} frames, schedule predicts {total}")
    # verify: decoded crop == raw simulator front image (upscaled like the renderer), for every step
    x, y, w, h = CFG["source_layout"]["camera_box"]
    view_y0 = CFG["source_layout"]["front_view_origin"][1]
    worst = 0.0
    for idx, f in frame_of.items():
        png = os.path.join(run_dir, "frames", f"{idx + 1:04d}_front.png")
        ref = np.asarray(Image.open(png).convert("RGB").resize((600, 600), Image.LANCZOS))[y - view_y0:y - view_y0 + h]
        err = float(np.abs(cam[f].astype(np.int16) - ref.astype(np.int16)).mean())
        worst = max(worst, err)
        if err > CFG["source_layout"]["verify_max_mean_abs_err"]:
            raise SystemExit(f"{key}: frame {f} does not match step {idx} (mean abs err {err:.1f})")

    out_steps = []
    for idx in range(-1, len(steps)):
        if idx < 0:
            out_steps.append({"step": 0, "frame": frame_of[-1], "subtask": 1, "action": None,
                              "distance_to_goal": None, "status": "start"})
            continue
        s = steps[idx]
        k = s["stage"]
        if s["predicted_action"] == "stop":
            dist = float(res["navigation_errors"][k])
            status = ("final_goal_reached" if k == n_sub - 1 else "goal_reached") if res["successes"][k] else "premature_stop"
        else:
            dist = float(s["geodesic_distance_after_m"])
            status = "recovering" if s.get("phase", "").startswith("scripted_recovery") else "navigating"
        out_steps.append({"step": idx + 1, "frame": frame_of[idx], "subtask": k + 1, "action": s["predicted_action"],
                          "distance_to_goal": round(dist, 2), "status": status})

    subtasks = []
    for k in range(n_sub):
        end = stop_idx[k] if k < len(stop_idx) else None
        subtasks.append({"subtask": k + 1, "target": ep["targets"][k], "completed": bool(res["successes"][k]),
                         "stop_distance_m": round(float(res["navigation_errors"][k]), 2),
                         "end_step": end + 1 if end is not None else None})

    # events: subtask ends from the simulator verdicts + the configured narrative events for this method
    events = []
    for st in subtasks:
        if st["end_step"] is None:
            continue
        k = st["subtask"]
        if st["completed"]:
            last = k == n_sub
            events.append({"step": st["end_step"], "type": "final_goal_reached" if last else "subtask_completed",
                           "title": "Final goal reached" if last else f"Subtask {k} completed",
                           "detail": f"STOP {st['stop_distance_m']:.2f} m from the {st['target']}",
                           "duration_s": 2.5, "timeline_label": f"{m['short']}: S{k} ✓"})
        else:
            events.append({"step": st["end_step"], "type": "premature_stop", "title": "Premature STOP",
                           "detail": f"Goal not reached: {st['stop_distance_m']:.1f} m from the {st['target']}",
                           "duration_s": 3.0, "timeline_label": f"{m['short']}: STOP (S{k} ✗)"})
    for ev in m.get("narrative_events", []):
        e = dict(ev)
        if e.get("step") == "failure_point":
            e["step"] = fp + 1                   # 1-based step at which the baseline predicted its premature STOP
        events.append(e)
    events.sort(key=lambda e: (e["step"], e.get("offset_s", 0)))

    meta = {"method": m["title"], "key": key, "kind": m["kind"], "video": m["video"],
            "source_run": m["source_run"], "episode_id": ep["episode_id"], "scene": ep["scene"],
            "instruction": ep["instruction"], "num_subtasks": n_sub,
            "frame_verification": {"checked_steps": len(frame_of), "worst_mean_abs_err": round(worst, 2)},
            "subtasks": subtasks, "events": events, "steps": out_steps}
    out = os.path.join(HERE, "metadata", m["metadata"])
    json.dump(meta, open(out, "w"), indent=1)
    print(f"{key:9s}: {len(out_steps)} steps, {len(events)} events, frames verified "
          f"(worst mean abs err {worst:.2f}) -> metadata/{m['metadata']}")


if __name__ == "__main__":
    for k in CFG["methods"]:
        build(k)
