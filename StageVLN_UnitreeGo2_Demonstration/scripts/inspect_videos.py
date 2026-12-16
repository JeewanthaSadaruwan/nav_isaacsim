#!/usr/bin/env python3
"""Inventory every Habitat MP4 in the workspace and write documentation/video_metadata.csv.

The trajectory type of a video is only assigned when a metadata file next to it proves it:
  * episode.json with "checkpoint" + model_calls.jsonl   -> FantasyVLN inference (real model run)
  * episode.json with mode == "ground_truth_replay"      -> dataset expert actions replayed
  * episode.json with mode starting "conceptual_recovery" -> scripted illustration (not a model result)
Copies in outputs/videos and outputs/gt_videos are matched to their source run by episode id in the filename.
Anything else is written as "unverified".

  python3 scripts/inspect_videos.py
"""
import csv, glob, json, os, re, subprocess

WS = os.path.expanduser("~/jeewan_space/nav_isaac_sim")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJ, "documentation", "video_metadata.csv")


def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate,nb_frames:format=duration", "-of", "json", p],
                       capture_output=True, text=True)
    j = json.loads(r.stdout or "{}")
    s = (j.get("streams") or [{}])[0]
    num, den = (s.get("r_frame_rate", "0/1").split("/") + ["1"])[:2]
    return {"duration_s": round(float(j.get("format", {}).get("duration", 0)), 2),
            "resolution": f"{s.get('width')}x{s.get('height')}",
            "fps": round(float(num) / float(den or 1), 2), "frames": s.get("nb_frames")}


def classify(meta_dir):
    ep = os.path.join(meta_dir, "episode.json")
    if not os.path.exists(ep):
        return None
    e = json.load(open(ep))
    mode = e.get("mode", "")
    if mode == "ground_truth_replay":
        kind = "ground_truth_replay (LHPR-VLN expert actions)"
    elif mode.startswith("conceptual_recovery"):
        kind = "conceptual_recovery_demo (scripted; NOT a model result)"
    elif e.get("checkpoint") and os.path.exists(os.path.join(meta_dir, "model_calls.jsonl")):
        kind = "fantasyvln_inference (real model run)"
    else:
        kind = "unverified"
    res = e.get("result", {})
    succ = res.get("successes")
    if succ is None:
        outcome = "unverified"
    else:
        ne = [round(x, 2) for x in res.get("navigation_errors", [])]
        outcome = f"{sum(map(bool, succ))}/{len(succ)} subtasks reached; stop errors (m) {ne}"
    stage = ""
    if "step_task" in e.get("mode", "") or ":" in e.get("episode_id", ""):
        stage = "step task"
    return {"episode_id": e.get("episode_id"), "scene_id": e.get("scene"),
            "instruction": e.get("instruction"), "trajectory_type": kind, "outcome_verified": outcome,
            "task_kind": stage or "long-horizon", "metadata_source": os.path.relpath(ep, WS)}


def find_meta(mp4):
    d = os.path.dirname(mp4)
    m = classify(d)
    if m:
        return m
    name = os.path.basename(mp4)
    mm = re.search(r"(batch_\d+__episode_\d+)(_ST\d+)?", name)
    if not mm:
        return None
    eid = mm.group(1) + (mm.group(2).replace("_ST", "_ST") if mm.group(2) else "")
    cands = []
    if "gt_videos" in d:
        cands = [os.path.join(WS, "outputs/gt_replay", mm.group(1))]
    elif os.path.basename(d) == "videos" and "outputs" in d:
        cands = glob.glob(os.path.join(WS, "outputs/step_tasks_10", f"*{mm.group(1)}*{(mm.group(2) or '').replace('_ST', ':ST').replace(':', '*')}*"))
    for c in cands:
        m = classify(c)
        if m:
            m["metadata_source"] += " (matched by filename)"
            return m
    return None


def main():
    vids = sorted(p for p in glob.glob(os.path.join(WS, "**/*.mp4"), recursive=True)
                  if "/StageVLN_UnitreeGo2_Demonstration/videos/processed" not in p
                  and "/StageVLN_UnitreeGo2_Demonstration/videos/comparison" not in p)
    rows = []
    for p in vids:
        m = find_meta(p) or {"episode_id": "unverified", "scene_id": "unverified", "instruction": "unverified",
                             "trajectory_type": "unverified", "outcome_verified": "unverified",
                             "task_kind": "unverified", "metadata_source": ""}
        rows.append({"filename": os.path.relpath(p, WS), **probe(p), **m})
    cols = ["filename", "duration_s", "resolution", "fps", "frames", "episode_id", "scene_id", "task_kind",
            "trajectory_type", "outcome_verified", "instruction", "metadata_source"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} videos -> {os.path.relpath(OUT, WS)}")
    for r in rows:
        print(f"  {r['trajectory_type'][:32]:32s} {r['duration_s']:6.1f}s {r['resolution']:9s} {r['filename']}")


if __name__ == "__main__":
    main()
