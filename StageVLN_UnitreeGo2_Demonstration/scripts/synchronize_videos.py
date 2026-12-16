#!/usr/bin/env python3
"""Event-based alignment of the three trajectories of the selected episode.

All three runs start from the same simulator state (same scene, start pose, instruction, settings), so step 0
is a true common event. After that the runs take different numbers of actions per subtask, so they are aligned
on the only events they share: the end of each subtask (the STOP that closes stage k). Within stage k every
run plays its own actions one per frame; a run that ends stage k earlier holds its last frame until the
longest run reaches the same event. One extra common event exists between baseline and conceptual demo:
the step where the baseline predicted its first (premature) STOP, which is where the demo diverges.

Writes documentation/sync_plan.json, consumed by generate_comparison.py.

  python3 scripts/synchronize_videos.py
"""
import json, os

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJ, "videos", "source")
RUNS = {
    "gt": "ground_truth_replay__batch_1__episode_20",
    "baseline": "fantasyvln_baseline__batch_1__episode_20",
    "stagevln": "stagevln_conceptual_recovery__batch_1__episode_20",
}


def load(run):
    d = os.path.join(SRC, RUNS[run])
    steps = [json.loads(l) for l in open(os.path.join(d, "steps.jsonl"))]
    meta = json.load(open(os.path.join(d, "episode.json")))
    return d, steps, meta


def stage_ranges(steps, n_stages):
    """[(first_step_idx, last_step_idx_inclusive)] per stage; None if the stage was never started."""
    out = []
    for k in range(n_stages):
        idx = [i for i, s in enumerate(steps) if s["stage"] == k]
        out.append((idx[0], idx[-1]) if idx else None)
    return out


def main():
    runs = {r: load(r) for r in RUNS}
    n = runs["gt"][2]["num_stages"]
    starts = {r: runs[r][1][0]["position_before"] for r in runs}
    same_start = all(max(abs(a - b) for a, b in zip(starts[r], starts["gt"])) < 1e-6 for r in runs)
    instr = {runs[r][2]["instruction"] for r in runs}
    plan = {"episode_id": runs["gt"][2]["episode_id"], "scene": runs["gt"][2]["scene"],
            "instruction": runs["gt"][2]["instruction"], "targets": runs["gt"][2]["targets"],
            "same_start_pose": same_start, "same_instruction": len(instr) == 1, "runs": {}, "segments": []}
    for r, (d, steps, meta) in runs.items():
        plan["runs"][r] = {"dir": os.path.relpath(d, PROJ), "num_actions": len(steps),
                           "stage_ranges": stage_ranges(steps, n), "result": meta["result"]}
    fp = runs["stagevln"][2]["failure_point"]["step_index"]
    base_first_stop = next(i for i, s in enumerate(runs["baseline"][1]) if s["predicted_action"] == "stop")
    assert fp == base_first_stop, "demo divergence point must equal the baseline's first STOP"
    plan["divergence_event"] = {"step_index": fp, "stage": runs["stagevln"][2]["failure_point"]["stage"],
                                "baseline_stop_distance_m": runs["stagevln"][2]["failure_point"]["geodesic_distance_m"]}
    for k in range(n):
        lens = {}
        for r in runs:
            rg = plan["runs"][r]["stage_ranges"][k]
            lens[r] = 0 if rg is None else rg[1] - rg[0] + 1
        plan["segments"].append({"stage": k, "target": plan["targets"][k], "actions": lens,
                                 "frames": max(lens.values())})
    out = os.path.join(PROJ, "documentation", "sync_plan.json")
    json.dump(plan, open(out, "w"), indent=1)
    print(json.dumps({k: plan[k] for k in ("same_start_pose", "same_instruction", "divergence_event")}))
    for s in plan["segments"]:
        print(f"  stage {s['stage'] + 1} ({s['target']}): actions {s['actions']} -> {s['frames']} aligned frames")


if __name__ == "__main__":
    main()
