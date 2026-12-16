#!/usr/bin/env python
"""Generate the *conceptual* StageVLN recovery trajectory (NOT a model result).

What it does, in the official LH-VLN SceneSimulator (same scene, instruction, start pose and settings as the
recorded FantasyVLN baseline run):

  1. Re-executes the recorded FantasyVLN baseline actions (from its steps.jsonl) up to, but not including,
     the baseline's first STOP. Every pose is checked against the recorded baseline pose.
  2. At that point the baseline predicted STOP while the goal was still far away. Here the STOP is withheld
     ("goal not verified") and the remaining navigation is driven by habitat_sim's GreedyGeodesicFollower,
     the simulator's shortest-path planner, which knows the goal location. It stands in for the proposed
     memory-guided recovery. The planner's own STOP is then judged by the official success rule.

The result is a continuous, physically valid trajectory (no teleporting or stitching), but the recovery part
uses privileged goal information, so it is an illustration of intended behaviour, never a StageVLN result.

Run with the fantasyvln_eval env:
  python scripts/generate_recovery_demo.py \
      --baseline-dir videos/source/fantasyvln_baseline__batch_1__episode_20 \
      --output-dir   videos/source/stagevln_conceptual_recovery__batch_1__episode_20
"""
import argparse, json, os, sys

ROOT = os.path.expanduser("~/jeewan_space/nav_isaac_sim")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import run_episode as R  # official-pipeline helpers (args, split, instrumented simulator)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-step", type=int, default=None)
    ap.add_argument("--cfg-file", default=os.path.join(R.REPO, "lhvln/configs/infer.yaml"))
    cli = ap.parse_args()
    base_dir, out_dir = os.path.abspath(cli.baseline_dir), os.path.abspath(cli.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    base_meta = json.load(open(os.path.join(base_dir, "episode.json")))
    base_steps = [json.loads(l) for l in open(os.path.join(base_dir, "steps.jsonl"))]
    first_stop = next(i for i, s in enumerate(base_steps) if s["predicted_action"] == "stop")
    prefix = base_steps[:first_stop]

    os.chdir(R.REPO); sys.path.insert(0, os.path.join(R.REPO, "lhvln"))
    a, _ = R.build_args(cli)
    ep = next(e for e in R.load_split(a, cli.split) if e["raw_id"] == base_meta["episode_id"])
    t = ep["task"]
    from habitat_base.simulation import SceneSimulator

    rec = R.Recorder(out_dir, True, False)
    sim = R.make_instrumented_sim(SceneSimulator, rec)(a, t)
    sim.actor("stop")                         # initial observation, exactly as HabitatAgent.validate()
    sim.gt_step = sim.count_gt_step(False)

    # ---- phase 1: replay the recorded baseline actions, verify poses
    max_dev = 0.0
    for s in prefix:
        sim.actor(s["predicted_action"])
        got = rec.steps[-1]["position_after"]
        max_dev = max(max_dev, max(abs(g - b) for g, b in zip(got, s["position_after"])))
    if max_dev > 1e-3:
        raise SystemExit(f"baseline replay diverged from the recording (max {max_dev:.4f} m); aborting")
    failure = {"step_index": len(rec.steps), "stage": sim.stage, "target": t["Object"][sim.stage],
               "geodesic_distance_m": float(sim.info["geo dis"]),
               "baseline_action_here": base_steps[first_stop]["predicted_action"],
               "position": rec.steps[-1]["position_after"]}
    print(f"baseline prefix reproduced: {len(prefix)} actions, max pose deviation {max_dev:.2e} m")
    print(f"baseline STOP withheld at step {failure['step_index']}: {failure['geodesic_distance_m']:.2f} m from '{failure['target']}'")

    # ---- phase 2: scripted recovery with the simulator's shortest-path planner (privileged goal info)
    import habitat_sim
    planner_errors = 0
    while not sim.episode_over:
        goal = sim.info["target coord"]
        try:
            act = sim.get_next_action(goal)
        except habitat_sim.errors.GreedyFollowerError:
            planner_errors += 1
            act = "stop"
        sim.actor(act if act is not None else "stop")
    res = json.loads(json.dumps(sim.return_results(), default=float))
    sim.close()

    for i, s in enumerate(rec.steps):
        s["phase"] = "baseline_replay" if i < len(prefix) else "scripted_recovery_shortest_path"
    meta = {"episode_id": ep["raw_id"], "mode": "conceptual_recovery_demo (NOT a model result)",
            "scene": t["Scene"], "instruction": t["Task instruction"], "targets": t["Object"],
            "num_stages": len(t["Object"]), "baseline_dir": base_dir,
            "baseline_prefix_actions": len(prefix), "baseline_replay_max_pose_dev_m": max_dev,
            "failure_point": failure, "recovery_policy": "habitat_sim.nav.GreedyGeodesicFollower to the "
            "simulator's current goal coordinate (privileged information; stand-in for proposed memory-guided recovery)",
            "planner_errors": planner_errors, "result": res, "executed_actions": len(rec.steps),
            "collisions": sum(s["collided"] for s in rec.steps),
            "navmesh_points": rec.extra.get("navmesh_points", [])}
    json.dump(meta, open(os.path.join(out_dir, "episode.json"), "w"), indent=1)
    with open(os.path.join(out_dir, "steps.jsonl"), "w") as f:
        for s in rec.steps:
            f.write(json.dumps(s) + "\n")
    print(f"=== RECOVERY DEMO {ep['raw_id']}: successes={res['successes']} "
          f"nav_errors={[round(x, 2) for x in res['navigation_errors']]} actions={len(rec.steps)}")


if __name__ == "__main__":
    main()
