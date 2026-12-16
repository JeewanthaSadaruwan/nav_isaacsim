# Simulation scenario used for the demonstration

## Selected episode
| Field | Value |
|---|---|
| Benchmark | LH-VLN (LHPR-VLN data), official **test** split |
| Episode | `batch_1/episode_20` |
| Scene | HM3D `00861-GLAQ4DNUx5U` (two floors), Habitat-Sim 0.3.1 |
| Instruction | "take the bath towel in bedroom to the laundry basket in bathroom, then retrieve a bag from the kitchen" |
| Subtasks (targets) | 1. bath towel → 2. laundry basket → 3. bag |
| Goal locations | goals 1 and 2 on the upper floor, goal 3 on the ground floor |
| Success rule (official) | STOP within 1 m (geodesic) of the current goal |
| Actions | move forward 0.25 m, turn left/right 30°, stop. Step limit 500 |

### Why this episode
- It has the longest expert path of the 6 test episodes available locally: 355 actions across rooms on two floors.
- It has 3 dependent subtasks.
- The real baseline run shows a clear, documented failure: a premature STOP on subtask 1, 26.7 m from the goal, after 47 actions.
- A ground-truth replay of the same episode exists.

## The three trajectories
All three start from the same simulator state: the same start pose (checked to 1e-6 m), the same instruction, scene and settings.

| # | Trajectory | Source | Kind | Result (simulator) |
|---|---|---|---|---|
| 1 | Ground truth / reference | Expert action sequence from the LHPR-VLN dataset, replayed with the official `SceneSimulator` (`tools/replay_gt.py`) | Dataset reference | 3/3 reached; STOP errors 0.13 / 0.29 / 0.13 m; 355 actions |
| 2 | FantasyVLN baseline | Real inference with the official `acvlab/FantasyVLN` checkpoint via the official `HabitatAgent.validate()` (`tools/run_episode.py`) | **Measured** | 0/3 reached; STOP errors 26.68 / 30.71 / 2.47 m; 126 actions |
| 3 | StageVLN conceptual recovery | `scripts/generate_recovery_demo.py` | **Illustration, not a model result** | 3/3 reached; STOP errors 0.81 / 0.94 / 0.91 m; 387 actions |

### How trajectory 3 is produced
1. The first 46 baseline actions are re-executed in the simulator. Every resulting pose matches the recorded baseline pose; the maximum deviation is 0.0 m.
2. At step 47 the baseline predicted STOP, 26.7 m from the bath towel. Here that STOP is withheld: "Goal not verified — continue navigation".
3. From there, `habitat_sim.nav.GreedyGeodesicFollower`, the simulator's shortest-path planner, drives toward the simulator's goal coordinate. The planner's own STOPs are judged by the official success rule.

The trajectory is continuous and physically valid: no teleporting, and no stitching of unrelated runs. The recovery part, however, uses privileged knowledge of the goal location. It stands in for the proposed memory-guided recovery and **is not a StageVLN result**. StageVLN is not implemented yet.

## Differences between the runs (documented)
- **Different action counts per subtask.** Video 04 aligns the runs on subtask boundaries (event-based), as described in `sync_plan.json`. Within a subtask each panel plays its own actions, one per frame at 8 fps. A panel that finishes a subtask earlier is dimmed and waits.
- **One extra shared event.** Baseline and conceptual demo are identical up to step 46. Video 04 pauses there for 4 s, showing the same pose in both panels.
- **Goal measured to the nearest instance.** The simulator measures distance to the nearest instance of the target class. Map stars show the instances the reference trajectory reached.
- **Frame resolution.** Camera frames are the simulator's 512×512 renders, which the official `display_env` stores at 366×366. They are upscaled for 1080p export.
- **Collisions.** Collisions with walls are allowed by the simulator; they happened in all three runs (1, 6 and 3 times respectively).

## Limitations
- This is one episode, and it is illustrative. Our partial baseline evaluation covers 6 test episodes and 16 subtasks, in which FantasyVLN reached 0 subtasks. It is not a reproduction of the paper's numbers.
- Only scene 00861 of the 27 test scenes is installed. The remaining scenes need HM3D (Matterport) access.
