# Inference guide

All commands run from `~/jeewan_space/nav_isaac_sim` with the env active:

```bash
conda activate fantasyvln_eval
export HAB_GPU_DEVICE=0 PYTHONDONTWRITEBYTECODE=1      # single GPU: Habitat renders on GPU 0
```

## Pipeline (repo code, unchanged)

```
episode_task/*.json.gz ──EpisodeDataset──► create_split_datasets (by scene) ──► test split (205 eps)
        │
HabitatAgent(args, task, nav_model)              lhvln/utils/agent.py
  └─ SceneSimulator(args, task)                   lhvln/habitat_base/simulation.py  (HM3D scene, 3 RGB cams −60/0/+60°,
                                                                                       0.25 m forward, 30° turns)
validate():
  obs = actor('stop')  # initial 3 views (366×366, contrast ×1.5, from display_env)
  loop until episode_over:
     if action queue empty:
        actions = My_VLM_NavModel.step({instruction, view_feats=[l,f,r] paths, stop_count})
                  └ prompt(+ ≤20 history front frames) → Qwen2.5-VL generate → <answer><|..|>×≤5</answer>
     action = queue.pop(0)
     obs, done, info = actor(action)   # STOP closes the current stage (success if geodesic < 1 m)
     history += front frame; history cleared after STOP
  return successes / oracle / nav_steps / nav_errors / gt_step / gt_path → NavigationMetrics
```

## A. Single episodes / subsets: `tools/run_episode.py`

```bash
python tools/run_episode.py --list                       # split listing with scene availability
python tools/run_episode.py --episode-id batch_7/episode_27 --log-steps --video --output-dir results/ep_b7e27
python tools/run_episode.py --index 130 --log-steps --save-depth --output-dir results/ep130
python tools/run_episode.py --all-available --log-steps --video --output-dir results/test_available
python lhvln/compute_metrics.py ...                      # see below; output format is run.py-compatible
```

Options: `--split {train,valid,test}` (default test, scene-based like `run.py`), `--seed` (default 0, as in `run.py`), `--max-step` (default 500 from `infer.yaml`), `--checkpoint`, `--limit`, `--no-plot`.

What it does: it builds args from `infer.yaml` exactly as `run.py` does, seeds with `utils.parser.random_seed`, loads `My_VLM_NavModel`, and runs **`HabitatAgent.validate()` itself**. Logging works by swapping in a recording subclass of `SceneSimulator` and pass-through wrappers around `My_VLM_NavModel.step` and `processor.batch_decode`. These only record values and never change them. Checked: the logged actions match the simulator's own printout (153/153), and re-running gives identical actions and poses.

### Outputs (per episode folder `<batch>__<episode>/`)

| File | Content |
|---|---|
| `episode.json` | metadata (instruction, subtasks, targets, scene, robot, gt_step, snapped goal coordinates), the official result dict, episode metrics, termination reason, number of actions/calls, random-fallback count, mean latency, collisions |
| `steps.jsonl` (`--log-steps`) | one line per executed action: step, stage, target, instruction, `observation_paths` (the 3 views the model saw), `predicted_action`, `stop_predicted`, `model_call_id`, `action_index_in_call`, pose before/after (position xyz, rotation wxyz, yaw), `collided` (Habitat `observations["collided"]`; always false for STOP, which isn't sent to the simulator), geodesic distance after, successes so far, `sim_step_ms` |
| `model_calls.jsonl` (`--log-steps`) | one line per model call: number of input/history images, `stop_count`, **raw generated text**, `answer_parsed` (False means the baseline picked a *random* action), parsed actions, `inference_time_ms`, peak GPU memory |
| `frames/NNNN_{left,front,right}.png` | observations exactly as fed to the model (366×366); `--save-depth` adds `NNNN_depth_front.npy` (512×512, metres) |
| `episode.mp4` (`--video`) | 3-view video with step, action, stage, target, distance, successes and instruction overlaid |
| `trajectory.png` | top-down x–z: sampled navmesh (same floor), agent path coloured by stage, start, STOP points, collisions, snapped goal per stage. **No GT path**: GT trajectories aren't in the eval data |
| `.cache/`, `outputs/success_traj/` | written by the official `validate()` itself |

Per run folder: `summary.json` (per-episode rows + metrics) and `subset_1_results.txt` (the `run.py` element-wise format), so

```bash
cd fantasy-vln && python lhvln/compute_metrics.py --res_dir ../results/test_available
```

aggregates with the **official** metric code.

Logs are not available for: action probabilities/logits (`generate()` returns only token ids), and intermediate CoT, because at test time the model runs non-CoT and `<think>`/`<var>` come back empty.

## B. Official evaluation command

Multi-GPU (unchanged): edit `HAB_GPU_ID`, `RUN_GPU_IDS`, `SAVE_PATHS`, `MODEL_IDS` in `fantasy-vln/eval.sh`, then run `./eval.sh`.

Single GPU (this machine):

```bash
tools/eval_single_gpu.sh            # env: GPU=0 SAVE_PATH=... MODEL_ID=...
```

This runs `lhvln/run.py --cfg_file lhvln/configs/infer.yaml --subset_id 1 --num_gpus 1 ...` and then `compute_metrics.py`, exactly like `eval.sh`. It needs **all 27 HM3D val scenes**. Verified so far: arg parsing, the 205-episode scene split and model loading. It currently stops at the first test episode, whose scene (`00880-Nfvxx8J5NCo`) isn't installed yet.

Expected runtime for the full test split, extrapolated from the 6 episodes run here (20–52 s each): roughly 2–3 hours on one RTX 5090.

## C. Ground-truth (expert) replay: `tools/replay_gt.py`

```bash
python tools/replay_gt.py --random 5 --seed 0 --output-dir outputs/gt_replay --videos-dir outputs/gt_videos
python tools/replay_gt.py --episode-id batch_7/episode_27 --output-dir outputs/gt_replay
```

* Expert actions come from the step-folder names `<step>_<action>_for_<target>` inside the LHPR-VLN `batch_N.zip`. Only each zip's **central directory** is read over HTTP range requests (`tools/remote_zip_names.py`): 12–44 MB per batch instead of 4–15 GB. File lists are cached in `downloads/gt_actions/`.
* Executed with the official `SceneSimulator.actor()` from the episode start; no model involved. Success is judged by the official rule.
* Decoding rules (verified by 14/14 stages succeeding): sort by step index; at an equal index the move comes before the STOP; the `-1` entry is dropped (it's either the `move_forward` `SceneSimulator.__init__` already performs, or just the initial-observation folder), **except** a `-1` STOP for a target that has no other STOP (first goal reached at the start).
* Result for 5 episodes in scene 00861: all 14 stages succeed, stopping 0.10–0.89 m from the goal.
* `trajectory.png` stars mark the goal **instance the simulator measured against** at the end of each stage (`goal_coord_used` in `steps.jsonl`). Objects such as "bag" can have several instances.
