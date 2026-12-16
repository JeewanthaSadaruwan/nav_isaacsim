# Baseline results: FantasyVLN on LH-VLN (partial; NOT a reproduction)

## Configuration

| Item | Value |
|---|---|
| Model | `acvlab/FantasyVLN` (Qwen2.5-VL-7B, bf16), loaded with the repo's `My_VLM_NavModel` |
| Decoding | checkpoint `generation_config` (do_sample, T=1e-6, rep. penalty 1.05), `max_new_tokens=2048`, seed 0 |
| Code | `fantasy-vln` @ `01be276`; loop `HabitatAgent.validate()`; metrics `utils/metrics.py` via `compute_metrics.py` |
| Simulator | Habitat-Sim 0.3.1 headless, 512×512 sensors, 0.25 m forward / 30° turns, `max_step=500`, `success_dis=1 m` |
| Split | official **test** split (scene-based, 205 episodes / 27 HM3D val scenes); **6 episodes run** (all of scene `00861-GLAQ4DNUx5U`, the only scene installed) |
| GPU | 1 × RTX 5090; model and Habitat both on GPU 0 (`HAB_GPU_DEVICE=0`); torch 2.7.1+cu128 |
| Command | `python tools/run_episode.py --all-available --log-steps --video --output-dir results/test_available` then `compute_metrics.py --res_dir results/test_available` |

## Results (official metric code, `results/test_available/res.txt`)

| Episode | Stages | Robot | Successes | Oracle | NE per stage (m) | Actions | Calls |
|---|---|---|---|---|---|---|---|
| batch_1/episode_20 | 3 | spot | F F F | F F F | 26.7, 30.7, 2.5 | 126 | 26 |
| batch_1/episode_25 | 3 | spot | F F F | F F F | 17.6, 10.7, 5.6 | 114 | 24 |
| batch_3/episode_63 | 2 | spot | F F | F F | 19.1, 7.6 | 63 | 13 |
| batch_6/episode_17 | 3 | stretch | F F F | F F F | 17.7, 20.1, 22.1 | 152 | 31 |
| batch_6/episode_37 | 2 | spot | F F | F F | 22.5, 26.3 | 107 | 22 |
| batch_7/episode_27 | 3 | spot | F F F | **T T** F | 7.0, 4.6, 18.9 | 153 | 32 |

| Metric (6 episodes, 16 stages) | Value | Paper (full test set, Table 2) |
|---|---|---|
| SR | 0.00 | 2.44 |
| ISR | 0.00 (0/16 subtasks) | 11.01 |
| CSR | 0.00 | 9.64 |
| CGT | 0.00 | 8.99 |
| OSR | 0.00 (episode level) | — |
| NE (mean of episode means) | 16.53 m | — |
| TAR | 0.170 | — |

**Interpretation.** This is **not** a reproduction. It covers 6 of 205 test episodes from a single scene. At the paper's ISR of 11%, observing 0 successes in 16 subtasks has a probability of about 0.89¹⁶ ≈ 15%, so the result is consistent with the published numbers and does not indicate a pipeline fault. Reproducing Table 2 needs the full HM3D val download and `tools/eval_single_gpu.sh`.

## Runtime and behaviour

| | |
|---|---|
| Model load | 2.4 s (cached), 15.5 GiB; peak about 17 GiB with 23 images |
| Inference latency per call | mean 714 ms, median 866 ms, p95 887 ms (148 calls; 3 to 23 input images) |
| Actions per call | 4.8 (open-loop chunks of ≤ 5) |
| Wall time per episode | 19–52 s |
| Random-fallback actions (unparseable output) | 0 / 148 calls |
| Collisions | 49 of 494 forward moves (Habitat `observations["collided"]`) |
| Determinism | 3 complete reruns of all 6 episodes gave identical actions, poses and metrics |
| Termination | all 6: one STOP per stage (none hit `max_step`) |

## Failure observations (for StageVLN; n is small)

* **Premature STOP:** 10 of 16 stages ended with STOP **before** taking even the shortest-path number of steps (`nav_steps < gt_step`). Median STOP distance from the goal was 18.3 m (range 2.5–30.7 m).
* **Goal reached but not recognised:** in `batch_7/episode_27` the first action brings the agent 0.21 m from the bag (inside the 1 m radius). It doesn't stop, walks away and stops 7.0 m off. Stage 2 also passes within 1 m of the table without stopping.
* **No stage signal:** the same full instruction is sent at every step and `stop_count` is always 0 (see STAGEVLN_INTEGRATION_POINTS.md §1, §4).

## Artifacts

* `results/test_available/<episode>/`: `episode.json`, `steps.jsonl`, `model_calls.jsonl`, `frames/`, `episode.mp4`, `trajectory.png`
* `results/test_available/{summary.json, subset_1_results.txt, res.txt, run.log}`
* `results/episode_b7e27/`: the same single episode, including front depth `.npy` per step
