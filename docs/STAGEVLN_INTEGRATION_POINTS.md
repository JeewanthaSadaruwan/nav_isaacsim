# StageVLN integration points in FantasyVLN (LH-VLN eval code)

Repo: `fantasy-vln` @ `01be276`. Paths are relative to `fantasy-vln/lhvln/`. Line numbers are for that commit.
**[CONFIRMED]** means verified by reading the code and/or the step logs of real runs. **[PROPOSED]** means a modification that doesn't exist yet. Nothing here changes model weights.

## Control flow summary

`run.py:57` creates `HabitatAgent` per episode → `utils/agent.py:76 validate()` runs the loop → `NavModel/VLMModel.py:166 step()` produces ≤ 5 actions → `habitat_base/simulation.py:86 actor()` executes each one.

The model is called **only when its action queue is empty** (`agent.py:144-152`), so it plans in open-loop chunks of up to 5 actions: 4.8 actions per call on average in the runs here.

---

### 1. Where the instruction enters — [CONFIRMED]

| | |
|---|---|
| Source | `simulation.py:27` `self.ins = config['Task instruction']` → `agent.py:130` `"instruction": self.task_sim.ins` → `VLMModel.py:168` `task_ins` → `_get_prompt()` `VLMModel.py:66-90`, line 85 `"# Your mission is: {task_ins}"` |
| Input / output | str (the whole long-horizon instruction) → prompt text |
| Constraints | The **same full instruction** is sent at every step of every stage. Nothing tells the model which subtask is active. |

### 2. How visual observations are processed — [CONFIRMED]

| | |
|---|---|
| Source | `simulation.py:96-104` `actor()` → `visualization.py:14 display_env()`: left/front/right RGBA 512×512 → contrast ×1.5 → resize 366×366 → returns 3 PIL images. `agent.py:~107-112` saves them to `.cache/<n>.png`; the **paths** go to the model as `view_feats`. `VLMModel.py:96 _prepare_nav_inputs` → `qwen_vl_utils.process_vision_info` → `AutoProcessor`. |
| History | `agent.py:171-173` appends the **front** frame after every executed action and keeps the last 20; `agent.py:176-177` **clears history after STOP**. (`VLMModel.py:219` `his_images.extend` is commented out.) Prompt: `"# Your historical pictures are: <image>×(n-3)"` then `"current observations is leftside: <image>, frontside: <image>, rightside: <image>"`. |
| Constraints | The number of `<image>` placeholders must equal the number of images. Depth is rendered but **not** given to the model. Up to 23 images per call, about 4–5k tokens. |

### 3. Where actions are generated — [CONFIRMED]

| | |
|---|---|
| Source | `VLMModel.py:166 step()`: chat template → `model.generate(max_new_tokens=2048)` (line 208, checkpoint `generation_config`: effectively greedy) → `batch_decode` → `_get_action()` `VLMModel.py:120` parses `<answer>…</answer>` (or `<var>…</answer>`) into tokens `<|forward|left|right|stop|>` → `move_forward / turn_left / turn_right / stop`. |
| Output | `(list[str] actions ≤5, None)` |
| Constraints | If parsing fails, the baseline **substitutes a random action** (`VLMModel.py:126,135`). `run_episode.py` logs this as `answer_parsed=false` (0 times so far). Logits aren't returned; capturing them needs `generate(output_scores=True, return_dict_in_generate=True)` [PROPOSED]. |

### 4. Where STOP is handled — [CONFIRMED]

| | |
|---|---|
| Source | `agent.py:152` pops `'stop'` → `simulation.py:117-139`: success if geodesic distance < `success_dis` (1 m); nav error recorded; `self.stage += 1`; episode over after the last stage. `simulation.py:141` ends the episode at `max_step` (500). `agent.py:176` clears the history. |
| Observed facts | `stop_count` is **always 0**: initialized at `agent.py:95`, never incremented. The `note_part` text that would mention it (`VLMModel.py:86-89`) is built but **not returned** (line 90). The model therefore gets **no explicit stage counter**; the only hint is the cleared history. The remaining queued actions are **not** cleared after a STOP (`agent.py:146-152`), so carry-over into the next stage is possible (observed 0 times in 6 episodes). |
| StageVLN hook | A goal verifier can sit between `step()` and `actor()`: intercept `'stop'`, decide whether to accept or veto it [PROPOSED]. |

### 5. Can the instruction change during an episode? — [CONFIRMED mechanism] / [PROPOSED use]

`agent.py:130` reads `self.task_sim.ins` **on every iteration**, so setting `agent.task_sim.ins = <new text>` (for example the current subtask, or the step-task instruction from `st_task[i]["Task instruction"]`) affects the next model call with no weight changes. Constraint: the model was trained on the full LH instruction in this exact template, so other text is out of distribution. That is what StageVLN would measure.

### 6. Injecting external text or memory without changing weights — [PROPOSED]

* Override `My_VLM_NavModel._get_prompt` (subclass, or wrap it as `run_episode.py` wraps `step`) to append e.g. `"# Progress: subgoal 2/3 (bag) reached. Current goal: table in kitchen."` after `mission_part`, or re-enable the unused `note_part` with a real `stop_count`.
* Memory images can be added to `his_images` (≤ 20 front frames) as long as the placeholder count matches.
* Constraints: keep the `<|NAV|>`-free template the model saw at test time (`note_part`, which contains `<|NAV|>`, is currently unused); text is part of the input only, so it's fully reversible.

### 7. Restarting or continuing from a simulator state — [CONFIRMED primitives] / [PROPOSED snapshot]

* Primitives: `simulation.py:153 set_state(pos, rot)`, `simulation.py:354 return_state()`. Step tasks already use them (`agent.py:82-86`, from `start_pos`/`start_yaw`).
* Full episode state lives in: `SceneSimulator.{step, stage, successes, oracle_successes, nav_steps, nav_errors, gt_path, info, observations}` plus `nav_model.his_images` (list of PNG paths) plus the local `action_list` inside `validate()`.
* `validate()` is one monolithic loop, so branching mid-episode needs a resumable copy of that loop that can snapshot and restore all of the above [PROPOSED].
* Determinism: Habitat `random_seed=0` and greedy decoding give **identical runs** (verified: 63/63 actions and all poses identical on rerun).

### 8. Comparing baseline vs corrected runs — [CONFIRMED tooling]

Run the baseline with `tools/run_episode.py --log-steps`, then run the corrected variant with the same `--seed` and episode. Diff `steps.jsonl` (actions, poses, `stop_predicted`, geodesic distance) and `episode.json` (successes, nav_errors). Both write `run.py`-format results, so `compute_metrics.py` scores both identically.

### 9. Intercepting actions for diagnostics — [CONFIRMED]

* Model side: wrap `nav_model.step` (implemented in `tools/run_episode.py:instrument_model`).
* Simulator side: subclass `SceneSimulator.actor` (implemented in `make_instrumented_sim`).
* Privileged oracle (diagnostics/evaluation only, not for the agent): `agent.py:140` already computes `label = task_sim.get_next_action(info["target coord"])`, the greedy shortest-path action (`simulation.py:348`), every step and never uses it. It's useful for marking "wrong decision" steps. `info['geo dis']` gives the geodesic distance to the current goal.

## Failure patterns seen in the 6 test episodes (scene 00861)

These are only indicative, because n = 6. Stage-level evidence comes from `steps.jsonl`.

* **Goal reached but not recognised:** in `batch_7/episode_27` the first action brings the agent 0.21 m from the bag. It doesn't stop and finally stops 7.0 m away. It also passes within 1 m of the table (stage 2) and stops 4.6 m away.
* **Premature STOP:** 10/16 stages end with STOP before even `gt_step` (shortest-path) steps. Median STOP distance is 18.3 m (range 2.5–30.7 m).
* **Collisions:** 49/494 forward moves collide (about 10%), a possible signal of a stuck or looping agent.
* **No stage awareness:** see §1 and §4. Same instruction every step, `stop_count = 0`.

These map directly onto StageVLN's goal verification (veto or accept STOP) and stage-aligned memory (tell the model which subgoal is active).

## Upstream quirk in step-task mode (`validate(step_task=True)`) — [CONFIRMED]

`agent.py:79` takes the initial observation (`actor('stop')`) **before** `agent.py:86` teleports the agent to the
step task's `start_pos`/`start_yaw` with `set_state`. The first model call therefore plans its first ≤5 actions
from the view at the scene's default start, not the task's start. Evidence: in `outputs/step_tasks_10/`, 9 of 10
tasks have a byte-identical `frames/0000_front.png` (the 10th differs only by robot camera height). `run.py` never
runs step tasks (only long-horizon episodes), so the official benchmark numbers are unaffected. A fix would be to call
`self.task_sim.sim.get_sensor_observations()` → `display_env` after `set_state` [PROPOSED, not applied].
