# Dataset setup: LH-VLN tasks and HM3D scenes

## 1. LH-VLN / LHPR-VLN task data (done)

Source: <https://huggingface.co/datasets/Starry123/LHPR-VLN>. Online evaluation needs only the three small archives:

| File | Size | Content |
|---|---|---|
| `task.zip` | 7.0 MB | `task/batch_{1..8}/{2,3,4}/<instruction>/config.json` (+ `success/trial_1/<step task>.json`) |
| `step_task.zip` | 1.6 MB | `step_task/batch_{1..8}/<instruction>.json`, 2,290 step tasks |
| `episode_task.zip` | 0.3 MB | `episode_task/batch_{1..8}.json.gz`, 1,052 episodes; **the files the eval code reads** |

**Not downloaded:** `batch_{1..8}.zip` (91 GB). These are the training image archives (per-step left/front/right PNGs of the ground-truth trajectories). The README says they aren't needed for online evaluation. One side effect: **ground-truth trajectories (the per-step action folders) are only inside those archives**, so GT paths can't be drawn without them. `gt_step` counts and geodesic distances are available.

Download script: `downloads/fetch_assets.sh` (resumable). Extracted into `fantasy-vln/lhvln/data/{task,step_task,episode_task}`.

## 2. Episode schema (`episode_task/batch_N.json.gz`)

```
{ "episode_K": {
    "lh_task": { "Task instruction": str,             # one long-horizon instruction for the whole episode
                 "Subtask list": ["Move_to('bag_3')", "Grab('bag')", "Move_to('table_5')", ...],
                 "Robot": "spot" | "stretch",           # camera height 0.5 m (spot) / 1.0 m (stretch)
                 "Scene": "00861-GLAQ4DNUx5U",
                 "Object": [[name, "Region n: Room"], ...],
                 "Start pos": [x, y, z],
                 "gt_step": [steps per stage] },
    "st_task": [ { "trajectory path", "start", "end", "Robot", "Scene", "target": [name],
                   "Region": [id], "start_pos", "start_yaw", "Task instruction": short step instruction }, ... ] } }
```

* **Stages / goals:** each `Move_to('<object>_<region>')` is one navigation stage. The goal is any instance of `<object>` in semantic region `<region>`, found through HM3D semantics (`SceneSimulator.get_coord`) and snapped to the navmesh.
* **Success:** the agent outputs STOP with geodesic distance < `success_dis` = 1 m (`infer.yaml`). Oracle success means it came within 1 m at any time. The episode ends after one STOP per stage, or at `max_step` = 500.
* **Start pose:** `SceneSimulator` places the agent at `pathfinder.get_random_navigable_point()`. With Habitat's `random_seed=0` this is deterministic and **equals the episode's `Start pos`** (checked on `00861`).
* **Ground truth:** `gt_step` (the shortest-path step count per stage) feeds SPL/CGT. No GT pose sequence is stored in `episode_task`.

## 3. Splits used by evaluation (important)

`infer.yaml` lists `test_batch: [batch_7, batch_8]`, **but** `split_by_scene: True` makes `run.py` call `create_split_datasets`. That pools all 8 batches and re-splits by HM3D scene number:

| Split | Rule | Episodes | Scenes |
|---|---|---|---|
| train | scene < 00700 | 756 | 112 |
| valid | 00700–00799 | 91 | 14 |
| **test** (used by `eval.sh`) | **≥ 00800, i.e. all HM3D `val` scenes** | **205** | **27** |

So the **official test evaluation needs only HM3D `val`** (`hm3d_val_v0.2`), not the HM3D train split.

## 4. HM3D scenes

Required per scene, in `lhvln/data/hm3d/{train|val}/<id>/`: `<sid>.basis.glb`, `.basis.navmesh`, `.semantic.glb`, `.semantic.txt`. Semantics are mandatory, because goals are looked up through `sim.semantic_scene.regions`. Plus `lhvln/data/hm3d/hm3d_annotated_basis.scene_dataset_config.json`.

### Installed now (no Matterport token needed)

The public **HM3D example** (`--uids hm3d_example`, 215 MB) contains `00861-GLAQ4DNUx5U` with full semantics, which is **one of the 27 official test scenes** (6 test episodes). It also ships the full official `hm3d_annotated_basis.scene_dataset_config.json` covering every train/val scene.

```
habitat_data/versioned_data/hm3d-0.2/hm3d/
├── example/00861-GLAQ4DNUx5U/ ...                 (downloaded)
├── val/00861-GLAQ4DNUx5U -> ../example/00861-...  (symlink)
└── hm3d_annotated_basis.scene_dataset_config.json (copied from example/)
fantasy-vln/lhvln/data/hm3d -> that directory
```

### Blocked: the remaining 26 test scenes (needs your Matterport authorization)

HM3D requires accepting Matterport's academic-use terms and an API token:

1. Apply at <https://matterport.com/habitat-matterport-3d-research-dataset> (accept the EULA).
2. Once approved, create an API token at <https://my.matterport.com/settings/account/devtools>.
3. Run `MP_TOKEN_ID=<id> MP_TOKEN_SECRET=<secret> tools/download_hm3d.sh val`. It fills `.../hm3d/val/` in place (the example symlink is replaced by the real files), then runs the integrity checker.

`hm3d_train_v0.2` is needed only for the train/valid splits.

## 5. Integrity checker

```bash
python tools/check_dataset.py [--json docs/dataset_report.json]
```

It checks the layout, the schema of every episode and step task, consistency between episodes and `task/` configs, Move_to vs gt_step counts, which scenes each split needs, whether each scene's files are present (glb/navmesh/semantic), and whether each scene is listed in the dataset config. Current result: **0 structural errors**; test split has 6/205 episodes and 1/27 scenes ready. The full report is in `docs/dataset_report.json`.
