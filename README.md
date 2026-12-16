# StageVLN simulation workspace (Habitat-Sim and Isaac Sim)

StageVLN is final-year research at the Department of Electronic and Telecommunication Engineering, University
of Moratuwa. It targets long-horizon vision-language navigation (VLN) with FantasyVLN as the baseline. This
folder holds the Habitat baseline setup, the demonstration videos and the shareable PDF. The Isaac Sim Unitree
Go2 project lives in a separate folder, listed below.

| Stage | Environment | Status |
|---|---|---|
| StageVLN development and benchmark evaluation | Habitat-Sim, LH-VLN, HM3D | FantasyVLN baseline running, StageVLN in development |
| Robot-specific integration | NVIDIA Isaac Sim, Unitree Go2 | Preliminary environment ready, StageVLN not yet integrated |
| Physical validation | Unitree Go2 | Planned |

## Layout

```
fantasy-vln/        official FantasyVLN repo @ 01be276 (+4-line single-GPU option in lhvln/habitat_base/config.py)
checkpoints/        acvlab/FantasyVLN weights (16.7 GB, SHA-256 verified)           [not in git]
habitat_data/       HM3D scenes, currently only the public test scene 00861         [not in git]
downloads/          LHPR-VLN task / step_task / episode_task files (9 MB)           [not in git]
env/                exported conda environment (yml + pip freeze)
tools/              checks, episode runner, ground-truth replay, eval and download scripts
results/            long-horizon FantasyVLN runs (logs, frames, videos, metrics)    [not in git]
outputs/            10 step-task inference videos and 5 ground-truth replays        [not in git]
docs/               setup, dataset, checkpoint, inference, results, troubleshooting, StageVLN integration points
StageVLN_UnitreeGo2_Demonstration/   demonstration videos, comparison video, PDFs
```

## Habitat baseline (FantasyVLN on LH-VLN)

Environment `fantasyvln_eval` (Python 3.9, habitat-sim 0.3.1, torch 2.7.1+cu128) on one RTX 5090.

```bash
conda activate fantasyvln_eval
export HAB_GPU_DEVICE=0 PYTHONDONTWRITEBYTECODE=1

python tools/run_episode.py --list                                    # episodes and installed scenes
python tools/run_episode.py --episode-id batch_7/episode_27 \
       --log-steps --video --output-dir results/ep_b7e27              # one long-horizon episode
python tools/run_episode.py --random-step-tasks 10 --seed 0 \
       --log-steps --video --output-dir outputs/step_tasks_10                     # single-subtask (step) tasks
python tools/replay_gt.py --random 5 --seed 0                         # replay the dataset's expert actions
bash   tools/eval_single_gpu.sh                                       # official evaluation (needs all test scenes)
```

Run `python tools/run_episode.py --help` for every option. Per-step logs contain the model's raw output,
action, pose, collisions and timing. Videos overlay step, action, goal and distance.

**Open blocker.** Only 1 of the 27 official test scenes (00861) is installed. The other 26 are HM3D val scenes
that need Matterport approval and an API token. See `docs/DATASET_SETUP.md`, then run
`MP_TOKEN_ID=... MP_TOKEN_SECRET=... tools/download_hm3d.sh val` and `tools/eval_single_gpu.sh`.

## Demonstration videos

All Habitat demonstrations use LH-VLN test episode `batch_1/episode_20` in HM3D scene 00861, with the
instruction *"take the bath towel in bedroom to the laundry basket in bathroom, then retrieve a bag from the
kitchen"* (three subtasks).

| Video | What it shows | Local path (under `StageVLN_UnitreeGo2_Demonstration/`) |
|---|---|---|
| **Three-way comparison (main)** | Reference, baseline and conceptual recovery side by side, aligned at subtask boundaries | `video_comparison/output/StageVLN_Three_Way_Research_Demo.mp4` |
| Reference navigation | Replay of the dataset's expert actions, 3 of 3 subtasks | `videos/processed/01_GroundTruth_Reference_Navigation.mp4` |
| FantasyVLN baseline | Real inference. STOP at step 47 about 27 m from the first target, 0 of 3 subtasks | `videos/processed/02_FantasyVLN_Baseline.mp4` |
| StageVLN conceptual recovery | **Illustration, not a model result.** Baseline actions up to the STOP, then the simulator's shortest-path planner | `videos/processed/03_StageVLN_Conceptual_Recovery.mp4` |
| Unitree Go2 in Isaac Sim | Preliminary instruction-based navigation, 4x speed | `~/jeewan_space/isaac_unitree/StageVLN_IsaacSim_Go2/outputs/videos/05_Go2_Instruction_Missions_4x.mp4` |

Shared links

* Drive folder (Habitat videos and PDF): https://drive.google.com/drive/folders/1DTrht-NgmvbFrGM3qzkzfY4qrz5ISEZE?usp=sharing
* Go2 Isaac Sim video: https://drive.google.com/file/d/1qUUHsS7G99uvWtDElpKVbRYNkgODHE2l/view?usp=sharing

`StageVLN_UnitreeGo2_Demonstration/upload_to_drive/` holds the exact files to upload.

Re-render the comparison video after editing `config.json` or `metadata/*.json`

```bash
cd StageVLN_UnitreeGo2_Demonstration/video_comparison
~/miniconda3/envs/fantasyvln_eval/bin/python build_metadata.py      # metadata from the simulator logs
~/miniconda3/envs/fantasyvln_eval/bin/python create_comparison.py   # 1920x1080, 30 fps, H.264
```

## Demonstration PDF

`StageVLN_UnitreeGo2_Demonstration/simulation_demonstrations/StageVLN_Simulation_Demonstrations.pdf`
(2 pages, for an industry collaborator who has read the main proposal). Rebuild with

```bash
cd StageVLN_UnitreeGo2_Demonstration/simulation_demonstrations
~/miniconda3/envs/latex/bin/tectonic StageVLN_Simulation_Demonstrations.tex
```

The four per-file links for the Habitat videos (`\linkGT`, `\linkBaseline`, `\linkStage`, `\linkCompare` at
the top of the `.tex`) still point to the Drive folder. Replace them with the individual file links once known.

## Isaac Sim Unitree Go2 (separate folder)

Project `~/jeewan_space/isaac_unitree/StageVLN_IsaacSim_Go2`, environment `isaacsim` (Isaac Sim 6.2). It has an
office scene, a Go2 walking with NVIDIA's pretrained velocity policy, RGB-D cameras, an A* and pure-pursuit
navigation stack, scripted multi-stage scenarios and a ROS 2 bridge. Full commands are in that folder's README.

```bash
cd ~/jeewan_space/isaac_unitree/StageVLN_IsaacSim_Go2
conda activate isaacsim && export OMNI_KIT_ACCEPT_EULA=yes
python scripts/run_instruction.py --viz kit --livestream 2   # instruction mode, view over WebRTC
python scripts/run_multistage.py --scenario all --record     # scripted scenarios and videos
```

In the current demo each stage goal comes from the scene's ground-truth map and is reached with a conventional
planner. StageVLN has not yet been integrated, trained or evaluated in Isaac Sim.

## Integrity rules

* The StageVLN conceptual recovery video is an illustration and is never presented as a measured result.
* All numbers in videos and documents come from the simulator logs.
* Large assets (weights, scenes, datasets, generated videos) are kept out of git, see `.gitignore`.
