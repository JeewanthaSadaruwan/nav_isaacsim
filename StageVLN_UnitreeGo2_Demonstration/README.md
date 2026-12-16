# StageVLN: Unitree Go2 demonstration package

This package contains simulation videos and a two-page overview prepared for an industry partner who has access to a Unitree Go2. All content is built from real Habitat runs of one LH-VLN test episode (`batch_1/episode_20`, HM3D scene 00861).

| Deliverable | Path |
|---|---|
| Ground truth / reference video | `videos/processed/01_GroundTruth_Reference_Navigation.mp4` |
| FantasyVLN baseline video (real inference) | `videos/processed/02_FantasyVLN_Baseline.mp4` |
| StageVLN conceptual recovery video (**illustration, not a model result**) | `videos/processed/03_StageVLN_Conceptual_Recovery.mp4` |
| Three-way comparison video | `videos/comparison/04_StageVLN_Three_Way_Comparison.mp4` |
| Two-page PDF | `output/StageVLN_UnitreeGo2_Project_Overview.pdf` |

## Rebuild
```bash
cd ~/jeewan_space/nav_isaac_sim/StageVLN_UnitreeGo2_Demonstration
PY=~/miniconda3/envs/fantasyvln_eval/bin/python
python3 scripts/inspect_videos.py                       # inventory -> documentation/video_metadata.csv
HAB_GPU_DEVICE=0 PYTHONDONTWRITEBYTECODE=1 $PY scripts/generate_recovery_demo.py \
    --baseline-dir videos/source/fantasyvln_baseline__batch_1__episode_20 \
    --output-dir   videos/source/stagevln_conceptual_recovery__batch_1__episode_20   # ~1 min, GPU
python3 scripts/synchronize_videos.py                   # event alignment -> documentation/sync_plan.json
$PY scripts/generate_comparison.py                      # renders the 4 videos (~30 s)
(cd latex && ~/miniconda3/envs/latex/bin/tectonic -o ../output main.tex && mv ../output/main.pdf ../output/StageVLN_UnitreeGo2_Project_Overview.pdf)
python3 scripts/validate_outputs.py                     # final checks
```

## Integrity notes
- **Video 01** replays the dataset's expert actions.
- **Video 02** is unedited FantasyVLN inference; its "Destination Not Reached" label comes from the simulator result.
- **Video 03** replays the baseline's first 46 actions exactly, then uses the simulator's shortest-path planner, which knows the goal location. It illustrates intended behaviour and is labelled as such on every frame.
- Details are in `documentation/simulation_scenarios.md` and `documentation/video_manifest.md`.

## Isaac Sim / Go2 (optional, not built)
- **Software available:** the machine has Isaac Sim 6.2.0 (conda env `isaacsim`), and `~/jeewan_space/isaac_unitree/IsaacLab` defines `UNITREE_GO2_CFG`, which uses `Robots/Unitree/Go2/go2.usd` from NVIDIA's asset server.
- **Hardware:** the GPU is an RTX 5090 with 32 GB.
- **Possible use:** replaying a Habitat trajectory with a Go2 in Isaac Sim is plausible as software-in-the-loop testing of the motion interface. It would need a scene in Isaac format, because HM3D meshes are not directly usable there, plus a Go2 locomotion policy.
- **Status:** it was not attempted, so that it would not delay the Habitat package. It is listed in the PDF as a future option.

## Pending
The Google Drive upload has not been done; see `documentation/video_manifest.md`. The PDF's video links point to the shared folder until the per-file links are inserted.
