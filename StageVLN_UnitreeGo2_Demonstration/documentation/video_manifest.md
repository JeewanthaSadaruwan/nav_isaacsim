# Video manifest

Final videos. All are 1920×1080, H.264, 8 fps, rendered by `scripts/generate_comparison.py` from recorded simulator frames.

| File | Duration | Size | Content | Label basis |
|---|---|---|---|---|
| `videos/processed/01_GroundTruth_Reference_Navigation.mp4` | 58.1 s | 36 MB | Left, front and right cameras, subtask checklist, two-floor map | `videos/source/ground_truth_replay__batch_1__episode_20/episode.json` (mode `ground_truth_replay`, successes [T,T,T]) |
| `videos/processed/02_FantasyVLN_Baseline.mp4` | 29.5 s | 12 MB | Same layout; ends on "Destination Not Reached" | `videos/source/fantasyvln_baseline__batch_1__episode_20/episode.json` (checkpoint `acvlab/FantasyVLN`, successes [F,F,F]) |
| `videos/processed/03_StageVLN_Conceptual_Recovery.mp4` | 65.0 s | 39 MB | Same layout. Persistent "Illustrative behavior; not a measured model result." "Goal not verified — Continue navigation" appears at the baseline's STOP, then "Memory-guided recovery (proposed)" | `videos/source/stagevln_conceptual_recovery__batch_1__episode_20/episode.json` (mode `conceptual_recovery_demo (NOT a model result)`) |
| `videos/comparison/04_StageVLN_Three_Way_Comparison.mp4` | 66.4 s | 29 MB | 3 front-camera panels, maps, instruction bar, event banners, outcome summary | `documentation/sync_plan.json` |

Thumbnails are in `videos/thumbnails/`. The PDF figure is `latex/figures/comparison_thumbnail.jpg`, a frame of video 04 at the divergence event.

## Google Drive upload: PENDING
Target folder: https://drive.google.com/drive/folders/1DTrht-NgmvbFrGM3qzkzfY4qrz5ISEZE?usp=sharing

No authenticated Google Drive integration was available in this session, so nothing has been uploaded. After uploading:
1. Put each file's sharing link into the `\linkGT`, `\linkBaseline`, `\linkStage` and `\linkCompare` macros at the top of `latex/main.tex`. They currently point to the folder.
2. Rebuild: `cd latex && tectonic -o ../output main.tex && mv ../output/main.pdf ../output/StageVLN_UnitreeGo2_Project_Overview.pdf`.
3. Run `python3 scripts/validate_outputs.py`.

## Source recordings (copied, originals untouched)
| Copy in `videos/source/` | Original |
|---|---|
| `ground_truth_replay__batch_1__episode_20/` | `outputs/gt_replay/batch_1__episode_20/` |
| `fantasyvln_baseline__batch_1__episode_20/` | `results/test_available/batch_1__episode_20/` |
| `stagevln_conceptual_recovery__batch_1__episode_20/` | generated here by `scripts/generate_recovery_demo.py` |

The full inventory of the 45 workspace videos is in `documentation/video_metadata.csv`. The 6 unverified entries are promotional clips shipped with the upstream repositories; none of them is used.
