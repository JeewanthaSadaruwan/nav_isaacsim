# StageVLN three-way research demo video

Output: `output/StageVLN_Three_Way_Research_Demo.mp4`. It is 1920×1080, H.264, 30 fps, 78 s, with no audio. The sources have no audio track.

```bash
cd ~/jeewan_space/nav_isaac_sim/StageVLN_UnitreeGo2_Demonstration/video_comparison
PY=~/miniconda3/envs/fantasyvln_eval/bin/python     # numpy + Pillow; uses the system ffmpeg/ffprobe
$PY build_metadata.py       # (re)generate metadata/*.json from the simulator logs, frame indices verified
$PY create_comparison.py    # render the video (~25 s); also writes output/event_schedule.json
```

## Sources
| Video | Resolution | FPS | Duration | Frames |
|---|---|---|---|---|
| `01_GroundTruth_Reference_Navigation.mp4` | 1920×1080 | 8 | 58.1 s | 465 |
| `02_FantasyVLN_Baseline.mp4` | 1920×1080 | 8 | 29.5 s | 236 |
| `03_StageVLN_Conceptual_Recovery.mp4` | 1920×1080 | 8 | 65.0 s | 520 |

Each panel uses two crops from its source video, set in `config.json → source_layout`, and neither is stretched:
- **Front camera:** 600×440 at 1:1 pixels. The crop stops above the source videos' own banners.
- **Two-floor map:** scaled uniformly.

## Synchronisation (`config.json → sync`)
- **Start:** all runs begin on the same initial frame.
- **Subtask segments:** the comparison has one segment per subtask. In each segment every run plays its own steps at `steps_per_second`, which is 8, the source's natural speed.
- **Freezing:** a run that finishes a subtask early is **frozen**, never looped, until the slowest run reaches the same boundary.
- **After a STOP:** FantasyVLN freezes after its premature STOP at step 47 with "STOP predicted / Goal NOT reached / Subtask 1 incomplete". The other two runs keep moving. Under the benchmark protocol FantasyVLN then continues with subtask 2 from where it stopped, and the video says so.
- **`slow_motion`:** slows all runs equally around that moment, so alignment is kept. It is shown on screen as "slow motion 0.35×".
- **`offset_steps`:** shifts a run's start within each segment.

## Metadata (`metadata/<run>.json`)
```jsonc
{
  "method": "FANTASYVLN BASELINE", "key": "fantasyvln",
  "kind": "measured",                 // "reference" | "measured" | "conceptual"
  "video": "../videos/processed/02_FantasyVLN_Baseline.mp4",
  "num_subtasks": 3,
  "subtasks": [ {"subtask": 1, "target": "bath towel", "completed": false,
                 "stop_distance_m": 26.68, "end_step": 47}, ... ],
  "steps": [                          // one entry per navigation step; index 0 = initial observation
    {"step": 47, "frame": 94,          // frame = source-video frame index showing this step
     "subtask": 1, "action": "stop",
     "distance_to_goal": 26.68,        // metres, from the simulator; null if unknown
     "status": "premature_stop"}       // start | navigating | recovering | goal_reached | final_goal_reached | premature_stop
  ],
  "events": [                         // callouts (edit text / timing freely)
    {"step": 47, "type": "premature_stop", "title": "Premature STOP",
     "detail": "Goal not reached: 26.7 m from the bath towel",
     "duration_s": 3.0,                // how long the callout stays
     "offset_s": 0.0,                  // optional delay after the run first shows this step
     "timeline_label": "...",          // optional: marks the event on the timeline bar
     "explanation": "..."}             // optional: sentence for the EVENT line
  ]
}
```
- **Where the values come from:** `build_metadata.py` takes every value from the run logs in `../videos/source/<run>/`. It checks every step's frame index against the raw simulator image; the worst mean absolute error is 2.8 out of 255.
- **Narrative events:** the StageVLN events ("Premature STOP detected", "Goal verification: FAILED → STOP rejected", "Continue navigation") are set in `config.json → methods.stagevln.narrative_events`.
- **Editing:** to change wording or timing, edit `config.json` and rerun both scripts, or edit `metadata/*.json` directly and run only `create_comparison.py`.
- **Missing data:** if a value is missing (`null`), it is shown as "—"; nothing is guessed.

## Integrity
The right-hand panel is the conceptual recovery illustration. It replays the baseline's actions up to its premature STOP, after which a scripted shortest-path planner that knows the goal takes over. It is labelled "ILLUSTRATIVE – NOT A MEASURED RESULT" throughout and again on the end screen.
