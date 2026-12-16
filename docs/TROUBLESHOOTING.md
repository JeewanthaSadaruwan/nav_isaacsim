# Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `CUDA error: no kernel image is available for execution on the device` | torch build without `sm_120` (e.g. the official torch 2.6.0) on the RTX 5090 | Use torch ≥ 2.7 with cu128 (installed: 2.7.1+cu128) |
| Habitat fails creating the renderer / EGL device error on a 1-GPU machine | `habitat_base/config.py` renders on visible device 1 (official 2-GPU layout) | `export HAB_GPU_DEVICE=0` |
| `Render asset template handle 'lhvln/data/hm3d/val/<scene>/...basis.glb' ... not found`, then a traceback in `SceneSimulator.__init__` | HM3D scene not installed | `python tools/check_dataset.py` lists missing scenes; download with `tools/download_hm3d.sh val` (needs a Matterport token) |
| `wrong target` printed, geodesic distance `inf` | Scene has no semantic annotation (`.semantic.glb/.txt`) | Download the semantic files (the HM3D `*_v0.2` groups include them) |
| `pip install -r lhvln/requirements.txt` fails | The file doesn't exist upstream | See ENVIRONMENT_SETUP.md for the inference dependency set |
| `git status` shows dozens of modified `.pyc` | Upstream commits `__pycache__` | `PYTHONDONTWRITEBYTECODE=1`; restore with `git ls-files '*.pyc' \| xargs git checkout --` |
| `output/ run/ save_checkpoints/ .cache/ outputs/` appear in the cwd | Created by `utils/parser.py` at import / `validate()` | Harmless; `run_episode.py` keeps them inside episode folders |
| `--- warning--- Illigal action` in the log, or `answer_parsed: false` in `model_calls.jsonl` | Model output had no `<answer>` block; baseline falls back to a **random** action (`VLMModel._get_action`) | That's the official behavior; count these, since they affect results (0 occurred in the 6 runs here) |
| `conda env export` lists `numpy==1.23.5` | Stale metadata inside the habitat-sim egg; the runtime is 1.26.4 | Use `env/fantasyvln_eval.pip-freeze.txt` |
| `--output-dir` files appear inside `fantasy-vln/` | Old runner version resolved paths after `chdir` | Fixed: paths are now resolved against the caller's cwd |
| Downloads interrupted | Network | `downloads/fetch_assets.sh` resumes (`curl -C -`); `datasets_download` re-run with `--no-replace` |
| Step tasks stop after 6–7 actions / first frames identical across tasks | Upstream: step-task mode observes before teleporting to the task start (`agent.py:79` vs `:86`) | Known quirk, left as-is for fidelity; see STAGEVLN_INTEGRATION_POINTS.md |
