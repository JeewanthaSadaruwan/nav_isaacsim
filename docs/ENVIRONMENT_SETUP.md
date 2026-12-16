# Environment setup: `fantasyvln_eval`

## Layout

```
~/jeewan_space/nav_isaac_sim/
├── fantasy-vln/            official repo @ 01be27681184b1b878d79ac9fd434f032051427a (one local change, see below)
│   └── lhvln/data/         LH-VLN eval data (git-ignored by the repo); hm3d -> ../../../habitat_data/...
├── checkpoints/FantasyVLN/ official checkpoint (acvlab/FantasyVLN)
├── habitat_data/           HM3D scenes (habitat_sim datasets_download layout)
├── downloads/              LHPR-VLN task zips + fetch_assets.sh
├── env/                    exported environment spec
├── tools/                  checks, episode runner, single-GPU eval, HM3D download
├── results/                episode outputs
└── docs/
```

## Install (as performed)

```bash
conda create -n fantasyvln_eval python=3.9
conda install -n fantasyvln_eval habitat-sim=0.3.1 headless -c conda-forge -c aihabitat   # official
conda activate fantasyvln_eval

# DEVIATION 1: torch 2.7.1+cu128 instead of torch 2.6.0 (no sm_120 kernels for the RTX 5090)
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128

# DEVIATION 2: lhvln/requirements.txt (named in the README) does not exist in the repo.
# Installed the minimal set that the evaluation code imports, with transformers pinned to the
# version from the repo's requirements.txt (the checkpoint was saved by 4.55.x/4.56.x).
# torch and numpy were pinned with a constraints file so pip could not replace them.
pip install transformers==4.56.1 accelerate qwen_vl_utils easydict pyyaml tqdm tensorboard \
    imageio imageio-ffmpeg matplotlib PyQt5 safetensors numpy-quaternion xformers==0.0.31.post1
```

The exact resolved versions are in `env/fantasyvln_eval.pip-freeze.txt` (authoritative) and `env/fantasyvln_eval.environment.yml`. In the yml, numpy is corrected to 1.26.4, the version that actually loads; Habitat-Sim's package metadata reports 1.23.5.

Key versions: Python 3.9.23 · habitat-sim 0.3.1 (headless, no-bullet) · torch 2.7.1+cu128 · transformers 4.56.1 · qwen-vl-utils 0.0.14 · accelerate 1.10.1 · xformers 0.0.31.post1 · numpy 1.26.4.

Training dependencies (ms-swift, deepspeed, vllm, sglang, …) were **not** installed, since inference doesn't need them.

## Deviations from the official setup

| # | What | Why | Effect on results |
|---|---|---|---|
| 1 | torch 2.7.1+cu128 instead of 2.6.0 | The RTX 5090 needs `sm_120` kernels | Same bf16 model; tiny numerical differences possible |
| 2 | Hand-picked inference requirements | `lhvln/requirements.txt` is missing upstream | None. Every import of the eval code is covered (checked) |
| 3 | `lhvln/habitat_base/config.py`: `gpu_device_id` read from `HAB_GPU_DEVICE` (default `1`) | Single GPU | Render device only; default keeps official behavior |

Repo diff (the only change): `git -C fantasy-vln diff` shows 4 lines in `lhvln/habitat_base/config.py`.

## Running tips

* Use `PYTHONDONTWRITEBYTECODE=1`. The upstream repo **commits** `__pycache__/*.pyc` files, and running the code rewrites them, which clutters `git status`. If that happens, run `git ls-files '*.pyc' | xargs git checkout --`.
* `lhvln/utils/parser.py` creates `output/`, `run/` and `save_checkpoints/` in the current directory when imported. They are harmless.
* `HabitatAgent.validate()` writes `.cache/<n>.png` (observations fed to the model) and `outputs/success_traj/` into the current directory. `tools/run_episode.py` runs it inside each episode's output folder.

## Verification

```bash
python -c "import torch; print(torch.cuda.get_arch_list())"     # contains sm_120
python tools/check_habitat.py      # scene + semantics + actions       -> HABITAT_OK
python tools/check_model.py --views <dir with left/front/right.png>   # -> MODEL_OK
python tools/check_dataset.py      # data layout/schema/scene presence  -> OK
```
