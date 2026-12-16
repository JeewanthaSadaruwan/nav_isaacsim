#!/usr/bin/env bash
# Single-GPU variant of fantasy-vln/eval.sh (official script unchanged).
# Official layout: model on RUN_GPU_IDS, Habitat on a separate HAB_GPU_ID, CUDA_VISIBLE_DEVICES="<run>,<hab>"
# and habitat_base/config.py renders on visible device 1.  With one GPU both share device 0:
#   CUDA_VISIBLE_DEVICES=0, HAB_GPU_DEVICE=0 (env override added to config.py; default stays 1).
# Model behaviour, data split, prompts and decoding are identical to eval.sh.
# NOTE: runs the FULL official test split (205 episodes / 27 HM3D val scenes); all scenes must be installed
#       (check: python tools/check_dataset.py).  For installed-scene subsets use tools/run_episode.py.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
GPU=${GPU:-0}
SAVE_PATH=${SAVE_PATH:-$ROOT/results/official_eval_$(date +%m%d_%H%M)}
MODEL_ID=${MODEL_ID:-$ROOT/checkpoints/FantasyVLN}
PY=${PY:-$HOME/miniconda3/envs/fantasyvln_eval/bin/python}
mkdir -p "$SAVE_PATH"
cd "$ROOT/fantasy-vln"
export CUDA_VISIBLE_DEVICES=$GPU HAB_GPU_DEVICE=0 PYTHONDONTWRITEBYTECODE=1
echo "==> eval: model=$MODEL_ID save=$SAVE_PATH gpu=$GPU"
"$PY" lhvln/run.py --cfg_file lhvln/configs/infer.yaml --subset_id 1 --num_gpus 1 \
  --save_path "$SAVE_PATH" --model_id "$MODEL_ID" 2>&1 | tee "$SAVE_PATH/log_$(date +%m%d)_subset_1.txt"
"$PY" lhvln/compute_metrics.py --res_dir "$SAVE_PATH" > "$SAVE_PATH/res.txt" 2>&1
echo "==> metrics: $SAVE_PATH/res.txt"
