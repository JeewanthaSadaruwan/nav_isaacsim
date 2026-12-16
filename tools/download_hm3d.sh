#!/usr/bin/env bash
# Download HM3D v0.2 with semantics (requires Matterport academic-use approval + API token).
# Token: https://my.matterport.com/settings/account/devtools  (after approval at
#        https://matterport.com/habitat-matterport-3d-research-dataset).
# Usage: MP_TOKEN_ID=... MP_TOKEN_SECRET=... tools/download_hm3d.sh val     # official test split only (27 scenes)
#        MP_TOKEN_ID=... MP_TOKEN_SECRET=... tools/download_hm3d.sh train   # needed only for train/valid splits
set -euo pipefail
: "${MP_TOKEN_ID:?set MP_TOKEN_ID}"; : "${MP_TOKEN_SECRET:?set MP_TOKEN_SECRET}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SPLIT=${1:-val}
PY=${PY:-$HOME/miniconda3/envs/fantasyvln_eval/bin/python}
"$PY" -m habitat_sim.utils.datasets_download --username "$MP_TOKEN_ID" --password "$MP_TOKEN_SECRET" \
  --uids "hm3d_${SPLIT}_v0.2" --data-path "$ROOT/habitat_data"
# downloaded into habitat_data/versioned_data/hm3d-0.2/hm3d/<split>/ which fantasy-vln/lhvln/data/hm3d links to
"$PY" "$ROOT/tools/check_dataset.py"
