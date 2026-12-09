#!/bin/bash
set -euo pipefail

# Exact single-seed evaluation script on HumanML3D native test split (default seed: 1295).
#
# Usage:
#   bash reproduce_s1295.sh [OUTPUT_DIR] [GPU_ID_OR_UUID] [SEED] [DDPO_CKPT]
#
# Defaults:
#   OUTPUT_DIR     = ./eval_results/mld_rendering_rl_s1295
#   GPU_ID_OR_UUID = 0
#   SEED           = 1295
#   DDPO_CKPT      = ./checkpoints/mld_rendering_rl.pt
#
# Environment overrides (optional):
#   PYTHON_BIN     Python executable (default: python)
#   BASE_CKPT      Pretrained MLD checkpoint (default: ./checkpoints/1222_mld_humanml3d_FID041.ckpt)
#   DDPO_CKPT      Post-trained RL checkpoint (default: ./checkpoints/mld_rendering_rl.pt)
#   CFG_ASSETS     Asset config YAML (default: ./configs/assets.yaml)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

OUT_DIR="${1:-$REPO_ROOT/eval_results/mld_rendering_rl_s1295}"
GPU_SPEC="${2:-0}"
SEED="${3:-1295}"
DDPO_CKPT="${4:-${DDPO_CKPT:-$REPO_ROOT/checkpoints/mld_rendering_rl.pt}}"

PYTHON_BIN="${PYTHON_BIN:-python}"
BASE_CKPT="${BASE_CKPT:-$REPO_ROOT/checkpoints/1222_mld_humanml3d_FID041.ckpt}"
CFG_ASSETS="${CFG_ASSETS:-$REPO_ROOT/configs/assets.yaml}"

export CUDA_VISIBLE_DEVICES="$GPU_SPEC"
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$OUT_DIR"
cd "$REPO_ROOT"

"$PYTHON_BIN" -u "$REPO_ROOT/scripts/evaluate_ddpo_text.py" \
  --cfg "$REPO_ROOT/configs/config_mld_humanml3d.yaml" \
  --cfg_assets "$CFG_ASSETS" \
  --base_checkpoint "$BASE_CKPT" \
  --ddpo_checkpoint "$DDPO_CKPT" \
  --split test \
  --seed "$SEED" \
  --replication_times 1 \
  --device 0 \
  --batch_size 32 \
  --num_workers 0 \
  --skip_multimodality \
  --output_dir "$OUT_DIR"
