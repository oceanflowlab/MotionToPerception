#!/bin/bash
set -euo pipefail

# One-shot end-to-end training script for MotionRL (20-stage + 2-soup DAG)
# starting strictly from the public CLIP MLD checkpoint (1222_mld_humanml3d_FID041.ckpt).
#
# Usage:
#   bash train_from_scratch.sh [WORK_DIR] [GPU_ID_OR_UUID] [EXTRA_ARGS...]
#
# Environment overrides (optional):
#   PYTHON_BIN           Python executable for MLD policy training (default: python)
#   VIDEO_PYTHON         Python executable for CogVideoX-2b worker (default: PYTHON_BIN)
#   LANDMARK_PYTHON      Python executable for MediaPipe landmark worker (default: PYTHON_BIN)
#   MOTIONREWARD_PYTHON  Python executable for MotionReward auxiliary worker (default: PYTHON_BIN)
#   HF_HUB_OFFLINE       Set to 0 to allow HuggingFace downloads (default: 1)
#   TRANSFORMERS_OFFLINE Set to 0 to allow Transformers downloads (default: 1)
#
# Examples:
#   # Dry-run validation (no GPU used, materializes all 20 stage configs):
#   bash train_from_scratch.sh ./runs/dryrun_check 0 --dry-run
#
#   # Full end-to-end training from scratch + native HumanML3D test (seed=1295) evaluation:
#   nohup bash train_from_scratch.sh ./runs/mld_rendering_rl 0 --eval-s1295 > train.log 2>&1 < /dev/null &

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WORK_DIR="${1:-$REPO_ROOT/runs/mld_rendering_rl}"
GPU_SPEC="${2:-0}"
shift $(( $# >= 2 ? 2 : $# ))

PYTHON_BIN="${PYTHON_BIN:-python}"

export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONDONTWRITEBYTECODE=1

exec "$PYTHON_BIN" -u "$REPO_ROOT/train.py" \
  --work-dir "$WORK_DIR" \
  --gpu "$GPU_SPEC" \
  --skip-existing \
  "$@"
