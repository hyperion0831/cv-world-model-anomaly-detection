#!/usr/bin/env bash
# Keyboard teleoperation — Single Grasp (cam1 viewpoint)
# Usage: bash scripts/inference/keyboard/single_grasp_cam1_kybd.sh
# Controls: G=grasp, R=release, C=start, Enter=save, Backspace=reset, Esc=quit.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

python scripts/inference/teleoperate_keyboard.py \
  +output_dir='data/wm_demo/single_grasp_cam1' \
  +use_joystick=false \
  +use_dataset=false \
  +act_horizon=1 \
  +scene=single_grasp_cam_1 \
  "+ckpt_paths=['outputs/single_grasp_cam1/checkpoints/best.ckpt']" \
  dataset=real_aloha_dataset \
  dataset.dataset_dir=data/mini/single_grasp/val \
  "dataset.obs_keys=['camera_1_color']" \
  "$@"
