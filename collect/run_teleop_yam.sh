#!/usr/bin/env bash
# Keyboard teleop of the YAM rope world model (2026-11-28; in the repository 2026-12-01).
#   bash collect/run_teleop_yam.sh                       val episode 0
#   bash collect/run_teleop_yam.sh --episode 5 --split train --step_mm 3
# Keys follow the screen: left gripper w/s away-toward, a/d left-right, r/f up-down; right gripper i/k, j/l, p/;
#   .  hold still     [ ]  jog size     x  restart     n  next episode     q  quit
# Checkpoint / config / data: rl/dice/yam_rope/paths.sh (ROPE_WM_CKPT, ROPE_WM_CFG, ROPE_DATA). Env: PY (python, default the iws env).
set -u
source "$(dirname "$(readlink -f "$0")")/../rl/dice/yam_rope/paths.sh"
cd "$REPO" && PYTHONPATH=$REPO CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} exec "$PY" -u collect/teleop_yam_wm.py "$@"
