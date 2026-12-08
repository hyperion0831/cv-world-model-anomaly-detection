#!/usr/bin/env bash
# Record the medium_up11 BC demos in the real PushT world model outputs/pusht_real (2026-11-12; replaces
# outputs/diagnostics/medium_center_20261029/code/teleop/teleop_up11{,_train30}.sh, which ran from the wt_pusht_real_rl worktree).
#   bash collect/run_teleop_up11.sh train20 [teleop_wm args]   20 demos = the 20 TRAIN starts, each once -> data/wm_demos/ours_medium_up11
#   bash collect/run_teleop_up11.sh train30 [teleop_wm args]   30 demos = the 30 TRAIN starts of the second split -> data/wm_demos/ours_medium_up11_train30
# Task: the T starts around (60, 71) at about -155 deg; rotate it 180 deg and push it up into the green outline at (64, 59), 25 deg.
#   w a s d   the gripper on the LEFT of the picture: up / left / down / right
#   i j k l   the gripper on the RIGHT of the picture
#   ESC       discard this episode and restart from the SAME start      q   quit
# The dream only advances while a movement key is held. An episode saves itself the moment the CV reading of the dream frame is
# within the box (4 px, 6 deg) of the goal outline; the script stops by itself once the folder holds 20 / 30 saved episodes.
# One seed walks each start once. If you stop early, resume with the SAME seed (printed at start):
#   bash collect/run_teleop_up11.sh train20 --seed <N>
# Keys, `state` and the saved actions are in the OURS policy units (collect/teleop_wm.py TASKS: policy_normalizer).
# CHANGED (2026-11-22): one tick moves 5 mm on every axis (collect/teleop_wm.py --step_mm, the default; it was 0.05 normalised
#   units = 12.5 / 10.0 / 8.4 mm). `--dstep 0.05` restores the old jog. A re-recording goes to its own folder: --out <dir>.
# Env: OPERATOR (recorded in every episode summary; default $USER), PY (python, default the iws env).
set -u
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
R=$PWD
SPLIT=${1:-}; [ -n "$SPLIT" ] && shift
case "$SPLIT" in
  train20) TASK=ours_medium_up11 ;;
  train30) TASK=ours_medium_up11_train30 ;;
  *) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
export PYTHONPATH=$R:$R/external/dice-rl:$R/external/gym-aloha MUJOCO_GL=egl
unset PYOPENGL_PLATFORM
exec "${PY:-/home/yiru/Downloads/yes/envs/iws/bin/python}" -m collect.teleop_wm --task "$TASK" --pos_tol 4 --ang_tol 6 \
  --operator "${OPERATOR:-${USER:-}}" "$@"
