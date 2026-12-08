#!/usr/bin/env bash
# run_teleop_mp.sh [teleop_mp_wm.py arguments] -- keyboard teleop of the move_pillbottle_pad world model. Checkpoint / config / data: rl/dice/mp/paths.sh.
set -u
source "$(dirname "$(readlink -f "$0")")/../rl/dice/mp/paths.sh"
cd "$REPO" && PYTHONPATH=$REPO CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 exec "$PY" -u collect/teleop_mp_wm.py "$@"
