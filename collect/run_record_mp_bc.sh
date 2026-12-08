#!/usr/bin/env bash
# run_record_mp_bc.sh [record_mp_bc.py arguments] -- record move_pillbottle_pad BC demos by keyboard teleop of the world model. Checkpoint / config / data: rl/dice/mp/paths.sh.
set -u
source "$(dirname "$(readlink -f "$0")")/../rl/dice/mp/paths.sh"
cd "$REPO" && PYTHONPATH=$REPO CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 exec "$PY" -u collect/record_mp_bc.py "$@"
