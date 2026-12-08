#!/usr/bin/env bash
# Record YAM rope BC demos by keyboard teleop of the rope world model, from the 20 rope-on-top starts (2026-11-30; in the repository
# 2026-12-01). Demos -> $ROPE_DEMOS (default data/wm_demos/yam_rope_bc20_top), one file per start: start<NN>_v<k>.hdf5.
#   bash collect/run_record_yam_bc.sh                  continue at the first start without a demo
#   bash collect/run_record_yam_bc.sh --start 7 --redo
# Drive keys as collect/run_teleop_yam.sh;   v  save + next start     x  scrap, restart this start     n / b  next / previous     q  quit
# Paths: rl/dice/yam_rope/paths.sh. Env: PY (python, default the iws env).
set -u
source "$(dirname "$(readlink -f "$0")")/../rl/dice/yam_rope/paths.sh"
cd "$REPO" && PYTHONPATH=$REPO CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 exec "$PY" -u collect/record_yam_bc.py "$@"
