#!/usr/bin/env bash
# train_bc.sh [smoke] [hydra overrides] (2026-11-30; in the repository 2026-12-01) -- DICE flow-matching BC on the YAM rope increment
# dataset (convert_bc.py), cfg rl/dice/cfg/pretrain/yam_rope_bc20_top.
#   dataset  $ROPE_BC_DATA (default $ROPE_BC_DIR/data/yam_rope_bc20_top_d10)
#   runs     $ROPE_BC_DIR/runs/<date>_<time>_<seed>/checkpoint/state_<epoch>.pt (+ .hydra/, delta_meta.json); smoke: 2 epochs into runs_smoke/
# 3000 epochs, a checkpoint every 500 (the RL of record starts from state_2000.pt). Paths: paths.sh; env PY.
set -eu
source "$(dirname "$(readlink -f "$0")")/paths.sh"
export IWS_DICE_DATA_DIR=${ROPE_BC_DATA:-$ROPE_BC_DIR/data/yam_rope_bc20_top_d10} IWS_DICE_LOGDIR=$ROPE_BC_DIR/runs
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=8
export PYTHONPATH=$REPO:$REPO/external/dice-rl
EXTRA=()
if [ "${1:-}" = smoke ]; then shift; export IWS_DICE_LOGDIR=$ROPE_BC_DIR/runs_smoke; EXTRA=(train.n_epochs=2 train.save_model_freq=1); fi
mkdir -p "$IWS_DICE_LOGDIR"
cd "$REPO"
exec "$PY" -u external/dice-rl/script/run.py --config-path "$REPO/rl/dice/cfg/pretrain/yam_rope_bc20_top" --config-name pre_flow_matching_mlp_img "${EXTRA[@]}" "$@"
