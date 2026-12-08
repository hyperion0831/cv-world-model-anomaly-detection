#!/usr/bin/env bash
# train_bc.sh SEED [smoke] [hydra overrides] -- DICE flow-matching BC on the move_pillbottle_pad demos (convert_bc.py), cfg
# rl/dice/cfg/pretrain/mp_bc. = rl/dice/yam_rope/train_bc.sh with the mp pieces.
#   dataset  $MP_BC_DATA (default $MP_BC_DIR/data/mp_bc10_padcorner_ft155k_d10)
#   runs     $MP_BC_DIR/runs/<date>_<time>_<seed>/checkpoint/state_<epoch>.pt; smoke: 2 epochs into runs_smoke/
set -eu
source "$(dirname "$(readlink -f "$0")")/paths.sh"
SEED=${1:?seed}; shift
export IWS_DICE_DATA_DIR=${MP_BC_DATA:-$MP_BC_DIR/data/mp_bc10_padcorner_ft155k_d10} IWS_DICE_LOGDIR=$MP_BC_DIR/runs IWS_REPO=$REPO
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=4 WANDB_MODE=disabled
export PYTHONPATH=$REPO:$REPO/external/dice-rl
EXTRA=()
if [ "${1:-}" = smoke ]; then shift; export IWS_DICE_LOGDIR=$MP_BC_DIR/runs_smoke; EXTRA=(train.n_epochs=2 train.save_model_freq=1); fi
mkdir -p "$IWS_DICE_LOGDIR"; cd "$REPO"
exec "$PY" -u external/dice-rl/script/run.py --config-path "$REPO/rl/dice/cfg/pretrain/mp_bc" --config-name pre_flow_matching_mlp_img seed=$SEED "${EXTRA[@]}" "$@"
