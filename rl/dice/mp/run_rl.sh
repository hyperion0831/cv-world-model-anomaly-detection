#!/usr/bin/env bash
# run_rl.sh smoke|real -- move_pillbottle_pad DICE-RL in the mp world model (task mp) with the mp Robometer LoRA reward and the RoboTwin arm
# as the local controller (one simulator arm process per env). The level reward of the progress head, a query every 4 steps, the success
# head >= 0.90 ends the episode, no bonus; 8 envs; 3-step chunk-aligned returns; RLPD; max_q_min 16; a checkpoint every 2000; cap 300.
# Before: rm_server.sh start. smoke = 4 envs, 40 steps, a checkpoint at 20 and 40.
# Env (defaults in brackets): GPU [0], SEED [42], BCW [25 = the DICE-RL default bc_loss_weight], CTRL [1; 0 = no controller],
#   MP_BC [the 10-demo BC's state_1500], MP_RL_DATA [its demos relabelled (relabel.py)], MP_BANK [the 20 train starts (bake_banks.py)]
#   + everything in paths.sh. Runs -> $MP_RL_DIR/rl/<env name>/<run name>.
set -u
MODE=${1:?smoke|real}
source "$(dirname "$(readlink -f "$0")")/paths.sh"
D=$MP_RL_DIR; LOGS=$D/logs; GPU=${GPU:-0}; SEED=${SEED:-42}; BCW=${BCW:-25}; CTRL=${CTRL:-1}
BC=${MP_BC:-$MP_BC_DIR/runs/2026-12-03_17-08-37_43/checkpoint/state_1500.pt}
DATA=${MP_RL_DATA:-$D/data/mp_bc10_rm090}; BANK=${MP_BANK:-$D/banks/train20/manifest.json}
CTRLCFG=(); TAG=""
if [ "$CTRL" = 1 ]; then
  CTRLCFG=(+env.specific.local_ctrl.kind=mp_sim +env.specific.local_ctrl.env_sh=$MP_SIM/env.sh +env.specific.local_ctrl.mp_code=$MP_SIM
           +env.specific.local_ctrl.bank=$MP_STARTS/bank.json +env.specific.local_ctrl.gpu=$GPU); TAG=ctrl_
  for f in "$MP_SIM/env.sh" "$MP_SIM/mpcollect.py" "$MP_STARTS/bank.json"; do [ -e "$f" ] || { echo "missing $f"; exit 2; }; done
fi
for f in "$BC" "$DATA/train.npz" "$DATA/delta_meta.json" "$BANK" "$MP_WM_CKPT" "$MP_WM_CFG"; do [ -e "$f" ] || { echo "missing $f"; exit 2; }; done
[ -S "$MP_RM_SOCK" ] || { echo "no reward server on $MP_RM_SOCK (rl/dice/mp/rm_server.sh start)"; exit 2; }
export PYTHONPATH=$REPO:$REPO/external/dice-rl IWS_REPO=$REPO CUDA_VISIBLE_DEVICES=$GPU DPPO_LOG_DIR=$D/rl
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset ROBOMETER_SOCK PYOPENGL_PLATFORM
mkdir -p "$LOGS" "$D/rl"
md5sum "$BC" "$DATA/train.npz" "$DATA/delta_meta.json" "$BANK" "$MP_WM_CKPT" "$REPO/rl/dice/mp_wm_wrapper.py" "$REPO/rl/dice/agents.py" \
    "$REPO/rl/dice/cfg/finetune/task/mp.yaml" > "$LOGS/rl_${MODE}_${TAG}s$SEED.inputs.md5"
CFG=(task=mp seed=$SEED base_policy_path=$BC dice_data_dir=$DATA env.max_episode_steps=300 "env.specific.wm_ckpt='$MP_WM_CKPT'"
     env.specific.run_cfg=$MP_WM_CFG env.specific.start_bank=$BANK env.specific.foundation_reward.socket=$MP_RM_SOCK
     replay_buffer.use_n_step=true replay_buffer.n_step=3 +replay_buffer.n_step_chunk_aligned=true "${CTRLCFG[@]}"
     train.num_train_steps=30000 train.save_freq=2000 model.bc_loss_weight=$BCW)
cd "$REPO/external/dice-rl" || exit 1
RUN=("$PY" -u script/run.py --config-dir="$REPO/rl/dice/cfg/finetune" --config-name=ft "${CFG[@]}")
case $MODE in
  smoke) exec "${RUN[@]}" env.n_envs=4 env.max_episode_steps=40 train.num_train_steps=40 train.save_freq=20 progress_every=5 "name=smoke_mp_${TAG}bcw${BCW}_s${SEED}_\${now:%m%d-%H%M%S}" ;;
  real)  exec "${RUN[@]}" "name=mp_bc10e1500_${TAG}bcw${BCW}_s${SEED}_\${now:%m%d-%H%M%S}" ;;
  *) echo "usage: run_rl.sh smoke|real"; exit 2 ;;
esac
