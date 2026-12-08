#!/usr/bin/env bash
# run_rl.sh smoke|real (2026-11-30; in the repository 2026-12-01) -- YAM rope DICE-RL in the rope world model with the rope Robometer LoRA
# reward. User 11-30: "我希望用它在本地基于前面的BC进行dice-rl。然后本地eval".
# = the lift pot IWS recipe (the bottle three-seed recipe) with the rope pieces (rl/dice/cfg/finetune/task/yam_rope.yaml):
#   same   reward = the level form of the Robometer progress head booked once per chunk (query every 4 steps, 8 frames, 256 px), the
#          success head ends the episode, no bonus; 8 envs; bc weight 2.5; gamma 0.99; 3-step chunk-aligned online returns; RLPD expert
#          ratio; max_q_min 16 samples; a checkpoint every 2000; num_train_steps 30000 (nothing stops the run early); seed 42
#   rope   BC state_2000 of the increment BC (train_bc.sh; 10 mm); data = its 20 demos relabelled with the same reward and cut at the
#          head (relabel.py); the 20 demo starts (bake_banks.py, banks/train20); the rope LoRA, success threshold 0.90; cap 200
# Before: rm_server.sh start. smoke = 4 envs, 40 steps, a checkpoint at 20 and 40.
# Env (defaults = the run of record): SEED 42, BCW 2.5, BCE 2000 (the BC epoch),
#   ROPE_BC_RUN  the BC run dir (default $ROPE_BC_DIR/runs/2026-11-30_18-49-56_42)     ROPE_RL_DATA  the relabelled dataset
#   (default $ROPE_RL_DIR/data/yam_rope_bc20_rm090_d10)     + everything in paths.sh. Runs -> $ROPE_RL_DIR/rl/<env name>/<run name>.
set -u
MODE=${1:?smoke|real}
source "$(dirname "$(readlink -f "$0")")/paths.sh"
SEED=${SEED:-42}; BCW=${BCW:-2.5}; BCE=${BCE:-2000}
D=$ROPE_RL_DIR; LOGS=$D/logs
export PYTHONPATH=$REPO:$REPO/external/dice-rl IWS_REPO=$REPO CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DPPO_LOG_DIR=$D/rl
unset ROBOMETER_SOCK PYOPENGL_PLATFORM
BC=${ROPE_BC_RUN:-$ROPE_BC_DIR/runs/2026-11-30_18-49-56_42}/checkpoint/state_$BCE.pt
DATA=${ROPE_RL_DATA:-$D/data/yam_rope_bc20_rm090_d10}
[ -S "$ROPE_RM_SOCK" ] || { echo "no Robometer server on $ROPE_RM_SOCK (rl/dice/yam_rope/rm_server.sh start)"; exit 2; }
for f in "$BC" "$DATA/train.npz" "$DATA/delta_meta.json" "$D/banks/train20/manifest.json" "$ROPE_WM_CKPT" "$ROPE_WM_CFG"; do
  [ -e "$f" ] || { echo "missing $f"; exit 2; }
done
mkdir -p "$LOGS" "$D/rl"
CFG=(task=yam_rope seed=$SEED base_policy_path=$BC dice_data_dir=$DATA env.max_episode_steps=200
     "env.specific.wm_ckpt='$ROPE_WM_CKPT'"                                      # quoted: '=' in the name
     env.specific.run_cfg=$ROPE_WM_CFG
     env.specific.start_bank=$D/banks/train20/manifest.json
     env.specific.foundation_reward.socket=$ROPE_RM_SOCK
     replay_buffer.use_n_step=true replay_buffer.n_step=3 +replay_buffer.n_step_chunk_aligned=true
     train.num_train_steps=30000 train.save_freq=2000
     model.bc_loss_weight=$BCW)
md5sum "$BC" "$DATA/train.npz" "$DATA/delta_meta.json" "$D/banks/train20/manifest.json" "$REPO/rl/dice/agents.py" "$REPO/rl/dice/yam_rope_wm_wrapper.py" \
    "$REPO/rl/dice/wm_env.py" "$REPO/rl/reward/tracker.py" "$REPO/rl/reward/protocol.py" "$REPO/rl/dice/delta_action.py" \
    "$REPO/rl/dice/cfg/finetune/task/yam_rope.yaml" "$REPO/external/dice-rl/util/hybrid_replay_buffer.py" > "$LOGS/rl_${MODE}_s$SEED.inputs.md5"
cd "$REPO/external/dice-rl" || exit 1
RUN=("$PY" -u script/run.py --config-dir="$REPO/rl/dice/cfg/finetune" --config-name=ft "${CFG[@]}")
case $MODE in
  smoke) exec "${RUN[@]}" env.n_envs=4 env.max_episode_steps=40 train.num_train_steps=40 train.save_freq=20 progress_every=5 \
             "name=smoke_yam_rope_s${SEED}_\${now:%m%d-%H%M%S}" ;;
  real)  exec "${RUN[@]}" "name=yam_rope_bc${BCE}_bcw${BCW}_s${SEED}_\${now:%m%d-%H%M%S}" ;;
  *) echo "MODE smoke|real"; exit 1 ;;
esac
