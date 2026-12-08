#!/bin/bash
# rl/dice/launch/pusht_ctrl.sh BCW GPU EGL [real|smoke] (ADDED 2026-11-21) -- PushT sim_realmedium RL (task realmedium) with the task's
# default local controller (MuJoCo PushT arm, rl/dice/local_ctrl.py) and model.bc_loss_weight = BCW: the sel20 BC state_2000,
#   increments 0.1, 8 envs, seed 42, 50k steps, a checkpoint + the in-run MuJoCo evaluation (sel20 + test15) every 2000.
#   EGL = the MuJoCo EGL device index of physical card GPU (they differ on multi-GPU hosts; robo02: EGL 2 = GPU 0).
# Inputs from the environment (defaults = the workstation layout):
#   IWS_REPO   this repository                      PY        python of the iws env
#   RUN_ROOT   holds bc/sim_realmedium_sel20_d01_s42, data/sim_realmedium_sel20_d01, logs/, rl/ (default <repo>/outputs/delta_rl_20261119)
set -u
BCW=${1:?bc weight}; GPU=${2:?gpu}; EGL=${3:?egl device}; MODE=${4:-real}
R=${IWS_REPO:-$(cd "$(dirname "$0")/../../.." && pwd)}
PY=${PY:-/home/yiru/Downloads/yes/envs/iws/bin/python}
O=${RUN_ROOT:-$R/outputs/delta_rl_20261119}
BC=$O/bc/sim_realmedium_sel20_d01_s42/checkpoint/state_2000.pt
DATA=$O/data/sim_realmedium_sel20_d01
LOGS=$O/logs; mkdir -p $LOGS $O/rl
TAG=delta_rm_ctrl_bcw${BCW}_s42; [ $MODE = smoke ] && TAG=smoke_$TAG
log() { echo "[$TAG $(hostname -s) $(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOGS/$TAG.launch.log; }
for f in $BC $DATA/train.npz $DATA/delta_meta.json $R/rl/dice/local_ctrl.py $R/data/mujoco/pusht/val/episode_2.hdf5 $R/external/dice-rl/script/run.py; do
  [ -e "$f" ] || { log "missing $f"; exit 1; }
done
export PYTHONPATH=$R:$R/external/dice-rl:$R/external/gym-aloha IWS_REPO=$R DPPO_LOG_DIR=$O/rl CUDA_VISIBLE_DEVICES=$GPU
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$EGL EGL_DEVICE_ID=$EGL OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
unset PYOPENGL_PLATFORM
RUN=($PY -u script/run.py --config-dir=$R/rl/dice/cfg/finetune --config-name=ft task=realmedium seed=42
     base_policy_path=$BC dice_data_dir=$DATA train.num_train_steps=50000
     model.bc_loss_weight=$BCW)
cd $R/external/dice-rl || exit 1
log "bcw $BCW gpu $GPU egl $EGL mode $MODE tree $R"
if [ $MODE = smoke ]; then
  "${RUN[@]}" env.n_envs=2 env.max_episode_steps=40 train.num_train_steps=40 train.save_freq=20 \
      "eval_at_ckpt.mujoco_sets=[{reset_set:$R/repro_assets/reset_sets/sim_realmedium_sel20.json,n:2},{reset_set:$R/repro_assets/reset_sets/sim_realmedium_test15.json,n:2}]" \
      "name=${TAG}_\${now:%m%d-%H%M%S}" > $LOGS/$TAG.out 2>&1 && log "smoke passed" || { log "SMOKE FAILED (see $LOGS/$TAG.out)"; exit 5; }
  exit 0
fi
setsid nohup "${RUN[@]}" "name=${TAG}_\${now:%m%d-%H%M%S}" > $LOGS/$TAG.out 2>&1 < /dev/null &
echo $! > $LOGS/$TAG.pid
log "real run pid $(cat $LOGS/$TAG.pid) (log $LOGS/$TAG.out)"
