#!/bin/bash
# launch.sh B|C [real|smoke] (2026-12-06; user: "就用1500的ckpt，开始跑B和C") -- real PushT up11 in pusht_real, DICE-RL on increment actions, the reward's T pose read by SAM3 (a 3x3 page per step, prompt "pink
# block", no HSV fallback: a miss = the -10 penalty).
#   B  the shape detector only writes a log         C  an alarm ends the episode as a failure, reward -500   (ood/online.py)
# Everything else is the same in both, and as in the 11-22 run that squeezed (interactive_world_sim/outputs/real_up11_delta_20261121/launch_rl.sh: no EBM, bcw 0.5, no controller, 8 envs, cap 400, seed 42, 50k
# steps, a checkpoint every 2000), with: the new BC (20 demos, epoch 1500), its 20 starts, and the demos' rewards relabelled by SAM3.
set -u
ARM=${1:?B|C}; MODE=${2:-real}; R=/home/yiru/Documents/iws_dice; O=$R/outputs/ood_rl_20261206; PY=$HOME/venvs/sam3_est/bin/python
BCR=$R/outputs/real_up11_bc20_20261206; BC=$BCR/bc/ours_medium_up11_bc20_d01_s42/checkpoint/state_1500.pt; DATA=$O/data/ours_medium_up11_bc20_d01_sam3
SAM=$(ls -d $HOME/.cache/huggingface/hub/models--facebook--sam3/snapshots/* | tail -1)
case $ARM in B) OM=log ;; C) OM=end ;; *) echo "B|C"; exit 1 ;; esac
TAG=${ARM}_sam3_bcw0.5_s42; [ $MODE = smoke ] && TAG=smoke_$TAG
for f in $BC $DATA/train.npz $DATA/sam3_relabel.json $SAM/model.safetensors; do [ -e "$f" ] || { echo "missing $f"; exit 1; }; done
export PYTHONPATH=$R:$R/external/dice-rl:$R/external/gym-aloha IWS_REPO=$R IWS_DICE_DATA_DIR=$DATA DPPO_LOG_DIR=$O/rl
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PYOPENGL_PLATFORM
K=+env.specific.estimator_kwargs
RUN=($PY -u script/run.py --config-dir=$R/rl/dice/cfg/finetune --config-name=ft task=medium env_name=iws_pusht_ours_medium_up11
     base_policy_path=$BC dice_data_dir=$DATA env.max_episode_steps=400 env.specific.local_ctrl=null
     env.specific.goal=repro_assets/goals/ours_medium_up11_goal.pt env.specific.start_bank=repro_assets/reset_sets/ours_medium_up11_bank/manifest.json
     ++env.specific.wm_ckpt=outputs/pusht_real/checkpoints/pusht_real.ckpt ++env.specific.cv_preset=REAL env.specific.normalizer=ckpt
     ++env.specific.policy_normalizer=repro_assets/pusht_real_action_normalizer.json
     +env.specific.estimator=sam3 $K.weights=$SAM $K.tile=3 $K.score_thr=0.05 $K.mask_res=256 $K.mask_out=128 "$K.prompt='pink block'" $K.fallback=false $K.log_every=400
     +env.specific.ood.mode=$OM +env.specific.ood.penalty=-500 '+env.specific.ood.log_dir=${logdir}/ood' +env.specific.batch_wm_cv_workers=2
     eval_at_ckpt.pretrain_cfg=$BCR/cfg/pretrain/pre_flow_matching_mlp_img.yaml seed=42 train.num_train_steps=50000 ++train.save_freq=2000 model.bc_loss_weight=0.5 replay_buffer.max_size=1700000)
cd $R/external/dice-rl || exit 1
if [ $MODE = smoke ]; then
  "${RUN[@]}" env.max_episode_steps=40 train.num_train_steps=${STEPS:-40} ++train.save_freq=20 progress_every=5 +$K.log_every=20 "name=${TAG}_\${now:%m%d-%H%M%S}" > $O/logs/$TAG.out 2>&1; rc=$?
  grep -a -q "Training completed" $O/logs/$TAG.out && echo "smoke $ARM passed" || { echo "SMOKE $ARM FAILED rc=$rc"; exit 5; }; exit 0
fi
[ -f $O/logs/$TAG.pid ] && kill -0 "$(cat $O/logs/$TAG.pid)" 2>/dev/null && { echo "already runs"; exit 1; }
setsid nohup "${RUN[@]}" "name=${TAG}_\${now:%m%d-%H%M%S}" > $O/logs/$TAG.out 2>&1 < /dev/null &
echo $! > $O/logs/$TAG.pid; echo "[$(date '+%m-%d %H:%M:%S')] arm $ARM pid $(cat $O/logs/$TAG.pid)" | tee -a $O/logs/launch.log
