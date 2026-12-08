#!/bin/bash
# rl/dice/launch/bottle_ctrl.sh GPU [real|smoke] -- the bottle IWS RL of task bottle_cnn (its default RoboTwin local controller,
# bc_loss_weight 5). One RoboTwin child per env runs the controller.
# Inputs from the environment (defaults = robo02's layout, /local/robopil/yiru/simrl_cnn_20261119):
#   IWS_REPO   this repository; PY python of the iws env
#   B          holds assets/ (= IWS_BOTTLE_ASSETS), data/ab_r3_cnn_d10 (dice_data_dir), logs/, rl_iws/
#   BC         the frozen increment BC (state_1500 of simrl_delta_20261119/bc/ab)
#   IWS_BOTTLE_ASSETS (default $B/assets), ROBOTWIN_SIM_PYTHON, ROBOTWIN_SIM_REPO (default this repository: sim/robotwin), ROBOTWIN_ROOT
#   -> the cfg keys bottle_assets and robotwin_sim.{python,repo,root} (saved in the run's cfg)
# The physics and dream evaluations of every checkpoint run beside it (robo02: eval_watch_iws.sh, eval_watch_wm_bottle_ctrl.sh).
set -u
GPU=${1:?gpu}; MODE=${2:-real}
R=${IWS_REPO:-$(cd "$(dirname "$0")/../../.." && pwd)}
PY=${PY:-/local/robopil/kaifeng/miniconda3/envs/iws/bin/python}
B=${B:-/local/robopil/yiru/simrl_cnn_20261119}
BC=${BC:-/local/robopil/yiru/simrl_delta_20261119/bc/ab/2026-11-19_19-23-41_42/checkpoint/state_1500.pt}
IWS_BOTTLE_ASSETS=${IWS_BOTTLE_ASSETS:-$B/assets}
ROBOTWIN_SIM_PYTHON=${ROBOTWIN_SIM_PYTHON:-/local/robopil/yiru/slowdata/env/robotwin_sim/bin/python}
ROBOTWIN_SIM_REPO=${ROBOTWIN_SIM_REPO:-$R}
ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-/local/robopil/yiru/simrl_20261113/RoboTwin}
NM=bottle_cnn_ctrl_bcw5_s42
DATA=$B/data/ab_r3_cnn_d10; LOGS=$B/logs; mkdir -p $LOGS $B/rl_iws
for f in $BC $DATA/train.npz $DATA/aa_meta.json $DATA/delta_meta.json $IWS_BOTTLE_ASSETS/wm/adjust_bottle_mid_wm.ckpt $ROBOTWIN_SIM_PYTHON \
         $ROBOTWIN_SIM_REPO/sim/robotwin/ee8_driver.py $R/external/dice-rl/script/run.py; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
export PYTHONPATH=$R:$R/external/dice-rl IWS_REPO=$R CUDA_VISIBLE_DEVICES=$GPU DPPO_LOG_DIR=$B/rl_iws
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset ROBOMETER_SOCK PYOPENGL_PLATFORM
RUN=($PY -u script/run.py --config-dir=$R/rl/dice/cfg/finetune --config-name=ft task=bottle_cnn seed=42 base_policy_path=$BC dice_data_dir=$DATA
     bottle_assets=$IWS_BOTTLE_ASSETS robotwin_sim.python=$ROBOTWIN_SIM_PYTHON robotwin_sim.repo=$ROBOTWIN_SIM_REPO
     robotwin_sim.root=$ROBOTWIN_ROOT)
cd $R/external/dice-rl || exit 1
case $MODE in
  smoke) exec "${RUN[@]}" env.n_envs=4 env.max_episode_steps=40 train.num_train_steps=40 train.save_freq=20 progress_every=5 "name=smoke_${NM}_\${now:%m%d-%H%M%S}" ;;
  real)  exec "${RUN[@]}" "name=${NM}_\${now:%m%d-%H%M%S}" ;;
  *) echo "MODE smoke|real"; exit 1 ;;
esac
