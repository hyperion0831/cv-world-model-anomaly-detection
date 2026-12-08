# paths.sh -- sourced by the rope shell scripts: the same table as paths.py (environment variable, repo-relative default).
# README.md lists what each file is and where to fetch it.
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)
PY=${PY:-/home/yiru/Downloads/yes/envs/iws/bin/python}                                  # the iws python
ROPE_WM_CKPT=${ROPE_WM_CKPT:-$REPO/outputs/yam_rope_v2_wm_20261127/s3_run/checkpoints/epoch=5-step=20000.ckpt}
ROPE_WM_CFG=${ROPE_WM_CFG:-$REPO/outputs/yam_rope_v2_wm_20261127/s2_ckpt/config_local.yaml}
ROPE_DATA=${ROPE_DATA:-$REPO/data/yam/rope_v2_iws}
ROPE_DEMOS=${ROPE_DEMOS:-$REPO/data/wm_demos/yam_rope_bc20_top}
ROPE_BC_DIR=${ROPE_BC_DIR:-$REPO/outputs/yam_rope_v2_wm_20261127/bc}
ROPE_RL_DIR=${ROPE_RL_DIR:-$REPO/outputs/yam_rope_rl_20261130}
ROPE_RM_SOCK=${ROPE_RM_SOCK:-/tmp/rm_rope_rl.sock}
ROPE_RM_CKPT=${ROPE_RM_CKPT:-$REPO/outputs/robometer_lora_yam_rope_20261130/r32_s1000/checkpoint-1000}   # the rope Robometer LoRA (merged)
ROBOMETER_DIR=${ROBOMETER_DIR:-/mnt/slow/robometer}                                     # the Robometer code tree
ROBOMETER_PY=${ROBOMETER_PY:-$ROBOMETER_DIR/.venv/bin/python}                           # its python
export ROPE_WM_CKPT ROPE_WM_CFG ROPE_DATA ROPE_DEMOS ROPE_BC_DIR ROPE_RL_DIR ROPE_RM_SOCK
