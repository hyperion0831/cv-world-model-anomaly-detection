# paths.sh -- sourced by the mp shell scripts: the same table as paths.py (environment variable, repo-relative default).
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)
PY=${PY:-/home/yiru/Downloads/yes/envs/iws/bin/python}                                  # the iws python
MP_WM_CKPT=${MP_WM_CKPT:-$REPO/outputs/mp/wm/s3_65k_dyn_155k.ckpt}
MP_WM_CFG=${MP_WM_CFG:-$REPO/outputs/mp/wm/config.yaml}
MP_STARTS=${MP_STARTS:-$REPO/outputs/mp/bc_starts}
MP_DEMOS=${MP_DEMOS:-$REPO/data/wm_demos/mp_bc20_padcorner_ft155k}
MP_BC_DIR=${MP_BC_DIR:-$REPO/outputs/mp/bc}
MP_RL_DIR=${MP_RL_DIR:-$REPO/outputs/mp/rl}
MP_RM_SOCK=${MP_RM_SOCK:-/tmp/rm_mp.sock}
MP_RM_CKPT=${MP_RM_CKPT:-$REPO/outputs/robometer_lora_mp_20261201/r32_s1000/checkpoint-1000}   # the mp Robometer LoRA (merged)
ROBOMETER_DIR=${ROBOMETER_DIR:-/mnt/slow/robometer}                                     # the Robometer code tree
ROBOMETER_PY=${ROBOMETER_PY:-$ROBOMETER_DIR/.venv/bin/python}                           # its python
MP_SIM=$REPO/sim/move_pillbottle_pad                                                    # the RoboTwin side (env.sh, mpcollect.py, ...)
export MP_WM_CKPT MP_WM_CFG MP_STARTS MP_DEMOS MP_BC_DIR MP_RL_DIR MP_RM_SOCK
