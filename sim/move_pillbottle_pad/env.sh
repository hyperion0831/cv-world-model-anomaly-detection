# env.sh -- the environment of the move_pillbottle_pad RoboTwin tools (source it): every module they import is in this directory.
#   usage: source sim/move_pillbottle_pad/env.sh; cd $RT; $P -u <script> ...
#   MP_RT / ROBOTWIN_ROOT = the RoboTwin tree, ROBOTWIN_SIM_PYTHON = its python, MP = where collections are written
_MPS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
export MP_REPO=$(cd "$_MPS/../.." && pwd)
export MP=${MP:-$MP_REPO/outputs/mp/collect}
export RT=${MP_RT:-${ROBOTWIN_ROOT:-/mnt/slow/robotwin_local/RoboTwin}}
export RT_CODE=$_MPS SLOW_CODE=$_MPS SLOW_EVAL17=$_MPS SLOW_NMCODE=$_MPS LP_CODE=$_MPS LP_BASE=$MP MUJOCO_GL=egl
export SLOW_NORM=$_MPS/ee8_normalizer.json MP_WS=$_MPS/ws_85.json
export P=${ROBOTWIN_SIM_PYTHON:-/home/yiru/Downloads/yes/envs/robotwin_sim/bin/python}
