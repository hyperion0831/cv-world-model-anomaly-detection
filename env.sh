# env.sh -- source it before running anything by hand: `source env.sh`. Every launcher in this repository sets the same things itself.
# The iws conda environment holds an editable install of interactive_world_sim and gym-aloha that points at another checkout;
# PYTHONPATH below puts this repository first. `python scripts/check_paths.py` verifies it.
export IWS_REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
export PYTHONPATH=$IWS_REPO:$IWS_REPO/external/dice-rl:$IWS_REPO/external/gym-aloha
export PY=${PY:-/home/yiru/Downloads/yes/envs/iws/bin/python}
export ROBOTWIN_SIM_PYTHON=${ROBOTWIN_SIM_PYTHON:-/home/yiru/Downloads/yes/envs/robotwin_sim/bin/python}
export ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-/mnt/slow/robotwin_local/RoboTwin}
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
