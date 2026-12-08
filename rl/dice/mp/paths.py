"""Where the move_pillbottle_pad (mp) pipeline's files are -- one table for every mp script (paths.sh is the same table for the shell
scripts). Each entry is an environment variable with a repo-relative default (outputs/ and data/ are not in git; scripts/link_assets.sh
links them). The reward settings are read from the RL task file, so the relabel and the scoring use exactly what the env uses."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def _p(var: str, default: str) -> Path:
    v = os.environ.get(var)
    return Path(v) if v else REPO / default


WM_CKPT = _p("MP_WM_CKPT", "outputs/mp/wm/s3_65k_dyn_155k.ckpt")   # stage-3 65k decoder + contact fine-tune 155k dynamics
WM_CFG = _p("MP_WM_CFG", "outputs/mp/wm/config.yaml")              # the STAGE-2 config (horizon 10)
STARTS = _p("MP_STARTS", "outputs/mp/bc_starts")                   # bank.npz + bank.json (sim/move_pillbottle_pad/bake_bank.py)
DEMOS = _p("MP_DEMOS", "data/wm_demos/mp_bc20_padcorner_ft155k")   # the teleop demos (collect/record_mp_bc.py)
BC_DIR = _p("MP_BC_DIR", "outputs/mp/bc")                          # data/<dataset>, runs/<run>
RL_DIR = _p("MP_RL_DIR", "outputs/mp/rl")                          # banks/, data/, rl/, eval/, eval_phys/, logs/
RM_SOCK = os.environ.get("MP_RM_SOCK", "/tmp/rm_mp.sock")          # the mp Robometer LoRA server (rm_server.sh)
SIM_CODE = REPO / "sim/move_pillbottle_pad"                        # the RoboTwin side (mp_sim, mpcollect, env.sh)
TASK_CFG = REPO / "rl/dice/cfg/finetune/task/mp.yaml"


def reward_cfg(socket: str | None = None) -> dict:
    """env.specific.foundation_reward of the RL task file, with the server's socket filled in."""
    import yaml
    fr = dict(yaml.safe_load(open(TASK_CFG))["env"]["specific"]["foundation_reward"])
    fr["socket"] = socket or RM_SOCK
    return fr
