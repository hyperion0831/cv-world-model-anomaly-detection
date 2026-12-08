"""Where the YAM rope pipeline's files are -- one table for every rope script (paths.sh is the same table for the shell scripts).

Each entry is an environment variable with a repo-relative default = where the file is on the machine the pipeline was built on
(outputs/ and data/ are not in git; README.md lists what to fetch). Set the variable to use another place.
The reward settings are NOT repeated here: reward_cfg() reads them from the RL task file, so the relabel, the scoring and the videos
use exactly what the env uses."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def _p(var: str, default: str) -> Path:
    v = os.environ.get(var)
    return Path(v) if v else REPO / default


WM_CKPT = _p("ROPE_WM_CKPT", "outputs/yam_rope_v2_wm_20261127/s3_run/checkpoints/epoch=5-step=20000.ckpt")   # dynamics s2 40k + decoder s3 20k
WM_CFG = _p("ROPE_WM_CFG", "outputs/yam_rope_v2_wm_20261127/s2_ckpt/config_local.yaml")                     # its STAGE-2 config (horizon 10)
DATA = _p("ROPE_DATA", "data/yam/rope_v2_iws")                     # the world model's dataset (the starts are its episodes)
DEMOS = _p("ROPE_DEMOS", "data/wm_demos/yam_rope_bc20_top")        # the 20 teleop demos (collect/record_yam_bc.py)
BC_DIR = _p("ROPE_BC_DIR", "outputs/yam_rope_v2_wm_20261127/bc")   # data/<dataset>, runs/<run>, rollout_<tag>
RL_DIR = _p("ROPE_RL_DIR", "outputs/yam_rope_rl_20261130")         # banks/, data/, rl/, eval/, logs/
RM_SOCK = os.environ.get("ROPE_RM_SOCK", "/tmp/rm_rope_rl.sock")   # the rope Robometer LoRA server (rm_server.sh)
STARTS_DEMO = HERE / "starts_top20.json"                           # the 20 demo starts = the RL's training starts
STARTS_EVAL = HERE / "starts_eval25.json"                          # those 20 + 5 starts no demo used (u0-u4)
TASK_CFG = REPO / "rl/dice/cfg/finetune/task/yam_rope.yaml"


def reward_cfg(socket: str | None = None) -> dict:
    """env.specific.foundation_reward of the RL task file, with the server's socket filled in."""
    import yaml
    fr = dict(yaml.safe_load(open(TASK_CFG))["env"]["specific"]["foundation_reward"])
    fr["socket"] = socket or RM_SOCK
    return fr
