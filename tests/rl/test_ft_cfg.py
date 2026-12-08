"""rl/dice/cfg/finetune/ft.yaml: the one finetune cfg composes into the production recipes.

CHANGED (ADDED 2026-09-26). Pure hydra composition, no GPU, no torch: the test pins the contract
that a recipe = task x seed and that switching one axis touches only that axis's keys.
The numeric equivalence with the historical per-arm cfgs was checked once at landing
(outputs/diagnostics/code_review_20260926/report_zh.md section 7).
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import MissingConfigException
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[2]
CFG_DIR = REPO / "rl/dice/cfg/finetune"

TASK_KEYS = {
    "task_name", "env_name", "base_policy_path", "dice_data_dir", "normalization_path",
    "env.max_episode_steps", "env.specific.goal", "env.specific.start_bank",
    "env.specific.delta_action",     # CHANGED (ADDED 2026-11-19): ${dice_data_dir}/delta_meta.json, PushT domain only
    "expert_dataset.dataset_path", "eval_at_ckpt.pretrain_cfg",
    # interpolations of the above, resolved by to_container
    "env.specific.episode_cap", "env.wrappers.multi_step.max_episode_steps",
    "model.pretrained_flow_policy_path",
}
BOOKKEEPING = {"name", "logdir"}
# CHANGED (ADDED 2026-09-27): what switching to a task of the OTHER domain (bottle = RoboTwin) may touch on
# top of TASK_KEYS: the domain block (dims, gym id, domain-level env.specific) and the bottle
# task's own extras (reward_source / gate / episode_log, save_freq, no pretrain cfg)
DOMAIN_KEYS = {
    "domain_name", "obs_dim", "action_dim", "noise_dim", "env.name",
    "shape_meta.obs.state.shape", "shape_meta.action.shape",
    "model.obs_dim", "model.action_dim", "model.noise_dim",
    # PushT-only specifics gone, RoboTwin specifics in
    "env.specific.goal_overlay", "env.specific.normalizer",
    "env.specific.wm_ckpt", "env.specific.run_cfg", "env.specific.estimator", "env.specific.carry_max",
    "env.specific.move_tol", "env.specific.goal_scale", "env.specific.reward_source",
    "env.specific.plausibility_gate", "env.specific.episode_log",
    "train.save_freq",
    # each domain has its own local controller (env.specific.local_ctrl) and, for RoboTwin, the simulator it runs in
    "env.specific.local_ctrl.kind", "env.specific.local_ctrl.initial_hdf5", "env.specific.local_ctrl.initial_frame",
    "env.specific.local_ctrl.frame_stride", "env.specific.local_ctrl.python", "env.specific.local_ctrl.sim_repo",
    "env.specific.local_ctrl.robotwin_root", "robotwin_sim.python", "robotwin_sim.repo", "robotwin_sim.root",
}


def _flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{p}{k}."))
        else:
            out[p + k] = v
    return out


def _compose(*overrides):
    os.environ.setdefault("DPPO_LOG_DIR", "/tmp/dppo_test")
    with initialize_config_dir(version_base=None, config_dir=str(CFG_DIR)):
        cfg = compose(config_name="ft", overrides=list(overrides))
    return _flat(OmegaConf.to_container(cfg, resolve=True))


def _diff(a, b):
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


def test_defaults_are_medium_seed42():
    c = _compose()
    assert (c["task_name"], c["seed"]) == ("medium", 42)
    assert c["env_name"] == "iws_pusht_rot180tele" and c["env.max_episode_steps"] == 400
    assert "env.specific.reach_clip" not in c                  # retired key; the wrapper refuses it


def test_task_switch_touches_only_task_keys():
    d = _diff(_compose(), _compose("task=easy"))
    assert d == TASK_KEYS | BOOKKEEPING, d
    m = _compose("task=easy")
    assert m["env_name"] == "iws_pusht_centre1" and m["env.max_episode_steps"] == 250
    assert m["env.specific.goal"] == "repro_assets/goals/sim_centre_cw90_goal.pt"


def test_name_is_recipe_seed_time_unless_given():
    c = _compose("task=easy", "seed=43")
    assert re.fullmatch(r"easy_s43_\d{4}-\d{6}", c["name"]), c["name"]
    assert c["logdir"].endswith(f"/iws_pusht_centre1-finetune/{c['name']}")
    assert _compose("name=my_run")["name"] == "my_run"


def test_unknown_task_is_refused():
    with pytest.raises(MissingConfigException):
        _compose("task=nope")


def test_resets_come_from_a_bank_and_nothing_else():
    """CHANGED (2026-09-27): the start bank is the only reset and batched stepping the only venv
    path, so the cfg carries neither the retired reset keys nor a batch switch."""
    for task in ("medium", "easy"):
        c = _compose(f"task={task}")
        assert c["env.specific.start_bank"].endswith("_bank/manifest.json"), c["env.specific.start_bank"]
        assert (REPO / c["env.specific.start_bank"]).exists()
        for retired in ("reset_set", "initial_hdf5", "initial_frame", "frame_stride", "pose_calib",
                        "start_noise_px", "start_pool_size", "batch_wm"):
            assert f"env.specific.{retired}" not in c


def test_replay_flow_warmup_is_their_default():
    """L4 (2026-09-27): written out in ft.yaml for visibility; it must equal their constructor default,
    otherwise the recipe silently changed."""
    import inspect
    import sys
    sys.path.insert(0, str(REPO / "external/dice-rl"))
    from model.rl.distill_residual_rl import DistillResidualRLModel
    default = inspect.signature(DistillResidualRLModel.__init__).parameters["replay_flow_warmup_steps"].default
    c = _compose()
    assert c["model.replay_flow_warmup_steps"] == default == 1000



# CHANGED (ADDED 2026-09-27): the domain group and the RoboTwin task
def test_pusht_tasks_select_the_pusht_domain():
    for task in ("medium", "easy"):
        c = _compose(f"task={task}")
        assert c["domain_name"] == "pusht" and c["env.name"] == "iws-pusht-wm-v0"
        assert (c["obs_dim"], c["action_dim"], c["noise_dim"]) == (4, 4, 16)
        assert c["shape_meta.obs.state.shape"] == [4] and c["shape_meta.action.shape"] == [4]
        assert c["env.specific.goal_overlay"] is True and c["env.specific.normalizer"].endswith("action_normalizer.json")
        assert c["progress_every"] == 25


def test_bottle_switch_touches_task_and_domain_keys_only():
    d = _diff(_compose(), _compose("task=bottle"))
    assert d == TASK_KEYS | DOMAIN_KEYS | BOOKKEEPING, d ^ (TASK_KEYS | DOMAIN_KEYS | BOOKKEEPING)
    b = _compose("task=bottle")
    assert b["domain_name"] == "robotwin" and b["env.name"] == "robotwin-ee8-wm-v0"
    assert (b["obs_dim"], b["action_dim"], b["noise_dim"]) == (8, 8, 32)
    assert b["shape_meta.obs.state.shape"] == [8] and b["shape_meta.action.shape"] == [8]
    assert b["env.max_episode_steps"] == 150 and b["env.specific.episode_cap"] == 150
    assert b["env.specific.reward_source"] == "estimator" and b["env.specific.plausibility_gate"] is False
    assert b["env.specific.start_bank"].endswith("robotwin_teleop25_bank/manifest.json")
    assert b["env.specific.wm_ckpt"].endswith("adjust_bottle_wm.ckpt") and b["train.save_freq"] == 250
    assert b["eval_at_ckpt.pretrain_cfg"] is None and b["eval_at_ckpt.mujoco_n"] == 0
    for gone in ("env.specific.goal", "env.specific.goal_overlay", "env.specific.normalizer", "env.specific.data_dir",
                 "env.specific.selection", "env.specific.batch_wm"):
        assert gone not in b
