"""The 2026-09-27 code-review fixes that touch no PushT number (report_zh.md §12):

  M3  rl/dice/evaluate_residual.training_cap reads the episode cap from the checkpoint's saved config
      (env.specific.episode_cap, else env.max_episode_steps; neither -> KeyError)
  L1  (CUDA + sim WM ckpt + medium bank) the WM wrapper's info carries contour_area (finite when the CV
      succeeded, NaN otherwise) and the reward/success/done tuple is unchanged in shape
  L4  is in tests/rl/test_ft_cfg.py (replay_flow_warmup_steps == their constructor default)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.pop("PYOPENGL_PLATFORM", None)

REPO = Path(__file__).resolve().parents[2]


# M3 -----------------------------------------------------------------------------------------
def _fake_ckpt(path: Path, env: dict) -> Path:
    torch.save({"config": OmegaConf.create({"env": env}), "step": 7}, path)
    return path


def test_training_cap_reads_the_checkpoint_config(tmp_path):
    from rl.dice.evaluate_residual import training_cap
    # ft.yaml's layout: episode_cap interpolates max_episode_steps
    p = _fake_ckpt(tmp_path / "a.pth", {"max_episode_steps": 400, "specific": {"episode_cap": "${env.max_episode_steps}"}})
    assert training_cap(p) == 400
    p = _fake_ckpt(tmp_path / "b.pth", {"max_episode_steps": 250, "specific": {"episode_cap": 250}})
    assert training_cap(p) == 250
    p = _fake_ckpt(tmp_path / "c.pth", {"max_episode_steps": 150, "specific": {"goal": "x"}})   # no episode_cap
    assert training_cap(p) == 150
    p = _fake_ckpt(tmp_path / "d.pth", {"specific": {"goal": "x"}})
    with pytest.raises(KeyError, match="neither"):
        training_cap(p)


# L1 -----------------------------------------------------------------------------------------
MEDIUM_BANK = REPO / "repro_assets/reset_sets/rot180tele_bc20_bank/manifest.json"
MEDIUM_GOAL = "repro_assets/goals/sim_centre_rot180_goal.pt"


def _stack_available():
    try:
        from rl.dice.wm_wrapper import WM_CKPT
    except Exception:
        return False
    return torch.cuda.is_available() and (REPO / WM_CKPT).exists() and MEDIUM_BANK.exists()


@pytest.mark.skipif(not _stack_available(), reason="needs CUDA, the sim WM checkpoint and the medium start bank")
def test_info_carries_contour_area():
    from rl.dice.wm_wrapper import IWSPushTWMWrapper
    env = IWSPushTWMWrapper(start_bank=str(MEDIUM_BANK), goal=MEDIUM_GOAL, device="cuda:0", episode_cap=3,
                            delta_action=dict(kind="delta", task="pusht", dims=[0, 1, 2, 3], scale=[0.1] * 4, clip=1.0))
    try:
        obs = env.reset(options={"reset_idx": 0})
        out = env.step(np.zeros(4))       # hold the pose (CHANGED 2026-11-19: a zero increment; was the state as an absolute target)
        assert len(out) == 4
        _, r, done, info = out
        assert np.isfinite(r) and isinstance(done, bool)
        assert "contour_area" in info
        if info["cv_ok"]:
            assert np.isfinite(info["contour_area"]) and info["contour_area"] > 0
        else:
            assert np.isnan(info["contour_area"])
    finally:
        env.close()
