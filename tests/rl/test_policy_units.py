"""rl/dice/wm_wrapper.py policy_normalizer (the policy's action units vs the world model's), CPU only: no world model is
loaded (load_wm=False). Ported 2026-11-12 from outputs/diagnostics/old_real_tasks_text_20261029/v2s_rl_20261008/code/tests/
test_policy_units.py (the policy_units.patch checks of 2026-10-08) to the real model's new name and the repo's own assets.
  1 default (no policy_normalizer): _to_model / _from_model return the SAME object, norm = the model's own affine
  2 the real model outputs/pusht_real/checkpoints/pusht_real.ckpt is refused in its own units (its affine is not registered
    in env/reach_clip.ACTION_BOXES); with policy_normalizer = repro_assets/pusht_real_action_normalizer.json (the OURS affine,
    registered as "ours_merged", box "cube"): norm = OURS, _model_norm = the checkpoint's, the workspace box is the policy
    cube, the policy cube maps inside the model's [-1, 1] (the model-side clip never fires), _to_model =
    model.normalize(ours.unnormalize(a)) and the round trip is exact to 1e-12
  3 one physical point: the same metres give the OURS units on the policy side and the model's units on the model side
  4 collect/teleop_wm.py TASKS ours_medium_up11 / ours_medium_up11_train30: the env constructs from the entry; the bank's
    goal string is the entry's goal exactly (the env compares the strings), the bank was encoded with this checkpoint
    (sha256), its windows end on the bank's HOME and lie inside the policy cube once converted with _from_model
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from env.pusht_assets import ActionNormalizer
from env.reach_clip import ACTION_BOXES, registered_box
from rl.dice.wm_wrapper import DEFAULTS, IWSPushTWMWrapper

REPO = Path(__file__).resolve().parents[2]
CKPT = "outputs/pusht_real/checkpoints/pusht_real.ckpt"
PN = "repro_assets/pusht_real_action_normalizer.json"
GOAL = "repro_assets/goals/ours_medium_up11_goal.pt"
SIM_GOAL = "repro_assets/goals/sim_centre_cw90_goal.pt"
needs_ckpt = pytest.mark.skipif(not (REPO / CKPT).exists(), reason=f"needs the real world model {CKPT}")


def test_policy_affine_is_registered_as_the_ours_cube():
    ours = ActionNormalizer.load(REPO / PN)
    e = registered_box(ours)
    assert e["name"] == "ours_merged" and e["box"] == "cube"
    assert np.allclose(ours.scale, e["scale"], atol=1e-12) and np.allclose(ours.offset, e["offset"], atol=1e-12)
    assert not any(x["name"] == "real" for x in ACTION_BOXES)          # the camera-1 model's entry is gone


def test_default_is_the_identity():
    w0 = IWSPushTWMWrapper(goal=SIM_GOAL, device="cpu", load_wm=False)   # the sim stack, its json affine
    a = np.array([0.1, -0.2, 0.3, -0.4])
    assert w0._model_norm is None
    assert w0._to_model(a) is a and w0._from_model(a) is a
    assert w0.norm == ActionNormalizer.load(REPO / DEFAULTS["normalizer"])


@needs_ckpt
def test_real_model_is_refused_in_its_own_units():
    with pytest.raises(ValueError, match="registered"):
        IWSPushTWMWrapper(goal=GOAL, wm_ckpt=CKPT, normalizer="ckpt", device="cpu", load_wm=False)


@needs_ckpt
def test_policy_units_round_trip():
    w1 = IWSPushTWMWrapper(goal=GOAL, wm_ckpt=CKPT, normalizer="ckpt", policy_normalizer=PN, device="cpu", load_wm=False)
    ours, model = ActionNormalizer.load(REPO / PN), ActionNormalizer.from_ckpt(REPO / CKPT)
    assert w1.norm.scale == ours.scale and w1.norm.offset == ours.offset
    assert w1._model_norm.scale == model.scale and w1._model_norm.offset == model.offset
    assert np.array_equal(w1._reach_lo, -np.ones(4)) and np.array_equal(w1._reach_hi, np.ones(4))
    corners = np.array(list(itertools.product([-1.0, 1.0], repeat=4)))
    m = np.array([model.normalize(ours.unnormalize(c)) for c in corners])
    assert m.min() >= -1 - 1e-9 and m.max() <= 1 + 1e-9, (m.min(0), m.max(0))
    for c in np.vstack([corners, np.random.default_rng(0).uniform(-1, 1, (1000, 4))]):
        t = w1._to_model(c)
        assert np.allclose(t, model.normalize(ours.unnormalize(c)), atol=1e-12)
        assert np.allclose(w1._from_model(t), c, atol=1e-12)
    # 3: one physical point
    x_m = np.array([0.15, 0.10, 0.15, -0.25])
    assert np.allclose(w1._to_model(ours.normalize(x_m)), model.normalize(x_m), atol=1e-12)
    assert np.allclose(w1._from_model(model.normalize(x_m)), ours.normalize(x_m), atol=1e-12)


@needs_ckpt
@pytest.mark.parametrize("task", ["ours_medium_up11", "ours_medium_up11_train30"])
def test_teleop_task_entry(task):
    from collect.teleop_wm import TASKS
    from env.start_bank import StartBank
    from rl.dice.wm_env import ckpt_sha256
    t = TASKS[task]
    assert t["wm_ckpt"] == CKPT and t["policy_normalizer"] == PN and t["goal"] == GOAL
    env = IWSPushTWMWrapper(goal=t["goal"], wm_ckpt=t["wm_ckpt"], normalizer=t["normalizer"],
                            policy_normalizer=t["policy_normalizer"], cv_preset=t["cv_preset"], device="cpu", load_wm=False)
    manifest = json.loads((REPO / t["start_bank"]).read_text())
    assert manifest["goal"] == t["goal"]                                     # wm_wrapper compares the strings
    assert manifest["wm_ckpt_sha256"] == ckpt_sha256(t["wm_ckpt"])
    bank = StartBank.load(t["start_bank"])
    assert len(bank) == t["target_episodes"] and bank.goal == t["goal"]
    a = bank.a.numpy().astype(np.float64)                                    # the model's units
    home = env._model_norm.normalize(np.asarray(bank.home_m))
    assert np.abs(a[:, -1] - home).max() < 1e-4                              # every window ends on HOME
    pol = np.array([env._from_model(r) for r in a.reshape(-1, 4)])
    assert np.abs(pol).max() <= 1.0 + 1e-6                                   # inside the policy cube
    assert (REPO / t["calib"]).exists()
