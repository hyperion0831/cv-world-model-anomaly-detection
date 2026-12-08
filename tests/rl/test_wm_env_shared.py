"""The shared world-model env layer (2026-09-27): env/wm_core.py WMSpec / WorldModelCore, rl/dice/wm_env.py
WMEnvBase and the start bank's RoboTwin extension.

  1. (CPU) WMSpec factories keep each domain's load-time overrides; combine_seeds is the 2026-09-18 formula
  2. (CPU) StartBank round-trips a_raw / domain and leaves the PushT banks as they were
  3. (CPU) WMEnvBase.batch_runners routes dream / decode through the core with the members' seeds (or none)
     and adds "est" only when the domain provides one
  4. (CUDA + the RoboTwin stack) the bank env: draw k is the manifest's episode, pos_rest / the raw history
     come from the bank, the retired reset kwargs are refused with a pointer, load_wm=False is spaces only
  5. (CUDA + the sim PushT stack) load_wm=False is spaces only; the shared core is one object per process
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.pop("PYOPENGL_PLATFORM", None)

from env.wm_core import WMSpec, combine_seeds      # noqa: E402
from env.start_bank import KIND, StartBank         # noqa: E402

REPO = Path(__file__).resolve().parents[2]


# 1 ------------------------------------------------------------------------------------------
def test_wm_spec_factories(tmp_path):
    ck = tmp_path / "run" / "checkpoints" / "best.ckpt"
    ck.parent.mkdir(parents=True)
    ck.write_bytes(b"x")
    p = WMSpec.pusht(ck)
    assert p.cfg_path == str(tmp_path / "run" / ".hydra" / "config.yaml")
    assert (p.n_frames, p.sampling_timesteps, p.deterministic_attention, p.strict, p.freeze_params) == (10, 10, False, False, True)
    rc = tmp_path / "stage2"
    (rc / ".hydra").mkdir(parents=True)
    (rc / ".hydra" / "config.yaml").write_text("x: 1\n")
    r = WMSpec.robotwin(ck, rc)
    assert r.cfg_path == str(rc / ".hydra" / "config.yaml")
    assert (r.n_frames, r.sampling_timesteps, r.deterministic_attention, r.strict, r.freeze_params) == (None, None, True, True, False)
    (rc / "config.yaml").write_text("x: 1\n")                       # config.yaml wins when present
    assert WMSpec.robotwin(ck, rc).cfg_path == str(rc / "config.yaml")
    assert WMSpec.robotwin(ck, rc, deterministic=False).deterministic_attention is False
    assert hash(p) != hash(r)                                        # hashable: the process-wide cache key
    assert combine_seeds([5, 3, 9]) == (3 * 31 + 3) % 2 ** 62


# 2 ------------------------------------------------------------------------------------------
def _write_bank(d: Path, n: int, W: int, A: int, with_raw: bool, domain: str = "") -> Path:
    d.mkdir(parents=True, exist_ok=True)
    draws = []
    for i in range(n):
        w = {"z_hist": torch.randn(W, 2, 3, 3), "a_hist": torch.randn(W, A)}
        if with_raw:
            w["a_raw"] = torch.randn(W, A, dtype=torch.float64)
        torch.save(w, d / f"draw{i:02d}.pt")
        draws.append({"draw": i, "window": f"draw{i:02d}.pt", "T_start": [1.0, 2.0, 3.0], "cache_ep": 10 + i,
                      "pos_rest": [0.1, 0.2, 0.3]})
    m = {"kind": KIND, "n": n, "goal": "", "home_m": [], "wm_ckpt_sha256": "", "source": "test", "draws": draws}
    if domain:
        m["domain"] = domain
    (d / "manifest.json").write_text(json.dumps(m))
    return d / "manifest.json"


def test_start_bank_a_raw_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = _write_bank(tmp_path / "rt", 3, 9, 8, with_raw=True, domain="robotwin")
    b = StartBank.load(m)
    assert len(b) == 3 and b.domain == "robotwin" and b.a_raw is not None
    assert b.a_raw.shape == (3, 9, 8) and b.a_raw.dtype == torch.float64 and b.a.dtype == torch.float32
    z, a, meta = b[1]
    assert meta["cache_ep"] == 11 and meta["pos_rest"] == [0.1, 0.2, 0.3]
    w = torch.load(tmp_path / "rt" / "draw01.pt", weights_only=False)
    assert torch.equal(b.a_raw[1], w["a_raw"]) and torch.equal(a, w["a_hist"])
    m2 = _write_bank(tmp_path / "pusht", 2, 10, 4, with_raw=False)   # a PushT bank written before
    b2 = StartBank.load(m2)
    assert b2.a_raw is None and b2.domain == "" and b2.a.shape == (2, 10, 4)


# 3 ------------------------------------------------------------------------------------------
class _FakeCore:
    def __init__(self):
        self.calls = []

    def dream_batch(self, zs, ahs, ans, *, seeds=None):
        self.calls.append(("dream", len(list(zs)), None if seeds is None else list(seeds)))
        return [z + 1 for z in zs]

    def decode_batch(self, zs, *, seeds=None):
        self.calls.append(("decode", len(list(zs)), None if seeds is None else list(seeds)))
        return [z * 2 for z in zs]


def _env_with_core(core, est=None):
    from rl.dice.wm_env import WMEnvBase

    class E(WMEnvBase):
        def est_runner(self, cv_workers=0):
            return est
    e = E.__new__(E)
    e.core = core
    return e


def test_batch_runners_route_through_the_core():
    core = _FakeCore()
    r = _env_with_core(core).batch_runners(cv_workers=0)
    assert set(r) == {"dream", "decode"}
    zs = [torch.full((1,), float(i)) for i in range(3)]
    out = r["dream"]([(z, torch.zeros(2), torch.zeros(1), None) for z in zs])         # PushT: no seeds
    assert [float(o) for o in out] == [1.0, 2.0, 3.0] and core.calls[-1] == ("dream", 3, None)
    out = r["dream"]([(z, torch.zeros(2), torch.zeros(1), 7 + i) for i, z in enumerate(zs)])   # RoboTwin: seeds
    assert core.calls[-1] == ("dream", 3, [7, 8, 9])
    out = r["decode"]([(z, 4) for z in zs])
    assert [float(o) for o in out] == [0.0, 2.0, 4.0] and core.calls[-1] == ("decode", 3, [4, 4, 4])
    with pytest.raises(AssertionError):                                            # mixed seeds are a bug
        r["decode"]([(zs[0], 1), (zs[1], None)])
    r2 = _env_with_core(core, est=lambda frames: frames).batch_runners()
    assert set(r2) == {"dream", "decode", "est"} and r2["est"]([1, 2]) == [1, 2]


# 4 ------------------------------------------------------------------------------------------
def _robotwin_stack():
    try:
        from rl.dice.robotwin_wm_wrapper import DEFAULTS
        from collect.teleop_ee8_wm import DEFAULT_ESTIMATOR
    except Exception:
        return False
    return (torch.cuda.is_available() and (REPO / DEFAULTS["wm_ckpt"]).exists()
            and (REPO / DEFAULTS["start_bank"]).exists() and (REPO / DEFAULT_ESTIMATOR).exists())


@pytest.mark.skipif(not _robotwin_stack(), reason="needs CUDA, the RoboTwin WM ckpt, its bank and the estimator")
def test_robotwin_bank_env():
    from rl.dice.robotwin_wm_wrapper import DEFAULTS, RoboTwinWMWrapper, WARMUP_LEN
    man = json.loads((REPO / DEFAULTS["start_bank"]).read_text())
    assert man["domain"] == "robotwin" and man["warmup_len"] == WARMUP_LEN
    with pytest.raises(TypeError, match="from-robotwin-selection"):
        RoboTwinWMWrapper(device="cuda:0", load_wm=False, selection="x.json")
    with pytest.raises(TypeError, match="data_dir"):
        RoboTwinWMWrapper(device="cuda:0", load_wm=False, data_dir="x")
    e0 = RoboTwinWMWrapper(device="cuda:0", load_wm=False)              # spaces only
    assert e0.core is None and e0.model is None and e0._bank is None
    with pytest.raises(RuntimeError, match="load_wm=False"):
        e0.reset()
    env = RoboTwinWMWrapper(device="cuda:0", episode_cap=4, reward_source="estimator", plausibility_gate=False)
    try:
        assert env.n_starts == man["n"]
        k = 3
        obs = env.reset(options={"reset_idx": k})
        d = man["draws"][k]
        assert env._ep == d["cache_ep"] and env._k == k and env.last_reset_idx == k
        assert np.array_equal(env._pos_rest, np.asarray(d["pos_rest"], np.float64))
        assert np.array_equal(env._prev_raw, env._bank.a_raw[k][-1].numpy())
        assert env._zh.shape[0] == WARMUP_LEN and env._ah.shape == (WARMUP_LEN, 8)
        assert obs["rgb"].dtype == np.uint8 and obs["rgb"].shape == (128, 128, 3) and obs["state"].shape == (8,)
        with pytest.raises(NotImplementedError, match="not wired"):     # CHANGED (2026-11-19): no policy interface here
            env.step(obs["state"])
        for t in range(1, 5):
            obs, r, done, info = env.step_abs(obs["state"])
            assert np.isfinite(r) and r <= 0 and info["t"] == t and info["episode"] == d["cache_ep"]
        assert done
        env2 = RoboTwinWMWrapper(device="cuda:0", episode_cap=4, reward_source="none")
        assert env2.core is env.core                                    # one loaded model per process
        env2.close()
    finally:
        env.close()


# 5 ------------------------------------------------------------------------------------------
PUSHT_BANK = REPO / "repro_assets/reset_sets/centre_task1_bc50_bank/manifest.json"
PUSHT_GOAL = "repro_assets/goals/sim_centre_cw90_goal.pt"


def _pusht_stack():
    try:
        from rl.dice.wm_wrapper import WM_CKPT
    except Exception:
        return False
    return torch.cuda.is_available() and (REPO / WM_CKPT).exists() and PUSHT_BANK.exists()


@pytest.mark.skipif(not _pusht_stack(), reason="needs CUDA, the sim WM checkpoint and the centre1 start bank")
def test_pusht_load_wm_false_and_shared_core():
    from rl.dice.wm_wrapper import IWSPushTWMWrapper
    e0 = IWSPushTWMWrapper(goal=PUSHT_GOAL, device="cuda:0", load_wm=False)     # no bank needed
    assert e0.core is None and e0.estimator is None and e0._bank is None
    assert e0.observation_space["rgb"].dtype == np.float32 and e0.action_space.shape == (4,)
    with pytest.raises(RuntimeError, match="load_wm=False"):
        e0.reset()
    a = IWSPushTWMWrapper(start_bank=str(PUSHT_BANK), goal=PUSHT_GOAL, device="cuda:0", episode_cap=2,
                          delta_action=dict(kind="delta", task="pusht", dims=[0, 1, 2, 3], scale=[0.1] * 4, clip=1.0))
    b = IWSPushTWMWrapper(start_bank=str(PUSHT_BANK), goal=PUSHT_GOAL, device="cuda:0", episode_cap=2)
    try:
        assert a.core is b.core and a.core.n_tokens == 10 and a.core.spec.sampling_timesteps == 10
        assert a.estimator is not b.estimator                          # the CV labeler stays per env
        obs = a.reset(options={"reset_idx": 0})
        _, r, _, info = a.step(np.zeros(4))                # CHANGED (2026-11-19): a zero increment holds the pose
        assert np.isfinite(r) and "box_dist" in info and a._fr_frame is None
        assert np.allclose(a._state, obs["state"], atol=5e-3)   # held (a reset pose a hair outside the box is clipped onto it)
        b.reset(options={"reset_idx": 0})                  # b was built without delta_action: the teleop's entry works,
        _, r, _, _ = b.step_abs(obs["state"])              # the policy's refuses
        assert np.isfinite(r)
        with pytest.raises(RuntimeError, match="increments only"):
            b.step(np.zeros(4))
    finally:
        a.close(); b.close()
