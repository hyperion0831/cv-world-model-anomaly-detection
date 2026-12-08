"""YAM rope (two-arm, 6-d fingertip xyz) world-model env for DICE-RL (ADDED 2026-11-30).

User 11-30: "我希望用它在本地基于前面的BC进行dice-rl。然后本地eval" -- "它" = the rope Robometer LoRA
(outputs/robometer_lora_yam_rope_20261130/r32_s1000/checkpoint-1000, outputs/diagnostics/yam_rope_rm_lora_20261130), "前面的BC" = the
increment BC trained on the 20 teleop demos (outputs/yam_rope_v2_wm_20261127/bc). Everything that is not the task is WMEnvBase's; this
file mirrors rl/dice/robotwin_bim8_wm_wrapper.py (the lift pot env), minus what the rope does not have.

=== REFERENCE ===
  rl/dice/wm_env.py                     WMEnvBase: gym surface, step/reset skeleton, batching hooks, foundation reward, start-bank reset
  rl/dice/robotwin_bim8_wm_wrapper.py   RoboTwinBim8WMWrapper: the env this one mirrors (seeding, the head decides success)
  rl/dice/yam_rope/rollout_bc.py        the BC's rollout in the same world model: the same step, written as one loop
  collect/record_yam_bc.py              the recorder of the demos (collect/teleop_yam_wm.py Session.step)
  rl/dice/yam_rope/README.md            the whole rope pipeline (demos -> BC -> RL -> rollouts), its files and commands

The world model: YAM rope v2, dynamics = stage 2 40k, decoder = stage 3 20k (one checkpoint), loaded with the STAGE-2 config (horizon
10: 9 context frames + the target). The camera key is camera_0_color, 128 px.
Units: state and action are the 6-d [x0 y0 z0 x1 y1 z1] fingertip positions (task frame, m) in the WORLD MODEL's own action normaliser
(x * scale + offset, [-1, 1] = the training range): the units the BC was trained in (rl/dice/yam_rope/convert_bc.py). So _to_model / _from_model are
the identity, and clipping the command to [-1, 1] = clipping it to the training range -- what the recorder and the BC rollout did
(np.clip(pose, core.a_min, core.a_max) in raw metres). No gripper dim (the grippers hold the rope closed in all the data).
No controller: the demos were recorded with the command taken as reached (S1), as the BC rollout.
Reward: reward_source "none" (0, done at the cap) or "foundation" (the Robometer tracker; its success head ends the episode,
FOUNDATION_DECIDES_SUCCESS); foundation_success must be "head". No estimator.
Reset: a bank draw = 9 REAL frames (the first 9 of a data episode, the BC's warm-up) and their achieved poses (bake_yam_bank below).
Seeds: dream / decode seeded from (wm_seed, the draw's start id, t), as the lift pot env.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.wm_core import WMSpec                                                     # noqa: E402
from rl.dice.wm_env import WMEnvBase, abs_path                                     # noqa: E402

OBS_KEY = "camera_0_color"
ACTION_DIM = 6
WARMUP_LEN = 9                     # = n_tokens - 1; asserted against the checkpoint
DELTA_TASK = "yam_rope"            # the task name of the BC dataset's delta_meta.json (rl/dice/yam_rope/convert_bc.py)


class YamRopeWMWrapper(WMEnvBase):
    ACTION_DIM = ACTION_DIM
    DELTA_TASK = DELTA_TASK
    REWARD_SOURCES = ("none", "foundation")
    FOUNDATION_DECIDES_SUCCESS = True

    def __init__(
        self,
        wm_ckpt: str | None = None,
        run_cfg: str | None = None,           # the STAGE-2 config (horizon 10): a .yaml or a run dir
        start_bank: str | None = None,
        image_size: int = 128,
        episode_cap: int = 200,
        device: str = "cuda",
        load_wm: bool = True,
        deterministic: bool = True,           # MATH attention: bit-exact given the seed
        seed: int = 1000,
        render: bool = False,                 # their make_async pass-through
        abs_action: bool = False,             # their pretrain agent's pass-through
        reward_source: str = "none",
        foundation_reward: dict | None = None,
        foundation_success: str = "head",     # only the head decides success here (no estimator)
        delta_action=None,                    # the dataset's delta_meta.json (or its inline form): the action is an INCREMENT
        local_ctrl=None,                      # must stay None (no arm model for the YAM rig)
        **kwargs,
    ):
        if kwargs:
            raise TypeError(f"YamRopeWMWrapper: unknown kwargs {sorted(kwargs)}; delete them from env.specific")
        if foundation_success != "head":
            raise ValueError(f"foundation_success={foundation_success!r}: this env has no estimator, only 'head'")
        if local_ctrl:
            raise ValueError("YamRopeWMWrapper: no local controller for the YAM rope (the demos were recorded without one)")
        if not (wm_ckpt and run_cfg):
            raise ValueError("YamRopeWMWrapper needs wm_ckpt and run_cfg")
        self.wm_ckpt, self.run_cfg = abs_path(wm_ckpt), abs_path(run_cfg)
        self.deterministic = bool(deterministic)
        self._k = self._sid = 0
        self._seed_base = 0
        super().__init__(image_size=image_size, episode_cap=episode_cap, device=device, seed=seed,
                         reward_source=reward_source,
                         foundation_reward=foundation_reward, load_wm=load_wm,
                         delta_action=delta_action, local_ctrl=None)
        if self.core is not None:
            cfg = self.core.cfg
            assert int(cfg.dataset.horizon) == WARMUP_LEN + 1, (
                f"{self.core.spec.cfg_path}: dataset.horizon={cfg.dataset.horizon}; pass the STAGE-2 config (horizon 10)")
            assert self.core.action_dim == ACTION_DIM, self.core.action_dim
            assert self.core.resolution == self.image_size, (self.core.resolution, self.image_size)
            assert self.core.n_tokens - 1 == WARMUP_LEN, self.core.n_tokens
            if not start_bank:
                raise ValueError("YamRopeWMWrapper needs a start_bank (bake_yam_bank)")
            bank = self._load_bank(start_bank, self.wm_ckpt)
            if int(bank.z.shape[1]) != WARMUP_LEN or bank.domain != "yam_rope":
                raise ValueError(f"start_bank {start_bank} is not a yam_rope bank (window {tuple(bank.z.shape[1:2])}, domain "
                                 f"{bank.domain!r})")
            missing = [i for i, d in enumerate(bank.draws) if "start_id" not in d]
            if missing:
                raise ValueError(f"start_bank {start_bank}: draws {missing[:5]} carry no start_id")

    # -- compat / convenience --------------------------------------------------------------
    @property
    def model(self):
        return None if self.core is None else self.core.model

    def pose_raw(self) -> np.ndarray:
        """The pose the world model last consumed, raw (m)."""
        return (np.asarray(self._state, np.float64) - self.core.a_offset) / self.core.a_scale

    # -- hooks ---------------------------------------------------------------------------
    def wm_spec(self) -> WMSpec:
        return WMSpec.robotwin(self.wm_ckpt, self.run_cfg, self.deterministic)

    def _call_seed(self, kind: str) -> int:
        # as robotwin_bim8_wm_wrapper.py: dream seed_base + 2t + 1 (t before the increment), decode seed_base + 2t (t after)
        return self._seed_base + 2 * self._t + (1 if kind == "dream" else 0)

    def _sanitise(self, action) -> np.ndarray:
        """A target in the world model's normalised units -> the command: clip to [-1, 1] = the training range."""
        return np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)

    def _after_reset(self, idx: int, meta: dict) -> None:
        self._k, self._sid = int(idx), int(meta["start_id"])
        self._seed_base = (self._wm_seed * 1_000_003 + self._sid * 1009) * 4096

    def _score(self, frame, frame_u8, z, a, cap_hit) -> tuple[float, bool, dict]:
        return 0.0, False, {"t": self._t, "start_id": self._sid, "reset_idx": self._k, "success": False}


def bake_yam_bank(starts: list[dict], data_dir: str | Path, out: str | Path, wm_ckpt: str | Path, run_cfg: str | Path,
                  device: str = "cuda:0") -> Path:
    """A yam_rope start bank: one draw per entry of `starts` ({start_id, split, index, ...}: the data episode `index` of split
    `split` of the YAM IWS dataset `data_dir` = data/yam/rope_v2_iws), in order -- the latents of the episode's 9 REAL first frames
    (encoded with the checkpoint), their achieved poses normalised (a_hist) and raw (a_raw). The same windows the BC's rollout and the
    recorder warmed the model with (frames 0..8, actions 0..8 of the episode)."""
    import zarr
    from env.start_bank import KIND, _sha256
    from env.wm_core import WorldModelCore
    from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs

    register_codecs()
    out, ck, rc, dd = abs_path(out), abs_path(wm_ckpt), abs_path(run_cfg), abs_path(data_dir)
    core = WorldModelCore.get(WMSpec.robotwin(ck, rc, deterministic=True), device)
    assert core.n_tokens - 1 == WARMUP_LEN and core.action_dim == ACTION_DIM, (core.n_tokens, core.action_dim)
    stores = {}
    out.mkdir(parents=True, exist_ok=True)
    draws = []
    for k, s in enumerate(starts):
        sp = str(s["split"])
        if sp not in stores:
            z = zarr.open(zarr.ZipStore(str(dd / sp / "cache.zarr.zip"), mode="r"), mode="r")
            stores[sp] = (z, z["meta/episode_ends"][:].astype(int))
        z, ends = stores[sp]
        i = int(s["index"])
        b = 0 if i == 0 else int(ends[i - 1])
        frames = np.ascontiguousarray(z[f"data/{OBS_KEY}"][b:b + WARMUP_LEN])
        acts = np.asarray(z["data/ee_actual_task"][b:b + WARMUP_LEN], np.float64)
        assert frames.shape == (WARMUP_LEN, 128, 128, 3) and acts.shape == (WARMUP_LEN, ACTION_DIM), (k, frames.shape, acts.shape)
        zh = core.encode(frames).detach().cpu().float()
        ah = torch.from_numpy(acts * core.a_scale + core.a_offset).float()
        name = f"draw{k:02d}.pt"
        torch.save({"z_hist": zh, "a_hist": ah, "a_raw": torch.from_numpy(acts)}, out / name)
        draws.append(dict({kk: v for kk, v in s.items()}, draw=k, window=name, start_id=int(s["start_id"])))
    manifest = {"kind": KIND, "domain": "yam_rope", "n": len(draws), "goal": "", "home_m": [], "wm_ckpt_sha256": _sha256(ck),
                "wm_ckpt": str(ck), "run_cfg": str(rc), "data_dir": str(dd), "warmup_len": WARMUP_LEN,
                "source": "rl.dice.yam_rope_wm_wrapper.bake_yam_bank", "draws": draws}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return out / "manifest.json"


__all__ = ["YamRopeWMWrapper", "bake_yam_bank", "WARMUP_LEN", "ACTION_DIM", "OBS_KEY", "DELTA_TASK"]
