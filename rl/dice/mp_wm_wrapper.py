"""mp-wm-v0: the move_pillbottle_pad world-model env for DICE-RL (put the pill bottle on the blue pad, left arm, fixed wrist).
Everything that is not the task is WMEnvBase's (rl/dice/wm_env.py); the same shape as rl/dice/yam_rope_wm_wrapper.py.
  world model  a stage-3 checkpoint loaded with the STAGE-2 config (horizon 10: 9 context frames + the target); head_camera, 128 px
  units        state / action = 4-d [x y z g] of the left arm (link6 xyz, world m; gripper 1 open) in the world model's action normaliser
               ([-1, 1] = the training range). _sanitise clips to [-1, 1]. Increments on x y z, the gripper absolute (delta_meta.json "mp").
  controller   env.specific.local_ctrl = {kind: mp_sim, env_sh, mp_code, [bank, gpu, log]}: the RoboTwin arm model
               (rl/dice/mp_local_ctrl.MpSimArm) between the command and the world model -- the REACHED pose is fed to the world model and
               reported as `state`. Absent / null / {kind: none} = no controller (command = reached).
  reward       reward_source "none" or "foundation" (the mp Robometer LoRA through rl/reward/tracker; its success head ends the episode);
               foundation_success must be "head"
  reset        a bank draw = 9 REAL RoboTwin frames + their act4 (bake_mp_bank below, from sim/move_pillbottle_pad/bake_bank.py's bank)"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from env.wm_core import WMSpec
from rl.dice.wm_env import WMEnvBase, abs_path

ACTION_DIM, WARMUP_LEN, DELTA_TASK, ENV_ID = 4, 9, "mp", "mp-wm-v0"


class MpWMWrapper(WMEnvBase):
    ACTION_DIM = ACTION_DIM
    DELTA_TASK = DELTA_TASK
    REWARD_SOURCES = ("none", "foundation")
    FOUNDATION_DECIDES_SUCCESS = True

    def __init__(self, wm_ckpt=None, run_cfg=None, start_bank=None, image_size: int = 128, episode_cap: int = 300, device: str = "cuda",
                 load_wm: bool = True, deterministic: bool = True, seed: int = 1000, render: bool = False, abs_action: bool = False,
                 reward_source: str = "none", foundation_reward=None, foundation_success: str = "head",
                 delta_action=None, local_ctrl=None, **kwargs):
        if kwargs:
            raise TypeError(f"MpWMWrapper: unknown kwargs {sorted(kwargs)}")
        if foundation_success != "head":
            raise ValueError(f"foundation_success={foundation_success!r}: only 'head'")
        if local_ctrl and str(dict(local_ctrl).get("kind", "none")).lower() in ("none", "", "null"):
            local_ctrl = None
        if local_ctrl and str(dict(local_ctrl).get("kind")).lower() != "mp_sim":
            raise ValueError(f"MpWMWrapper: local_ctrl kind {dict(local_ctrl).get('kind')!r}; known: mp_sim")
        if not (wm_ckpt and run_cfg):
            raise ValueError("MpWMWrapper needs wm_ckpt and run_cfg")
        self.wm_ckpt, self.run_cfg = abs_path(wm_ckpt), abs_path(run_cfg)
        self.deterministic = bool(deterministic); self._k = self._sid = 0; self._seed_base = 0
        super().__init__(image_size=image_size, episode_cap=episode_cap, device=device, seed=seed,
                         reward_source=reward_source, foundation_reward=foundation_reward, load_wm=load_wm, delta_action=delta_action,
                         local_ctrl=local_ctrl)
        if self.core is not None:
            cfg = self.core.cfg
            assert int(cfg.dataset.horizon) == WARMUP_LEN + 1, f"pass the STAGE-2 config (horizon 10), got {cfg.dataset.horizon}"
            assert self.core.action_dim == ACTION_DIM and self.core.resolution == self.image_size and self.core.n_tokens - 1 == WARMUP_LEN
            if not start_bank:
                raise ValueError("MpWMWrapper needs a start_bank (bake_mp_bank)")
            bank = self._load_bank(start_bank, self.wm_ckpt)
            if int(bank.z.shape[1]) != WARMUP_LEN or bank.domain != "mp":
                raise ValueError(f"start_bank {start_bank} is not an mp bank")
            if any("start_id" not in d for d in bank.draws):
                raise ValueError(f"start_bank {start_bank}: draws without start_id")

    @property
    def model(self):
        return None if self.core is None else self.core.model

    def pose_raw(self) -> np.ndarray:
        return (np.asarray(self._state, np.float64) - self.core.a_offset) / self.core.a_scale

    def wm_spec(self) -> WMSpec:
        return WMSpec.robotwin(self.wm_ckpt, self.run_cfg, self.deterministic)

    def _call_seed(self, kind: str) -> int:
        return self._seed_base + 2 * self._t + (1 if kind == "dream" else 0)

    def _sanitise(self, action) -> np.ndarray:
        return np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)

    def _ctrl_reset(self, idx: int, meta: dict) -> None:   # the mp arm model instead of rl.dice.local_ctrl.build
        if self._ctrl is None:
            from rl.dice.mp_local_ctrl import MpSimArm
            cfg = {k: v for k, v in dict(self._ctrl_cfg).items() if k != "kind"}
            self._ctrl = MpSimArm(scale=self.core.a_scale, offset=self.core.a_offset, **cfg)
        self._ctrl.reset(np.asarray(self._state, np.float64), dict(meta, reset_idx=int(idx)))

    def _after_reset(self, idx: int, meta: dict) -> None:
        self._k, self._sid = int(idx), int(meta["start_id"])
        self._seed_base = (self._wm_seed * 1_000_003 + self._sid * 1009) * 4096

    def _score(self, frame, frame_u8, z, a, cap_hit):
        return 0.0, False, {"t": self._t, "start_id": self._sid, "reset_idx": self._k, "success": False}


def bake_mp_bank(bank_dir, out, wm_ckpt, run_cfg, split=None, device: str = "cuda:0") -> Path:
    """An mp start bank from bc_starts_20261201/bank.npz + bank.json (9 real frames + act4 raw per start): the latents of the frames
    (encoded with the checkpoint), act4 normalised (a_hist) and raw (a_raw); split = 'train' / 'heldout' / None (all), in start order."""
    from env.start_bank import KIND, _sha256
    from env.wm_core import WorldModelCore
    out, ck, rc = abs_path(out), abs_path(wm_ckpt), abs_path(run_cfg)
    core = WorldModelCore.get(WMSpec.robotwin(ck, rc, deterministic=True), device)
    z = np.load(Path(bank_dir) / "bank.npz"); rows = json.load(open(Path(bank_dir) / "bank.json"))["starts"]
    out.mkdir(parents=True, exist_ok=True); draws = []
    for r in rows:
        if split and r["split"] != split:
            continue
        s = int(r["start"]); fr = np.ascontiguousarray(z["frames"][s]); acts = z["act"][s].astype(np.float64)
        zh = core.encode(fr).detach().cpu().float(); ah = torch.from_numpy(acts * core.a_scale + core.a_offset).float()
        name = f"draw{len(draws):02d}.pt"
        torch.save({"z_hist": zh, "a_hist": ah, "a_raw": torch.from_numpy(acts)}, out / name)
        draws.append(dict(r, draw=len(draws), window=name, start_id=s, name=f"{s:02d}", set=r["split"]))
    man = {"kind": KIND, "domain": "mp", "n": len(draws), "goal": "", "home_m": [], "wm_ckpt_sha256": _sha256(ck), "wm_ckpt": str(ck),
           "run_cfg": str(rc), "source": str(bank_dir), "warmup_len": WARMUP_LEN, "split": split, "draws": draws}
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return out / "manifest.json"


__all__ = ["ACTION_DIM", "WARMUP_LEN", "ENV_ID", "MpWMWrapper", "bake_mp_bank"]
