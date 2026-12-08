"""The ONE inference implementation of the IWS latent world model on the RL side (2026-09-27).

=== REFERENCE ===
  interactive_world_sim/algorithms/latent_dynamics/latent_world_model.py   LatentWorldModel: encoder_forward,
                                                                           dynamics_forward (slides over the last
                                                                           n_tokens frames, :288), normalizer
  interactive_world_sim/algorithms/common/diffusion_helper.py:67           render_img_cm (decoder sampler)

WHY
  Until 2026-09-27 the RL code held three copies of "load the checkpoint, encode, dynamics_forward, render":
  env/world_model.py (PushT, via env/pusht_wm_env.py), rl/dice/robotwin_wm_wrapper.py (RoboTwin) and
  collect/teleop_ee8_wm.py DreamModel (the RoboTwin collector). The native calls were identical; the copies
  differed only in WHAT THEY OVERRIDE AT LOAD TIME, how long a context they pass, whether they seed the
  torch RNG per call, and the output format. Those four things are now explicit:

    WMSpec            what to load and which cfg keys to override (per world model, see the two factories)
    WorldModelCore    encode / dynamics / dream / decode (+ batched versions), one instance per (spec, device)
                      in the process (the RoboTwin envs always shared one model; the PushT envs now do too)
    seed=...          None = leave the global torch RNG alone (PushT); int = torch.manual_seed before the
                      call (RoboTwin: bit-reproducible given the seed, with deterministic_attention)
    decode -> float   (3,H,W) in [0,1], exactly render_img_cm's clamped output; every consumer converts
                      to uint8 ITSELF, because the two domains round differently (the PushT observation
                      rounds, the PushT CV pose and RoboTwin truncate -- up to 1 grey level apart)

LOAD-TIME OVERRIDES ARE LOAD-BEARING (do not "unify" them)
  PushT  (WMSpec.pusht, = env/world_model.py of 2026-07..09): n_frames = 10 (the REAL PushT checkpoint's cfg
         says dataset.horizon = 1, so without this the model attends over ONE frame), sampling_timesteps = 10
         for both diffusion blocks (the cfgs say 50), load_ae = None, strict = False.
  RoboTwin (WMSpec.robotwin, = rl/dice/robotwin_wm_wrapper.py _load_wm of 2026-09-15..27): the STAGE-2 run
         config as it is (horizon 10, sampling_timesteps 50), load_ae = None, strict load, and every SDPA
         module pinned to the MATH backend when deterministic (bit-exact given the seed).
  The two models therefore run with different sampler settings; that was true before this module and
  changing it is an experiment, not a refactor. The same holds for freeze_params (WMSpec): PushT froze its
  parameters, RoboTwin did not, and the choice changes the dynamics' CUDA kernels by ~1e-4.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def _register_resolvers() -> None:
    from omegaconf import OmegaConf
    # the RoboTwin cfgs use ${eval:...} with np in scope; the PushT cfgs use plain ${eval:...} -- one superset
    OmegaConf.register_new_resolver("eval", lambda e: eval(e, {"np": np}), replace=True)
    OmegaConf.register_new_resolver("torch", lambda x: getattr(torch, x), replace=True)


@dataclass(frozen=True)
class WMSpec:
    """What to load. Hashable: the process-wide cache is keyed by (spec, device)."""

    ckpt: str                                  # absolute path
    cfg_path: str                              # absolute path of the run's hydra config.yaml
    n_frames: int | None = None                # override cfg.n_frames / cfg.algorithm.n_frames
    sampling_timesteps: int | None = None      # override both diffusion blocks' sampling_timesteps
    deterministic_attention: bool = False      # pin SDPA to the MATH backend (RoboTwin)
    strict: bool = True                        # Lightning load_from_checkpoint(strict=...)
    # requires_grad_(False) on every parameter. NUMERICS, not just bookkeeping: with frozen parameters the
    # dynamics picks different CUDA kernels (measured 2026-09-27: 1.3e-4 max latent difference on the RoboTwin
    # model, decode unaffected, each setting bit-reproducible with itself). PushT always froze (env/world_model.py),
    # RoboTwin never did; each domain keeps its own so the refactor stays bit-identical to its former env.
    freeze_params: bool = True

    @classmethod
    def pusht(cls, ckpt: str | Path) -> "WMSpec":
        """env/world_model.DifferentiableDynamics's loading, verbatim: cfg two levels above the ckpt,
        n_frames 10, sampling_timesteps 10, strict=False, parameters frozen."""
        ck = _abs(ckpt)
        return cls(ckpt=str(ck), cfg_path=str(ck.parent.parent / ".hydra" / "config.yaml"),
                   n_frames=10, sampling_timesteps=10, deterministic_attention=False, strict=False,
                   freeze_params=True)

    @classmethod
    def robotwin(cls, ckpt: str | Path, run_cfg: str | Path, deterministic: bool = True) -> "WMSpec":
        """rl/dice/robotwin_wm_wrapper._load_wm's loading, verbatim: the STAGE-2 run config (config.yaml,
        else .hydra/config.yaml, or a .yaml path), no overrides, MATH attention when deterministic, parameters
        NOT frozen (see freeze_params)."""
        ck, rc = _abs(ckpt), _abs(run_cfg)
        cfg_path = rc if rc.suffix == ".yaml" else rc / "config.yaml"
        if not cfg_path.exists():
            cfg_path = rc / ".hydra" / "config.yaml"
        return cls(ckpt=str(ck), cfg_path=str(cfg_path), deterministic_attention=bool(deterministic), strict=True,
                   freeze_params=False)


def dynamics_call(model, z_hist: torch.Tensor, all_actions: torch.Tensor) -> torch.Tensor:
    """THE native dynamics call: z_hist (B,T,C,h,w), all_actions (B,T+k,A) -> (B,k,C,h,w).
    Every dream in the repo goes through this line (env/world_model.py's adapter included)."""
    return model.dynamics_forward(z_hist, all_actions)


def render_call(model, z: torch.Tensor, resolution: int) -> torch.Tensor:
    """THE native decode: z (B,C,h,w) -> (B,3,res,res) float in [0,1] (render_img_cm clamps)."""
    from interactive_world_sim.algorithms.common.diffusion_helper import render_img_cm
    return render_img_cm(model, z, resolution, model.normalizer, num_views=1).float().clamp(0.0, 1.0)


def combine_seeds(seeds) -> int:
    """One torch seed for a batched call from its members' per-call seeds (the 2026-09-18 RoboTwin
    batcher's formula). Per-sample noise differs from the batch-1 path, its distribution does not."""
    seeds = [int(s) for s in seeds]
    return (min(seeds) * 31 + len(seeds)) % (2 ** 62)


class WorldModelCore:
    """One loaded LatentWorldModel behind encode / dynamics / dream / decode. Get it through
    ``WorldModelCore.get(spec, device)``; direct construction loads a second copy."""

    _CACHE: dict = {}

    @classmethod
    def get(cls, spec: WMSpec, device: str) -> "WorldModelCore":
        key = (spec, str(device))
        if key not in cls._CACHE:
            cls._CACHE[key] = cls(spec, device)
        return cls._CACHE[key]

    @classmethod
    def clear_cache(cls) -> None:          # tests
        cls._CACHE.clear()

    def __init__(self, spec: WMSpec, device: str) -> None:
        from omegaconf import OmegaConf
        from interactive_world_sim.algorithms.latent_dynamics.latent_world_model import LatentWorldModel
        _register_resolvers()
        self.spec, self.device = spec, str(device)
        cfg = OmegaConf.load(spec.cfg_path)
        if spec.n_frames is not None:
            cfg.n_frames = int(spec.n_frames)
            cfg.algorithm.n_frames = int(spec.n_frames)
        if spec.sampling_timesteps is not None:
            if "diffusion" in cfg.algorithm and "sampling_timesteps" in cfg.algorithm.diffusion:
                cfg.algorithm.diffusion.sampling_timesteps = int(spec.sampling_timesteps)
            if "diffusion" in cfg.algorithm.dynamics and "sampling_timesteps" in cfg.algorithm.dynamics.diffusion:
                cfg.algorithm.dynamics.diffusion.sampling_timesteps = int(spec.sampling_timesteps)
        cfg.algorithm.load_ae = None
        self.cfg = cfg
        # Lightning moves the model to the checkpoint's map_location; .to(device) is a no-op guard
        self.model = LatentWorldModel.load_from_checkpoint(
            spec.ckpt, cfg=cfg.algorithm, map_location=self.device, strict=spec.strict, weights_only=False,
        ).eval().to(self.device)
        self.model.dynamics.eval()
        if spec.freeze_params:
            for p in self.model.parameters():
                p.requires_grad_(False)
        if spec.deterministic_attention:
            from torch.nn.attention import SDPBackend
            for mod in self.model.modules():
                if hasattr(mod, "cuda_backends"):
                    mod.cuda_backends = [SDPBackend.MATH]
        self.obs_key = str(self.model.obs_keys[0])
        self.action_dim = int(cfg.algorithm.action_dim)
        self.n_tokens = int(self.model.n_tokens)
        self.resolution = int(cfg.dataset.resolution)
        pd = self.model.normalizer["action"].params_dict
        self.a_scale = pd["scale"].detach().cpu().numpy().astype(np.float64)      # normalize(x) = x*scale + offset
        self.a_offset = pd["offset"].detach().cpu().numpy().astype(np.float64)
        st = pd["input_stats"]
        self.a_min = st["min"].detach().cpu().numpy().astype(np.float64)          # the training range, raw units
        self.a_max = st["max"].detach().cpu().numpy().astype(np.float64)
        log.info(f"[wm_core] loaded {Path(spec.ckpt).name} on {self.device}: n_tokens {self.n_tokens}, "
                 f"action_dim {self.action_dim}, res {self.resolution}, obs {self.obs_key}, "
                 f"overrides n_frames={spec.n_frames} sampling_timesteps={spec.sampling_timesteps} "
                 f"math_attention={spec.deterministic_attention}")

    # -- encode --------------------------------------------------------------------------
    @torch.no_grad()
    def encode_chw(self, x: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) float in [0,1], NOT yet normalised -> (B,C,h,w) float32."""
        x = self.model.normalizer[self.obs_key].normalize(x).to(self.device)
        return self.model.encoder_forward(x).float()

    @torch.no_grad()
    def encode(self, frames_u8: np.ndarray) -> torch.Tensor:
        """(T,H,W,3) uint8 RGB -> (T,C,h,w) float32 (the RoboTwin envs' and collectors' conversion)."""
        x = torch.from_numpy(np.ascontiguousarray(frames_u8)).float().permute(0, 3, 1, 2).to(self.device) / 255.0
        return self.encode_chw(x)

    # -- dynamics ------------------------------------------------------------------------
    @torch.no_grad()
    def dynamics(self, z_hist: torch.Tensor, all_actions: torch.Tensor, *, seed: int | None = None) -> torch.Tensor:
        """Batched native call on the last n_tokens frames: z_hist (B,T,C,h,w), all_actions (B,T+k,A) with the
        history actions co-located with the frames and the k future actions last -> (B,k,C,h,w)."""
        T = z_hist.shape[1]
        ctx = min(self.n_tokens, T)
        z = z_hist[:, -ctx:].to(self.device)
        a = torch.cat([all_actions[:, T - ctx:T], all_actions[:, T:]], dim=1).to(device=z.device, dtype=z.dtype)
        if seed is not None:
            torch.manual_seed(int(seed))
        return dynamics_call(self.model, z, a)

    @torch.no_grad()
    def dream(self, z_hist: torch.Tensor, a_hist: torch.Tensor, a_new: torch.Tensor, *,
              seed: int | None = None) -> torch.Tensor:
        """One env's step: z_hist (T,C,h,w), a_hist (T,A) NORMALISED, a_new (A,) -> the next latent (C,h,w)."""
        a_all = torch.cat([a_hist, a_new.reshape(1, -1).to(a_hist.device, a_hist.dtype)], 0)
        return self.dynamics(z_hist[None], a_all[None], seed=seed)[0, -1]

    @torch.no_grad()
    def dream_batch(self, zs: list, ahs: list, ans: list, *, seeds=None) -> list:
        """The same step for n envs as ONE call (rl/dice/wm_batch.py runner). seeds: None or one per member."""
        z = torch.stack(list(zs))
        a = torch.stack([torch.cat([ah, an.reshape(1, -1).to(ah.device, ah.dtype)], 0) for ah, an in zip(ahs, ans)])
        seed = None if seeds is None else combine_seeds(seeds)
        return list(self.dynamics(z, a, seed=seed)[:, -1])

    # -- decode --------------------------------------------------------------------------
    @torch.no_grad()
    def decode_batch_t(self, z: torch.Tensor, *, seed: int | None = None, resolution: int | None = None) -> torch.Tensor:
        """(B,C,h,w) -> (B,3,res,res) float in [0,1]."""
        if seed is not None:
            torch.manual_seed(int(seed))
        return render_call(self.model, z.to(self.device), int(resolution or self.resolution))

    @torch.no_grad()
    def decode(self, z: torch.Tensor, *, seed: int | None = None) -> torch.Tensor:
        """(C,h,w) -> (3,res,res) float in [0,1]. ONE decoder sample; the decoder is stochastic."""
        return self.decode_batch_t(z[None], seed=seed)[0]

    @torch.no_grad()
    def decode_batch(self, zs: list, *, seeds=None) -> list:
        seed = None if seeds is None else combine_seeds(seeds)
        return list(self.decode_batch_t(torch.stack(list(zs)), seed=seed))


__all__ = ["WMSpec", "WorldModelCore", "dynamics_call", "render_call", "combine_seeds"]
