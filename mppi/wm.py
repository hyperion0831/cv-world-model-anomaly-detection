"""The IWS latent world model as a planning environment: load, encode a real context window, roll out, decode.

These are the calls scripts/inference/teleoperate_keyboard.py makes (load_model, encoder_forward,
dynamics_forward, render_img_cm), batched over candidate action sequences. Load-time settings that matter:
  * n_frames = 10; the supplied diffusion.sampling_timesteps overrides are retained, while the
    CM model uses its configured dyn_infer_steps / dec_infer_steps (recorded in WM.settings);
  * parameters frozen; inference weights loaded strictly, unused validation metrics omitted;
  * every attention module pinned to the MATH kernel: upstream picks FLASH-only on X.0 GPUs (A100, H100,
    RTX 5090), and flash kernels reject the fp32 model ("No available kernel"). MATH also makes a run
    bit-reproducible for a given seed (the memory-efficient kernel drifts ~5e-4 in latent per rollout); its
    cost is memory (the full attention matrix), so use --chunk if a large candidate batch runs out.

Context actions use recorded obs/ee_pos transformed into world XY, [Lx, Ly, Rx, Ry], then normalised.
This supplied mapping does not apply the FK/clipping used by the keyboard runtime. Planned actions
are absolute normalised XY positions and execute only inside the world model.
"""
from __future__ import annotations

import pickle
import re
import sys
import types
from pathlib import Path, PurePosixPath

import h5py
import numpy as np
import torch
from torch.nn.attention import SDPBackend

from mppi.pose import crop_resize

CAMERA = "camera_1_color"       # the only camera the pusht checkpoint was trained on


class _PortableCheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "pathlib" and name == "PosixPath":
            return PurePosixPath
        return super().find_class(module, name)


_CHECKPOINT_PICKLE = types.ModuleType("portable_checkpoint_pickle")
_CHECKPOINT_PICKLE.Unpickler = _PortableCheckpointUnpickler


def world_xy(ee_pos: np.ndarray, base: np.ndarray) -> np.ndarray:
    """(4,) world-frame [Lx, Ly, Rx, Ry] from one frame's obs/ee_pos (14,) and obs/world_t_robot_base (2, 4, 4).
    Both arms go through the LEFT base pose: ee_pos[7:10] is the right EE in the left robot's frame."""
    b = base[0]
    left, right = b @ np.append(ee_pos[0:3], 1.0), b @ np.append(ee_pos[7:10], 1.0)
    return np.array([left[0], left[1], right[0], right[1]], dtype=np.float32)


class WM:
    def __init__(self, ckpt: str, device: str = "cuda:0", upstream_root: str | None = None):
        from omegaconf import OmegaConf

        upstream = Path(upstream_root).resolve() if upstream_root else Path(__file__).resolve().parents[1] / "interactive_world_sim"
        if upstream_root and not (upstream / "interactive_world_sim/algorithms").is_dir():
            raise FileNotFoundError(f"Not an IWS source checkout: {upstream}")
        if (upstream / "interactive_world_sim/algorithms").is_dir():
            sys.path.insert(0, str(upstream))
        from interactive_world_sim.algorithms.common.diffusion_helper import render_img_cm
        from interactive_world_sim.algorithms.latent_dynamics.latent_world_model import LatentWorldModel

        ckpt = Path(ckpt)
        OmegaConf.register_new_resolver("eval", lambda e: eval(e, {"np": np}), replace=True)
        OmegaConf.register_new_resolver("torch", lambda x: getattr(torch, x), replace=True)
        config_path = ckpt.parent.parent / ".hydra" / "config.yaml"
        config_text = config_path.read_text(encoding="utf-8")
        config_text = re.sub(r"(_target_:\s*)algorithms\.", r"\1interactive_world_sim.algorithms.", config_text)
        config_text = re.sub(r"(_target_:\s*)utils\.", r"\1interactive_world_sim.utils.", config_text)
        cfg = OmegaConf.create(config_text)
        cfg.n_frames = cfg.algorithm.n_frames = 10
        for d in (cfg.algorithm, cfg.algorithm.dynamics):
            if "diffusion" in d and "sampling_timesteps" in d.diffusion:
                d.diffusion.sampling_timesteps = 10
        cfg.algorithm.load_ae = None
        cfg.algorithm.metrics = []
        checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False, pickle_module=_CHECKPOINT_PICKLE)
        metric_prefixes = ("validation_fid_model.", "validation_lpips_model.", "validation_fvd_model.")
        inference_state = {k: v for k, v in checkpoint["state_dict"].items() if not k.startswith(metric_prefixes)}
        m = LatentWorldModel(cfg.algorithm)
        m.load_state_dict(inference_state, strict=True)
        m = m.eval().to(device=device, dtype=cfg.algorithm.get("dtype", torch.float32))
        del checkpoint, inference_state
        m.dynamics.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        for mod in m.modules():
            if hasattr(mod, "cuda_backends"):
                mod.cuda_backends = [SDPBackend.MATH]
        self.m, self.device = m, device
        self._render_img_cm = render_img_cm
        self.key, self.n_tokens, self.res = str(m.obs_keys[0]), int(m.n_tokens), int(cfg.dataset.resolution)
        self.settings = dict(n_frames=10, dyn_infer_steps=int(cfg.algorithm.dyn_infer_steps),
                             dec_infer_steps=int(cfg.algorithm.dec_infer_steps), attention_backend="MATH",
                             action_source="recorded_ee_pos_world_xy_without_fk_clipping")

    @torch.no_grad()
    def encode(self, rgb: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) float in [0, 1] -> (B, C, h, w) latents."""
        return self.m.encoder_forward(self.m.normalizer[self.key].normalize(rgb.to(self.device))).float()

    @torch.no_grad()
    def window(self, hdf5: str, end: int, T: int = 10):
        """The T real frames ending at `end` (inclusive) and the achieved action recorded with each of them:
        z_hist (T, C, h, w), a_hist (T, 4). Rollouts then predict frame end + 1 onwards."""
        if end < T - 1:
            raise ValueError(f"the context needs {T} frames: --frame must be >= {T - 1}")
        idx = range(end - T + 1, end + 1)
        with h5py.File(hdf5, "r") as f:
            raw = [f[f"obs/images/{CAMERA}"][i] for i in idx]
            xy = np.stack([world_xy(np.asarray(f["obs/ee_pos"][i], dtype=np.float64),
                                    np.asarray(f["obs/world_t_robot_base"][i], dtype=np.float64)) for i in idx])
        z = torch.cat([self.encode(torch.from_numpy(crop_resize(r).astype(np.float32) / 255.0).permute(2, 0, 1)[None])
                       for r in raw])
        return z, self.m.normalizer["action"].normalize(torch.from_numpy(xy).to(self.device)).float()

    @torch.no_grad()
    def rollout(self, z_hist: torch.Tensor, a_hist: torch.Tensor, acts: torch.Tensor, chunk: int = 0) -> torch.Tensor:
        """z_hist (T, C, h, w), a_hist (T, A), acts (N, H, A) -> the latent after the last of H steps, per
        candidate: (N, C, h, w). a_hist[i] is the action that drove INTO z_hist[i]."""
        n, ctx = len(acts), min(self.n_tokens, len(z_hist))
        out = []
        for i in range(0, n, chunk or n):
            a = acts[i:i + (chunk or n)].to(self.device, z_hist.dtype)
            z = z_hist[-ctx:][None].expand(len(a), -1, -1, -1, -1).contiguous()
            h = a_hist[-ctx:][None].expand(len(a), -1, -1).to(a.dtype).contiguous()
            out.append(self.m.dynamics_forward(z, torch.cat([h, a], 1))[:, -1])
        return torch.cat(out)

    @torch.no_grad()
    def decode_u8(self, z: torch.Tensor, chunk: int = 0) -> np.ndarray:
        """(B, C, h, w) latents -> (B, res, res, 3) uint8 RGB. The decoder is stochastic: every call draws new noise."""
        imgs = torch.cat([self._render_img_cm(self.m, z[i:i + (chunk or len(z))].to(self.device), self.res,
                                        self.m.normalizer, num_views=1).float().clamp(0, 1)
                          for i in range(0, len(z), chunk or len(z))])
        return np.ascontiguousarray(np.clip(imgs.cpu().numpy() * 255.0, 0, 255).astype(np.uint8).transpose(0, 2, 3, 1))
