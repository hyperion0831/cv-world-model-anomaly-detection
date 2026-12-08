"""Sim-schema warmup / action helpers for the closed-loop runner.

Counterpart of env/expert_action.py + PushTWMEnv.load_initial_with_warmup
(REAL-schema only: flat (14,) ee_pos + world_t_robot_base + camera_1_color
480x640). The sim hdf5 (data/mujoco/pusht) stores obs/ee_pos (T,2,4,4)
WORLD-frame EE mats and obs/images/top_pov already at the training 128x128
— this module reads those directly.

Load-bearing invariant: the sim-trained WM's training action[i] is the
ACHIEVED EE world XY at frame i — SimAlohaDataset
(sim_aloha_dataset.py:96-100) rebuilds it as
    concat(ee_pos[i, 0, :2, 3], ee_pos[i, 1, :2, 3])   # [Lx, Ly, Rx, Ry]
and IGNORES the recorded `action` dataset (PID targets the WM never saw).
The recorded `action` dataset is not read anywhere in the closed-loop stack.
"""

from __future__ import annotations

import h5py
import numpy as np
import torch


def sim_achieved_action_raw(f: h5py.File, t: int) -> np.ndarray:
    """(4,) float32 [Lx,Ly,Rx,Ry] world meters — the WM training action."""
    ee = f["obs/ee_pos"][t]  # (2, 4, 4) world-frame EE mats, arm0=left
    return np.concatenate([ee[0, :2, 3], ee[1, :2, 3]]).astype(np.float32)


def load_sim_warmup(
    env,
    hdf5_path: str,
    end_frame: int,
    window_size: int = 10,
    stride: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (z_history, action_history_norm) from strided frames
    [end - (w-1)*stride .. end : stride].

    Frames are the stored 128x128 uint8 top_pov — already the exact
    training preprocessing, so no crop/resize here on purpose. stride
    should match the WM's training-time frame stride (5 for the s5 /
    10Hz-equivalent ckpt).

    Returns:
        z_history:       (window_size, C, H_lat, W_lat) on env.device
        action_history:  (window_size, action_dim) normalized, on env.device
    """
    t0 = end_frame - (window_size - 1) * stride
    if t0 < 0:
        raise ValueError(
            f"end_frame={end_frame} needs {(window_size - 1) * stride} frames "
            f"of strided history; use end_frame >= {(window_size - 1) * stride}"
        )
    zs: list[torch.Tensor] = []
    acts: list[np.ndarray] = []
    with h5py.File(hdf5_path, "r") as f:
        n = f["obs/images/top_pov"].shape[0]
        if end_frame >= n:
            raise ValueError(f"end_frame={end_frame} >= episode length {n}")
        for i in range(t0, end_frame + 1, stride):
            frame = f["obs/images/top_pov"][i]  # (128,128,3) uint8
            rgb = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
            with torch.no_grad():
                zs.append(env.encode(rgb))
            acts.append(sim_achieved_action_raw(f, i))
    z_history = torch.stack(zs, dim=0)
    raw = torch.from_numpy(np.stack(acts, axis=0))  # (w, 4) raw meters
    action_history = (
        env._wm.normalizer["action"]  # noqa: SLF001 
        .normalize(raw)
        .to(device=env.device, dtype=torch.float32)
    )
    return z_history, action_history
