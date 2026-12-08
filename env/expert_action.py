"""Expert action extraction from episode HDF5. Ported from yiru
(SHA 90d6f025d43e8acc86497424f5c5831b2207b912).

Uses the 4mm closed-form approximation:

    raw_action[0:2] = (world_t_robot_base[0] @ [ee_pos[0:3], 1])[:2]
    raw_action[2:4] = (world_t_robot_base[0] @ [ee_pos[7:10], 1])[:2]

Both arms go through the LEFT robot's pose because ``obs/ee_pos[7:10]``
is the right EE expressed in the left robot's frame, not its own. Skips
the workspace clip in ``joint_pos_to_action_primitive``; residual error
~2-4mm world-frame, ~0.018 normalized.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import h5py
import numpy as np
import torch

if TYPE_CHECKING:
    from env.pusht_wm_env import PushTWMEnv


def ee_pos_to_world_xy(
    ee_pos: np.ndarray,
    world_t_robot_base: np.ndarray,
) -> np.ndarray:
    """4D world-frame action (left_xy, right_xy) from ee_pos. Both arms use
    the LEFT robot's frame (index 0); see module docstring."""
    base = world_t_robot_base[0]  # (4, 4)
    left_local = np.concatenate([ee_pos[0:3], [1.0]])
    right_local = np.concatenate([ee_pos[7:10], [1.0]])
    left_world = base @ left_local   # (4,)
    right_world = base @ right_local  # (4,)
    return np.array(
        [left_world[0], left_world[1], right_world[0], right_world[1]],
        dtype=np.float32,
    )


def expert_action_from_episode(
    env: "PushTWMEnv",
    episode_path: str,
    t: int,
) -> np.ndarray:
    """Expert normalized action at step t from an episode HDF5.

    Returns (4,) float32, roughly [-1, 1] (small overshoot possible;
    see module docstring).
    """
    with h5py.File(episode_path, "r") as f:
        ee_pos = np.asarray(f["obs/ee_pos"][t], dtype=np.float64)
        base = np.asarray(f["obs/world_t_robot_base"][t], dtype=np.float64)

    raw_world_xy = ee_pos_to_world_xy(ee_pos, base)  # (4,) float32 meters

    # env._wm is the thin native-WM adapter; it exposes the checkpoint normalizer.
    normalizer = env._wm.normalizer["action"]
    raw_t = torch.from_numpy(raw_world_xy).to(env.device).float()
    normalized_t = normalizer.normalize(raw_t)
    return normalized_t.detach().cpu().numpy().astype(np.float32)
