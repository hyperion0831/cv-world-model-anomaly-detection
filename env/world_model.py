"""Thin adapter around the pretrained IWS latent world model (the PushTWMEnv contract).

Inference has one canonical implementation: ``LatentWorldModel.dynamics_forward``, reached
through ``env/wm_core.py`` (CHANGED 2026-09-27: the loading with its PushT-specific overrides
-- n_frames 10, sampling_timesteps 10, strict=False -- moved there as ``WMSpec.pusht``, and the
native dynamics / render calls are ``wm_core.dynamics_call`` / ``render_call``, the same lines the
RL envs use). This module only adapts the RL-facing history/action contract to that native API
and prepends the current latent to its future-only output. Everything here is contract
translation -- no dynamics math is reimplemented, so upstream stays the single source of truth.

A gradient-capable hand-copy of ``dynamics_forward``'s inner loop used to live here for actor
training. It had zero callers, and it was never bit-equivalent to the native path
(``dynamics_forward`` writes the denoised window back into history, the copy did not), so it
was deleted rather than maintained. If a differentiable planner is ever needed, write it
against the native model.
"""

import torch
import torch.nn as nn

from env.wm_core import WMSpec, WorldModelCore, dynamics_call, render_call
from interactive_world_sim.algorithms.latent_dynamics.latent_world_model import (
    LatentWorldModel,
)
from interactive_world_sim.utils.normalizer import LinearNormalizer


class DifferentiableDynamics(nn.Module):
    """Adapt the native world model to RL rollout inputs.

    All WM parameters are frozen; inference delegates to
    :meth:`LatentWorldModel.dynamics_forward`.
    """

    def __init__(self, ckpt_path: str, device: str = "cuda:0"):
        super().__init__()
        # CHANGED (2026-09-27): one loaded model per (checkpoint, device) in the process
        self.core = WorldModelCore.get(WMSpec.pusht(ckpt_path), device)
        self.wm: LatentWorldModel = self.core.model
        self._device = device
        self.normalizer: LinearNormalizer = self.wm.normalizer

    # ── encode ───────────────────────────────────────────────────────
    @torch.no_grad()
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Encode preprocessed image(s) to latent.

        image: (B, 3, H, W) float32 in [0, 1], NOT yet normalizer'd.
        Returns z: (B, C, H_lat, W_lat) float32.
        """
        return self.core.encode_chw(image)                           # CHANGED (2026-09-27): the shared call

    # ── native inference adapter ─────────────────────────────────────
    def _prepare_native_rollout_inputs(
        self,
        z_init: torch.Tensor,
        actions: torch.Tensor,
        hist_context: int,
        action_history: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the two tensors expected by ``wm.dynamics_forward``.

        Native Yixuan API:

        * ``z_history``: ``(B, T_hist, C, H, W)``
        * ``all_actions``: ``(B, T_hist + T_future, A)``

        The RL API keeps future actions separate from optional warmup actions,
        so this is the only place where those sequences are joined.
        """
        if z_init.dim() != 5 or z_init.shape[1] < 1:
            raise ValueError(
                f"z_init must be (B, T_hist, C, H, W); got "
                f"{tuple(z_init.shape)}."
            )
        if actions.dim() != 3:
            raise ValueError(
                f"actions must be (B, T_future, A); got {tuple(actions.shape)}."
            )
        if actions.shape[0] != z_init.shape[0]:
            raise ValueError(
                f"actions batch ({actions.shape[0]}) != "
                f"z_init batch ({z_init.shape[0]})."
            )
        if hist_context < 1:
            raise ValueError(f"hist_context must be >= 1; got {hist_context}.")

        # The native model performs its own sliding-window selection using
        # n_tokens.  Trimming here only prevents carrying unusable older
        # context through the adapter.
        context = min(int(hist_context), int(self.wm.n_tokens), z_init.shape[1])
        z_history = z_init[:, -context:].to(self._device)

        if action_history is None:
            if z_init.shape[1] != 1:
                raise ValueError(
                    "action_history=None is only valid for a single-frame "
                    f"z_init; got T_hist={z_init.shape[1]}."
                )
            history_actions = torch.zeros(
                z_init.shape[0],
                1,
                actions.shape[2],
                device=z_history.device,
                dtype=actions.dtype,
            )
        else:
            if action_history.dim() != 3:
                raise ValueError(
                    "action_history must be (B, T_hist, A); got "
                    f"{tuple(action_history.shape)}."
                )
            if action_history.shape[:2] != z_init.shape[:2]:
                raise ValueError(
                    "action_history (B, T_hist) must match z_init; got "
                    f"{tuple(action_history.shape[:2])} vs "
                    f"{tuple(z_init.shape[:2])}."
                )
            if action_history.shape[2] != actions.shape[2]:
                raise ValueError(
                    f"action dims differ: history A={action_history.shape[2]}, "
                    f"future A={actions.shape[2]}."
                )
            history_actions = action_history[:, -context:]

        # Device/dtype alignment mirrors the native inference scripts, which
        # move both inputs to the model device before dynamics_forward.
        actions = actions.to(device=z_history.device, dtype=z_history.dtype)
        history_actions = history_actions.to(
            device=z_history.device, dtype=z_history.dtype
        )
        all_actions = torch.cat([history_actions, actions], dim=1)
        return z_history, all_actions

    @torch.no_grad()
    def inference_rollout(
        self,
        z_init: torch.Tensor,
        actions: torch.Tensor,
        hist_context: int = 10,
        action_history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the exact native Yixuan inference implementation.

        ``LatentWorldModel.dynamics_forward`` returns only predicted future
        frames.  The RL/env contract additionally returns the current frame at
        index 0, hence the single concatenation after the native call.
        """
        z_history, all_actions = self._prepare_native_rollout_inputs(
            z_init, actions, hist_context, action_history
        )
        z_future = dynamics_call(self.wm, z_history, all_actions)   # CHANGED (2026-09-27): the shared call
        return torch.cat([z_history[:, -1:], z_future], dim=1)

    # ── decode (for evaluation / video) ──────────────────────────────
    @torch.no_grad()
    def decode(self, z: torch.Tensor, resolution: int = 128) -> torch.Tensor:
        """Decode latent to image.  z: (B, C, H, W) → (B, 3, res, res) in [0,1]."""
        return render_call(self.wm, z, resolution)                   # CHANGED (2026-09-27): the shared call
