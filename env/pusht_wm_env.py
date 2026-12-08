"""PushTWMEnv — atomic operations on the IWS world model + CV state estimator.

Wraps the native LatentWorldModel through a thin DifferentiableDynamics adapter,
plus CVLabeler (CV pose estimator), behind one interface for RL
code.

Design rules:
  * Every public method accepts both batched ``(B, ...)`` and unbatched
    ``(...)`` input; output batching matches input.
  * WM lives on GPU, CV labeler is CPU-only; `estimate_state` hides the
    conversion.
  * HDF5 loading *hardcodes* ``obs_key='camera_1_color'`` (PUSHT_CAMERA_KEY) —
    the only camera the IWS PushT checkpoint was trained on (see
    ``outputs/pusht_real/.hydra/config.yaml:71-72``; commit ``fd875ef`` fixed it
    against the camera-1 model's config, which had the same key; CHANGED 2026-11-12:
    that model is deleted, our real model's processed data renames its camera to it).
    Not exposed as a parameter on purpose — that's what caused the bug before.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import torch

from env.cv_labeler import CVLabeler
from env.world_model import DifferentiableDynamics

DEFAULT_RES = 128
DEFAULT_DIAGONAL = float(np.sqrt(DEFAULT_RES ** 2 + DEFAULT_RES ** 2))  # ≈ 181.02

# Only camera the IWS PushT WM was trained on. Hardcoded to prevent a
# regression of the pre-fix camera bug — don't make this configurable.
PUSHT_CAMERA_KEY = "camera_1_color"

# Cap on rollout() horizon. LatentWorldModel.dynamics_forward slides a 10-frame
# window internally, so H up to 50 works natively; ValueError beyond that
# because (a) drift is only validated to H=50 and (b) an accidental H=10000
# should not silently spawn a multi-hour run.
MAX_HORIZON = 50


def _is_batched_latent(z: torch.Tensor) -> bool:
    """Latent shape is (C, H, W) unbatched or (B, C, H, W) batched."""
    return z.dim() == 4


def _is_batched_rgb(rgb: torch.Tensor | np.ndarray) -> bool:
    """RGB shape is (3, H, W) unbatched or (B, 3, H, W) batched (torch convention)."""
    return rgb.ndim == 4


def _preprocess_rgb_uint8(raw: np.ndarray, resolution: int = DEFAULT_RES) -> np.ndarray:
    """Center-crop to square, resize to ``resolution``, return float [0, 1] CHW."""
    h, w = raw.shape[:2]
    s = min(h, w)
    cropped = raw[(h - s) // 2 : (h - s) // 2 + s, (w - s) // 2 : (w - s) // 2 + s]
    resized = cv2.resize(cropped, (resolution, resolution), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


class PushTWMEnv:
    """Atomic operations on the IWS PushT WM + CV state estimator.

    Args:
        device: torch device for WM tensors; CV labeler stays on CPU.
        resolution: decoded RGB resolution; 128 is what the checkpoint
            was trained at.
        cv_preset: ``"REAL"`` matches the pink T-block under top-down
            ALOHA lighting — the only preset validated for this WM.
        cv_n_workers: ``0`` (default) is sequential, bit-exact with the
            old per-image loop. Spawn-pool only pays off around
            ``n_sample >= 16``.
    """

    def __init__(
        self,
        wm_ckpt_path: str,
        device: str = "cuda:0",
        resolution: int = DEFAULT_RES,
        cv_preset: str = "REAL",
        cv_n_workers: int = 0,
    ) -> None:
        self.wm_ckpt_path = wm_ckpt_path
        self.device = device
        self.resolution = resolution
        self.image_diagonal = float(np.sqrt(resolution ** 2 + resolution ** 2))
        self._wm = DifferentiableDynamics(wm_ckpt_path, device=device)
        self._labeler = CVLabeler(preset=cv_preset, resolution=resolution)
        self.cv_n_workers = int(cv_n_workers)
        # Fixed by the WM checkpoint; cached to avoid digging into hydra config.
        self.action_dim = 4
        # When set (via set_warmup), rollout() uses this window as
        # dynamics context instead of a single frame — eliminates the OOD
        # 1..9-frame ramp at rollout start. None preserves legacy behavior.
        self._warmup: tuple[torch.Tensor, torch.Tensor] | None = None

    # ── lifecycle ─────────────────────────────────────────────────────

    def close(self) -> None:
        """Tear down the CV labeler's spawn pool. Idempotent. Call from a
        finally block — don't rely on the unreliable __del__ shutdown path."""
        labeler = getattr(self, "_labeler", None)
        if labeler is not None:
            labeler.close()

    def __del__(self) -> None:
        # Fallback for callers that forget close(); must not raise.
        try:
            self.close()
        except Exception:
            pass

    # ── encode / decode ───────────────────────────────────────────────

    def encode(self, rgb: torch.Tensor) -> torch.Tensor:
        """Encode RGB (float [0,1] or uint8, auto-converted) to latent,
        L2-normalized to total norm ≈ ``resolution`` (128 → 32)."""
        was_batched = _is_batched_rgb(rgb)
        if not was_batched:
            rgb = rgb.unsqueeze(0)
        if rgb.dtype == torch.uint8:
            rgb = rgb.float() / 255.0
        rgb = rgb.to(self.device)
        z = self._wm.encode(rgb)
        return z if was_batched else z[0]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent back to RGB, float in [0, 1]."""
        was_batched = _is_batched_latent(z)
        if not was_batched:
            z = z.unsqueeze(0)
        z = z.to(self.device)
        rgb = self._wm.decode(z, resolution=self.resolution)
        rgb = rgb.clamp(0.0, 1.0).float()
        return rgb if was_batched else rgb[0]

    # ── dynamics ─────────────────────────────────────────────────────

    @staticmethod
    def _batch_rollout_inputs(
        z0: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Validate public env shapes and add a batch dimension if needed."""
        if z0.dim() == 3:
            if actions.dim() != 2:
                raise ValueError(
                    "unbatched z0 (C,H,W) requires actions (T,A); got "
                    f"{tuple(actions.shape)}."
                )
            return z0.unsqueeze(0), actions.unsqueeze(0), False
        if z0.dim() == 4:
            if actions.dim() != 3:
                raise ValueError(
                    "batched z0 (B,C,H,W) requires actions (B,T,A); got "
                    f"{tuple(actions.shape)}."
                )
            if z0.shape[0] != actions.shape[0]:
                raise ValueError(
                    f"batch mismatch: z0 B={z0.shape[0]}, "
                    f"actions B={actions.shape[0]}."
                )
            return z0, actions, True
        raise ValueError(
            f"z0 must be (C,H,W) or (B,C,H,W); got {tuple(z0.shape)}."
        )

    @staticmethod
    def _validate_rollout_horizon(actions: torch.Tensor, caller: str) -> None:
        horizon = actions.shape[-2]
        if horizon > MAX_HORIZON:
            raise ValueError(
                f"{caller} supports H up to {MAX_HORIZON}; got H={horizon}. "
                "The IWS WM's internal sliding window would still produce an "
                f"output, but drift past H={MAX_HORIZON} has not been quantified."
            )

    def rollout(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Multi-step batched rollout through the WM dynamics.

        Returns latents ``(B, H+1, ...)`` (or unbatched); index 0 is the
        current context frame (z0, or the installed warmup's last frame).

        H > 10 is supported natively via a sliding 10-frame attention
        window; H > MAX_HORIZON raises ValueError (see the constant above).
        """
        z0, actions, was_batched = self._batch_rollout_inputs(z0, actions)
        self._validate_rollout_horizon(actions, "PushTWMEnv.rollout")
        z0 = z0.to(self.device)
        actions = actions.to(self.device)

        # Warmup path: ignore z0's content, use the warmup history as
        # dynamics context (eliminates the OOD 1..9-frame ramp). z0's batch
        # shape still sizes the output. Caller must keep self._warmup's last
        # frame aligned with what would have been z0.
        if self._warmup is not None:
            z_history, action_history = self._warmup  # (T_warm, C, H, W), (T_warm, A)
            batch_size = z0.shape[0]
            z_hist_b = (
                z_history.unsqueeze(0)
                .expand(batch_size, -1, -1, -1, -1)
                .contiguous()
            )  # (B, T_warm, C, H, W)
            a_hist_b = (
                action_history.unsqueeze(0)
                .expand(batch_size, -1, -1)
                .contiguous()
            )  # (B, T_warm, A)
            traj = self._wm.inference_rollout(
                z_hist_b,
                actions,
                action_history=a_hist_b,
            )  # (B, H+1, C, H_lat, W_lat)
            return traj if was_batched else traj[0]

        z_init = z0.unsqueeze(1)  # (B, 1, C, H_lat, W_lat)
        traj = self._wm.inference_rollout(
            z_init,
            actions,
        )  # (B, H+1, C, H_lat, W_lat)
        return traj if was_batched else traj[0]

    # ── state estimation ─────────────────────────────────────────────

    def estimate_state(self, rgb: torch.Tensor | np.ndarray) -> dict[str, Any]:
        """Run the CV labeler on each frame.

        Args:
            rgb: ``(3, H, W)`` or ``(B, 3, H, W)`` torch tensor in [0, 1],
                OR ``(H, W, 3)`` / ``(B, H, W, 3)`` uint8 numpy.

        Returns:
            A dict whose every entry is a 1-d tensor of length ``B`` (or a
            scalar tensor if input was unbatched). Keys:

              ``'cx', 'cy'``        — pose centre, pixels
              ``'sin_theta'``       — sin of detected angle
              ``'cos_theta'``       — cos of detected angle
              ``'theta_deg'``       — angle in degrees (-180, 180]
              ``'success'``         — bool tensor
              ``'contour_area'``    — float (NaN where success is False)
              ``'icp_residual'``    — float (NaN where success is False)
        """
        # Normalise to a (B, H, W, 3) uint8 numpy block.
        was_batched: bool
        if isinstance(rgb, torch.Tensor):
            was_batched = _is_batched_rgb(rgb)
            arr = rgb.detach().cpu().float().numpy()
            if not was_batched:
                arr = arr[None]  # (1, 3, H, W)
            arr = arr.transpose(0, 2, 3, 1)  # (B, H, W, 3)
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.asarray(rgb)
            if arr.ndim == 3:
                was_batched = False
                arr = arr[None]
            else:
                was_batched = True
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)

        N = arr.shape[0]
        # n_workers=0 (default): sequential, bit-exact with the old per-image
        # loop. n_workers>=1: spawn pool (see CVLabeler.label_batch).
        images = [arr[i] for i in range(N)]
        results = self._labeler.label_batch(images, n_workers=self.cv_n_workers)

        keys = ("cx", "cy", "sin_theta", "cos_theta", "theta_deg",
                "contour_area", "icp_residual")
        out: dict[str, Any] = {}
        for k in keys:
            vals = [r[k] if r["success"] else float("nan") for r in results]
            out[k] = torch.tensor(vals, dtype=torch.float32)
        out["success"] = torch.tensor(
            [r["success"] for r in results], dtype=torch.bool,
        )

        if not was_batched:
            out = {k: v[0] for k, v in out.items()}
        return out

    def estimate_from_latent(self, z: torch.Tensor) -> dict[str, Any]:
        """Convenience: decode then estimate. Useful for the reward."""
        rgb = self.decode(z)
        return self.estimate_state(rgb)

    # ── reward ───────────────────────────────────────────────────────

    def compute_reward(
        self,
        state: dict[str, Any],
        goal_state: dict[str, Any],
        image_diagonal: float | None = None,
        cv_fail_penalty: float = -10.0,
    ) -> torch.Tensor:
        """CV-based per-batch reward.

        ``R = -‖pos − pos_goal‖₂ / image_diagonal − (1 − cos(Δθ))``,
        clamped via cv_fail_penalty wherever ``state['success']`` is False.
        """
        if image_diagonal is None:
            image_diagonal = self.image_diagonal
        success = state["success"]
        was_batched = success.dim() == 1
        if not was_batched:
            success = success.unsqueeze(0)
            cx, cy = state["cx"].unsqueeze(0), state["cy"].unsqueeze(0)
            sin_t, cos_t = state["sin_theta"].unsqueeze(0), state["cos_theta"].unsqueeze(0)
        else:
            cx, cy = state["cx"], state["cy"]
            sin_t, cos_t = state["sin_theta"], state["cos_theta"]

        gx = float(goal_state["cx"])
        gy = float(goal_state["cy"])
        gs = float(goal_state["sin_theta"])
        gc = float(goal_state["cos_theta"])
        # NaN in failed entries -> goal, so the math stays finite; overwritten
        # by the penalty below regardless.
        cx = torch.nan_to_num(cx, nan=gx)
        cy = torch.nan_to_num(cy, nan=gy)
        sin_t = torch.nan_to_num(sin_t, nan=gs)
        cos_t = torch.nan_to_num(cos_t, nan=gc)

        pos_dist = torch.sqrt((cx - gx) ** 2 + (cy - gy) ** 2)
        pos_term = -pos_dist / image_diagonal
        cos_delta = (sin_t * gs + cos_t * gc).clamp(-1.0, 1.0)
        # reward_ang_weight: optional env attribute set by runners from config.
        # Default 1.0 is bit-identical to the historical reward (x*1.0 exact
        # in IEEE754) — old runs/goldens are unaffected.
        ang_term = -(1.0 - cos_delta) * float(
            getattr(self, "reward_ang_weight", 1.0))
        reward = pos_term + ang_term

        reward = torch.where(
            success, reward, torch.full_like(reward, cv_fail_penalty)
        )
        return reward if was_batched else reward[0]

    # ── utility ──────────────────────────────────────────────────────

    def load_goal(self, goal_path: str | Path) -> dict[str, Any]:
        """Load a saved ``state_goal.pt`` file. Returns a dict with float keys
        ``cx, cy, sin_theta, cos_theta, theta_deg`` and a 4-vector ``state``."""
        # weights_only=True blocks pickle RCE from this user-supplied artifact.
        # Legit payloads use numpy scalars, which the strict loader otherwise
        # rejects; allowlist only those DATA-ONLY globals (can't execute code).
        _safe = [np.core.multiarray.scalar, np.dtype]
        for _dt in ("Float64DType", "Float32DType", "Int64DType", "Int32DType"):
            _cls = getattr(getattr(np, "dtypes", None), _dt, None)
            if _cls is not None:
                _safe.append(_cls)
        with torch.serialization.safe_globals(_safe):
            g = torch.load(str(goal_path), map_location="cpu", weights_only=True)
        return {
            "cx": float(g["cx"]),
            "cy": float(g["cy"]),
            "sin_theta": float(g["sin_theta"]),
            "cos_theta": float(g["cos_theta"]),
            "theta_deg": float(g["theta_deg"]),
            "state": torch.tensor(
                [g["cx"], g["cy"], g["sin_theta"], g["cos_theta"]],
                dtype=torch.float32,
            ),
        }

    # ── multi-frame warmup ──────────────────────────────────────────

    def load_initial_with_warmup(
        self,
        hdf5_path: str | Path,
        end_frame_index: int,
        window_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load a multi-frame warmup window from an HDF5 episode.

        Loads ``window_size`` consecutive RGB frames ending at
        ``end_frame_index`` (inclusive), encodes each, and pairs frame
        Pairs frame ``i`` with its OWN expert action ``ee_pos[i]`` — the
        "colocated" convention the WM trained on (P1 probe 2026-07-01:
        ~3x lower single-step rollout MSE vs the old "departure" pairing,
        since purged).

        Args:
            end_frame_index: last warmup frame (inclusive); rollouts
                effectively predict from ``end_frame_index + 1``.
            window_size: capped at the WM's context (typically 10).

        Returns:
            ``(z_history, action_history)``: ``(window_size, C, H_lat,
            W_lat)`` and ``(window_size, action_dim)``.
        """
        from env.expert_action import expert_action_from_episode

        if window_size < 1:
            raise ValueError(f"window_size must be >= 1; got {window_size}")
        start_idx = end_frame_index - window_size + 1
        if start_idx < 0:
            raise ValueError(
                f"window_size={window_size} reaches before frame 0 with "
                f"end_frame_index={end_frame_index}. Either bump "
                f"end_frame_index or shrink the window."
            )

        z_list: list[torch.Tensor] = []
        a_list: list[torch.Tensor] = []
        with h5py.File(str(hdf5_path), "r") as f:
            dset = f[f"obs/images/{PUSHT_CAMERA_KEY}"]
            for i in range(window_size):
                frame_idx = start_idx + i
                raw = dset[int(frame_idx)]
                pre = _preprocess_rgb_uint8(raw, resolution=self.resolution)
                rgb_t = torch.from_numpy(pre).permute(2, 0, 1)  # (3, H, W)
                z_list.append(self.encode(rgb_t))  # (C, H_lat, W_lat)

                # colocated pairing (see docstring); frame_idx >= 0 always,
                # so no departure/zero-placeholder edge case.
                a_np = expert_action_from_episode(self, str(hdf5_path), frame_idx)
                a_list.append(torch.from_numpy(a_np).to(self.device))

        z_history = torch.stack(z_list, dim=0)         # (T_warm, C, H_lat, W_lat)
        action_history = torch.stack(a_list, dim=0)    # (T_warm, A)
        return z_history, action_history

    def set_warmup(
        self,
        z_history: torch.Tensor,
        action_history: torch.Tensor,
    ) -> None:
        """Install a multi-frame warmup window; subsequent rollout() calls
        use it as dynamics context instead of a single frame + dummy zero.

        Args:
            action_history: action[i] drove INTO z_history[i] (yiru
                convention (b)); action_history[0] is typically zeros if
                z_history[0] is the first episode frame.
        """
        if z_history.dim() != 4:
            raise ValueError(
                f"z_history must be (T_warm, C, H, W); got {tuple(z_history.shape)}"
            )
        if action_history.dim() != 2:
            raise ValueError(
                f"action_history must be (T_warm, A); got {tuple(action_history.shape)}"
            )
        if z_history.shape[0] != action_history.shape[0]:
            raise ValueError(
                f"z_history T_warm ({z_history.shape[0]}) != "
                f"action_history T_warm ({action_history.shape[0]})"
            )
        if action_history.shape[1] != self.action_dim:
            raise ValueError(
                f"action_history action_dim ({action_history.shape[1]}) != "
                f"env.action_dim ({self.action_dim})"
            )
        self._warmup = (
            z_history.to(self.device),
            action_history.to(self.device),
        )

    def clear_warmup(self) -> None:
        """Remove any installed warmup; rollouts return to single-frame init."""
        self._warmup = None

    def rollout_with_warmup(
        self,
        z_history: torch.Tensor,
        action_history: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Stateless multi-frame-warmup rollout: equivalent to set_warmup +
        rollout(z_history[-1], actions) + clear_warmup, without touching
        self._warmup (for callers that don't want a stateful env).

        Returns latents ``(B, H+1, ...)`` (or unbatched); index 0 is
        ``z_history[-1]``.
        """
        if z_history.dim() == 4:
            was_batched = False
            if action_history.dim() != 2 or actions.dim() != 2:
                raise ValueError(
                    "unbatched warmup requires z_history (T,C,H,W), "
                    "action_history (T,A), and actions (H,A)."
                )
            z_history = z_history.unsqueeze(0)
            action_history = action_history.unsqueeze(0)
            actions = actions.unsqueeze(0)
        elif z_history.dim() == 5:
            was_batched = True
            if action_history.dim() != 3 or actions.dim() != 3:
                raise ValueError(
                    "batched warmup requires z_history (B,T,C,H,W), "
                    "action_history (B,T,A), and actions (B,H,A)."
                )
            if not (
                z_history.shape[0]
                == action_history.shape[0]
                == actions.shape[0]
            ):
                raise ValueError(
                    "warmup batch mismatch: "
                    f"z={z_history.shape[0]}, "
                    f"history_actions={action_history.shape[0]}, "
                    f"future_actions={actions.shape[0]}."
                )
        else:
            raise ValueError(
                "z_history must be (T,C,H,W) or (B,T,C,H,W); got "
                f"{tuple(z_history.shape)}."
            )

        self._validate_rollout_horizon(
            actions, "PushTWMEnv.rollout_with_warmup"
        )
        z_history = z_history.to(self.device)
        action_history = action_history.to(self.device)
        actions = actions.to(self.device)
        traj = self._wm.inference_rollout(
            z_history,
            actions,
            action_history=action_history,
        )
        return traj if was_batched else traj[0]
