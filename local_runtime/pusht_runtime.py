"""Run the official PushT world model without Linux robot-hardware packages.

The model, weights, normalization, image preprocessing, action mapping, and
10-frame context follow ``interactive_world_sim/deploy/server.py``. This adapter
only replaces SAPIEN-based initial forward kinematics, disables unused validation
metrics, and enables PyTorch's normal attention fallback for float32 inference.
The downloaded repository and checkpoint configuration are never modified.
"""

from __future__ import annotations

import pickle
import re
import sys
import time
import types
from collections import deque
from pathlib import Path, PurePosixPath

import cv2
import h5py
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.nn.attention import SDPBackend

from .kinematics import initial_pusht_action


class _PortableCheckpointUnpickler(pickle.Unpickler):
    """Retain Linux metadata paths without constructing OS-specific Path objects."""

    def find_class(self, module: str, name: str):
        if module == "pathlib" and name == "PosixPath":
            return PurePosixPath
        return super().find_class(module, name)


_CHECKPOINT_PICKLE = types.ModuleType("portable_checkpoint_pickle")
_CHECKPOINT_PICKLE.Unpickler = _PortableCheckpointUnpickler


def _square_image(image: np.ndarray, resolution: int) -> np.ndarray:
    """Use the same center crop and INTER_AREA resize as the official demo."""
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    cropped = image[top : top + side, left : left + side]
    return cv2.resize(
        cropped, (resolution, resolution), interpolation=cv2.INTER_AREA
    )


class PushTRuntime:
    """Single-GPU PushT session; one ``step`` is one nonzero keyboard action.

    ``frame`` is an RGB uint8 image at the model's native 128-by-128 resolution.
    ``action`` and ``normalized_action`` each contain four values, ordered as
    ``[robot_0_x, robot_0_y, robot_1_x, robot_1_y]``. Array properties return copies.
    The caller owns keyboard input, display, and recording. Call on one thread.
    """

    OBS_KEY = "camera_1_color"
    HISTORY_LENGTH = 10

    def __init__(
        self, project_root: Path, episode: int = 0, seed: int = 42
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.repo_root = self.project_root / "interactive_world_sim"
        self.seed = int(seed)
        self._episode = int(episode)
        self.last_step_seconds = 0.0
        self._device = torch.device("cuda:0")
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Start with this project's .venv Python "
                "and the installed CUDA 12.8 PyTorch build."
            )

        checkpoint_path = (
            self.repo_root / "outputs/pusht_cam1/checkpoints/best.ckpt"
        )
        config_path = checkpoint_path.parent.parent / ".hydra/config.yaml"
        if not checkpoint_path.is_file() or not config_path.is_file():
            raise FileNotFoundError(
                f"PushT checkpoint/configuration is missing: {checkpoint_path}"
            )
        if str(self.repo_root) not in sys.path:
            sys.path.insert(0, str(self.repo_root))

        # These are the original model and renderer, not local reimplementations.
        from interactive_world_sim.algorithms.common.diffusion_helper import (
            render_img_cm,
        )
        from interactive_world_sim.algorithms.latent_dynamics.latent_world_model import (
            LatentWorldModel,
        )
        from interactive_world_sim.algorithms.models.attention import Attention

        self._render_img_cm = render_img_cm
        OmegaConf.register_new_resolver(
            "eval", lambda expression: eval(expression, {"np": np}), replace=True
        )
        OmegaConf.register_new_resolver(
            "torch", lambda name: getattr(torch, name), replace=True
        )
        config_text = config_path.read_text(encoding="utf-8")
        config_text = re.sub(
            r"(_target_:\s*)algorithms\.",
            r"\1interactive_world_sim.algorithms.",
            config_text,
        )
        config_text = re.sub(
            r"(_target_:\s*)utils\.",
            r"\1interactive_world_sim.utils.",
            config_text,
        )
        config = OmegaConf.create(config_text)
        config.algorithm.load_ae = None
        config.algorithm.metrics = []
        config.n_frames = self.HISTORY_LENGTH
        config.algorithm.n_frames = self.HISTORY_LENGTH
        self.resolution = int(config.dataset.resolution)
        dtype = config.algorithm.get("dtype", torch.float32)

        # Only metric modules are omitted. Strict loading requires every original
        # encoder, dynamics, decoder, scheduler, and normalizer weight to match.
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
            pickle_module=_CHECKPOINT_PICKLE,
        )
        state_dict = checkpoint["state_dict"]
        metric_prefixes = (
            "validation_fid_model.",
            "validation_lpips_model.",
            "validation_fvd_model.",
        )
        inference_state = {
            name: value
            for name, value in state_dict.items()
            if not name.startswith(metric_prefixes)
        }
        self.model = LatentWorldModel(config.algorithm)
        self.model.load_state_dict(inference_state, strict=True)
        self.model.to(device=self._device, dtype=dtype)
        self.model.eval()
        self.model.requires_grad_(False)
        if list(self.model.obs_keys) != [self.OBS_KEY]:
            raise ValueError("The loaded checkpoint is not the PushT camera_1 model.")

        # Upstream labels SM >= 8 with minor == 0 as A100 and forces Flash only.
        # RTX 5080 (SM 12.0) also meets that test, although this checkpoint uses
        # float32. These are upstream's regular fallback backends and preserve
        # scaled_dot_product_attention; no network or weights are substituted.
        for module in self.model.modules():
            if isinstance(module, Attention):
                module.cuda_backends = [
                    SDPBackend.MATH,
                    SDPBackend.EFFICIENT_ATTENTION,
                ]
        self.normalizer = self.model.normalizer
        action_stats = self.normalizer["action"].state_dict()
        action_range = (
            action_stats["params_dict.input_stats.max"]
            - action_stats["params_dict.input_stats.min"]
        )
        self._action_range_scale = (
            (action_range / action_range.max()).detach().cpu().numpy().reshape(4)
        )
        if not np.isfinite(self._action_range_scale).all() or np.any(
            self._action_range_scale <= 0
        ):
            raise ValueError("Invalid action ranges in the checkpoint normalizer.")
        del checkpoint, state_dict, inference_state
        self.reset(episode)

    @property
    def frame(self) -> np.ndarray:
        return self._frame.copy()

    @property
    def action(self) -> np.ndarray:
        """Current physical end-effector XY coordinates, in metres."""
        return self._physical_action.copy()

    @property
    def normalized_action(self) -> np.ndarray:
        return self._normalized_action.copy()

    @property
    def episode(self) -> int:
        return self._episode

    def _update_action_arrays(self) -> None:
        self._normalized_action = (
            self._current_action.detach().cpu().numpy().reshape(4).copy()
        )
        self._physical_action = (
            self.normalizer["action"]
            .unnormalize(self._current_action)
            .detach()
            .cpu()
            .numpy()
            .reshape(4)
            .copy()
        )

    def _render(self) -> np.ndarray:
        rendered = self._render_img_cm(
            self.model,
            self._latent[:, -1],
            self.resolution,
            normalizer=self.normalizer,
            num_views=1,
        )
        rgb = rendered.permute(0, 2, 3, 1).detach().cpu().numpy()[0]
        return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

    @torch.inference_mode()
    def reset(self, episode: int | None = None) -> np.ndarray:
        """Reset from a mini-data first frame, retaining the loaded model."""
        next_episode = self._episode if episode is None else int(episode)
        if next_episode < 0:
            raise ValueError("Episode must be a nonnegative integer.")
        episode_path = (
            self.repo_root / f"data/mini/pusht/val/episode_{next_episode}.hdf5"
        )
        with h5py.File(episode_path, "r") as episode_file:
            raw_image = np.asarray(episode_file[f"obs/images/{self.OBS_KEY}"][0])
            initial_action = initial_pusht_action(episode_file)

        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        raw_image = _square_image(raw_image, self.resolution)
        # Upstream divides the uint8 array by 255 before converting to tensor;
        # its normalizer casts to the learned float32 normalization parameters.
        image = torch.from_numpy(raw_image / 255.0).permute(2, 0, 1).unsqueeze(0)
        image = self.normalizer[self.OBS_KEY].normalize(image)
        image = image.to(device=self._device, dtype=self.model.dtype)
        self._latent = self.model.encoder_forward(image)[:, None]
        physical_action = torch.as_tensor(
            initial_action, device=self._device, dtype=torch.float32
        ).reshape(1, 4)
        self._current_action = self.normalizer["action"].normalize(physical_action)
        self._action_history = deque(
            [self._current_action.clone()], maxlen=self.HISTORY_LENGTH + 1
        )
        self._frame = self._render()
        self._episode = next_episode
        self._update_action_arrays()
        self.last_step_seconds = 0.0
        return self.frame

    @torch.inference_mode()
    def step(self, keys: set[str]) -> np.ndarray:
        """Advance exactly one model step using the official browser controls.

        WASD and IJKL control the two end effectors. Opposite simultaneous keys
        use the same precedence as the official parser. With no motion key, the
        world stays still and no model inference or random sampling is performed.
        """
        keys = {key.lower() for key in keys}
        delta = np.zeros(4)
        for key, axis, value in (
            ("w", 1, 1), ("s", 1, -1), ("a", 0, -1), ("d", 0, 1),
            ("i", 3, 1), ("k", 3, -1), ("j", 2, -1), ("l", 2, 1),
        ):
            if key in keys:
                delta[axis] = value
        if np.linalg.norm(delta) < 1e-8:
            self.last_step_seconds = 0.0
            return self.frame

        start = time.perf_counter()
        delta = delta / (50.0 * self._action_range_scale)
        robot_delta = np.array([-delta[3], delta[2], -delta[1], delta[0]])
        # Match deploy/server.py, including its float64 control accumulation and
        # conversion to float32 for model dynamics inputs.
        self._current_action = torch.clamp(
            self._current_action
            + torch.from_numpy(robot_delta).to(device=self._device),
            -1.0,
            1.0,
        )
        self._action_history.append(self._current_action.clone())
        action = torch.cat(list(self._action_history), dim=0).float()[None]
        predicted = self.model.dynamics_forward(self._latent, action)
        self._latent = torch.cat([self._latent, predicted], dim=1)[
            :, -self.HISTORY_LENGTH :
        ]
        self._frame = self._render()
        self._update_action_arrays()
        self.last_step_seconds = time.perf_counter() - start
        return self.frame
