from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from env.pusht_wm_env import MAX_HORIZON, PushTWMEnv
from env.world_model import DifferentiableDynamics


class _FakeNativeWM(nn.Module):
    """Small recorder implementing the native dynamics_forward contract."""

    def __init__(self) -> None:
        super().__init__()
        self.n_tokens = 10
        self.calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def dynamics_forward(
        self, z_history: torch.Tensor, all_actions: torch.Tensor
    ) -> torch.Tensor:
        self.calls.append((z_history.clone(), all_actions.clone()))
        horizon = all_actions.shape[1] - z_history.shape[1]
        current = z_history[:, -1:]
        offsets = torch.arange(
            1, horizon + 1, device=current.device, dtype=current.dtype
        ).view(1, horizon, 1, 1, 1)
        return current.expand(-1, horizon, -1, -1, -1) + offsets


def _adapter(native_wm: nn.Module) -> DifferentiableDynamics:
    adapter = DifferentiableDynamics.__new__(DifferentiableDynamics)
    nn.Module.__init__(adapter)
    adapter.wm = native_wm
    adapter._device = "cpu"
    return adapter


def test_inference_rollout_delegates_once_with_native_input_layout() -> None:
    native = _FakeNativeWM()
    adapter = _adapter(native)
    z_history = torch.arange(2 * 12 * 2 * 3 * 3, dtype=torch.float32).reshape(
        2, 12, 2, 3, 3
    )
    action_history = torch.arange(2 * 12 * 4, dtype=torch.float32).reshape(
        2, 12, 4
    )
    future_actions = torch.full((2, 3, 4), 7.0)

    output = adapter.inference_rollout(
        z_history,
        future_actions,
        hist_context=10,
        action_history=action_history,
    )

    assert len(native.calls) == 1
    native_z, native_actions = native.calls[0]
    torch.testing.assert_close(native_z, z_history[:, -10:])
    torch.testing.assert_close(
        native_actions,
        torch.cat([action_history[:, -10:], future_actions], dim=1),
    )
    assert output.shape == (2, 4, 2, 3, 3)
    torch.testing.assert_close(output[:, 0], z_history[:, -1])


def test_single_frame_native_layout_inserts_dummy_history_action() -> None:
    native = _FakeNativeWM()
    adapter = _adapter(native)
    z_init = torch.randn(3, 1, 2, 3, 3)
    future_actions = torch.randn(3, 4, 4)

    output = adapter.inference_rollout(z_init, future_actions)

    assert len(native.calls) == 1
    native_z, native_actions = native.calls[0]
    torch.testing.assert_close(native_z, z_init)
    torch.testing.assert_close(native_actions[:, 0], torch.zeros(3, 4))
    torch.testing.assert_close(native_actions[:, 1:], future_actions)
    assert output.shape == (3, 5, 2, 3, 3)
    assert not output.requires_grad


class _FakeEnvWM:
    def __init__(self) -> None:
        self.calls = []

    def inference_rollout(
        self,
        z_history: torch.Tensor,
        actions: torch.Tensor,
        hist_context: int = 10,
        action_history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.calls.append((z_history, actions, hist_context, action_history))
        horizon = actions.shape[1]
        future = z_history[:, -1:].expand(-1, horizon, -1, -1, -1) + 1
        return torch.cat([z_history[:, -1:], future], dim=1)


def _env(fake_wm: _FakeEnvWM) -> PushTWMEnv:
    env = PushTWMEnv.__new__(PushTWMEnv)
    env.device = "cpu"
    env.action_dim = 4
    env._wm = fake_wm
    env._warmup = None
    env._labeler = None
    return env


def test_env_rollout_uses_native_inference_adapter() -> None:
    fake_wm = _FakeEnvWM()
    env = _env(fake_wm)
    z0 = torch.randn(2, 3, 3)
    actions = torch.randn(4, 4)

    output = env.rollout(z0, actions)

    assert output.shape == (5, 2, 3, 3)
    assert len(fake_wm.calls) == 1
    native_z, native_actions, _, native_history = fake_wm.calls[0]
    assert native_z.shape == (1, 1, 2, 3, 3)
    assert native_actions.shape == (1, 4, 4)
    assert native_history is None


def test_env_stateful_warmup_expands_over_candidate_batch() -> None:
    fake_wm = _FakeEnvWM()
    env = _env(fake_wm)
    warmup_z = torch.randn(10, 2, 3, 3)
    warmup_actions = torch.randn(10, 4)
    env.set_warmup(warmup_z, warmup_actions)

    z0_batch = torch.randn(4, 2, 3, 3)
    actions = torch.randn(4, 3, 4)
    output = env.rollout(z0_batch, actions)

    assert output.shape == (4, 4, 2, 3, 3)
    native_z, _, _, native_history = fake_wm.calls[0]
    assert native_z.shape == (4, 10, 2, 3, 3)
    assert native_history is not None
    assert native_history.shape == (4, 10, 4)
    for batch_idx in range(4):
        torch.testing.assert_close(native_z[batch_idx], warmup_z)
        torch.testing.assert_close(native_history[batch_idx], warmup_actions)


def test_env_stateless_warmup_preserves_unbatched_api() -> None:
    fake_wm = _FakeEnvWM()
    env = _env(fake_wm)
    warmup_z = torch.randn(10, 2, 3, 3)
    warmup_actions = torch.randn(10, 4)
    future_actions = torch.randn(3, 4)

    output = env.rollout_with_warmup(
        warmup_z,
        warmup_actions,
        future_actions,
    )

    assert output.shape == (4, 2, 3, 3)
    native_z, native_actions, _, native_history = fake_wm.calls[0]
    assert native_z.shape == (1, 10, 2, 3, 3)
    assert native_actions.shape == (1, 3, 4)
    assert native_history is not None
    assert native_history.shape == (1, 10, 4)


def test_env_rollout_rejects_shape_and_horizon_mismatches() -> None:
    env = _env(_FakeEnvWM())
    z0 = torch.randn(2, 3, 3)

    with pytest.raises(ValueError, match="unbatched z0"):
        env.rollout(z0, torch.randn(1, 3, 4))
    with pytest.raises(ValueError, match="supports H up to"):
        env.rollout(z0, torch.randn(MAX_HORIZON + 1, 4))
