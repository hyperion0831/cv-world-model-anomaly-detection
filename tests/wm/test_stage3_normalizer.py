"""Stage 3 keeps the normaliser of its ``load_ae`` checkpoint (2026-11-12).

The bug this guards against: a stage 3 that followed a stage 2 continued on another dataset
recomputed the action range from its own dataset, so its checkpoints normalised actions
differently from what the frozen dynamics was trained on. The fix lives in
``LatentWorldModel.set_normalizer`` / ``on_load_checkpoint``; both go through
``inherit_normalizer_state``, which is what these tests exercise (no model is built, CPU only).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from interactive_world_sim.algorithms.latent_dynamics.latent_world_model import inherit_normalizer_state
from interactive_world_sim.utils.normalizer import LinearNormalizer


def _normalizer(action_low: float, action_high: float) -> LinearNormalizer:
    """A normaliser fitted on actions spanning [low, high] in every one of 8 dims, plus an image key."""
    n = LinearNormalizer()
    a = np.linspace(action_low, action_high, 50, dtype=np.float32)[:, None].repeat(8, 1)
    n.fit({"action": a, "head_camera": np.linspace(0.0, 1.0, 50, dtype=np.float32)[:, None]}, last_n_dims=1, mode="limits")
    return n


def _equal(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def test_stage2_normalizer_replaces_the_datasets() -> None:
    stage2 = _normalizer(-0.5, 0.5)                       # the range the dynamics was trained with
    dataset = _normalizer(-0.3, 0.3)                      # the trimmed stage-3 dataset: narrower actions, same images
    state = dict(dataset.state_dict())
    changed = inherit_normalizer_state(state, dict(stage2.state_dict()))
    assert changed and all(".action." in k for k in changed)            # only the action entries differ
    assert _equal(state, dict(stage2.state_dict()))
    assert _equal(dict(dataset.state_dict()), dict(_normalizer(-0.3, 0.3).state_dict()))     # the dataset's object is untouched
    out = LinearNormalizer()
    out.load_state_dict(state)                            # what set_normalizer does with the merged state
    x = torch.full((1, 8), 0.5)
    assert torch.allclose(out["action"].normalize(x), stage2["action"].normalize(x))
    assert not torch.allclose(out["action"].normalize(x), dataset["action"].normalize(x))


def test_nothing_changes_when_both_agree() -> None:
    a, b = _normalizer(-0.5, 0.5), _normalizer(-0.5, 0.5)
    state = dict(a.state_dict())
    before = {k: v.clone() for k, v in state.items()}
    assert inherit_normalizer_state(state, dict(b.state_dict())) == []
    assert _equal(state, before)


def test_checkpoint_state_dict_is_patched_under_the_prefix() -> None:
    stage2, old_stage3 = _normalizer(-0.5, 0.5), _normalizer(-0.3, 0.3)
    ckpt = {"normalizer." + k: v.clone() for k, v in old_stage3.state_dict().items()}
    ckpt["decoder.w"] = torch.ones(3)                     # everything outside the normaliser stays as it is
    changed = inherit_normalizer_state(ckpt, dict(stage2.state_dict()), prefix="normalizer.")
    assert changed and all(k.startswith("normalizer.params_dict.action.") for k in changed)
    assert _equal({k[len("normalizer."):]: v for k, v in ckpt.items() if k.startswith("normalizer.")}, dict(stage2.state_dict()))
    assert torch.equal(ckpt["decoder.w"], torch.ones(3))


def test_shape_mismatch_is_an_error() -> None:
    state = {"params_dict.action.scale": torch.ones(8)}
    with pytest.raises(ValueError, match="shape"):
        inherit_normalizer_state(state, {"params_dict.action.scale": torch.ones(7)})
