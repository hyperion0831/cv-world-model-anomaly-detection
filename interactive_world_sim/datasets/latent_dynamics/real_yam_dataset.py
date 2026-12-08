# === REFERENCE ===
# interactive_world_sim/datasets/latent_dynamics/real_aloha_dataset.py (this branch)
# The class below is a verbatim copy of RealAlohaDataset; every deviation is marked `# CHANGED`
# (the class name and its docstring, nothing else). `diff` of the two files from the `class`
# line on shows only those lines. What differs is where the data comes from:
#   * RealAlohaDataset builds its cache from <dataset_dir>/{train,val}/episode_*.hdf5 and
#     recomputes the action from obs/joint_pos with the ViperX (trossen_vx300s) kinematics --
#     wrong for YAM -- and names its cache after the `camera_1_color` entry of shape_meta.
#   * RealYamDataset reads a cache built by scripts/data_collection/build_yam_iws_dataset.py
#     from an end-effector-control collection: images + the fingertip xyz the followers actually
#     reached (see real_world/yam/iws_data.py). That xyz is the action; the teleop commands are
#     not in the cache at all.
# load_replay_buffer keeps real_aloha_dataset.load_replay_buffer's signature, which is why the
# class body needs no change.
import copy
import os
from typing import Dict

import numpy as np
import torch
import zarr
from imgaug import augmenters as iaa
from omegaconf import DictConfig

from interactive_world_sim.real_world.yam.iws_data import (
    ACTION_KEY,
    ACTION_MODE,
    ACTION_NAMES,
    CACHE_FORMAT,
)
from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs
from interactive_world_sim.utils.normalizer import (
    LinearNormalizer,
    array_to_stats,
    get_identity_normalizer_from_stat,
    get_image_range_normalizer,
    get_range_normalizer_from_stat,
)
from interactive_world_sim.utils.pytorch_util import dict_apply
from interactive_world_sim.utils.replay_buffer import ReplayBuffer
from interactive_world_sim.utils.sampler import SequenceSampler

from .base_dataset import BaseImageDataset

register_codecs()

BUILD_HINT = "build it with scripts/data_collection/build_yam_iws_dataset.py"


def load_replay_buffer(
    dataset_dir: str,
    use_cache: bool,
    shape_meta: dict,
    ctrl_mode: str,
) -> ReplayBuffer:
    """One split (<dataset>/train or <dataset>/val) of a YAM IWS dataset.

    ``cache.zarr`` (a directory) is opened in place: the frames stay on disk and in the page
    cache, which is what a machine with little RAM needs (a MemoryStore copy is duplicated by
    every dataloader worker as it is read). Without it ``cache.zarr.zip`` is copied into memory,
    as RealAlohaDataset does. Both hold the same arrays.

    The returned buffer has the camera arrays of ``shape_meta`` and ``action`` (T, 6), the reached
    fingertip xyz of both arms (real_world/yam/iws_data.ACTION_NAMES). ``ctrl_mode`` is
    ``dataset.action_mode`` and has to be ``iws_data.ACTION_MODE``.
    """
    if not use_cache:
        raise ValueError(f"RealYamDataset reads a prebuilt cache only (dataset.use_cache=true); {BUILD_HINT}")
    dir_path = os.path.join(dataset_dir, "cache.zarr")
    zip_path = os.path.join(dataset_dir, "cache.zarr.zip")
    if os.path.isdir(dir_path):
        print(f"Opening lazy directory cache {dir_path} (no RAM copy).")
        root = zarr.open_group(zarr.DirectoryStore(dir_path), mode="r")
        cache_format = root.attrs.get("format")
    elif os.path.exists(zip_path):
        print("Loading cached ReplayBuffer from Disk.")
        with zarr.ZipStore(zip_path, mode="r") as zip_store:
            cache_format = zarr.open_group(zip_store, mode="r").attrs.get("format")
            root = ReplayBuffer.copy_from_store(src_store=zip_store, store=zarr.MemoryStore()).root
        print("Loaded!")
    else:
        raise FileNotFoundError(f"no cache.zarr or cache.zarr.zip in {dataset_dir}; {BUILD_HINT}")
    if cache_format != CACHE_FORMAT:
        raise ValueError(f"{dataset_dir}: cache format {cache_format!r}, expected {CACHE_FORMAT!r}; {BUILD_HINT}")

    if ctrl_mode != ACTION_MODE:
        raise ValueError(f"dataset.action_mode={ctrl_mode!r}: a YAM IWS dataset has one action, {ACTION_MODE!r}")
    data = root["data"]
    action = data[ACTION_KEY][:]
    want = tuple(int(v) for v in shape_meta["action"]["shape"])
    if want != (action.shape[1],) or action.shape[1] != len(ACTION_NAMES):
        raise ValueError(
            f"{ACTION_MODE} is {len(ACTION_NAMES)}-d ({dataset_dir} holds {action.shape[1]}) but "
            f"dataset.shape_meta.action.shape is {list(want)}; set it and algorithm.action_dim to {len(ACTION_NAMES)}"
        )
    arrays: Dict[str, object] = {"action": action}
    for key, attr in shape_meta["obs"].items():
        if attr.get("type", "low_dim") != "rgb":
            raise ValueError(f"obs '{key}': a YAM IWS cache holds camera images only")
        if key not in data:
            cams = sorted(k for k in data.keys() if data[k].ndim == 4)
            raise KeyError(f"camera '{key}' is not in {dataset_dir} (it has {cams}); {BUILD_HINT}")
        c, h, w = (int(v) for v in attr["shape"])
        if tuple(data[key].shape[1:]) != (h, w, c):
            raise ValueError(
                f"camera '{key}' is cached at {tuple(data[key].shape[1:])} (H, W, C), "
                f"shape_meta asks for {(h, w, c)}; rebuild the cache at that resolution"
            )
        arrays[key] = data[key]
    return ReplayBuffer(root={"data": arrays, "meta": {"episode_ends": root["meta"]["episode_ends"][:]}})


class RealYamDataset(BaseImageDataset):  # CHANGED: was RealAlohaDataset
    """A dataset for the real-world data collected on the bimanual YAM rig."""  # CHANGED

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()

        # assign config
        shape_meta = cfg.shape_meta
        dataset_dir = cfg.dataset_dir
        horizon = cfg.horizon * cfg.skip_frame
        pad_before = cfg.pad_before
        pad_after = cfg.pad_after
        use_cache = cfg.use_cache
        self.action_mode = cfg.action_mode
        self.val_horizon = (
            cfg.val_horizon * cfg.skip_frame if "val_horizon" in cfg else horizon
        )
        self.skip_idx = cfg.skip_idx if "skip_idx" in cfg else 1
        self.aug_mode = cfg.aug_mode
        if cfg.aug_mode == "img_aug":
            self.aug = iaa.Sequential(
                [
                    iaa.Affine(
                        translate_percent={"x": (-0.2, 0.2), "y": (-0.2, 0.2)},
                        rotate=(-30, 30),
                        mode="edge",
                    ),
                    iaa.AdditiveGaussianNoise(
                        loc=0, scale=(0.0, 0.05), per_channel=0.5
                    ),
                    iaa.MultiplyHueAndSaturation(
                        mul_hue=(0.8, 1.2), mul_saturation=(0.8, 1.2)
                    ),
                    iaa.MultiplyBrightness(mul=(0.8, 1.2)),
                ]
            )
        elif cfg.aug_mode == "none":
            self.aug = None
        else:
            raise ValueError(f"Invalid augmentation mode: {cfg.aug_mode}")

        train_dir = os.path.join(dataset_dir, "train")
        self.replay_buffer = load_replay_buffer(
            train_dir, use_cache, shape_meta, ctrl_mode=cfg.action_mode
        )

        rgb_keys = list()
        depth_keys = list()
        lowdim_keys = list()
        obs_shape_meta = shape_meta["obs"]
        for key, attr in obs_shape_meta.items():
            type = attr.get("type", "low_dim")
            if type == "rgb":
                rgb_keys.append(key)
            elif type == "depth":
                depth_keys.append(key)
            elif type == "low_dim":
                lowdim_keys.append(key)

        train_mask = np.ones((self.replay_buffer.n_episodes,), dtype=bool)
        all_keys = list(self.replay_buffer.keys())

        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask,
            goal_sample=cfg.goal_sample,
            keys=all_keys,
            skip_frame=cfg.skip_frame,
            keys_to_keep_intermediate=["action"],
        )

        self.shape_meta = shape_meta
        self.rgb_keys = rgb_keys
        self.depth_keys = depth_keys
        self.lowdim_keys = lowdim_keys
        self.mask_keys = [f"{key}_mask" for key in rgb_keys]
        self.train_mask = train_mask
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.dataset_dir = dataset_dir
        self.skip_frame = cfg.skip_frame
        self.goal_sample = cfg.goal_sample
        self.use_cache = use_cache
        self.resolution = cfg.resolution

    def get_normalizer(self, mode: str = "none", **kwargs: dict) -> LinearNormalizer:
        """Return a normalizer for the dataset."""
        normalizer = LinearNormalizer()

        # action
        stat = array_to_stats(self.replay_buffer["action"])
        this_normalizer = get_range_normalizer_from_stat(stat)
        normalizer["action"] = this_normalizer

        # obs
        for key in self.lowdim_keys:
            stat = array_to_stats(self.replay_buffer[key])

            if key.endswith("pos"):
                # this_normalizer = get_range_normalizer_from_stat(stat)
                this_normalizer = get_identity_normalizer_from_stat(stat)
            elif key.endswith("quat"):
                # quaternion is in [-1,1] already
                this_normalizer = get_identity_normalizer_from_stat(stat)
            elif key.endswith("qpos"):
                this_normalizer = get_range_normalizer_from_stat(stat)
            elif key.endswith("vel"):
                this_normalizer = get_identity_normalizer_from_stat(stat)
            else:
                raise RuntimeError("unsupported")
            normalizer[key] = this_normalizer

        # image
        for key in self.rgb_keys:
            normalizer[key] = get_image_range_normalizer()

        for key in self.depth_keys:
            normalizer[key] = get_image_range_normalizer()

        # Add normalizers for mask keys
        for key in self.mask_keys:
            normalizer[key] = get_image_range_normalizer()

        return normalizer

    def __len__(self) -> int:
        if self.is_val:
            # the number of episodes in the validation set
            return self.replay_buffer.n_episodes // self.skip_idx
        else:
            return len(self.sampler)

    def get_validation_dataset(self) -> "BaseImageDataset":
        """Return a validation dataset."""
        val_set = copy.copy(self)
        val_set.is_val = True
        val_dir = os.path.join(self.dataset_dir, "val")
        shape_meta = self.shape_meta
        use_cache = self.use_cache
        val_set.replay_buffer = load_replay_buffer(
            val_dir, use_cache, shape_meta, ctrl_mode=self.action_mode
        )
        val_mask = np.ones((val_set.replay_buffer.n_episodes,), dtype=bool)
        val_set.sampler = SequenceSampler(
            replay_buffer=val_set.replay_buffer,
            sequence_length=self.val_horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=val_mask,
            skip_idx=self.skip_idx,
            goal_sample=self.goal_sample,
            skip_frame=self.skip_frame,
            keys_to_keep_intermediate=["action"],
        )
        val_set.train_mask = val_mask
        return val_set

    def _sample_to_data(self, sample: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        obs_dict = dict()
        final_dict = dict()

        # Apply augmentation with 0.2 probability
        apply_aug = np.random.random() < 0.2 if self.aug_mode == "img_aug" else False

        # skip_start = np.random.randint(0, self.skip_frame) + self.skip_frame
        for key in self.rgb_keys:
            # move channel last to channel first
            # T,H,W,C
            # convert uint8 image to float32
            obs_images = sample[key].astype(np.uint8)
            final_images = sample[f"{key}_final"].astype(np.uint8)

            # Apply augmentation if probability condition is met
            if apply_aug:
                aug_det = self.aug.to_deterministic()
                combined = [*obs_images, final_images]
                # apply the deterministic augmenter separately to each image
                combined_aug = [aug_det.augment_image(img) for img in combined]
                obs_images = np.stack(combined_aug[:-1], axis=0)
                final_images = combined_aug[-1]  # Last image

            obs_dict[key] = np.moveaxis(obs_images, -1, 1).astype(np.float32) / 255.0
            # obs_dict[key] = obs_dict[key][skip_start :: self.skip_frame]
            final_dict[key] = (
                np.moveaxis(final_images, -1, 0).astype(np.float32) / 255.0
            )
            del sample[f"{key}_final"]
            # T,C,H,W
            del sample[key]

            # Add mask data if available
            mask_key = f"{key}_mask"
            if mask_key in sample:
                obs_dict[mask_key] = sample[mask_key].astype(np.float32)
                # obs_dict[mask_key] = obs_dict[mask_key][skip_start :: self.skip_frame]
                final_dict[mask_key] = sample[f"{mask_key}_final"].astype(np.float32)
                del sample[f"{mask_key}_final"]
                del sample[mask_key]
        for key in self.depth_keys:
            # move channel last to channel first
            # T,H,W,C
            # convert uint16 image to float32
            obs_dict[key] = np.moveaxis(sample[key], -1, 1).astype(np.float32) / 1000.0
            # obs_dict[key] = obs_dict[key][skip_start :: self.skip_frame]
            final_dict[key] = (
                np.moveaxis(sample[f"{key}_final"], -1, 0).astype(np.float32) / 1000.0
            )
            del sample[f"{key}_final"]
            # T,C,H,W
            del sample[key]
        for key in self.lowdim_keys:
            obs_dict[key] = sample[key].astype(np.float32)
            # obs_dict[key] = obs_dict[key][skip_start :: self.skip_frame]
            final_dict[key] = sample[f"{key}_final"].astype(np.float32)
            del sample[f"{key}_final"]
            del sample[key]

        actions = sample["action"].astype(np.float32)
        # action_dim = actions.shape[-1]
        # downsample_horizon = actions.shape[0] // self.skip_frame - 1
        # action_len = downsample_horizon * self.skip_frame
        # action_start = skip_start - self.skip_frame
        # actions = actions[action_start : action_start + action_len]
        # actions = actions.reshape(downsample_horizon, self.skip_frame, action_dim)
        # actions = actions.reshape(downsample_horizon, self.skip_frame * action_dim)
        data = {
            "obs": dict_apply(obs_dict, torch.from_numpy),
            "goal": dict_apply(final_dict, torch.from_numpy),
            "action": torch.from_numpy(actions),
            "is_early_stop": torch.from_numpy(np.array([sample["is_early_stop"]])),
            "rel_stop_idx": torch.from_numpy(np.array([sample["rel_stop_idx"]])),
        }
        return data

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.is_val:
            epi_idx = idx * self.skip_idx
            epi_start = (
                self.replay_buffer.episode_ends[epi_idx - 1] if epi_idx > 0 else 0
            )
            epi_end = self.replay_buffer.episode_ends[epi_idx]
            val_horizon = self.val_horizon
            seq_end = min(epi_end, epi_start + val_horizon)
            sample = dict()
            for key in self.sampler.keys:
                sample[key] = self.replay_buffer[key][epi_start:seq_end]
                if sample[key].shape[0] < val_horizon:
                    pad_len = val_horizon - sample[key].shape[0]
                    pad_shape = (pad_len, *np.ones_like(sample[key].shape[1:]).tolist())
                    sample_pad = np.tile(sample[key][-1:], pad_shape)
                    sample[key] = np.concatenate([sample[key], sample_pad], axis=0)
                if key in self.sampler.keys_to_keep_intermediate:
                    inter_frames = sample[key].shape[0] // self.skip_frame
                    sample_shape = list(sample[key].shape[1:])
                    sample_shape[0] = sample_shape[0] * self.skip_frame
                    sample[key] = sample[key].reshape(
                        inter_frames, self.skip_frame, *sample[key].shape[1:]
                    )
                    sample[key] = sample[key].reshape(-1, *sample_shape)
                else:
                    sample[key] = sample[key][:: self.skip_frame]
                sample[f"{key}_final"] = sample[key][-1]
                sample["is_early_stop"] = False
                sample["rel_stop_idx"] = val_horizon - 1
        else:
            sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        return data
