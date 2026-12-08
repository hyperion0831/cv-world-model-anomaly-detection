from typing import Optional

import torch

from interactive_world_sim.algorithms.latent_dynamics import LatentWorldModel
from interactive_world_sim.datasets.latent_dynamics import (
    RealAlohaDataset,
    RealYamDataset,  # CHANGED (ADDED): bimanual YAM
    SimAlohaDataset,
)

from .exp_base import BaseLightningExperiment

# CHANGED (ADDED): RoboTwin domain. The dataset class lives OUTSIDE the package
# (robotwin_collect/, repo root — importable because main.py runs from there).
# Guarded so a checkout without that folder behaves byte-identically.
try:
    from robotwin_collect.iws_dataset import RoboTwinDataset
except ImportError:
    RoboTwinDataset = None


class LatentDynExperiment(BaseLightningExperiment):
    """Latent dynamics experiment for interactive world simulation."""

    compatible_algorithms = dict(
        latent_world_model=LatentWorldModel,
    )

    compatible_datasets = dict(
        sim_aloha_dataset=SimAlohaDataset,
        real_aloha_dataset=RealAlohaDataset,
        real_yam_dataset=RealYamDataset,  # CHANGED (ADDED): bimanual YAM (real_world/yam)
        # CHANGED (ADDED): resolves only when robotwin_collect/ exists
        **({"robotwin_dataset": RoboTwinDataset,
            "robotwin_ee8_dataset": RoboTwinDataset} if RoboTwinDataset else {}),
    )

    def _build_dataset(self, split: str) -> Optional[torch.utils.data.Dataset]:
        # build the dataset
        if not hasattr(self, "dataset"):
            self.dataset = self.compatible_datasets[
                self.root_cfg.dataset._name  # noqa
            ](self.root_cfg.dataset)
        if split == "training":
            return self.dataset
        elif split == "validation":
            return self.dataset.get_validation_dataset()
        else:
            raise NotImplementedError(f"split '{split}' is not implemented")
