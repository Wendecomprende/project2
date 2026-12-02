"""Dataset loaders for the ETH Mugs segmentation task."""

from .dataset import ETHMugsDataset
from .dataset_simplistic import ETHMugsDataset as SimplisticETHMugsDataset

__all__ = ["ETHMugsDataset", "SimplisticETHMugsDataset"]
