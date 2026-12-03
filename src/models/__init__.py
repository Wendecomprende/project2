"""Segmentation model architectures."""

from .attention import AttentionBlock
from .attention_unet import UNet as AttentionUNet
from .unet3plus import UNet as StandardUNet
from .unet3plus import UNet_3Plus, UNet_3Plus_DeepSup, UNet_3Plus_DeepSup_CGM
from .unet_simplistic import UNet as SimplisticUNet

__all__ = [
    "AttentionBlock",
    "AttentionUNet",
    "SimplisticUNet",
    "StandardUNet",
    "UNet_3Plus",
    "UNet_3Plus_DeepSup",
    "UNet_3Plus_DeepSup_CGM",
]
