"""Utility functions for metrics, mask I/O, Kaggle RLE export, and reproducibility."""

import json
import os
import random
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import Tensor

IMAGE_SIZE = (252, 378)


def dice_coeff(
    pred: Tensor,
    target: Tensor,
    reduce_batch_first: bool = False,
    epsilon: float = 1e-6,
) -> Tensor:
    """Average of Dice coefficient for all batches, or for a single mask."""
    assert pred.size() == target.size()
    assert pred.dim() == 3 or not reduce_batch_first

    sum_dim = (-1, -2) if pred.dim() == 2 or not reduce_batch_first else (-1, -2, -3)

    inter = 2 * (pred * target).sum(dim=sum_dim)
    sets_sum = pred.sum(dim=sum_dim) + target.sum(dim=sum_dim)
    sets_sum = torch.where(sets_sum == 0, inter, sets_sum)

    dice = (inter + epsilon) / (sets_sum + epsilon)
    return dice.mean()


def load_mask(mask_path: str) -> np.ndarray:
    """Load a binary segmentation mask from disk as an integer array in {0, 1}."""
    mask = np.asarray(Image.open(mask_path)).astype(int)
    if mask.max() > 1:
        mask = mask // 255
    return mask


def mask_to_rle(mask: np.ndarray) -> str:
    """Convert a 2D binary mask to column-major (Fortran-order) run-length encoding.

    Returns a space-separated string of `<start> <length>` pairs, or `""` if the
    mask is empty.
    """
    pixels = (np.asarray(mask) > 0.5).astype(np.uint8).flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    if len(runs) > 0:
        return " ".join(str(x) for x in runs)
    return ""


def save_predictions(
    image_ids: Sequence[str],
    pred_masks: Sequence[np.ndarray],
    save_path: str = "submission.csv",
    save_mask_dir: Optional[str] = None,
) -> None:
    """Save predicted binary masks to Kaggle RLE CSV (and optionally PNG files).

    Args:
        image_ids: Sequence of 4-digit image IDs (e.g. `["0000", "0001", ...]`).
        pred_masks: Sequence of 2D binary masks (bool/int/float numpy arrays).
        save_path: Output CSV path (`ImageId,EncodedPixels`).
        save_mask_dir: Optional directory where `<image_id>_mask.png` images are saved.
    """
    assert len(image_ids) == len(pred_masks)

    parent_dir = os.path.dirname(save_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    if save_mask_dir is not None:
        os.makedirs(save_mask_dir, exist_ok=True)

    predictions = {"ImageId": [], "EncodedPixels": []}
    for img_id, mask in zip(image_ids, pred_masks):
        mask_arr = (np.asarray(mask) > 0.5).astype(np.uint8)
        predictions["ImageId"].append(str(img_id))
        predictions["EncodedPixels"].append(mask_to_rle(mask_arr))

        if save_mask_dir is not None:
            mask_img = Image.fromarray(mask_arr * 255)
            mask_img.save(os.path.join(save_mask_dir, f"{img_id}_mask.png"))

    pd.DataFrame(predictions).to_csv(save_path, index=False)


def _to_binary_numpy(arr) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr) > 0.5


def compute_iou(pred_mask, gt_mask, eps: float = 1e-6) -> float:
    """Compute Intersection-over-Union (IoU) between binary/thresholded masks.

    Accepts bool, int, float numpy arrays or PyTorch tensors.
    """
    pred = _to_binary_numpy(pred_mask)
    gt = _to_binary_numpy(gt_mask)
    intersection = np.logical_and(pred, gt).sum(dtype=np.float64)
    union = np.logical_or(pred, gt).sum(dtype=np.float64)
    return float((intersection + eps) / (union + eps))


def preview_images(dataset) -> None:
    """Preview images and masks one at a time from a dataset."""
    for i in range(len(dataset)):
        image, mask = dataset[i]
        plt.figure(figsize=(5, 5))
        plt.imshow(image.permute(1, 2, 0))
        plt.axis("off")
        plt.title(f"Image {i + 1}")
        plt.show()
        plt.figure(figsize=(5, 5))
        plt.imshow(mask.permute(1, 2, 0))
        plt.axis("off")
        plt.title(f"Mask {i + 1}")
        plt.show()


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True


def debug_display(image, title: str = "Image") -> None:
    plt.imshow(image, cmap="gray")
    plt.title(title)
    plt.show()


def save_hyperparameters(ckpt_dir: str, hyperparams: dict) -> None:
    """Save hyperparameters dictionary to `hyperparameters.json` in `ckpt_dir`."""
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(ckpt_dir, "hyperparameters.json"), "w") as f:
        json.dump(hyperparams, f, indent=4)
