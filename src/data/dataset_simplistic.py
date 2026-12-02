"""Simplistic baseline ETH Mugs Dataset."""

import os

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class ETHMugsDataset(Dataset):
    """Baseline PyTorch Dataset for the ETH Mugs segmentation dataset.

    Args:
        root_dir (str): Path to the split directory (`train_data` or `test_data`).
        mode (str): One of `"train"`, `"val"`, or `"test"`.
    """

    def __init__(self, root_dir: str, mode: str = "train"):
        if mode not in ("train", "val", "test"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'train', 'val', or 'test'.")

        self.mode = mode
        self.root_dir = root_dir

        self.rgb_dir = os.path.join(self.root_dir, "rgb")
        self.mask_dir = os.path.join(self.root_dir, "masks")
        self.image_paths = sorted(
            os.path.join(self.rgb_dir, el)
            for el in os.listdir(self.rgb_dir)
            if el.endswith("_rgb.jpg")
        )

        if self.mode != "test":
            self.mask_paths = sorted(
                os.path.join(self.mask_dir, el)
                for el in os.listdir(self.mask_dir)
                if el.endswith("_mask.png")
            )
            assert len(self.image_paths) == len(self.mask_paths)

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])
        self.mask_transform = transforms.Compose([transforms.ToTensor()])

        print(f"[INFO] Dataset mode: {mode}")
        print(f"[INFO] Number of images in the ETHMugsDataset: {len(self.image_paths)}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def get_image_id(self, idx: int) -> str:
        """Return the 4-digit image ID prefix (e.g. '0000') for a sample."""
        return os.path.basename(self.image_paths[idx]).replace("_rgb.jpg", "")

    def __getitem__(self, idx: int):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        image = self.transform(image)

        if self.mode != "test":
            orig_mask = Image.open(self.mask_paths[idx]).convert("L")
            mask = self.mask_transform(orig_mask)
            mask = (mask > 0.5).float()
            return image, mask

        return image
