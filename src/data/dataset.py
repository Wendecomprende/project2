"""ETH Mugs Dataset with augmentation pipeline."""

import os

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2


class ETHMugsDataset(Dataset):
    """PyTorch Dataset for ETH Mugs binary segmentation.

    Original images are 378x252 (W x H). Padding by (3, 2) produces 384x256
    tensors divisible by 16 for 5-level U-Net architectures.

    Args:
        root_dir (str): Path to the split directory (e.g. `./datasets/train_data`
            or `./datasets/test_data`).
        mode (str): One of `"train"`, `"val"`, or `"test"`.
    """

    def __init__(self, root_dir: str, mode: str = "train"):
        if mode not in ("train", "val", "test"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'train', 'val', or 'test'.")

        self.mode = mode
        self.root_dir = root_dir

        self.rgb_dir = os.path.join(self.root_dir, "rgb")
        self.mask_dir = os.path.join(self.root_dir, "masks")
        self.image_paths = [
            os.path.join(self.rgb_dir, fname)
            for fname in sorted(os.listdir(self.rgb_dir))
            if fname.endswith("_rgb.jpg")
        ]

        # Preprocessing & augmentation transforms
        self.transform_tensor = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])
        self.transform_pad = v2.Compose([
            v2.Pad((3, 2), fill=0, padding_mode="constant"),
        ])
        self.transform_flip = v2.Compose([
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomHorizontalFlip(p=0.5),
        ])
        self.transform_heavy = v2.Compose([
            v2.RandomAffine(
                degrees=(-10, 10),
                translate=(0.2, 0.2),
                scale=(0.9, 1.1),
                shear=20,
            ),
            v2.ElasticTransform(alpha=60),
        ])
        self.transform_augment = v2.Compose([
            v2.RandomChannelPermutation(),
            v2.ToDtype(torch.float32, scale=True),
        ])
        self.transform_random_crop = v2.Compose([
            v2.RandomCrop((256, 256), 64, padding_mode="reflect"),
        ])
        self.transform_normalize = v2.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

        print(f"[INFO] Dataset mode: {mode}")
        print(f"[INFO] Number of images in the ETHMugsDataset: {len(self.image_paths)}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def get_image_id(self, idx: int) -> str:
        """Return the 4-digit image ID prefix (e.g. '0000') for a sample."""
        return os.path.basename(self.image_paths[idx]).replace("_rgb.jpg", "")

    def __getitem__(self, idx: int):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")

        if self.mode == "test":
            image = self.transform_tensor(image)
            image = self.transform_pad(image)
            image = self.transform_normalize(image)
            return image

        mask_name = os.path.basename(image_path).replace("_rgb.jpg", "_mask.png")
        mask_path = os.path.join(self.mask_dir, mask_name)
        mask = Image.open(mask_path).convert("L")

        if self.mode == "train":
            image, mask = self.transform_tensor(image, mask)
            image, mask = self.transform_pad(image, mask)
            image = self.transform_augment(image)
            image, mask = self.transform_flip(image, mask)
            image, mask = self.transform_heavy(image, mask)
            image, mask = self.transform_random_crop(image, mask)
            image = self.transform_normalize(image)
            mask = (mask > 0.5).float()
        else:  # val
            image, mask = self.transform_tensor(image, mask)
            image, mask = self.transform_pad(image, mask)
            image = self.transform_normalize(image)
            mask = (mask > 0.5).float()

        return image, mask
