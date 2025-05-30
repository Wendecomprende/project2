"""ETH Mugs Dataset."""

import os
from PIL import Image
import torch

from torch.utils.data import Dataset
from torchvision.transforms import v2
from torchvision.transforms import AutoAugment, RandomResizedCrop, Resize, ToTensor, Normalize

from utils import IMAGE_SIZE, load_mask


# This is only an example - you DO NOT have to use it exactly in this form!
class ETHMugsDataset(Dataset):
    """Torch dataset template shared as an example."""

    def __init__(self, root_dir, mode="train"):
        """This dataset class loads the ETH Mugs dataset.

        It will return the resized image according to the scale and mask tensors
        in the original resolution.

        Args:
            root_dir (str): Path to the root directory of the dataset.
            mode (str): Mode of the dataset. It can be "train", "val" or "test"
        """
        self.mode = mode
        self.root_dir = root_dir

        #get image and mask paths
        self.rgb_dir = os.path.join(self.root_dir, "rgb")
        self.mask_dir = os.path.join(self.root_dir, "masks")
        self.image_paths = self.image_paths = [ os.path.join(self.rgb_dir, fname) 
                                               for fname in sorted(os.listdir(self.rgb_dir)) 
                                               if fname.endswith("_rgb.jpg")]

        #set image transforms - these transforms will be applied to pre-process the data before passing it through the model
        self.transform_tensor = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])

        # Pad
        self.transform_pad = v2.Compose([
            v2.Pad((3, 2), fill=0, padding_mode="constant"),
        ])

        # Random flip
        self.transform_flip = v2.Compose([
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomHorizontalFlip(p=0.5),
        ])

        # Heavy geometric transformations
        self.transform_heavy = v2.Compose([
            v2.RandomAffine(degrees=(-10, 10), translate=(0.2, 0.2), scale=(0.9, 1.1), shear=20),
            v2.ElasticTransform(alpha=60),
        ])

        # AugMix and Random Channel Permutation
        self.transform_augment = v2.Compose([
            # v2.AugMix(),
            v2.RandomChannelPermutation(),
            v2.ToDtype(torch.float32, scale=True),
        ])

        self.transform_random_crop = v2.Compose([
            v2.RandomCrop((256, 256), 64, padding_mode="reflect"),
        ])
        
        self.transform_normalize = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        
        print("[INFO] Dataset mode:", mode)
        print(
            "[INFO] Number of images in the ETHMugDataset: {}".format(len(self.image_paths))
        )

    def __len__(self):
        """Return the length of the dataset."""
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        """Get an item from the dataset."""
        # load image and gt mask (unless when in test mode), apply transforms if necessary
        image_path = self.image_paths[idx]
        image = Image.open(image_path)

        if self.mode != "test":
            mask_name = os.path.basename(image_path).replace("_rgb.jpg", "_mask.png")
            mask_path = os.path.join(self.mask_dir, mask_name)
            mask = Image.open(mask_path).convert("L")
        # Test mode
        else:
            image = self.transform_tensor(image)
            image = self.transform_pad(image)
            image = self.transform_normalize(image)
            return image

        # Train mode
        if self.mode == "train":
            image, mask = self.transform_tensor(image, mask)
            image, mask = self.transform_pad(image, mask)
            image = self.transform_augment(image)
            image, mask = self.transform_flip(image, mask)
            image, mask = self.transform_heavy(image, mask)
            image, mask = self.transform_random_crop(image, mask)
            image = self.transform_normalize(image)
            mask = (mask > 0.5).float()
        # Validation mode
        elif self.mode == "val":
            image, mask = self.transform_tensor(image, mask)
            image, mask = self.transform_pad(image, mask)
            image = self.transform_normalize(image)
            mask = (mask > 0.5).float()
        
        return image, mask