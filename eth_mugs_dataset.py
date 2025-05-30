import os
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T


class ETHMugsDataset(Dataset):
    def __init__(self, root_dir, mode):
        self.mode = mode
        self.image_dir = os.path.join(root_dir, "rgb")
        self.mask_dir = os.path.join(root_dir, "mask")

        self.image_paths = sorted([
            os.path.join(self.image_dir, f)
            for f in os.listdir(self.image_dir)
            if f.endswith(".jpg") or f.endswith(".png")
        ])

        # Bildbasisnamen extrahieren
        self.base_names = [os.path.basename(p).replace("_rgb.jpg", "").replace("_rgb.png", "") for p in self.image_paths]

        self.mask_paths = [
            os.path.join(self.mask_dir, f"{name}_mask.png") for name in self.base_names
        ]

        missing = [p for p in self.mask_paths if not os.path.exists(p)]
        if missing:
            print(f"[FEHLER] {len(missing)} Masken nicht gefunden:")
            for m in missing:
                print(" -", m)
            raise FileNotFoundError("Einige erwartete Masken fehlen.")

        self.transform = T.Compose([
            T.Resize((256, 256)),
            T.ToTensor()
        ])
        self.mask_transform = T.Compose([
            T.Resize((256, 256)),
            T.ToTensor()
        ])

        print(f"[INFO] Dataset mode: {mode}")
        print(f"[INFO] Number of samples: {len(self.image_paths)}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("L")
        return self.transform(image), self.mask_transform(mask)