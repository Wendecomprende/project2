"""Training and inference script for the Attention U-Net on the ETH Mugs dataset."""

import argparse
import os
from contextlib import nullcontext
from datetime import datetime
from typing import Optional

import matplotlib.pyplot as plt
import torch
from sklearn.model_selection import train_test_split
from torch import optim
from torch.utils.data import DataLoader, Subset

from src.data.dataset import ETHMugsDataset
from src.models.attention_unet import UNet
from src.utils import IMAGE_SIZE, compute_iou, save_hyperparameters, save_predictions, seed_everything


def _unpad_mask(mask_2d):
    """Crop padded (256, 384) masks back to the original ETH Mugs size (252, 378)."""
    target_h, target_w = IMAGE_SIZE
    h, w = mask_2d.shape
    if (h, w) == (target_h + 4, target_w + 6):
        return mask_2d[2 : 2 + target_h, 3 : 3 + target_w]
    return mask_2d


def check_pipeline(train_data_root: str, num_samples: int = 5) -> None:
    """Inspect and visualize a few training samples from the dataset pipeline."""
    dataset = ETHMugsDataset(root_dir=train_data_root, mode="train")

    for i in range(min(num_samples, len(dataset))):
        image, mask = dataset[i]
        print(f"Sample {i}:")
        print(
            f"  Image shape: {image.shape}, dtype: {image.dtype}, "
            f"min: {image.min():.4f}, max: {image.max():.4f}"
        )
        print(
            f"  Mask shape: {mask.shape}, dtype: {mask.dtype}, "
            f"unique values: {torch.unique(mask)}"
        )
        plt.subplot(1, 2, 1)
        plt.imshow(image.permute(1, 2, 0).cpu())
        plt.title("Image")
        plt.subplot(1, 2, 2)
        plt.imshow(mask.squeeze().cpu(), cmap="gray")
        plt.title("Mask")
        plt.show()


def train(
    ckpt_dir: str,
    train_data_root: str,
    test_data_root: str,
    pred_dir: str = "./predictions",
    num_epochs: int = 10,
    batch_size: int = 8,
    val_batch_size: int = 4,
    lr: float = 1e-3,
    val_frequency: int = 1,
    num_workers: Optional[int] = None,
    seed: int = 42,
) -> None:
    """Train Attention U-Net, evaluate on validation split, and predict test masks."""
    seed_everything(seed)

    log_frequency = 10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if num_workers is None:
        num_workers = 4 if device.type == "cuda" else 0
    pin_memory = device.type == "cuda"

    print(f"[INFO]: Number of training epochs: {num_epochs}")
    print(f"[INFO]: Learning rate: {lr}")
    print(f"[INFO]: Training batch size: {batch_size}")
    print(f"[INFO]: Using device: {device}")
    if device.type == "cuda":
        print(f"[INFO]: CUDA device name: {torch.cuda.get_device_name(0)}")

    save_hyperparameters(
        ckpt_dir,
        {
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "val_batch_size": val_batch_size,
            "lr": lr,
            "val_frequency": val_frequency,
            "seed": seed,
            "device": str(device),
        },
    )

    # Separate train and validation dataset instances so train augmentations never leak into val
    train_full_dataset = ETHMugsDataset(root_dir=train_data_root, mode="train")
    val_full_dataset = ETHMugsDataset(root_dir=train_data_root, mode="val")

    indices = list(range(len(train_full_dataset)))
    train_indices, val_indices = train_test_split(
        indices, test_size=0.2, random_state=seed, shuffle=True
    )
    train_dataset = Subset(train_full_dataset, train_indices)
    val_dataset = Subset(val_full_dataset, val_indices)
    test_dataset = ETHMugsDataset(root_dir=test_data_root, mode="test")

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = UNet(in_channels=3, out_channels=1).to(device)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.3, patience=5, cooldown=2
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print("[INFO]: Model and data loaded successfully.")
    print("[INFO]: Starting training...")

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_iou = 0.0

        for i, (images, masks) in enumerate(train_dataloader):
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()

            autocast_ctx = (
                torch.amp.autocast(device_type="cuda", enabled=True)
                if use_amp
                else nullcontext()
            )
            with autocast_ctx:
                outputs = model(images)
                loss = criterion(outputs, masks.float())

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            preds_bin = torch.sigmoid(outputs.detach()) > 0.5
            iou = compute_iou(preds_bin, masks)
            train_loss += loss.item()
            train_iou += iou

            if i % log_frequency == 0:
                print(
                    f"[INFO] Epoch {epoch + 1}/{num_epochs} Batch {i} "
                    f"Loss {loss.item():.4f} IoU {iou:.4f}"
                )

        avg_loss = train_loss / max(len(train_dataloader), 1)
        avg_iou = train_iou / max(len(train_dataloader), 1)
        print(
            f"[INFO] End of Epoch {epoch + 1}: "
            f"Avg Loss {avg_loss:.4f} Avg IoU {avg_iou:.4f}"
        )

        # Save model checkpoint
        ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch + 1}.pth")
        torch.save(model.state_dict(), ckpt_path)
        print(f"[INFO] Saved checkpoint: {ckpt_path}", flush=True)

        # Validation
        if (epoch + 1) % val_frequency == 0 or (epoch + 1) == num_epochs:
            model.eval()
            val_loss = 0.0
            val_iou = 0.0
            with torch.no_grad():
                for val_images, val_masks in val_dataloader:
                    val_images, val_masks = val_images.to(device), val_masks.to(device)
                    autocast_ctx = (
                        torch.amp.autocast(device_type="cuda", enabled=True)
                        if use_amp
                        else nullcontext()
                    )
                    with autocast_ctx:
                        val_outputs = model(val_images)
                        batch_val_loss = criterion(val_outputs, val_masks.float())

                    preds = torch.sigmoid(val_outputs) > 0.5
                    val_loss += batch_val_loss.item()
                    val_iou += compute_iou(preds, val_masks)

            avg_val_loss = val_loss / max(len(val_dataloader), 1)
            avg_val_iou = val_iou / max(len(val_dataloader), 1)
            scheduler.step(avg_val_loss)
            print(
                f"[INFO] Validation Loss: {avg_val_loss:.4f} "
                f"Validation IoU: {avg_val_iou:.4f}"
            )

    # Test inference and Kaggle submission export
    os.makedirs(pred_dir, exist_ok=True)
    image_ids = []
    pred_masks = []
    model.eval()

    with torch.no_grad():
        for i, images in enumerate(test_dataloader):
            images = images.to(device)
            outputs = model(images)
            pred_mask = (torch.sigmoid(outputs) > 0.5).squeeze().cpu().numpy().astype("uint8")
            pred_mask = _unpad_mask(pred_mask)
            image_ids.append(test_dataset.get_image_id(i))
            pred_masks.append(pred_mask)

    csv_path = os.path.join(pred_dir, "submission.csv")
    save_predictions(
        image_ids=image_ids,
        pred_masks=pred_masks,
        save_path=csv_path,
        save_mask_dir=pred_dir,
    )
    print(f"[INFO] Saved predicted masks and submission CSV to: {pred_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Attention U-Net on the ETH Mugs segmentation dataset."
    )
    parser.add_argument(
        "-d",
        "--data_root",
        default="./datasets",
        help="Path to the datasets folder containing train_data/ and test_data/.",
    )
    parser.add_argument(
        "--ckpt_dir",
        default="./checkpoints",
        help="Directory where timestamped model checkpoints will be saved.",
    )
    parser.add_argument(
        "--pred_dir",
        default="./predictions",
        help="Directory where predicted test masks and submission.csv will be saved.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs (default: 10).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Training batch size (default: 8).",
    )
    parser.add_argument(
        "--val_batch_size",
        type=int,
        default=4,
        help="Validation batch size (default: 4).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Initial learning rate (default: 0.001).",
    )
    parser.add_argument(
        "--val_frequency",
        type=int,
        default=1,
        help="Run validation every N epochs (default: 1).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="DataLoader worker processes (default: 4 on CUDA, 0 on CPU).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split and training reproducibility (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dt_string = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    ckpt_dir = os.path.join(args.ckpt_dir, dt_string)
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"[INFO]: Model checkpoints will be saved to: {ckpt_dir}")

    train_data_root = os.path.join(args.data_root, "train_data")
    test_data_root = os.path.join(args.data_root, "test_data")
    if not os.path.exists(train_data_root):
        raise FileNotFoundError(f"Train data root {train_data_root} does not exist.")
    if not os.path.exists(test_data_root):
        raise FileNotFoundError(f"Test data root {test_data_root} does not exist.")

    print(f"[INFO]: Train data root: {train_data_root}")
    print(f"[INFO]: Test data root: {test_data_root}")

    train(
        ckpt_dir=ckpt_dir,
        train_data_root=train_data_root,
        test_data_root=test_data_root,
        pred_dir=args.pred_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        lr=args.lr,
        val_frequency=args.val_frequency,
        num_workers=args.num_workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
