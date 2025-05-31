"""Code template for training a model on the ETHMugs dataset."""

import argparse
import os
from datetime import datetime

import torch
from torch.utils.data import DataLoader, Subset
from torch import optim
from sklearn.model_selection import train_test_split
from tqdm import tqdm as tq

from eth_mugs_dataset_cleaned import ETHMugsDataset
from utils import IMAGE_SIZE, compute_iou
from eth_mugs_dataset_cleaned import ETHMugsDataset
import matplotlib.pyplot as plt
import torch

def check_pipline(ckpt_dir: str, train_data_root: str):
    dataset = ETHMugsDataset(root_dir="./datasets/train_data", mode="train")

    for i in range(5):
        image, mask = dataset[i]
        print(f"Sample {i}:")
        print(f"  Image shape: {image.shape}, dtype: {image.dtype}, min: {image.min()}, max: {image.max()}")
        print(f"  Mask shape: {mask.shape}, dtype: {mask.dtype}, unique values: {torch.unique(mask)}")
        plt.subplot(1,2,1)
        plt.imshow(image.permute(1,2,0).cpu())
        plt.title("Image")
        plt.subplot(1,2,2)
        plt.imshow(mask.squeeze().cpu(), cmap="gray")
        plt.title("Mask")
        plt.show()

def train(ckpt_dir: str, train_data_root: str):
    """Train function."""
    log_frequency = 10
    val_batch_size = 3
    val_frequency = 5

    num_epochs = 20
    lr = 1e-4
    train_batch_size = 8

    print(f"[INFO]: Number of training epochs: {num_epochs}")
    print(f"[INFO]: Learning rate: {lr}")
    print(f"[INFO]: Training batch size: {train_batch_size}")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"[INFO]: Using device: {device}")
    if device.type == "cuda":
        print(f"[INFO]: CUDA device name: {torch.cuda.get_device_name(0)}")

    # Lade gesamtes Dataset
    full_dataset = ETHMugsDataset(root_dir=train_data_root, mode="train")

    # Train/Val-Split
    train_indices, val_indices = train_test_split(
        list(range(len(full_dataset))), test_size=0.2, random_state=42, shuffle=True
    )
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    train_dataloader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True, num_workers=8, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False, num_workers=8, pin_memory=True)

    model = torch.hub.load('mateuszbuda/brain-segmentation-pytorch', 'unet', in_channels=3, out_channels=1, init_features=32, pretrained=False)
    model.to(device)

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.3, patience=5, cooldown=2)
    scaler = torch.cuda.amp.GradScaler()

    print("[INFO]: Model and data loaded successfully.")
    print("[INFO]: Starting training...")

    for epoch in range(num_epochs):
        train_loss = 0.0
        model.train()

        bar = tq(train_dataloader, postfix={"train_loss": 0.0})
        for image, gt_mask in bar:
            image = image.to(device)
            gt_mask = gt_mask.to(device)

            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                output = model(image)
                loss = criterion(output, gt_mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        train_loss /= len(train_dataloader)
        print(f"[INFO]: Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f}")

        torch.save(model.state_dict(), os.path.join(ckpt_dir, "last_epoch.pth"))

        if epoch % val_frequency == 0:
            model.eval()
            val_iou = 0.0
            with torch.no_grad():
                for val_image, val_gt_mask in val_dataloader:
                    val_image = val_image.to(device)
                    val_gt_mask = val_gt_mask.to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.float16):
                        val_output = model(val_image)
                    # Apply sigmoid and threshold
                    pred_mask = (torch.sigmoid(val_output) > 0.5).int()
                    gt_mask = (val_gt_mask > 0.5).int()
                    # Remove batch and channel dimensions if present
                    pred_mask_np = pred_mask.squeeze().cpu().numpy().astype(int)
                    gt_mask_np = gt_mask.squeeze().cpu().numpy().astype(int)
                    val_iou += compute_iou(pred_mask_np, gt_mask_np)
                val_iou /= len(val_dataloader)
                val_iou *= 100
                print(f"[INFO]: Validation IoU: {val_iou:.2f}")


if __name__ == "__main__":
    print(torch.cuda.is_available())
    parser = argparse.ArgumentParser(description="SML Project 2.")
    parser.add_argument(
        "-d",
        "--data_root",
        default="./datasets",
        help="Path to the datasets folder.",
    )
    parser.add_argument(
        "--ckpt_dir",
        default="./checkpoints",
        help="Path to save the model checkpoints to.",
    )
    args = parser.parse_args()


    now = datetime.now()
    dt_string = now.strftime("%Y-%m-%d-%H-%M-%S")
    ckpt_dir = os.path.join(args.ckpt_dir, dt_string)
    os.makedirs(ckpt_dir, exist_ok=True)
    print("[INFO]: Model checkpoints will be saved to:", ckpt_dir)

    train_data_root = os.path.join(args.data_root, "train_data")
    if not os.path.exists(train_data_root):
        raise FileNotFoundError(f"Train data root {train_data_root} does not exist.")
    print(f"[INFO]: Train data root: {train_data_root}")
    check_pipline(ckpt_dir, train_data_root)
    train(ckpt_dir, train_data_root)