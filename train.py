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

import os
from PIL import Image
import numpy as np
import pandas as pd

from custom_unet import UNet

def save_predictions(image_ids, pred_masks, save_path):
    # For Kaggle: save a CSV with image ids and encoded masks or file names
    df = pd.DataFrame({'id': image_ids, 'predicted': pred_masks})
    df.to_csv(save_path, index=False)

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

    num_epochs = 10
    lr = 0.001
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
    tests_dataset = ETHMugsDataset(root_dir=train_data_root, mode="test")

    train_dataloader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True, num_workers=8, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False, num_workers=8, pin_memory=True)
    test_dataloader = DataLoader(tests_dataset, batch_size=1, shuffle=False, num_workers=8, pin_memory=True)
    model = UNet(in_channels=3, out_channels=1)
    model.to(device)

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.3, patience=5, cooldown=2)
    scaler = torch.amp.GradScaler()

    print("[INFO]: Model and data loaded successfully.")
    print("[INFO]: Starting training...")

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_iou = 0.0
        for i, (images, masks) in enumerate(train_dataloader):
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type):
                outputs = model(images)
                loss = criterion(outputs, masks.float())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            preds_bin = (torch.sigmoid(outputs) > 0.5).cpu().numpy().astype(int)
            masks_bin = (masks.cpu().numpy() > 0.5).astype(int)


            # Compute IoU for this batch
            
            iou = compute_iou(preds_bin, masks_bin)
            train_loss += loss.item()
            train_iou += iou

            if i % 10 == 0:
                print(f"[INFO] Epoch {epoch+1} Batch {i} Loss {loss.item():.4f} IoU {iou:.4f}")

        avg_loss = train_loss / len(train_dataloader)
        avg_iou = train_iou / len(train_dataloader)
        print(f"[INFO] End of Epoch {epoch+1}: Avg Loss {avg_loss:.4f} Avg IoU {avg_iou:.4f}")

        # Save model checkpoint
        ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), ckpt_path)
        print(f"[INFO] Saved checkpoint: {ckpt_path}", flush=True)

        # Validation (periodically)
        if epoch % val_frequency == 0:
            model.eval()
            val_iou = 0.0
            with torch.no_grad():
                for val_images, val_masks in val_dataloader:
                    val_images, val_masks = val_images.to(device), val_masks.to(device)
                    with torch.amp.autocast(device_type=device.type):
                        val_outputs = model(val_images)
                    preds = (torch.sigmoid(val_outputs) > 0.5).int()
                    iou = compute_iou(preds.cpu().numpy(), val_masks.cpu().numpy())
                    val_iou += iou
            val_iou /= len(val_dataloader)
            print(f"[INFO] Validation IoU: {val_iou:.4f}")

    with torch.no_grad():
        for i, (images, _) in enumerate(test_dataloader):  # test_dataloader should load test images
            images = images.to(device)
            outputs = model(images)
            preds = (torch.sigmoid(outputs) > 0.5).squeeze().cpu().numpy().astype('uint8')
            # Save mask as PNG
            mask_img = Image.fromarray(preds * 255)
            mask_path = os.path.join(out_dir, f"{i:04d}_mask.png")
            mask_img.save(mask_path)
            image_ids.append(f"{i:04d}")
            pred_masks.append(mask_path)  # or encode mask as needed for Kaggle

    # Save CSV for Kaggle
    csv_path = os.path.join(out_dir, 'submission.csv')
    save_predictions(image_ids, pred_masks, save_path=csv_path)
    print(f"[INFO] Saved submission CSV: {csv_path}")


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
    #check_pipline(ckpt_dir, train_data_root)
    train(ckpt_dir, train_data_root)