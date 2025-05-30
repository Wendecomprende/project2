"""Code template for training a model on the ETHMugs dataset."""

import argparse
import os
from datetime import datetime

import torch
from torch.utils.data import DataLoader
from torch import optim

from eth_mugs_dataset import ETHMugsDataset
from utils import IMAGE_SIZE, compute_iou


def build_model():  # TODO: Add your model definition here
    """Build the model."""


def train(
    ckpt_dir: str,
    train_data_root: str,
    val_data_root: str,
):
    """Train function."""
    # Logging and validation settings
    log_frequency = 10
    val_batch_size = 1
    val_frequency = 1

    # TODO: Set your own values for the hyperparameters
    num_epochs = 50
    lr = 1e-4
    train_batch_size = 8
    val_batch_size = 1
    

    print(f"[INFO]: Number of training epochs: {num_epochs}")
    #print(f"[INFO]: Image scale: {image_scale}")
    print(f"[INFO]: Learning rate: {lr}")
    print(f"[INFO]: Training batch size: {train_batch_size}")

    # Choose Device
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Data loaders
    train_dataset = ETHMugsDataset(root_dir=train_data_root, mode="train")
    train_dataloader = DataLoader(train_dataset, train_batch_size, shuffle=True, num_workers=8, pin_memory=True)
    val_dataset = ETHMugsDataset(root_dir=val_data_root, mode="val")
    val_dataloader = DataLoader(val_dataset, val_batch_size, shuffle=False, pin_memory=True, num_workers=8)

    # Define model
    model = torch.hub.load('mateuszbuda/brain-segmentation-pytorch', 'unet', in_channels=3, out_channels=1, init_features=32, pretrained=False)
    model.to(device)

    
    # Define loss function
    criterion = DiceLossUNet()
    
    # Define Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    

    # Define Learning rate scheduler if needed
    scheduler =  torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.3, patience=5, cooldown=2)

    # Define scaler
    scaler = torch.cuda.amp.GradScaler()
    print("[INFO]: Model and data loaded successfully.")
    

    # Training loop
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

        # Save model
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
                    val_iou += compute_iou(val_output, val_gt_mask)
                val_iou /= len(val_dataloader)
                val_iou *= 100
                print(f"[INFO]: Validation IoU: {val_iou:.2f}")

            # Optionally step the scheduler
            scheduler.step(val_iou)


if __name__ == "__main__":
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

    # datetime object containing current date and time
    now = datetime.now()
    dt_string = now.strftime("%Y-%m-%d-%H-%M-%S")
    ckpt_dir = os.path.join(args.ckpt_dir, dt_string)
    os.makedirs(ckpt_dir, exist_ok=True)
    print("[INFO]: Model checkpoints will be saved to:", ckpt_dir)

    # Set data root
    train_data_root = os.path.join(args.data_root, "train_data")
    if not os.path.exists(train_data_root):
        raise FileNotFoundError(f"Train data root {train_data_root} does not exist.")
    print(f"[INFO]: Train data root: {train_data_root}")

    val_data_root = os.path.join(args.data_root, "test_data")
    if not os.path.exists(val_data_root):
        raise FileNotFoundError(f"Validation data root {val_data_root} does not exist.")
    print(f"[INFO]: Validation data root: {val_data_root}")

    train(ckpt_dir, train_data_root, val_data_root)