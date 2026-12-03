"""Baseline training script using the simplistic 3-level U-Net on ETH Mugs."""

import argparse
import os
from datetime import datetime

import torch

from src.data.dataset_simplistic import ETHMugsDataset
from src.models.unet_simplistic import UNet
from src.utils import compute_iou, save_predictions, seed_everything


def build_model() -> UNet:
    """Build the simplistic 3-level U-Net baseline model."""
    return UNet(3, 1)


def train(
    ckpt_dir: str,
    train_data_root: str,
    test_data_root: str,
    pred_dir: str = "./predictions",
    num_epochs: int = 1,
    batch_size: int = 1,
    lr: float = 1e-4,
    seed: int = 42,
) -> None:
    """Train the baseline U-Net and generate Kaggle submission predictions."""
    seed_everything(seed)

    test_batch_size = 1
    print(f"[INFO]: Number of training epochs: {num_epochs}")
    print(f"[INFO]: Learning rate: {lr}")
    print(f"[INFO]: Training batch size: {batch_size}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO]: Using device: {device}")

    train_dataset = ETHMugsDataset(root_dir=train_data_root, mode="train")
    test_dataset = ETHMugsDataset(root_dir=test_data_root, mode="test")
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset, batch_size=test_batch_size, shuffle=False
    )

    os.makedirs(pred_dir, exist_ok=True)
    print(f"[INFO]: Saving the predicted segmentation masks to {pred_dir}")

    model = build_model().to(device)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    print("[INFO]: Starting training...")
    for epoch in range(num_epochs):
        model.train()
        print("****************************")
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print("****************************")

        for i, (image, gt_mask) in enumerate(train_dataloader):
            image = image.to(device)
            gt_mask = gt_mask.to(device)

            optimizer.zero_grad()

            logits = model(image)
            loss = criterion(logits, gt_mask.float())

            loss.backward()
            optimizer.step()

            preds = torch.sigmoid(logits.detach()) > 0.5
            iou = compute_iou(preds, gt_mask)
            if i % 10 == 0:
                print(
                    f"Minibatch {i} - Training Loss: {loss.item():.4f} - IoU: {iou:.4f}"
                )

        torch.save(model.state_dict(), os.path.join(ckpt_dir, "last_epoch.pth"))

    # Run inference on test data
    image_ids = []
    pred_masks = []
    model.eval()

    with torch.no_grad():
        for i, test_image in enumerate(test_dataloader):
            test_image = test_image.to(device)
            test_logits = model(test_image)
            pred_mask = (torch.sigmoid(test_logits) > 0.5).squeeze().cpu().numpy().astype("uint8")

            image_ids.append(test_dataset.get_image_id(i))
            pred_masks.append(pred_mask)

    save_predictions(
        image_ids=image_ids,
        pred_masks=pred_masks,
        save_path=os.path.join(pred_dir, "submission.csv"),
        save_mask_dir=pred_dir,
    )
    print(f"[INFO]: Saved submission CSV and masks to {pred_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the baseline simplistic U-Net on the ETH Mugs dataset."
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
        default=1,
        help="Number of training epochs (default: 1).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Training batch size (default: 1).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate for SGD (default: 0.0001).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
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
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
