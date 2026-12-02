"""Smoke test suite for the ETH Mugs semantic segmentation repository."""

import csv
import importlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]


def _create_synthetic_split(root: Path, num_images: int = 2, with_masks: bool = True) -> None:
    """Create synthetic 378x252 (W x H) RGB images and optional binary masks."""
    rgb_dir = root / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    if with_masks:
        mask_dir = root / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    for idx in range(num_images):
        img_id = f"{idx:04d}"
        rgb = rng.integers(0, 256, size=(252, 378, 3), dtype=np.uint8)
        Image.fromarray(rgb, mode="RGB").save(rgb_dir / f"{img_id}_rgb.jpg")
        if with_masks:
            mask = np.zeros((252, 378), dtype=np.uint8)
            mask[60:180, 100:260] = 255
            Image.fromarray(mask, mode="L").save(mask_dir / f"{img_id}_mask.png")


class TestModuleImports(unittest.TestCase):
    """Verify all src.* modules import cleanly without errors."""

    MODULES = [
        "src",
        "src.data",
        "src.data.dataset",
        "src.data.dataset_simplistic",
        "src.losses",
        "src.models",
        "src.models.attention",
        "src.models.attention_unet",
        "src.models.init_weights",
        "src.models.layers",
        "src.models.unet3plus",
        "src.models.unet_simplistic",
        "src.train",
        "src.train_simplistic",
        "src.utils",
    ]

    def test_all_src_modules_import(self):
        for module_name in self.MODULES:
            with self.subTest(module=module_name):
                mod = importlib.import_module(module_name)
                self.assertIsNotNone(mod)


class TestModelForwardPasses(unittest.TestCase):
    """Verify forward passes of primary, baseline, and UNet 3+ models."""

    def test_attention_unet_forward(self):
        from src.models.attention_unet import UNet as AttentionUNet

        model = AttentionUNet(in_channels=3, out_channels=1).eval()
        with torch.no_grad():
            for h, w in ((256, 256), (256, 384)):
                x = torch.randn(1, 3, h, w)
                y = model(x)
                self.assertEqual(y.shape, (1, 1, h, w))
                self.assertTrue(torch.isfinite(y).all())

    def test_simplistic_unet_forward(self):
        from src.models.unet_simplistic import UNet as SimplisticUNet

        model = SimplisticUNet(n_channels=3, n_classes=1).eval()
        with torch.no_grad():
            x = torch.randn(1, 3, 252, 378)
            y = model(x)
            self.assertEqual(y.shape, (1, 1, 252, 378))
            self.assertTrue(torch.isfinite(y).all())

    def test_unet3plus_forward(self):
        from src.models.unet3plus import UNet_3Plus

        model = UNet_3Plus(in_channels=3, n_classes=1, feature_scale=4).eval()
        with torch.no_grad():
            x = torch.randn(1, 3, 64, 64)
            y = model(x)
            self.assertEqual(y.shape, (1, 1, 64, 64))
            self.assertTrue(torch.isfinite(y).all())
            self.assertGreaterEqual(float(y.min()), 0.0)
            self.assertLessEqual(float(y.max()), 1.0)


class TestLosses(unittest.TestCase):
    """Verify segmentation losses produce finite outputs and distinct IoU vs Dice."""

    def test_dice_iou_and_bce_iou_losses(self):
        from src.losses import BCEIoULoss, DiceLoss, IoULoss

        # Deterministic case without sigmoid: pr=[1, 1, 0, 0], gt=[1, 0, 0, 0]
        # Dice = 2*1 / (2 + 1) = 2/3 -> DiceLoss = 1/3
        # IoU  = 1 / (2 + 1 - 1) = 1/2 -> IoULoss = 1/2
        pr_prob = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
        gt = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])

        dice_raw = DiceLoss(activation=None)(pr_prob, gt)
        iou_raw = IoULoss(activation=None)(pr_prob, gt)
        self.assertTrue(torch.isfinite(dice_raw))
        self.assertTrue(torch.isfinite(iou_raw))
        self.assertAlmostEqual(float(dice_raw), 1.0 / 3.0, places=5)
        self.assertAlmostEqual(float(iou_raw), 0.5, places=5)
        self.assertNotAlmostEqual(float(dice_raw), float(iou_raw), places=3)

        # Logits with default sigmoid activation
        logits = torch.tensor([[[[2.0, 1.0], [-1.0, -2.0]]]])
        dice_loss = DiceLoss()(logits, gt)
        iou_loss = IoULoss()(logits, gt)
        bce_iou_loss = BCEIoULoss()(logits, gt)

        for loss_val in (dice_loss, iou_loss, bce_iou_loss):
            self.assertEqual(loss_val.ndim, 0)
            self.assertTrue(torch.isfinite(loss_val))

        self.assertGreater(float(iou_loss), float(dice_loss))
        expected_bce = torch.nn.BCEWithLogitsLoss()(logits, gt)
        self.assertAlmostEqual(
            float(bce_iou_loss), float(iou_loss + expected_bce), places=5
        )


class TestUtils(unittest.TestCase):
    """Verify compute_iou, mask_to_rle, and save_predictions utilities."""

    def test_compute_iou_input_types(self):
        from src.utils import compute_iou

        pred_bool = np.array([[True, True], [False, False]], dtype=bool)
        gt_bool = np.array([[True, False], [True, False]], dtype=bool)
        expected = 1.0 / 3.0

        # bool numpy
        self.assertAlmostEqual(compute_iou(pred_bool, gt_bool), expected, places=5)
        # int numpy
        self.assertAlmostEqual(
            compute_iou(pred_bool.astype(np.int64), gt_bool.astype(np.int64)),
            expected,
            places=5,
        )
        # float numpy (thresholded at 0.5)
        pred_float = np.array([[0.9, 0.7], [0.2, 0.1]], dtype=np.float32)
        gt_float = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        self.assertAlmostEqual(compute_iou(pred_float, gt_float), expected, places=5)
        # PyTorch tensors (bool and float)
        self.assertAlmostEqual(
            compute_iou(torch.from_numpy(pred_bool), torch.from_numpy(gt_bool)),
            expected,
            places=5,
        )
        self.assertAlmostEqual(
            compute_iou(torch.from_numpy(pred_float), torch.from_numpy(gt_float)),
            expected,
            places=5,
        )
        # Identical masks -> 1.0
        self.assertAlmostEqual(compute_iou(pred_bool, pred_bool), 1.0, places=5)

    def test_mask_to_rle_empty_and_column_major(self):
        from src.utils import mask_to_rle

        empty = np.zeros((4, 4), dtype=np.uint8)
        self.assertEqual(mask_to_rle(empty), "")

        # 3x3 mask with foreground at (row=0, col=1) and (row=1, col=1) and (row=2, col=2)
        # Fortran (column-major) 1-based indices:
        # col 0: 1,2,3 -> [0,0,0]
        # col 1: 4,5,6 -> [1,1,0] -> run "4 2"
        # col 2: 7,8,9 -> [0,0,1] -> run "9 1"
        mask = np.zeros((3, 3), dtype=np.uint8)
        mask[0, 1] = 1
        mask[1, 1] = 1
        mask[2, 2] = 1
        self.assertEqual(mask_to_rle(mask), "4 2 9 1")

    def test_save_predictions_csv_and_pngs(self):
        from src.utils import save_predictions

        m0 = np.zeros((3, 3), dtype=np.uint8)
        m0[0, 1] = 1
        m0[1, 1] = 1
        m1 = np.zeros((3, 3), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "submission.csv")
            mask_dir = os.path.join(tmpdir, "masks")
            save_predictions(
                image_ids=["0000", "0001"],
                pred_masks=[m0, m1],
                save_path=csv_path,
                save_mask_dir=mask_dir,
            )

            self.assertTrue(os.path.isfile(csv_path))
            with open(csv_path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))

            self.assertEqual(rows[0], ["ImageId", "EncodedPixels"])
            self.assertEqual(rows[1], ["0000", "4 2"])
            self.assertEqual(rows[2], ["0001", ""])

            p0 = os.path.join(mask_dir, "0000_mask.png")
            p1 = os.path.join(mask_dir, "0001_mask.png")
            self.assertTrue(os.path.isfile(p0))
            self.assertTrue(os.path.isfile(p1))

            arr0 = np.asarray(Image.open(p0))
            arr1 = np.asarray(Image.open(p1))
            self.assertEqual(arr0.shape, (3, 3))
            self.assertEqual(set(np.unique(arr0).tolist()), {0, 255})
            self.assertEqual(arr1.shape, (3, 3))
            self.assertEqual(set(np.unique(arr1).tolist()), {0})


class TestDatasets(unittest.TestCase):
    """Verify ETHMugsDataset (primary and simplistic) in train, val, and test modes."""

    def test_primary_dataset_modes(self):
        from src.data.dataset import ETHMugsDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_root = root / "train_data"
            test_root = root / "test_data"
            _create_synthetic_split(train_root, num_images=2, with_masks=True)
            _create_synthetic_split(test_root, num_images=2, with_masks=False)

            train_ds = ETHMugsDataset(str(train_root), mode="train")
            self.assertEqual(len(train_ds), 2)
            self.assertEqual(train_ds.get_image_id(0), "0000")
            img_tr, mask_tr = train_ds[0]
            self.assertEqual(img_tr.shape, (3, 256, 256))
            self.assertEqual(mask_tr.shape, (1, 256, 256))
            self.assertEqual(img_tr.dtype, torch.float32)
            self.assertEqual(mask_tr.dtype, torch.float32)
            self.assertTrue(set(torch.unique(mask_tr).tolist()).issubset({0.0, 1.0}))

            val_ds = ETHMugsDataset(str(train_root), mode="val")
            img_val1, mask_val1 = val_ds[0]
            img_val2, mask_val2 = val_ds[0]
            self.assertEqual(img_val1.shape, (3, 256, 384))
            self.assertEqual(mask_val1.shape, (1, 256, 384))
            self.assertEqual(img_val1.dtype, torch.float32)
            self.assertEqual(mask_val1.dtype, torch.float32)
            self.assertTrue(torch.equal(img_val1, img_val2))
            self.assertTrue(torch.equal(mask_val1, mask_val2))

            test_ds = ETHMugsDataset(str(test_root), mode="test")
            self.assertEqual(len(test_ds), 2)
            self.assertEqual(test_ds.get_image_id(1), "0001")
            img_te = test_ds[0]
            self.assertEqual(img_te.shape, (3, 256, 384))
            self.assertEqual(img_te.dtype, torch.float32)

            with self.assertRaises(ValueError):
                ETHMugsDataset(str(train_root), mode="invalid")

    def test_simplistic_dataset_modes(self):
        from src.data.dataset_simplistic import ETHMugsDataset as SimplisticDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_root = root / "train_data"
            test_root = root / "test_data"
            _create_synthetic_split(train_root, num_images=2, with_masks=True)
            _create_synthetic_split(test_root, num_images=2, with_masks=False)

            for mode in ("train", "val"):
                ds = SimplisticDataset(str(train_root), mode=mode)
                self.assertEqual(len(ds), 2)
                img, mask = ds[0]
                self.assertEqual(img.shape, (3, 252, 378))
                self.assertEqual(mask.shape, (1, 252, 378))
                self.assertEqual(img.dtype, torch.float32)
                self.assertEqual(mask.dtype, torch.float32)
                self.assertTrue(set(torch.unique(mask).tolist()).issubset({0.0, 1.0}))

            test_ds = SimplisticDataset(str(test_root), mode="test")
            self.assertEqual(len(test_ds), 2)
            self.assertEqual(test_ds.get_image_id(0), "0000")
            img_te = test_ds[0]
            self.assertEqual(img_te.shape, (3, 252, 378))
            self.assertEqual(img_te.dtype, torch.float32)

            with self.assertRaises(ValueError):
                SimplisticDataset(str(train_root), mode="invalid")


class TestCLIHelp(unittest.TestCase):
    """Verify CLI -h help flags for training entry points."""

    def test_train_cli_help(self):
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "src.train", "-h"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in ("--data_root", "--ckpt_dir", "--pred_dir", "--epochs", "--batch_size", "--lr"):
            self.assertIn(flag, proc.stdout)

    def test_train_simplistic_cli_help(self):
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "src.train_simplistic", "-h"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in ("--data_root", "--ckpt_dir", "--pred_dir", "--epochs", "--batch_size", "--lr"):
            self.assertIn(flag, proc.stdout)


if __name__ == "__main__":
    unittest.main()
