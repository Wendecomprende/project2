# ETH Mugs Semantic Segmentation (SML 2025 — Project 2)

Binary semantic segmentation of **ETH-branded coffee mugs** in real-world campus scenes, developed for the ETH Zurich course *Stochastics and Machine Learning (SML) 2025 — Project 2*.

Given a `378×252` RGB image containing ETH mugs alongside visual distractors (such as ETH T-shirts and Zurich cantonal-flag mugs), the model predicts a pixel-level binary mask (`1` = ETH mug, `0` = background). All models are trained **from scratch** without pretrained weights and evaluated using **Intersection-over-Union (IoU)**.

> Full problem statement and grading rubric: [docs/SML_2025_Project_2.pdf](docs/SML_2025_Project_2.pdf)

---

## Repository Structure

```text
project2/
├── README.md
├── requirements.txt
├── datasets/
│   ├── train_data/
│   │   ├── rgb/          # 454 training RGB images (378x252)
│   │   └── masks/        # 454 binary ground-truth masks
│   └── test_data/
│       └── rgb/          # 300 test RGB images (378x252)
├── docs/
│   └── SML_2025_Project_2.pdf
├── notebooks/
│   ├── Instructions_GoogleColab.ipynb
│   └── train_unet_simplistic.ipynb
├── scripts/
│   └── job.sh
├── src/
│   ├── __init__.py
│   ├── losses.py
│   ├── train.py
│   ├── train_simplistic.py
│   ├── utils.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   └── dataset_simplistic.py
│   └── models/
│       ├── __init__.py
│       ├── attention.py
│       ├── attention_unet.py
│       ├── init_weights.py
│       ├── layers.py
│       ├── unet3plus.py
│       └── unet_simplistic.py
└── tests/
    └── test_smoke.py
```

*Runtime outputs (`checkpoints/` and `predictions/`) are generated during training/inference and excluded via `.gitignore`.*

---

## Models & Data Pipeline

### Primary Model — Attention U-Net
- **Architecture** ([src/models/attention_unet.py](src/models/attention_unet.py), [src/models/attention.py](src/models/attention.py)): 5-level encoder–decoder U-Net (`64 → 128 → 256 → 512 → 512` channels with bilinear upsampling, ~13.7M parameters) equipped with additive **attention gates** (`AttentionBlock`) on all four skip connections to focus decoder features on ETH mug regions while suppressing background distractors.
- **Data Pipeline** ([src/data/dataset.py](src/data/dataset.py)): Built with `torchvision.transforms.v2`. Images (`378×252`) are padded by `(3, 2)` to `384×256` and standardized with ImageNet channel statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). Training applies `RandomChannelPermutation`, random horizontal/vertical flips, `RandomAffine` (rotation, translation, scale, shear), `ElasticTransform`, and `RandomCrop(256, 256)` with reflect padding. Validation and test modes run deterministically without random augmentations.
- **Training Loop** ([src/train.py](src/train.py)): 80/20 train/validation split, `AdamW` optimizer with `ReduceLROnPlateau` scheduling, `BCEWithLogitsLoss`, and Automatic Mixed Precision (AMP) on CUDA GPUs (with clean CPU fallback).

### Baseline Model — Simplistic U-Net
- **Architecture** ([src/models/unet_simplistic.py](src/models/unet_simplistic.py)): Compact 3-level U-Net (`64 → 128 → 256`, ~1.86M parameters) provided as the course baseline.
- **Data & Training** ([src/data/dataset_simplistic.py](src/data/dataset_simplistic.py), [src/train_simplistic.py](src/train_simplistic.py)): Minimal `ToTensor` + `Normalize((0.5,), (0.5,))` preprocessing, SGD optimizer, and `BCEWithLogitsLoss`.

### Additional Architectures & Losses
- **UNet 3+ Variants** ([src/models/unet3plus.py](src/models/unet3plus.py), [src/models/layers.py](src/models/layers.py), [src/models/init_weights.py](src/models/init_weights.py)): Full-scale skip-connection architectures (`UNet_3Plus`, `UNet_3Plus_DeepSup`, `UNet_3Plus_DeepSup_CGM`) plus a standard 5-level `UNet` with Kaiming weight initialization.
- **Segmentation Losses** ([src/losses.py](src/losses.py)): `DiceLoss`, `BCEDiceLoss`, `IoULoss`, `BCEIoULoss`, `DiceLossUNet`, `CombinedLoss`, and `deep_supervision_loss`.

---

## Setup & Installation

Requires **Python 3.10+** and PyTorch (`>=2.3.0`) / Torchvision (`>=0.18.0`). The dataset is already tracked in `./datasets/`, so no separate data download is needed.

### Using Conda
```bash
conda create -n project2 python=3.11
conda activate project2
pip install --upgrade pip
pip install -r requirements.txt
```

### Using `venv`
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Usage

Run commands from the repository root so package imports (`src.*`) resolve cleanly.

### Local Training — Attention U-Net (Primary)
```bash
python -m src.train -d ./datasets --ckpt_dir ./checkpoints
```

CLI options (run `python -m src.train -h` for full help):
| Flag | Description |
| :--- | :--- |
| `-d`, `--data_root` | Path to the `datasets` folder (default: `./datasets`) |
| `--ckpt_dir` | Directory where timestamped checkpoint folders are saved (default: `./checkpoints`) |
| `--pred_dir` | Directory for predicted test masks and `submission.csv` (default: `./predictions`) |
| `--epochs` | Number of training epochs (default: `10`) |
| `--batch_size` | Training batch size (default: `8`) |
| `--val_batch_size` | Validation batch size (default: `4`) |
| `--lr` | Initial learning rate (default: `0.001`) |
| `--val_frequency` | Run validation every N epochs (default: `1`) |
| `--num_workers` | DataLoader worker count (default: `4` on CUDA, `0` on CPU) |
| `--seed` | Random seed for reproducibility (default: `42`) |

### Local Training — Baseline U-Net
```bash
python -m src.train_simplistic -d ./datasets --ckpt_dir ./checkpoints
```

### SLURM Cluster (ETH Euler / D-INFK Student Cluster)
Submit the batch training job using the provided SLURM script:
```bash
sbatch scripts/job.sh
```
Adjust `#SBATCH` resource directives (GPU request, walltime, memory, and environment activation) in [scripts/job.sh](scripts/job.sh) as needed for your cluster allocation.

### Notebooks & Google Colab
- **Google Colab**: Upload the repository to Google Drive and follow [notebooks/Instructions_GoogleColab.ipynb](notebooks/Instructions_GoogleColab.ipynb) to mount Drive and launch `python -m src.train` on a Colab GPU.
- **Interactive Baseline**: Open [notebooks/train_unet_simplistic.ipynb](notebooks/train_unet_simplistic.ipynb) to step through the baseline U-Net workflow interactively.

---

## Testing

Run the smoke test suite to verify module imports, dataset loading, model forward passes, IoU calculation, and RLE encoding:

```bash
python -m unittest discover -s tests -v
```

---

## Outputs & Submission Format

Each training run produces two sets of gitignored runtime artifacts:

1. **Model Checkpoints** (`checkpoints/<YYYY-MM-DD-HH-MM-SS>/*.pth`): PyTorch `state_dict` weights saved across epochs.
2. **Predictions & Kaggle Submission** (`predictions/`):
   - Binary mask visualizations (`0000_mask.png` … `0299_mask.png`) for qualitative inspection.
   - `submission.csv` formatted for Kaggle evaluation using `mask_to_rle` and `save_predictions` in [src/utils.py](src/utils.py):

     ```csv
     ImageId,EncodedPixels
     0000,14251 12 14502 15 ...
     0001,
     ```

     - `ImageId`: 4-digit zero-padded image ID matching the test filename prefix (e.g., `0000` for `0000_rgb.jpg`).
     - `EncodedPixels`: 1-indexed, column-major (Fortran-order) run-length encoding of foreground (`1`) pixels.

For complete task rules, dataset details, and evaluation criteria, see [docs/SML_2025_Project_2.pdf](docs/SML_2025_Project_2.pdf).
