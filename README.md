# BrainTumorNetV3 — Reproducibility Package (M-06)

Code, model configurations, preprocessing scripts, split indices, random seeds, and trained weights for **BrainTumorNetV3** (`1,116,967` parameters / ~`1.12M`).

---

## Repository Contents

```text
BrainTumorNetV3/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── configs/
│   ├── braintumornet_v3.json          # Model config, preprocessing, loss weights, thresholds, seed=42
│   └── baselines_n05.json             # Fixed protocol config for N-05 segmentation baselines
├── src/
│   ├── __init__.py
│   ├── dataset.py                     # .mat loading, source-pool rotation fix, normalization & augmentations
│   ├── splits.py                      # Original random_state=42 split & N-01 pHash+ResNet18 group-aware splits
│   ├── model.py                       # BrainTumorNetV3 (supports joint, cls_only, seg_only & module ablation flags)
│   ├── losses.py                      # Multi-task loss (1.5 gate + 1.0 cls + 1.0 seg + 0.3 aux + 0.8 crop)
│   ├── train.py                       # Training CLI
│   ├── evaluate.py                    # Gate, Global/ROI/Ensemble cls, Seg & latency evaluation CLI
│   └── baselines.py                   # N-05 CustomAttentionUNet + SMP ResNet-18 baselines CLI
├── splits/
│   ├── original_split_seed42.json     # Exact reproduction of train_test_split(random_state=42) (5051/1263/1306)
│   ├── n01_group_splits.json          # 5-fold StratifiedGroupKFold over 7,568 pseudo-patients
│   ├── n01_leakage_audit.json         # N-01 near-duplicate audit metadata
│   └── n01_cross_partition_pairs.csv  # 35 confirmed cross-partition pairs (pHash<=10 & cos>=0.95)
└── weights/
    ├── primary_group_aware_best.pth   # Fold 0 primary BrainTumorNetV3 checkpoint (seed=42)
    ├── cv_fold1_best.pth              # Fold 1 CV checkpoint (seed=43)
    ├── cv_fold2_best.pth              # Fold 2 CV checkpoint (seed=44)
    ├── cv_fold3_best.pth              # Fold 3 CV checkpoint (seed=45)
    ├── cv_fold4_best.pth              # Fold 4 CV checkpoint (seed=46)
    ├── complementary_original_best.pth# Original random_state=42 split checkpoint (seed=42)
    ├── n06_cls_only_best.pth          # Single-task classification control checkpoint (seed=42)
    └── n06_seg_only_best.pth          # Single-task segmentation control checkpoint (seed=42)
```

---

## 1. Environment Setup

Requires **Python >= 3.10**.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. Dataset Sources & Layout (BRISCMAT)

- **BRISCMAT (.mat combined dataset):** https://www.kaggle.com/datasets/vivanrv/briscmat-brain-tumour-mri-dataset-2026
- **BRISC (source brain tumor MRI dataset, *Scientific Data*):** https://www.nature.com/articles/s41597-026-06753-y (DOI: `10.1038/s41597-026-06753-y`)
- **Non-MRI negative images source (Kaggle):** https://www.kaggle.com/datasets/ezzzio/random-images

Download **BRISCMAT** (`7,620` `.mat` slices = `6,314` `Train/` + `1,306` `Test/`) and place it locally as:

```text
/path/to/BriscMat/
├── Train/
│   └── train_1.mat ... train_6314.mat
└── Test/
    └── test_1.mat ... test_1306.mat
```

Labels: `0: No Tumor`, `1: Meningioma`, `2: Glioma`, `3: Pituitary`, `4: Non-MRI`.

---

## 3. Exact Reproducibility Commands

### Reproduce / Verify Split Indices (`random_state=42` & 5-Fold `StratifiedGroupKFold`)

```bash
python -m src.splits --data-dir /path/to/BriscMat --mode both
```

### Evaluate Saved Weights (Inference Only)

Group-aware primary model (**Fold 0**):
```bash
python -m src.evaluate \
  --data-dir /path/to/BriscMat \
  --weights weights/primary_group_aware_best.pth \
  --split group_aware \
  --fold 0 \
  --benchmark
```

Remaining CV folds (`--fold 1..4` with `weights/cv_fold1_best.pth` .. `weights/cv_fold4_best.pth`) and original `random_state=42` split:
```bash
python -m src.evaluate \
  --data-dir /path/to/BriscMat \
  --weights weights/complementary_original_best.pth \
  --split original
```

### Train from Scratch

Primary **Fold 0** (`group_aware`, `seed=42`, `120` epochs):
```bash
python -m src.train \
  --data-dir /path/to/BriscMat \
  --split group_aware \
  --fold 0 \
  --epochs 120 \
  --seed 42 \
  --output-dir runs
```

Original `random_state=42` split:
```bash
python -m src.train \
  --data-dir /path/to/BriscMat \
  --split original \
  --epochs 120 \
  --seed 42 \
  --output-dir runs
```

Single-task controls (`N-06`):
```bash
python -m src.train --data-dir /path/to/BriscMat --split group_aware --fold 0 --task-mode cls_only --no-roi --seed 42
python -m src.train --data-dir /path/to/BriscMat --split group_aware --fold 0 --task-mode seg_only --no-roi --seed 42
```

Segmentation baselines (`N-05`):
```bash
python -m src.baselines --data-dir /path/to/BriscMat --arch AttentionUNet --encoder-weights none --fold 0 --seed 42
python -m src.baselines --data-dir /path/to/BriscMat --arch UNetPlusPlus --encoder-weights imagenet --fold 0 --seed 42
```

---

## 4. Citation / DOI

- **Code & Weights DOI (Zenodo):** `<Add Zenodo DOI after tagging GitHub release>`
- **BRISCMAT Dataset:** https://www.kaggle.com/datasets/vivanrv/briscmat-brain-tumour-mri-dataset-2026https://www.kaggle.com/datasets/ezzzio/random-images
- **BRISC Paper (*Scientific Data*):** https://www.nature.com/articles/s41597-026-06753-y (`10.1038/s41597-026-06753-y`)
- **Non-MRI Images Dataset:** https://www.kaggle.com/datasets/ezzzio/random-images
