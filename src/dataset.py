"""BRISCMAT dataset scanning, rotation alignment, preprocessing, and DataLoaders."""

import glob
import os
import re
import cv2
import numpy as np
import scipy.io
import torch
from torch.utils.data import DataLoader, Dataset

IMG_SIZE = 256
CROP_SIZE = 64
NON_MRI_LABEL = 4
NUM_MRI_CLASSES = 4
ALL_CLASS_NAMES = ["No Tumor", "Meningioma", "Glioma", "Pituitary", "Non-MRI"]
MRI_CLASS_NAMES = ["No Tumor", "Meningioma", "Glioma", "Pituitary"]


def numeric_sort_key(fp: str) -> int:
    """Sort Train/train_<N>.mat and Test/test_<N>.mat numerically by integer suffix."""
    nums = re.findall(r"\d+", os.path.basename(str(fp)))
    return int(nums[0]) if nums else 0


def to_rel_briscmat(fp: str) -> str:
    """Normalize a local or Kaggle path to relative 'Train/...' or 'Test/...' form."""
    fp = str(fp).replace("\\", "/")
    for tok in ("/Train/", "/Test/"):
        if tok in fp:
            return tok.strip("/") + "/" + fp.split(tok, 1)[1]
    if fp.startswith(("Train/", "Test/")):
        return fp
    return os.path.basename(fp)


def extract_label(mat_path: str) -> int:
    """Read integer class label from a BRISCMAT .mat file (defaults to NON_MRI_LABEL)."""
    data = scipy.io.loadmat(mat_path)
    for key in ("cjdata.label", "label", "labels", "tumorLabel", "Class", "class"):
        if key in data:
            val = data[key]
            try:
                return int(val[0][0])
            except Exception:
                try:
                    return int(val[0])
                except Exception:
                    return int(val)
    return NON_MRI_LABEL


def scan_briscmat_pool(base_path: str):
    """Scan BRISCMAT Train/ and Test/ folders in exact numeric filename order."""
    train_pool = sorted(
        [p.replace("\\", "/") for p in glob.glob(os.path.join(base_path, "Train", "*.mat"))],
        key=numeric_sort_key,
    )
    test_pool = sorted(
        [p.replace("\\", "/") for p in glob.glob(os.path.join(base_path, "Test", "*.mat"))],
        key=numeric_sort_key,
    )
    if not train_pool or not test_pool:
        raise FileNotFoundError(
            f"Expected Train/*.mat and Test/*.mat inside '{base_path}'. "
            f"Found train={len(train_pool)}, test={len(test_pool)}."
        )
    train_rel_idx = {to_rel_briscmat(f): i for i, f in enumerate(train_pool)}
    test_rel_set = {to_rel_briscmat(f) for f in test_pool}
    return train_pool, test_pool, train_rel_idx, test_rel_set


def load_mat_corrected(
    filepath: str,
    train_rel_idx: dict | None = None,
    test_rel_set: set | None = None,
):
    """Load .mat image, mask, label, and view with exact source-pool orientation correction."""
    mat = scipy.io.loadmat(filepath)
    img_key = "cjdata.image" if "cjdata.image" in mat else "image"
    msk_key = "cjdata.tumorMask" if "cjdata.tumorMask" in mat else "tumorMask"
    lbl_key = "cjdata.label" if "cjdata.label" in mat else "label"
    view_key = "cjdata.view" if "cjdata.view" in mat else "view"

    image = mat[img_key].astype(np.float32)
    mask = mat[msk_key].astype(np.float32) if msk_key in mat else np.zeros_like(image)
    label = int(mat[lbl_key][0][0]) if lbl_key in mat else NON_MRI_LABEL
    try:
        view = max(0, min(int(mat[view_key][0][0]), 4))
    except Exception:
        view = 0

    rel = to_rel_briscmat(filepath)
    if label < NON_MRI_LABEL:
        if test_rel_set is not None and rel in test_rel_set and label == 0:
            if view == 2:
                image = np.rot90(image, 2).copy()
                mask = np.rot90(mask, 2).copy()
            elif view == 3:
                image = np.rot90(image, 1).copy()
                mask = np.rot90(mask, 1).copy()
        elif train_rel_idx is not None and rel in train_rel_idx:
            g = train_rel_idx[rel]
            if 2877 <= g <= 3137:
                image = np.rot90(image, 2).copy()
                mask = np.rot90(mask, 2).copy()
            elif 3138 <= g <= 3460:
                image = np.rot90(image, 1).copy()
                mask = np.rot90(mask, 1).copy()

    return image, mask, label, view


class BriscMatDataset(Dataset):
    """PyTorch Dataset handling 5-class MRI/Non-MRI BRISCMAT slices and masks."""

    def __init__(
        self,
        file_list,
        mode: str = "train",
        img_size: int = IMG_SIZE,
        train_rel_idx: dict | None = None,
        test_rel_set: set | None = None,
    ):
        self.files = list(file_list)
        self.mode = mode
        self.img_size = img_size
        self.train_rel_idx = train_rel_idx
        self.test_rel_set = test_rel_set

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        filepath = self.files[idx]
        image, mask, label, view = load_mat_corrected(
            filepath, train_rel_idx=self.train_rel_idx, test_rel_set=self.test_rel_set
        )

        image = cv2.resize(image, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.float32)

        image = (image - image.min()) / (image.max() - image.min() + 1e-8)

        if self.mode == "train":
            if np.random.rand() > 0.5:
                image = np.fliplr(image).copy()
                mask = np.fliplr(mask).copy()
            if np.random.rand() > 0.5:
                image = np.flipud(image).copy()
                mask = np.flipud(mask).copy()
            if np.random.rand() > 0.5:
                k = np.random.randint(1, 4)
                image = np.rot90(image, k).copy()
                mask = np.rot90(mask, k).copy()
            if np.random.rand() > 0.6:
                h, w = image.shape
                margin = int(0.1 * h)
                y0 = np.random.randint(0, margin)
                x0 = np.random.randint(0, margin)
                y1 = np.random.randint(h - margin, h)
                x1 = np.random.randint(w - margin, w)
                image = cv2.resize(image[y0:y1, x0:x1], (w, h))
                mask = cv2.resize(mask[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_NEAREST)
            image = np.clip(image * np.random.uniform(0.85, 1.15), 0, 1)
            if np.random.rand() > 0.7:
                image = np.clip(
                    image + np.random.normal(0, 0.02, image.shape).astype(np.float32), 0, 1
                )

        image = np.expand_dims(image, 0).astype(np.float32)
        mask = np.expand_dims(mask, 0).astype(np.float32)

        return (
            torch.tensor(image),
            torch.tensor(mask),
            torch.tensor(label, dtype=torch.long),
            torch.tensor(view, dtype=torch.long),
        )


def make_loaders(
    tr_files,
    va_files,
    te_files,
    batch_size: int = 16,
    device: str = "cpu",
    num_workers: int = 0,
    img_size: int = IMG_SIZE,
    train_rel_idx: dict | None = None,
    test_rel_set: set | None = None,
):
    tr_ds = BriscMatDataset(
        tr_files, mode="train", img_size=img_size, train_rel_idx=train_rel_idx, test_rel_set=test_rel_set
    )
    va_ds = BriscMatDataset(
        va_files, mode="val", img_size=img_size, train_rel_idx=train_rel_idx, test_rel_set=test_rel_set
    )
    te_ds = BriscMatDataset(
        te_files, mode="test", img_size=img_size, train_rel_idx=train_rel_idx, test_rel_set=test_rel_set
    )
    kw = {"num_workers": num_workers, "pin_memory": (device == "cuda")}
    if num_workers > 0:
        kw["persistent_workers"] = True
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, **kw)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, **kw)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, **kw)
    return tr_ds, va_ds, te_ds, tr_loader, va_loader, te_loader
