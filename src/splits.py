"""Split loading, exact original random_state=42 split reproduction, and N-01 group-aware leakage audit."""

import argparse
import json
import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.fft import dct
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
import torchvision.models as tv_models
from tqdm import tqdm

try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False

from .dataset import (
    ALL_CLASS_NAMES,
    extract_label,
    load_mat_corrected,
    scan_briscmat_pool,
    to_rel_briscmat,
)


def resolve_split_files(
    data_dir: str,
    split_mode: str = "group_aware",
    fold: int = 0,
    group_splits_path: str = "splits/n01_group_splits.json",
    orig_splits_path: str = "splits/original_split_seed42.json",
):
    """Resolve train/val/test absolute paths and pool maps for rotation correction."""
    train_pool, test_pool, train_rel_idx, test_rel_set = scan_briscmat_pool(data_dir)

    if split_mode == "group_aware":
        with open(group_splits_path, "r", encoding="utf-8") as f:
            folds = json.load(f)
        fd = folds[str(fold)]
        tr_rel, va_rel, te_rel = fd["train"], fd["val"], fd["test"]
    elif split_mode == "original":
        with open(orig_splits_path, "r", encoding="utf-8") as f:
            orig = json.load(f)
        tr_rel, va_rel, te_rel = orig["train"], orig["val"], orig["test"]
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")

    def _join(rel_list):
        return [os.path.join(data_dir, to_rel_briscmat(p)).replace("\\", "/") for p in rel_list]

    return (
        _join(tr_rel),
        _join(va_rel),
        _join(te_rel),
        train_rel_idx,
        test_rel_set,
    )


def generate_original_split(data_dir: str, out_json: str, val_split: float = 0.20, seed: int = 42):
    """Reproduce exact train_test_split(test_size=0.20, random_state=42, stratify=...) partition."""
    train_pool, test_pool, _, _ = scan_briscmat_pool(data_dir)
    train_labels = [extract_label(f) for f in train_pool]
    tr_files, va_files = train_test_split(
        train_pool, test_size=val_split, random_state=seed, stratify=train_labels
    )
    payload = {
        "description": "Exact reproduction of train_test_split(test_size=0.20, random_state=42, stratify=orig_train_labels).",
        "seed": seed,
        "val_split": val_split,
        "counts": {"train": len(tr_files), "val": len(va_files), "test": len(test_pool)},
        "train": [to_rel_briscmat(f) for f in tr_files],
        "val": [to_rel_briscmat(f) for f in va_files],
        "test": [to_rel_briscmat(f) for f in test_pool],
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved original split -> {out_json} (train={len(tr_files)}, val={len(va_files)}, test={len(test_pool)})")
    return payload


def run_n01_leakage_audit_and_group_splits(
    data_dir: str,
    out_splits_json: str,
    out_audit_json: str,
    out_pairs_csv: str,
    phash_thresh: int = 10,
    cos_thresh: float = 0.95,
    n_folds: int = 5,
    seed: int = 42,
):
    """Run N-01 near-duplicate audit (16x16 pHash + ResNet-18 cosine) & 5-fold StratifiedGroupKFold."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_pool, test_pool, train_rel_idx, test_rel_set = scan_briscmat_pool(data_dir)
    all_files = train_pool + test_pool
    all_labels = [extract_label(f) for f in all_files]

    net = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()
    net = net.to(device).eval()

    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    phash_list, emb_list, batch_imgs = [], [], []
    with torch.no_grad():
        for fp in tqdm(all_files, desc="N-01 Hash+Embed"):
            img, _, _, _ = load_mat_corrected(fp, train_rel_idx=train_rel_idx, test_rel_set=test_rel_set)
            img_norm = (img - img.min()) / (img.max() - img.min() + 1e-8)
            img_u8 = (np.clip(img_norm, 0, 1) * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_u8).convert("L")
            if HAS_IMAGEHASH:
                bits = imagehash.phash(pil_img, hash_size=16).hash.flatten().astype(np.uint8)
            else:
                arr = np.asarray(pil_img.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32)
                d = dct(dct(arr, axis=0), axis=1)[:16, :16]
                bits = (d > np.median(d)).flatten().astype(np.uint8)
            phash_list.append(bits)

            batch_imgs.append(cv2.resize(img_norm, (224, 224), interpolation=cv2.INTER_LINEAR))
            if len(batch_imgs) == 64:
                x = torch.tensor(np.array(batch_imgs), dtype=torch.float32, device=device).unsqueeze(1).repeat(1, 3, 1, 1)
                emb_list.append(F.normalize(net((x - mean_t) / std_t), dim=1).cpu().numpy())
                batch_imgs = []
        if batch_imgs:
            x = torch.tensor(np.array(batch_imgs), dtype=torch.float32, device=device).unsqueeze(1).repeat(1, 3, 1, 1)
            emb_list.append(F.normalize(net((x - mean_t) / std_t), dim=1).cpu().numpy())

    phash_bits = np.vstack(phash_list).astype(np.uint8)
    cnn_embeds = np.vstack(emb_list).astype(np.float32)

    h_pm = phash_bits.astype(np.float32) * 2.0 - 1.0
    hamming_mat = ((256.0 - (torch.tensor(h_pm, device=device) @ torch.tensor(h_pm, device=device).T)) * 0.5).round().cpu().numpy().astype(np.int16)
    cos_mat = (torch.tensor(cnn_embeds, device=device) @ torch.tensor(cnn_embeds, device=device).T).cpu().numpy().astype(np.float32)

    n_tr_pool = len(train_pool)
    tr_te_ham = hamming_mat[:n_tr_pool, n_tr_pool:]
    tr_te_cos = cos_mat[:n_tr_pool, n_tr_pool:]

    pair_rows = []
    for te_j in range(len(test_pool)):
        conf_i = np.where((tr_te_ham[:, te_j] <= phash_thresh) & (tr_te_cos[:, te_j] >= cos_thresh))[0]
        if len(conf_i) > 0:
            best_i = conf_i[np.argmax(tr_te_cos[conf_i, te_j])]
            pair_rows.append(
                {
                    "test_file": os.path.basename(test_pool[te_j]),
                    "test_label": ALL_CLASS_NAMES[all_labels[n_tr_pool + te_j]],
                    "train_file": os.path.basename(train_pool[best_i]),
                    "train_label": ALL_CLASS_NAMES[all_labels[best_i]],
                    "phash_dist": int(tr_te_ham[best_i, te_j]),
                    "cosine_sim": float(tr_te_cos[best_i, te_j]),
                }
            )
    pd.DataFrame(pair_rows).to_csv(out_pairs_csv, index=False)

    labels_arr = np.array(all_labels)
    same_lbl = labels_arr[:, None] == labels_arr[None, :]
    adj_bool = (hamming_mat <= phash_thresh) & (cos_mat >= cos_thresh) & same_lbl
    np.fill_diagonal(adj_bool, False)
    n_comp, groups = connected_components(csr_matrix(adj_bool), directed=False, return_labels=True)

    sgkf_outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = {}
    all_idx = np.arange(len(all_files))
    for fk, (tv_idx, te_idx) in enumerate(sgkf_outer.split(all_idx, labels_arr, groups)):
        sgkf_inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + fk)
        tr_rel, va_rel = next(sgkf_inner.split(tv_idx, labels_arr[tv_idx], groups[tv_idx]))
        folds[str(fk)] = {
            "train": [to_rel_briscmat(all_files[i]) for i in tv_idx[tr_rel]],
            "val": [to_rel_briscmat(all_files[i]) for i in tv_idx[va_rel]],
            "test": [to_rel_briscmat(all_files[i]) for i in te_idx],
        }

    with open(out_splits_json, "w", encoding="utf-8") as f:
        json.dump(folds, f, indent=2)
    with open(out_audit_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_total": len(all_files),
                "n_pseudo_patients": int(n_comp),
                "cross_partition_confirmed": len(pair_rows),
            },
            f,
            indent=2,
        )
    print(f"Saved group-aware splits -> {out_splits_json} (pseudo-patients={n_comp}, confirmed pairs={len(pair_rows)})")


def main():
    p = argparse.ArgumentParser(description="BRISCMAT split generation & N-01 leakage audit")
    p.add_argument("--data-dir", required=True, help="Path to BriscMat directory containing Train/ and Test/")
    p.add_argument("--mode", choices=["original", "group_aware", "both"], default="both")
    p.add_argument("--orig-out", default="splits/original_split_seed42.json")
    p.add_argument("--group-out", default="splits/n01_group_splits.json")
    p.add_argument("--audit-out", default="splits/n01_leakage_audit.json")
    p.add_argument("--pairs-out", default="splits/n01_cross_partition_pairs.csv")
    args = p.parse_args()

    if args.mode in ("original", "both"):
        generate_original_split(args.data_dir, args.orig_out)
    if args.mode in ("group_aware", "both"):
        run_n01_leakage_audit_and_group_splits(
            args.data_dir, args.group_out, args.audit_out, args.pairs_out
        )


if __name__ == "__main__":
    main()
