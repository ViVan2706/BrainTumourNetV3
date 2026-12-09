"""Evaluation & benchmarking CLI for BrainTumorNetV3."""

import argparse
import json
import os
import time
import cv2
import numpy as np
import torch
from scipy.ndimage import find_objects, label as nd_label
from scipy.spatial.distance import cdist
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

from .dataset import MRI_CLASS_NAMES, NON_MRI_LABEL, make_loaders
from .model import BrainTumorNetV3, count_parameters_by_module, load_checkpoint_weights
from .splits import resolve_split_files


def get_pred_bbox(mask_np: np.ndarray, pad: int = 8):
    if len(mask_np.shape) == 3:
        mask_np = mask_np.squeeze()
    mask_np = mask_np.astype(np.uint8)
    if mask_np.sum() == 0:
        return None
    num_l, lmap = cv2.connectedComponents(mask_np)
    if num_l <= 1:
        return None
    lg = 1 + int(np.argmax([np.sum(lmap == i) for i in range(1, num_l)]))
    ys, xs = np.where(lmap == lg)
    h, w = mask_np.shape
    return (
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(w, int(xs.max()) + pad),
        min(h, int(ys.max()) + pad),
    )


def crop_resize(img_np: np.ndarray, bbox, size: int = 64):
    x0, y0, x1, y1 = bbox
    c = img_np[y0:y1, x0:x1]
    if c.size == 0:
        return None
    c = cv2.resize(c, (size, size))
    return ((c - c.min()) / (c.max() - c.min() + 1e-8)).astype(np.float32)


def compute_hd95(pred: np.ndarray, target: np.ndarray, rng_seed: int = 42) -> float:
    if pred.sum() == 0 and target.sum() == 0:
        return 0.0
    if pred.sum() == 0 or target.sum() == 0:
        return float("nan")
    pred_pts = np.argwhere(pred > 0).astype(float)
    tgt_pts = np.argwhere(target > 0).astype(float)
    rng = np.random.default_rng(rng_seed)
    if len(pred_pts) > 500:
        pred_pts = pred_pts[rng.choice(len(pred_pts), 500, replace=False)]
    if len(tgt_pts) > 500:
        tgt_pts = tgt_pts[rng.choice(len(tgt_pts), 500, replace=False)]
    d = cdist(pred_pts, tgt_pts)
    return float(max(np.percentile(d.min(axis=1), 95), np.percentile(d.min(axis=0), 95)))


def extract_boxes(mask_bin: np.ndarray, tau: int = 20):
    lab, _ = nd_label(mask_bin > 0)
    return [
        (s[1].start, s[0].start, s[1].stop, s[0].stop)
        for i, s in enumerate(find_objects(lab), 1)
        if s is not None and (lab[s] == i).sum() >= tau
    ]


def benchmark_model(net: BrainTumorNetV3, device: str, img_size: int = 256, iters: int = 300):
    net.eval()
    x = torch.randn(1, 1, img_size, img_size, device=device)
    v = torch.ones(1, dtype=torch.long, device=device)
    times = []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(50):
            net(x, v)
        if device == "cuda":
            torch.cuda.synchronize()
        for _ in range(iters):
            t0 = time.perf_counter()
            net(x, v)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    peak_mb = torch.cuda.max_memory_allocated() / (2**20) if device == "cuda" else 0.0
    return {
        "device": device,
        "median_ms_b1": float(np.median(times)),
        "iqr_ms_b1": float(np.percentile(times, 75) - np.percentile(times, 25)),
        "peak_gpu_mb": float(peak_mb),
    }


def main():
    p = argparse.ArgumentParser(description="Evaluate BrainTumorNetV3")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--weights", required=True, help="Path to *_best.pth checkpoint")
    p.add_argument("--split", choices=["group_aware", "original"], default="group_aware")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--gate-thresh", type=float, default=0.50)
    p.add_argument("--seg-thresh", type=float, default=0.40)
    p.add_argument("--crop-weight", type=float, default=0.50)
    p.add_argument("--benchmark", action="store_true", help="Also run N-13 batch-1 timing")
    p.add_argument("--out-json", default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = BrainTumorNetV3(num_mri_classes=4).to(device)
    load_checkpoint_weights(net, args.weights, device=device)
    net.eval()

    _, _, te_files, train_rel_idx, test_rel_set = resolve_split_files(
        args.data_dir, split_mode=args.split, fold=args.fold
    )
    _, _, _, _, _, te_loader = make_loaders(
        te_files, te_files, te_files, batch_size=16, device=device, train_rel_idx=train_rel_idx, test_rel_set=test_rel_set
    )

    y_true, gate_prob, p_glob, p_roi = [], [], [], []
    mri_dice, mri_iou, mri_hd95 = [], [], []
    nt_areas, nt_boxes = [], []

    with torch.no_grad():
        for images, masks, labels, views in te_loader:
            images_d = images.to(device)
            views_d = views.to(device)
            gl, cl, sl, _ = net(images_d, views_d)
            gp = torch.sigmoid(gl).squeeze(1)
            is_mri = gp > args.gate_thresh
            sp = torch.sigmoid(sl)
            sb = (sp > args.seg_thresh).float()
            g_probs = torch.softmax(cl, dim=1)

            crops, crop_idx = [], []
            for i in is_mri.nonzero(as_tuple=True)[0].tolist():
                bbox = get_pred_bbox(sb[i, 0].cpu().numpy())
                if bbox:
                    c = crop_resize(images[i, 0].numpy(), bbox)
                    if c is not None:
                        crops.append(c)
                        crop_idx.append(i)

            crop_map = {}
            if crops:
                ct = torch.tensor(np.array(crops)[:, np.newaxis], dtype=torch.float32, device=device)
                _, _, _, crop_l = net(images_d[crop_idx], views_d[crop_idx], crop=ct)
                for j, i in enumerate(crop_idx):
                    crop_map[i] = torch.softmax(crop_l[j], 0).cpu().numpy()

            for i in range(images.size(0)):
                lbl = int(labels[i].item())
                g = g_probs[i].cpu().numpy()
                r = crop_map[i] if i in crop_map else g.copy()
                y_true.append(lbl)
                gate_prob.append(float(gp[i].item()))
                p_glob.append(g)
                p_roi.append(r)

                p_np = sb[i, 0].cpu().numpy()
                t_np = masks[i, 0].numpy()
                if lbl == 0:
                    nt_areas.append(int(p_np.sum()))
                    nt_boxes.append(len(extract_boxes(p_np, tau=20)))
                if lbl < NON_MRI_LABEL:
                    inter = (p_np * t_np).sum()
                    denom = p_np.sum() + t_np.sum()
                    union = ((p_np + t_np) > 0).sum()
                    mri_dice.append(float((2 * inter + 1e-6) / (denom + 1e-6) if denom > 0 else 1.0))
                    mri_iou.append(float((inter + 1e-6) / (union + 1e-6) if union > 0 else 1.0))
                    mri_hd95.append(compute_hd95(p_np, t_np))

    y_true = np.array(y_true)
    gate_prob = np.array(gate_prob)
    p_glob = np.vstack(p_glob)
    p_roi = np.vstack(p_roi)
    p_ens = (1.0 - args.crop_weight) * p_glob + args.crop_weight * p_roi

    is_mri_pred = gate_prob > args.gate_thresh
    mri_mask = y_true < NON_MRI_LABEL
    gated_mri = mri_mask & is_mri_pred
    yg = y_true[gated_mri]
    pe = np.argmax(p_ens[gated_mri], axis=1)
    pg = np.argmax(p_glob[gated_mri], axis=1)
    pr = np.argmax(p_roi[gated_mri], axis=1)
    pred5 = np.where(is_mri_pred, np.argmax(p_ens, axis=1), NON_MRI_LABEL)

    hd_valid = [h for h in mri_hd95 if not np.isnan(h)]
    metrics = {
        "params": count_parameters_by_module(net),
        "n_total": int(len(y_true)),
        "n_mri": int(mri_mask.sum()),
        "gate_acc": float(accuracy_score((y_true < NON_MRI_LABEL).astype(int), is_mri_pred.astype(int))),
        "overall_5class_acc": float(accuracy_score(y_true, pred5)),
        "global_acc": float(accuracy_score(yg, pg)),
        "global_f1": float(f1_score(yg, pg, average="macro")),
        "roi_acc": float(accuracy_score(yg, pr)),
        "roi_f1": float(f1_score(yg, pr, average="macro")),
        "ensemble_acc": float(accuracy_score(yg, pe)),
        "ensemble_f1": float(f1_score(yg, pe, average="macro")),
        "kappa": float(cohen_kappa_score(yg, pe)),
        "mcc": float(matthews_corrcoef(yg, pe)),
        "auc_roc_ovr": float(roc_auc_score(y_true[mri_mask], p_ens[mri_mask], multi_class="ovr", average="macro")),
        "dice": float(np.mean(mri_dice)),
        "iou": float(np.mean(mri_iou)),
        "hd95": float(np.mean(hd_valid)) if hd_valid else float("nan"),
        "notumor_empty_mask_share": float(np.mean(np.array(nt_areas) == 0)) if nt_areas else float("nan"),
        "notumor_mean_area_px": float(np.mean(nt_areas)) if nt_areas else float("nan"),
        "notumor_triggered_box_share": float(np.mean(np.array(nt_boxes) > 0)) if nt_boxes else float("nan"),
    }
    if args.benchmark:
        metrics["benchmark"] = benchmark_model(net, device)

    print(json.dumps(metrics, indent=2))
    print("\nEnsemble Classification Report (MRI gated classes):")
    print(classification_report(yg, pe, target_names=MRI_CLASS_NAMES, digits=4))

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
