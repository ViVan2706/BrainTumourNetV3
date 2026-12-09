"""Multi-task losses, ROI crop extraction, and segmentation metrics."""

from collections import Counter
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import NON_MRI_LABEL


def dice_coeff(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    p = pred.contiguous().view(pred.size(0), -1)
    t = target.contiguous().view(target.size(0), -1)
    inter = (p * t).sum(1)
    return ((2 * inter + smooth) / (p.sum(1) + t.sum(1) + smooth)).mean()


def focal_bce_loss(
    logits: torch.Tensor, target: torch.Tensor, alpha: float = 0.80, gamma: float = 2.0
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = torch.exp(-bce)
    alpha_t = target * alpha + (1 - target) * (1 - alpha)
    return (alpha_t * ((1 - pt) ** gamma) * bce).mean()


def tversky_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.3,
    beta: float = 0.7,
    smooth: float = 1e-6,
) -> torch.Tensor:
    p = pred.contiguous().view(pred.size(0), -1)
    t = target.contiguous().view(target.size(0), -1)
    tp = (p * t).sum(1)
    fp = (p * (1 - t)).sum(1)
    fn = ((1 - p) * t).sum(1)
    tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return (1 - tversky).mean()


def seg_combined_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    return 0.3 * focal_bce_loss(logits, target) + 0.7 * tversky_loss(prob, target)


def get_gt_crops(images: torch.Tensor, masks: torch.Tensor, labels: torch.Tensor, size: int = 64):
    """Extract padded bounding-box tumor crops (64x64) for MRI tumor classes 1, 2, 3."""
    crops, valid_idx = [], []
    for i in range(images.size(0)):
        if labels[i].item() not in (1, 2, 3):
            continue
        m = masks[i, 0].cpu().numpy().astype(np.uint8)
        if m.sum() == 0:
            continue
        ys, xs = np.where(m > 0)
        pad = 8
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(m.shape[1], int(xs.max()) + pad)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(m.shape[0], int(ys.max()) + pad)
        crop = images[i, 0].cpu().numpy()[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (size, size))
        crop = (crop - crop.min()) / (crop.max() - crop.min() + 1e-8)
        crops.append(crop.astype(np.float32))
        valid_idx.append(i)
    if not crops:
        return None, []
    return torch.tensor(np.array(crops)[:, np.newaxis], dtype=torch.float32), valid_idx


def compute_total_loss(
    gate_logit,
    cls_logits,
    seg_logits,
    aux_logits,
    labels,
    masks,
    crop_logits,
    crop_labels,
    ce_fn,
    w_gate: float = 1.5,
    w_cls: float = 1.0,
    w_seg: float = 1.0,
    w_aux: float = 0.3,
    w_crop: float = 0.8,
):
    gate_target = (labels < NON_MRI_LABEL).float().unsqueeze(1)
    gate_loss = F.binary_cross_entropy_with_logits(gate_logit, gate_target)

    mri_mask = labels < NON_MRI_LABEL
    if not mri_mask.any():
        return gate_loss, gate_loss.item(), 0.0, 0.0, 0.0

    cls_loss = (
        ce_fn(cls_logits[mri_mask], labels[mri_mask])
        if cls_logits is not None
        else torch.tensor(0.0, device=labels.device)
    )
    seg_loss = (
        seg_combined_loss(seg_logits[mri_mask], masks[mri_mask])
        if seg_logits is not None
        else torch.tensor(0.0, device=labels.device)
    )
    aux_loss = (
        seg_combined_loss(aux_logits[mri_mask], masks[mri_mask])
        if aux_logits is not None
        else torch.tensor(0.0, device=labels.device)
    )

    if crop_logits is not None and crop_labels is not None and len(crop_labels) > 0:
        crop_loss = ce_fn(crop_logits, crop_labels)
    else:
        crop_loss = torch.tensor(0.0, device=labels.device)

    total = (
        w_gate * gate_loss
        + w_cls * cls_loss
        + w_seg * seg_loss
        + w_aux * aux_loss
        + w_crop * crop_loss
    )
    return total, gate_loss.item(), float(cls_loss.item()), float(seg_loss.item()), float(crop_loss.item())


def build_ce_fn(tr_files, file_label_map: dict, device: str = "cpu", label_smoothing: float = 0.08):
    """Build inverse-frequency weighted CrossEntropyLoss from training split labels only."""
    mri_lbls = [file_label_map[f] for f in tr_files if file_label_map[f] < NON_MRI_LABEL]
    counts = Counter(mri_lbls)
    weights = torch.tensor([1.0 / counts.get(i, 1) for i in range(4)], dtype=torch.float32)
    weights = (weights / weights.sum()).to(device)
    return nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing), counts, weights
