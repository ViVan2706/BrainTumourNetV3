"""Training CLI for BrainTumorNetV3 (supports group-aware CV folds, original split, and task/ablation modes)."""

import argparse
import json
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from .dataset import NON_MRI_LABEL, extract_label, make_loaders
from .losses import build_ce_fn, compute_total_loss, dice_coeff, get_gt_crops
from .model import BrainTumorNetV3
from .splits import resolve_split_files


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    p = argparse.ArgumentParser(description="Train BrainTumorNetV3")
    p.add_argument("--data-dir", required=True, help="Path to BriscMat root folder")
    p.add_argument("--split", choices=["group_aware", "original"], default="group_aware")
    p.add_argument("--fold", type=int, default=0, help="Fold index 0..4 when split=group_aware")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--task-mode", choices=["joint", "cls_only", "seg_only"], default="joint")
    p.add_argument("--no-cbam", action="store_true")
    p.add_argument("--no-aspp", action="store_true")
    p.add_argument("--no-ag", action="store_true")
    p.add_argument("--no-roi", action="store_true")
    p.add_argument("--output-dir", default="runs")
    p.add_argument("--tag", default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    tag = args.tag or (f"cv_fold{args.fold}" if args.split == "group_aware" else "complementary_original")
    tr_files, va_files, _, train_rel_idx, test_rel_set = resolve_split_files(
        args.data_dir, split_mode=args.split, fold=args.fold
    )
    file_label_map = {f: extract_label(f) for f in (tr_files + va_files)}

    _, _, _, tr_loader, va_loader, _ = make_loaders(
        tr_files,
        va_files,
        va_files,
        batch_size=args.batch_size,
        device=device,
        num_workers=2 if os.name != "nt" else 0,
        train_rel_idx=train_rel_idx,
        test_rel_set=test_rel_set,
    )
    ce_fn, _, _ = build_ce_fn(tr_files, file_label_map, device=device)

    net = BrainTumorNetV3(
        num_mri_classes=4,
        use_cbam=not args.no_cbam,
        use_aspp=not args.no_aspp,
        use_ag=not args.no_ag,
        use_roi=not args.no_roi,
        task_mode=args.task_mode,
    ).to(device)

    optimizer = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def warmup_cosine(ep):
        if ep < args.warmup_epochs:
            return (ep + 1) / args.warmup_epochs
        return 0.5 * (1.0 + np.cos(np.pi * (ep - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_cosine)
    scaler = GradScaler("cuda", enabled=(device == "cuda"))

    best_score, best_weights = -1.0, None
    history = {"loss": [], "val_gate_acc": [], "val_mri_acc": [], "val_f1": [], "val_dice": []}
    best_pth = os.path.join(args.output_dir, f"{tag}_best.pth")

    for epoch in range(args.epochs):
        net.train()
        tot_l = 0.0
        for images, masks, labels, views in tqdm(tr_loader, desc=f"[{tag}] Ep {epoch+1:03d}/{args.epochs}", leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            views = views.to(device, non_blocking=True)

            mri_idx = (labels < NON_MRI_LABEL).nonzero(as_tuple=True)[0]
            crop_t, crop_local = None, []
            if args.task_mode == "joint" and not args.no_roi and len(mri_idx) > 0:
                crop_t, crop_local = get_gt_crops(images[mri_idx], masks[mri_idx], labels[mri_idx])

            optimizer.zero_grad()
            with autocast(device_type=device, enabled=(device == "cuda")):
                gate_l, cls_l, seg_l, aux_l = net(images, views)
                crop_logits = crop_labels = None
                if crop_t is not None:
                    global_crop_idx = mri_idx[crop_local]
                    _, _, _, crop_logits = net(images[global_crop_idx], views[global_crop_idx], crop=crop_t.to(device))
                    crop_labels = labels[global_crop_idx]
                loss, _, _, _, _ = compute_total_loss(
                    gate_l, cls_l, seg_l, aux_l, labels, masks, crop_logits, crop_labels, ce_fn
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tot_l += loss.item()

        scheduler.step()
        net.eval()
        vg_p, vg_t, vm_p, vm_t, v_dc = [], [], [], [], []
        with torch.no_grad():
            for images, masks, labels, views in va_loader:
                images = images.to(device)
                masks = masks.to(device)
                labels = labels.to(device)
                views = views.to(device)
                gate_l, cls_l, seg_l, _ = net(images, views)
                vg_p.extend((torch.sigmoid(gate_l) > 0.5).long().squeeze(1).cpu().tolist())
                vg_t.extend((labels < NON_MRI_LABEL).long().cpu().tolist())
                mm = labels < NON_MRI_LABEL
                if mm.any():
                    if cls_l is not None:
                        vm_p.extend(cls_l[mm].argmax(1).cpu().tolist())
                        vm_t.extend(labels[mm].cpu().tolist())
                    if seg_l is not None:
                        v_dc.append(dice_coeff(torch.sigmoid(seg_l[mm]), masks[mm]).item())

        ga = accuracy_score(vg_t, vg_p)
        ma = accuracy_score(vm_t, vm_p) if vm_t else 0.0
        f1 = f1_score(vm_t, vm_p, average="macro", zero_division=0) if vm_t else 0.0
        dc = float(np.mean(v_dc)) if v_dc else 0.0
        score = (0.7 * f1 + 0.3 * ga) if args.task_mode == "cls_only" else ((0.7 * dc + 0.3 * ga) if args.task_mode == "seg_only" else (0.5 * f1 + 0.3 * ga + 0.2 * dc))

        history["loss"].append(tot_l / max(1, len(tr_loader)))
        history["val_gate_acc"].append(ga)
        history["val_mri_acc"].append(ma)
        history["val_f1"].append(f1)
        history["val_dice"].append(dc)

        if score > best_score:
            best_score = score
            best_weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            torch.save({"best_score": best_score, "best_weights": best_weights, "epoch": epoch}, best_pth)
        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            print(f"[{tag}] Ep {epoch+1:03d}/{args.epochs} | Loss={history['loss'][-1]:.4f} | Gate={ga:.4f} Acc={ma:.4f} F1={f1:.4f} Dice={dc:.4f}")

    pd.DataFrame(history).to_csv(os.path.join(args.output_dir, f"{tag}_history.csv"), index=False)
    with open(os.path.join(args.output_dir, f"{tag}_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Finished training [{tag}]. Best score={best_score:.4f} saved to {best_pth}")


if __name__ == "__main__":
    main()
