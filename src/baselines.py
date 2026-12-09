"""N-05 Stronger Segmentation Baselines & paired statistical comparison utilities."""

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy import stats
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from .dataset import NON_MRI_LABEL, make_loaders
from .evaluate import compute_hd95
from .losses import dice_coeff, seg_combined_loss
from .model import AttentionGate
from .splits import resolve_split_files
from .train import seed_everything

try:
    import segmentation_models_pytorch as smp
    HAS_SMP = True
except ImportError:
    HAS_SMP = False


class ConvBnRelu2(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CustomAttentionUNet(nn.Module):
    """Custom Attention U-Net (Oktay et al.) for 1-channel 256x256 segmentation."""

    def __init__(self, in_c: int = 1, out_c: int = 1, base: int = 32):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.e1 = ConvBnRelu2(in_c, base)
        self.e2 = ConvBnRelu2(base, base * 2)
        self.e3 = ConvBnRelu2(base * 2, base * 4)
        self.e4 = ConvBnRelu2(base * 4, base * 8)
        self.b = ConvBnRelu2(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.ag4 = AttentionGate(base * 8, base * 8, base * 4)
        self.d4 = ConvBnRelu2(base * 16, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.ag3 = AttentionGate(base * 4, base * 4, base * 2)
        self.d3 = ConvBnRelu2(base * 8, base * 4)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.ag2 = AttentionGate(base * 2, base * 2, base)
        self.d2 = ConvBnRelu2(base * 4, base * 2)

        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.ag1 = AttentionGate(base, base, max(4, base // 2))
        self.d1 = ConvBnRelu2(base * 2, base)
        self.head = nn.Conv2d(base, out_c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        b = self.b(self.pool(e4))
        u4 = self.up4(b)
        d4 = self.d4(torch.cat([u4, self.ag4(u4, e4)], 1))
        u3 = self.up3(d4)
        d3 = self.d3(torch.cat([u3, self.ag3(u3, e3)], 1))
        u2 = self.up2(d3)
        d2 = self.d2(torch.cat([u2, self.ag2(u2, e2)], 1))
        u1 = self.up1(d2)
        d1 = self.d1(torch.cat([u1, self.ag1(u1, e1)], 1))
        return self.head(d1)


def build_seg_baseline(arch_name: str, encoder_weights: str | None = None) -> nn.Module:
    if arch_name == "AttentionUNet":
        return CustomAttentionUNet(in_c=1, out_c=1, base=32)
    if not HAS_SMP:
        raise RuntimeError("segmentation_models_pytorch is required for UNet/UNetPlusPlus/DeepLabV3Plus")
    if arch_name == "UNet":
        return smp.Unet(encoder_name="resnet18", encoder_weights=encoder_weights, in_channels=1, classes=1)
    if arch_name == "UNetPlusPlus":
        return smp.UnetPlusPlus(encoder_name="resnet18", encoder_weights=encoder_weights, in_channels=1, classes=1)
    if arch_name == "DeepLabV3Plus":
        return smp.DeepLabV3Plus(encoder_name="resnet18", encoder_weights=encoder_weights, in_channels=1, classes=1)
    raise ValueError(f"Unsupported architecture: {arch_name}")


def run_wilcoxon_dice_test(dice_a, dice_b):
    a = np.asarray(dice_a, dtype=float)
    b = np.asarray(dice_b, dtype=float)
    diff = a - b
    if np.allclose(diff, 0):
        return {"stat": 0.0, "p_value": 1.0, "mean_diff": 0.0}
    stat, p = stats.wilcoxon(a, b)
    return {"stat": float(stat), "p_value": float(p), "mean_diff": float(diff.mean())}


def run_mcnemar_test(y_true, pred_a, pred_b):
    ca = np.asarray(pred_a) == np.asarray(y_true)
    cb = np.asarray(pred_b) == np.asarray(y_true)
    b = int(np.sum(ca & (~cb)))
    c = int(np.sum((~ca) & cb))
    if b + c == 0:
        return {"b": b, "c": c, "stat": 0.0, "p_value": 1.0}
    if b + c < 25:
        return {"b": b, "c": c, "stat": float(min(b, c)), "p_value": float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)}
    chi2 = ((abs(b - c) - 1.0) ** 2) / (b + c)
    return {"b": b, "c": c, "stat": float(chi2), "p_value": float(1.0 - stats.chi2.cdf(chi2, df=1))}


def main():
    p = argparse.ArgumentParser(description="Train and evaluate N-05 segmentation baseline on MRI subset")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--arch", choices=["AttentionUNet", "UNet", "UNetPlusPlus", "DeepLabV3Plus"], required=True)
    p.add_argument("--encoder-weights", choices=["none", "imagenet"], default="none")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    from .dataset import extract_label

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(args.seed)
    ew = None if args.encoder_weights == "none" else "imagenet"
    tr_f, va_f, te_f, tr_idx, te_set = resolve_split_files(args.data_dir, split_mode="group_aware", fold=args.fold)

    tr_mri = [f for f in tr_f if extract_label(f) < NON_MRI_LABEL]
    va_mri = [f for f in va_f if extract_label(f) < NON_MRI_LABEL]
    te_mri = [f for f in te_f if extract_label(f) < NON_MRI_LABEL]
    _, _, _, tr_loader, va_loader, te_loader = make_loaders(
        tr_mri, va_mri, te_mri, batch_size=16, device=device, train_rel_idx=tr_idx, test_rel_set=te_set
    )

    net = build_seg_baseline(args.arch, encoder_weights=ew).to(device)
    optimizer = optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: (ep + 1) / 10 if ep < 10 else 0.5 * (1.0 + np.cos(np.pi * (ep - 10) / max(1, args.epochs - 10))),
    )
    scaler = GradScaler("cuda", enabled=(device == "cuda"))
    best_dice, best_weights = -1.0, None

    for epoch in range(args.epochs):
        net.train()
        for images, masks, _, _ in tqdm(tr_loader, desc=f"[{args.arch}] Ep {epoch+1:03d}/{args.epochs}", leave=False):
            optimizer.zero_grad()
            with autocast(device_type=device, enabled=(device == "cuda")):
                loss = seg_combined_loss(net(images.to(device)), masks.to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        net.eval()
        v_dc = []
        with torch.no_grad():
            for images, masks, _, _ in va_loader:
                v_dc.append(dice_coeff(torch.sigmoid(net(images.to(device))), masks.to(device)).item())
        dc = float(np.mean(v_dc))
        if dc > best_dice:
            best_dice = dc
            best_weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    net.eval()
    m_dice, m_iou, m_hd = [], [], []
    with torch.no_grad():
        for images, masks, _, _ in te_loader:
            probs = torch.sigmoid(net(images.to(device))).squeeze(1).cpu().numpy()
            for i in range(images.size(0)):
                p_np = (probs[i] > 0.40).astype(np.float32)
                t_np = masks[i, 0].numpy()
                inter = (p_np * t_np).sum()
                denom = p_np.sum() + t_np.sum()
                union = ((p_np + t_np) > 0).sum()
                m_dice.append(float((2 * inter + 1e-6) / (denom + 1e-6) if denom > 0 else 1.0))
                m_iou.append(float((inter + 1e-6) / (union + 1e-6) if union > 0 else 1.0))
                m_hd.append(compute_hd95(p_np, t_np))
    hd_v = [h for h in m_hd if not np.isnan(h)]
    print(f"Test {args.arch} ({args.encoder_weights}): Dice={np.mean(m_dice):.4f} | IoU={np.mean(m_iou):.4f} | HD95={np.mean(hd_v):.4f}")


if __name__ == "__main__":
    main()
