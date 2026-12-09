"""BrainTumorNetV3 architecture and building blocks."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSepConv(nn.Module):
    """Depthwise separable convolution with optional dilation."""

    def __init__(self, in_c: int, out_c: int, k: int = 3, dilation: int = 1):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.dw = nn.Conv2d(in_c, in_c, k, padding=pad, dilation=dilation, groups=in_c, bias=False)
        self.pw = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module: Channel + Spatial attention."""

    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.ch_mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ch, max(ch // r, 4), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(ch // r, 4), ch, bias=False),
        )
        self.sp_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sp_bn = nn.BatchNorm2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_w = self.ch_mlp(self.avg_pool(x))
        max_w = self.ch_mlp(self.max_pool(x))
        ch_w = torch.sigmoid(avg_w + max_w).view(x.size(0), x.size(1), 1, 1)
        x = x * ch_w
        sp = torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], 1)
        sp_w = torch.sigmoid(self.sp_bn(self.sp_conv(sp)))
        return x * sp_w


class LightConvBlock(nn.Module):
    """2x DepthwiseSepConv + CBAM + residual skip connection."""

    def __init__(self, in_c: int, out_c: int, use_cbam: bool = True):
        super().__init__()
        self.c1 = DepthwiseSepConv(in_c, out_c)
        self.c2 = DepthwiseSepConv(out_c, out_c)
        self.cbam = CBAMBlock(out_c) if use_cbam else nn.Identity()
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, bias=False),
                nn.BatchNorm2d(out_c),
            )
            if in_c != out_c
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cbam(self.c2(self.c1(x)))
        return F.relu(out + self.skip(x), inplace=True)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling (rates 1, 2, 4, 6 + GAP)."""

    def __init__(self, in_c: int, out_c: int, rates=(1, 2, 4, 6)):
        super().__init__()
        mid = out_c // len(rates)
        self.branches = nn.ModuleList([DepthwiseSepConv(in_c, mid, dilation=r) for r in rates])
        self.gap = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_c, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        fuse_in = (len(rates) + 1) * mid
        self.fuse = nn.Sequential(
            nn.Conv2d(fuse_in, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [b(x) for b in self.branches]
        # Safe guard for BatchNorm2d on 1x1 GAP when batch_size == 1 in train mode
        if self.training and x.size(0) == 1:
            self.gap.eval()
            gp = self.gap(x)
            self.gap.train()
        else:
            gp = self.gap(x)
        gap_f = F.interpolate(gp, size=x.shape[2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat(feats + [gap_f], dim=1))


class AttentionGate(nn.Module):
    """Attention Gate for decoder skip connections."""

    def __init__(self, F_g: int, F_x: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1, bias=False), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_x, F_int, 1, bias=False), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1, bias=False), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        if g1.shape[2:] != x.shape[2:]:
            g1 = F.interpolate(g1, size=x.shape[2:], mode="bilinear", align_corners=False)
        alpha = self.psi(F.relu(g1 + self.W_x(x), inplace=True))
        return x * alpha


class BrainTumorNetV3(nn.Module):
    """Multi-task network with shared encoder, MRI gate, decoder + heads, and ROI crop encoder."""

    def __init__(
        self,
        num_mri_classes: int = 4,
        num_views: int = 4,
        use_cbam: bool = True,
        use_aspp: bool = True,
        use_ag: bool = True,
        use_roi: bool = True,
        task_mode: str = "joint",
    ):
        super().__init__()
        self.use_ag = use_ag
        self.use_roi = use_roi
        self.task_mode = task_mode  # 'joint', 'cls_only', or 'seg_only'
        self.pool = nn.MaxPool2d(2)

        self.e1 = LightConvBlock(1, 48, use_cbam=use_cbam)
        self.e2 = LightConvBlock(48, 96, use_cbam=use_cbam)
        self.e3 = LightConvBlock(96, 192, use_cbam=use_cbam)

        self.aspp = ASPP(192, 320) if use_aspp else DepthwiseSepConv(192, 320)
        self.view_emb = nn.Embedding(num_views + 1, 16)

        self.gate_gap = nn.AdaptiveAvgPool2d(1)
        self.gate_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(320, 96),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(96, 1),
        )

        if task_mode in ("joint", "cls_only"):
            self.gap = nn.AdaptiveAvgPool2d(1)
            self.cls_head = nn.Sequential(
                nn.Linear(320 + 16, 160),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(160, num_mri_classes),
            )
            if use_roi:
                self.crop_enc = nn.Sequential(
                    DepthwiseSepConv(1, 40),
                    nn.MaxPool2d(2),
                    DepthwiseSepConv(40, 80),
                    nn.MaxPool2d(2),
                    CBAMBlock(80) if use_cbam else nn.Identity(),
                    DepthwiseSepConv(80, 160),
                    nn.AdaptiveAvgPool2d(1),
                )
                self.crop_cls = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(160 + 16, 80),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(80, num_mri_classes),
                )

        if task_mode in ("joint", "seg_only"):
            self.ag3 = AttentionGate(F_g=320, F_x=192, F_int=96) if use_ag else None
            self.up3 = nn.ConvTranspose2d(320, 192, 2, stride=2)
            self.d3 = LightConvBlock(384, 192, use_cbam=use_cbam)

            self.ag2 = AttentionGate(F_g=192, F_x=96, F_int=48) if use_ag else None
            self.up2 = nn.ConvTranspose2d(192, 96, 2, stride=2)
            self.d2 = LightConvBlock(192, 96, use_cbam=use_cbam)

            self.ag1 = AttentionGate(F_g=96, F_x=48, F_int=24) if use_ag else None
            self.up1 = nn.ConvTranspose2d(96, 48, 2, stride=2)
            self.d1 = LightConvBlock(96, 48, use_cbam=use_cbam)

            self.seg_out = nn.Conv2d(48, 1, 1)
            self.aux_out = nn.Conv2d(96, 1, 1)

    def forward(self, x: torch.Tensor, view: torch.Tensor, crop: torch.Tensor | None = None):
        view = view.clamp(0, 4)
        ve = self.view_emb(view)

        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        b = self.aspp(self.pool(e3))

        gate_logit = self.gate_head(self.gate_gap(b))

        if self.task_mode in ("joint", "cls_only"):
            cls_logits = self.cls_head(torch.cat([self.gap(b).view(b.size(0), -1), ve], dim=1))
        else:
            cls_logits = None

        if self.task_mode in ("joint", "seg_only"):
            e3_g = self.ag3(b, e3) if self.ag3 is not None else e3
            d3 = self.d3(torch.cat([self.up3(b), e3_g], dim=1))
            e2_g = self.ag2(d3, e2) if self.ag2 is not None else e2
            d2 = self.d2(torch.cat([self.up2(d3), e2_g], dim=1))
            e1_g = self.ag1(d2, e1) if self.ag1 is not None else e1
            d1 = self.d1(torch.cat([self.up1(d2), e1_g], dim=1))
            seg_logits = self.seg_out(d1)
            aux_logits = F.interpolate(
                self.aux_out(d2), size=x.shape[2:], mode="bilinear", align_corners=False
            )
        else:
            seg_logits = aux_logits = None

        if crop is not None and self.use_roi and self.task_mode == "joint":
            n_crop = crop.size(0)
            crop_feat = self.crop_enc(crop).view(n_crop, -1)
            crop_logits = self.crop_cls(torch.cat([crop_feat, ve[:n_crop]], 1))
            return gate_logit, cls_logits, seg_logits, crop_logits

        return gate_logit, cls_logits, seg_logits, aux_logits


def load_checkpoint_weights(model: nn.Module, ckpt_path: str, device: str = "cpu") -> nn.Module:
    """Load either a raw state_dict or {'best_weights': ...} / {'model_state': ...} checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        if "best_weights" in ckpt and ckpt["best_weights"] is not None:
            state = ckpt["best_weights"]
        elif "model_state" in ckpt:
            state = ckpt["model_state"]
        else:
            state = ckpt
    else:
        state = ckpt
    model.load_state_dict(state)
    return model


def count_parameters_by_module(model: BrainTumorNetV3) -> dict:
    """Return exact trainable/total parameter counts per architectural component."""
    total = sum(p.numel() for p in model.parameters())
    out = {
        "total": total,
        "encoder_e1_e2_e3": sum(
            p.numel()
            for p in list(model.e1.parameters())
            + list(model.e2.parameters())
            + list(model.e3.parameters())
        ),
        "aspp_bottleneck": sum(p.numel() for p in model.aspp.parameters()),
        "gate_head": sum(p.numel() for p in model.gate_head.parameters()),
        "view_emb": sum(p.numel() for p in model.view_emb.parameters()),
    }
    if hasattr(model, "cls_head"):
        out["cls_head"] = sum(p.numel() for p in model.cls_head.parameters())
    if hasattr(model, "crop_enc") and hasattr(model, "crop_cls"):
        out["crop_branch"] = sum(p.numel() for p in model.crop_enc.parameters()) + sum(
            p.numel() for p in model.crop_cls.parameters()
        )
    if hasattr(model, "d3"):
        dec_mods = [model.up3, model.d3, model.up2, model.d2, model.up1, model.d1, model.seg_out, model.aux_out]
        for ag in (model.ag3, model.ag2, model.ag1):
            if ag is not None:
                dec_mods.append(ag)
        out["decoder_and_ags"] = sum(p.numel() for m in dec_mods for p in m.parameters())
    return out
