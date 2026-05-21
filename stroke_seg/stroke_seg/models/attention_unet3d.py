"""3D Attention U-Net for tri-modal stroke segmentation."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from stroke_seg.config.base import DataConfig, ModelConfig


class ResConvBlock3D(nn.Module):
    """Residual conv block: 2× [Conv → InstanceNorm → LeakyReLU] + skip proj."""
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout3d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.proj = (nn.Conv3d(in_ch, out_ch, 1, bias=False)
                     if in_ch != out_ch else nn.Identity())

    def forward(self, x):
        return self.conv(x) + self.proj(x)


class ASPP3D(nn.Module):
    """Atrous Spatial Pyramid Pooling bottleneck."""
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        mid = max(out_ch // 4, 1)
        self.b1 = nn.Sequential(
            nn.Conv3d(in_ch, mid, 1, bias=False),
            nn.InstanceNorm3d(mid, affine=True), nn.LeakyReLU(0.01, inplace=True))
        self.b2 = nn.Sequential(
            nn.Conv3d(in_ch, mid, 3, padding=2, dilation=2, bias=False),
            nn.InstanceNorm3d(mid, affine=True), nn.LeakyReLU(0.01, inplace=True))
        self.b3 = nn.Sequential(
            nn.Conv3d(in_ch, mid, 3, padding=4, dilation=4, bias=False),
            nn.InstanceNorm3d(mid, affine=True), nn.LeakyReLU(0.01, inplace=True))
        self.b_gap = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(in_ch, mid, 1, bias=False),
            nn.LeakyReLU(0.01, inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv3d(mid * 4, out_ch, 1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout3d(dropout) if dropout > 0 else nn.Identity())

    def forward(self, x):
        gap = F.interpolate(self.b_gap(x), size=x.shape[2:],
                            mode="trilinear", align_corners=False)
        return self.fuse(torch.cat([self.b1(x), self.b2(x), self.b3(x), gap], dim=1))


class AttentionGate3D(nn.Module):
    """Soft attention gate — focuses decoder on relevant spatial regions."""
    def __init__(self, gate_ch, skip_ch, inter_ch):
        super().__init__()
        self.Wg   = nn.Sequential(nn.Conv3d(gate_ch, inter_ch, 1, bias=False),
                                   nn.InstanceNorm3d(inter_ch, affine=True))
        self.Ws   = nn.Sequential(nn.Conv3d(skip_ch, inter_ch, 1, bias=False),
                                   nn.InstanceNorm3d(inter_ch, affine=True))
        self.psi  = nn.Sequential(nn.Conv3d(inter_ch, 1, 1, bias=False), nn.Sigmoid())
        self.relu = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, gate, skip):
        g = self.Wg(gate)
        s = self.Ws(skip)
        if g.shape[2:] != s.shape[2:]:
            g = F.interpolate(g, size=s.shape[2:], mode="trilinear", align_corners=False)
        return skip * self.psi(self.relu(g + s))


class AttentionUNet3D(nn.Module):
    """
    3D Attention U-Net with ASPP bottleneck.
    in_channels = 3  (ADC | DWI | Mismatch)
    forward() returns (logits, sigmoid_output) — no deep supervision.
    """
    def __init__(self, in_channels=3, num_classes=1,
                 base_filters=16, dropout=0.20):
        super().__init__()
        f = base_filters

        # ── Encoder ──────────────────────────────────────────────────
        self.enc1       = ResConvBlock3D(in_channels, f)
        self.enc2       = ResConvBlock3D(f,    f*2,  dropout=dropout)
        self.enc3       = ResConvBlock3D(f*2,  f*4,  dropout=dropout)
        self.enc4       = ResConvBlock3D(f*4,  f*8,  dropout=dropout)
        self.bottleneck = ASPP3D(f*8, f*16,          dropout=dropout * 2)

        # ── Attention gates ────────────────────────────────────────────
        self.attn4 = AttentionGate3D(f*16, f*8, f*8)
        self.attn3 = AttentionGate3D(f*8,  f*4, f*4)
        self.attn2 = AttentionGate3D(f*4,  f*2, f*2)
        self.attn1 = AttentionGate3D(f*2,  f,   f)

        # ── Decoder ───────────────────────────────────────────────────
        self.up4  = nn.ConvTranspose3d(f*16, f*8, 2, stride=2)
        self.dec4 = ResConvBlock3D(f*16, f*8,  dropout=dropout)
        self.up3  = nn.ConvTranspose3d(f*8,  f*4, 2, stride=2)
        self.dec3 = ResConvBlock3D(f*8,  f*4,  dropout=dropout)
        self.up2  = nn.ConvTranspose3d(f*4,  f*2, 2, stride=2)
        self.dec2 = ResConvBlock3D(f*4,  f*2,  dropout=dropout)
        self.up1  = nn.ConvTranspose3d(f*2,  f,   2, stride=2)
        self.dec1 = ResConvBlock3D(f*2,  f)

        # ── Final 1×1 conv → logits ───────────────────────────────────
        self.final = nn.Conv3d(f, num_classes, 1)
        self.pool = nn.MaxPool3d(2)

    def _up_attn_cat(self, up_layer, dec_layer, attn_gate, x, skip):
        d = up_layer(x)
        if d.shape[2:] != skip.shape[2:]:
            d = F.interpolate(d, size=skip.shape[2:],
                              mode="trilinear", align_corners=False)
        return dec_layer(torch.cat([d, attn_gate(x, skip)], dim=1))

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))

        d4 = self._up_attn_cat(self.up4, self.dec4, self.attn4, b,  e4)
        d3 = self._up_attn_cat(self.up3, self.dec3, self.attn3, d4, e3)
        d2 = self._up_attn_cat(self.up2, self.dec2, self.attn2, d3, e2)
        d1 = self._up_attn_cat(self.up1, self.dec1, self.attn1, d2, e1)

        logits = self.final(d1)
        output = torch.sigmoid(logits)
        return logits, output


def build_model(data: DataConfig, model_cfg: ModelConfig):
    model = AttentionUNet3D(
        in_channels=data.image_channels,
        num_classes=data.num_classes,
        base_filters=model_cfg.base_filters,
        dropout=model_cfg.dropout,
    )
    n = sum(p.numel() for p in model.parameters())
    print(f"  Model : AttentionUNet3D  "
          f"in_ch={data.image_channels}  "
          f"filters={model_cfg.base_filters}  "
          f"dropout={model_cfg.dropout}  "
          f"deep_sup=OFF  "
          f"params={n/1e6:.2f}M")
    return model