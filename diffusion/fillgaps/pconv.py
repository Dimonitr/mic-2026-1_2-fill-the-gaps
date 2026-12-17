"""Partial-convolution U-Net: the challenge authors' kind of baseline (no uncertainty).

Re-implemented from the description in Ayar et al. (Small Methods 2025; bioRxiv
10.1101/2025.07.08.663539), "Partial-CNN": a U-Net whose convolutions are partial convolutions
(Liu et al., ECCV 2018), filters 64 -> 512, 20 % dropout, loss = MSE + SSIM terms, lr 5e-4 with an
exponential decay of 0.96, batch 16. The paper gives no code, kernel sizes, depth or loss weights,
so those follow Liu et al. 2018 (7/5/5/3/3 kernels, stride-2 encoder, nearest upsampling + skip
connections in the decoder). Weights for the loss terms are options of pconv_baseline.py.

Conventions as elsewhere: image (B,1,H,W) normalised to about [-1, 1]; `missing` = 1 where a pixel
is missing. Inside the network `valid` = 1 - missing.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PConv(nn.Module):
    """Partial convolution with a single-channel mask: the output only uses valid inputs,
    re-weighted by how many were valid, and the mask grows (any valid input -> valid output)."""

    def __init__(self, cin, cout, k, stride=1):
        super().__init__()
        self.k, self.stride, self.pad = k, stride, k // 2
        self.conv = nn.Conv2d(cin, cout, k, stride, self.pad, bias=False)
        self.bias = nn.Parameter(torch.zeros(cout))
        self.register_buffer("ones", torch.ones(1, 1, k, k))

    def forward(self, x, valid):
        with torch.no_grad():
            cnt = F.conv2d(valid, self.ones, stride=self.stride, padding=self.pad)
            new_valid = (cnt > 0).float()
            ratio = (self.k * self.k) / cnt.clamp(min=1.0) * new_valid
        out = self.conv(x * valid) * ratio + self.bias.view(1, -1, 1, 1) * new_valid
        return out, new_valid


class Enc(nn.Module):
    def __init__(self, cin, cout, k, bn=True):
        super().__init__()
        self.p = PConv(cin, cout, k, stride=2)
        self.bn = nn.BatchNorm2d(cout) if bn else nn.Identity()

    def forward(self, x, v):
        x, v = self.p(x, v)
        return F.relu(self.bn(x)), v


class Dec(nn.Module):
    def __init__(self, cin, cout, last=False, dropout=0.2):
        super().__init__()
        self.p = PConv(cin, cout, 3)
        self.last = last
        self.bn = nn.Identity() if last else nn.BatchNorm2d(cout)
        self.drop = nn.Identity() if last else nn.Dropout2d(dropout)

    def forward(self, x, v, skip, skip_v):
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        v = F.interpolate(v, size=skip.shape[-2:], mode="nearest")
        x, v = self.p(torch.cat([x, skip], 1), torch.maximum(v, skip_v))
        if self.last:
            return x, v
        return self.drop(F.leaky_relu(self.bn(x), 0.2)), v


class PConvUNet(nn.Module):
    def __init__(self, base=64, dropout=0.2):
        super().__init__()
        self.config = dict(base=base, dropout=dropout)
        b = base
        self.e1 = Enc(1, b, 7, bn=False)
        self.e2 = Enc(b, 2 * b, 5)
        self.e3 = Enc(2 * b, 4 * b, 5)
        self.e4 = Enc(4 * b, 8 * b, 3)
        self.e5 = Enc(8 * b, 8 * b, 3)
        self.d5 = Dec(16 * b, 8 * b, dropout=dropout)
        self.d4 = Dec(12 * b, 4 * b, dropout=dropout)
        self.d3 = Dec(6 * b, 2 * b, dropout=dropout)
        self.d2 = Dec(3 * b, b, dropout=dropout)
        self.d1 = Dec(b + 1, 1, last=True)

    downsample_factor = 32

    def forward(self, x, missing):
        v0 = 1.0 - missing
        x0 = x * v0
        x1, v1 = self.e1(x0, v0)
        x2, v2 = self.e2(x1, v1)
        x3, v3 = self.e3(x2, v2)
        x4, v4 = self.e4(x3, v3)
        x5, v5 = self.e5(x4, v4)
        h, v = self.d5(x5, v5, x4, v4)
        h, v = self.d4(h, v, x3, v3)
        h, v = self.d3(h, v, x2, v2)
        h, v = self.d2(h, v, x1, v1)
        h, _ = self.d1(h, v, x0, v0)
        return h


def _gauss(win=11, sigma=1.5, device="cpu"):
    g = torch.exp(-((torch.arange(win, device=device) - win // 2) ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(a, b, data_range=2.0):
    """Mean SSIM of two (B,1,H,W) tensors (Gaussian window 11, sigma 1.5)."""
    w = _gauss(device=a.device)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_a, mu_b = F.conv2d(a, w, padding=5), F.conv2d(b, w, padding=5)
    saa = F.conv2d(a * a, w, padding=5) - mu_a ** 2
    sbb = F.conv2d(b * b, w, padding=5) - mu_b ** 2
    sab = F.conv2d(a * b, w, padding=5) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return s.mean()


def pconv_loss(pred, gt, missing, w_hole=1.0, w_valid=0.1, w_ssim=0.5):
    """MSE on the gaps + small MSE on the measured pixels + (1 - SSIM) of the composite image."""
    comp = pred * missing + gt * (1 - missing)
    mse_hole = ((pred - gt) ** 2 * missing).sum() / missing.sum().clamp(min=1)
    mse_valid = ((pred - gt) ** 2 * (1 - missing)).sum() / (1 - missing).sum().clamp(min=1)
    return w_hole * mse_hole + w_valid * mse_valid + w_ssim * (1 - ssim(comp, gt))


def load_pconv(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("arch") != "pconv":
        raise ValueError(f"{path} is not a partial-conv checkpoint")
    m = PConvUNet(**ck["model_config"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck


@torch.no_grad()
def pconv_inpaint(model, img, missing, device="cpu"):
    """img: 2-D array (gap values ignored), missing: bool. Returns the reconstruction in image units."""
    from .data import denormalize, normalize
    x, stats = normalize(img, missing)
    H, W = x.shape
    f = model.downsample_factor
    ph, pw = (-H) % f, (-W) % f
    xt = torch.from_numpy(x)[None, None].to(device)
    mt = torch.from_numpy(missing.astype(np.float32))[None, None].to(device)
    if ph or pw:
        mode = "reflect" if (ph < H and pw < W) else "replicate"
        xt = F.pad(xt * (1 - mt), (0, pw, 0, ph), mode=mode)
        mt = F.pad(mt, (0, pw, 0, ph), mode=mode)
    pred = model(xt, mt)[0, 0, :H, :W].float().cpu().numpy()
    out = denormalize(pred, stats)
    out[~missing] = img[~missing]
    return out
