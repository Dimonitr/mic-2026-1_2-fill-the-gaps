"""Conditional U-Net for diffusion inpainting (Palette / guided-diffusion style, grayscale).

Input channels: [noisy image x_t, masked measurement, mask]  -> 3 channels
Output: predicted noise (epsilon), 1 channel.

The network is fully convolutional (plus self-attention at the coarse levels), so it works on
any image whose height and width are divisible by 2**(len(mults)-1). predict.py pads for you.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def norm(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(32, ch // 4) if ch >= 4 else 1, ch)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, temb: int, dropout: float):
        super().__init__()
        self.n1 = norm(cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(temb, 2 * cout)           # scale-shift conditioning on the timestep
        self.n2 = norm(cout)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + scale) + shift
        h = self.c2(self.drop(F.silu(h)))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.n = norm(ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.out = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(b, 3, self.heads, c // self.heads, h * w).unbind(1)
        q, k, v = (t.transpose(-1, -2) for t in (q, k, v))          # (b, heads, hw, d)
        a = F.scaled_dot_product_attention(q, k, v)                   # memory-efficient on GPU
        a = a.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.out(a)


class UNet(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = 1, base: int = 64, mults=(1, 2, 4, 8),
                 num_res: int = 2, attn_levels=(3,), dropout: float = 0.1):
        """attn_levels: which resolution levels (0 = full size) get self-attention."""
        super().__init__()
        self.config = dict(in_ch=in_ch, out_ch=out_ch, base=base, mults=tuple(mults),
                           num_res=num_res, attn_levels=tuple(attn_levels), dropout=dropout)
        temb = base * 4
        self.base = base
        self.t_mlp = nn.Sequential(nn.Linear(base, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.inp = nn.Conv2d(in_ch, base, 3, padding=1)

        self.down = nn.ModuleList()
        chans = [base]
        ch = base
        for lvl, m in enumerate(mults):
            for _ in range(num_res):
                blk = nn.ModuleList([ResBlock(ch, base * m, temb, dropout)])
                ch = base * m
                if lvl in attn_levels:
                    blk.append(Attention(ch))
                self.down.append(blk)
                chans.append(ch)
            if lvl != len(mults) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(ch, ch, 3, stride=2, padding=1)]))
                chans.append(ch)

        self.mid = nn.ModuleList([ResBlock(ch, ch, temb, dropout), Attention(ch), ResBlock(ch, ch, temb, dropout)])

        self.up = nn.ModuleList()
        for lvl, m in reversed(list(enumerate(mults))):
            for i in range(num_res + 1):
                blk = nn.ModuleList([ResBlock(ch + chans.pop(), base * m, temb, dropout)])
                ch = base * m
                if lvl in attn_levels:
                    blk.append(Attention(ch))
                if lvl != 0 and i == num_res:
                    blk.append(nn.Upsample(scale_factor=2, mode="nearest"))
                    blk.append(nn.Conv2d(ch, ch, 3, padding=1))
                self.up.append(blk)

        self.out = nn.Sequential(norm(ch), nn.SiLU(), nn.Conv2d(ch, out_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    @property
    def downsample_factor(self) -> int:
        return 2 ** (len(self.config["mults"]) - 1)

    def _run(self, blk, h, emb):
        for layer in blk:
            h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h)
        return h

    def forward(self, x, t):
        emb = self.t_mlp(timestep_embedding(t, self.base))
        h = self.inp(x)
        hs = [h]
        for blk in self.down:
            h = self._run(blk, h, emb)
            hs.append(h)
        for layer in self.mid:
            h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h)
        for blk in self.up:
            h = torch.cat([h, hs.pop()], dim=1)
            h = self._run(blk, h, emb)
        return self.out(h)
