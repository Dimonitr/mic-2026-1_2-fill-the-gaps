"""Gaussian diffusion (DDPM) for inpainting.

Training: the clean image is noised only inside the gaps; measured pixels are given to the
network clean, and the loss is computed on the gaps only.
Sampling: stochastic DDPM sampling on a strided subset of the timesteps (eta=1 by default;
eta=0 gives the deterministic DDIM-form update), with the measured pixels put
back after every step, so the result always agrees exactly with the measurement.

Conventions: tensors are (B, 1, H, W); mask = 1 where a pixel is MISSING, 0 where it was measured.
Images are normalised to roughly [-1, 1] (see data.normalize).
"""
from __future__ import annotations

import math

import torch


def cosine_alphas_cumprod(T: int, s: float = 0.008) -> torch.Tensor:
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
    ac = f / f[0]
    betas = (1 - ac[1:] / ac[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, dim=0).float()


def model_input(x_t, cond, mask, extra=None):
    """Network input: noisy image, measured image, mask (+ optional context channels for 2.5D)."""
    parts = [x_t, cond, mask] + ([extra] if extra is not None and extra.shape[1] > 0 else [])
    return torch.cat(parts, dim=1)


class Diffusion:
    def __init__(self, T: int = 1000, device="cpu"):
        self.T = T
        self.ac = cosine_alphas_cumprod(T).to(device)       # alpha-bar_t, t = 0..T-1

    def to(self, device):
        self.ac = self.ac.to(device)
        return self

    def _ab(self, t):
        return self.ac[t].view(-1, 1, 1, 1)

    def q_sample(self, x0, t, noise):
        ab = self._ab(t)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def loss(self, model, gt, mask, extra=None):
        """gt: clean image (B,1,H,W), mask: 1 = missing. Returns scalar MSE on missing pixels."""
        b = gt.shape[0]
        cond = gt * (1 - mask)                                # what the microscope measured (0 in gaps)
        t = torch.randint(0, self.T, (b,), device=gt.device)
        noise = torch.randn_like(gt)
        x_t = self.q_sample(gt, t, noise) * mask + gt * (1 - mask)
        eps = model(model_input(x_t, cond, mask, extra), t)
        se = (eps.float() - noise) ** 2 * mask
        return se.sum() / mask.sum().clamp(min=1.0)

    @torch.no_grad()
    def sample(self, model, cond, mask, steps: int = 50, eta: float = 1.0, clip: float = 3.0,
               generator: torch.Generator | None = None, amp: bool = False, progress: bool = False,
               extra=None):
        """Draw one sample per batch element. cond: measured image (anything in the gaps is ignored)."""
        cond = cond * (1 - mask)
        dev = cond.device
        ts = torch.linspace(self.T - 1, 0, steps, device=dev).round().long()
        x = torch.randn(cond.shape, generator=generator, device=dev)
        x = x * mask + cond * (1 - mask)
        it = range(len(ts))
        if progress:
            from tqdm import tqdm
            it = tqdm(it, leave=False)
        x0 = x
        for i in it:
            t = ts[i]
            tb = t.repeat(cond.shape[0])
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp and dev.type == "cuda"):
                eps = model(model_input(x, cond, mask, extra), tb).float()
            ab = self.ac[t]
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-clip, clip)
            if i == len(ts) - 1:
                break
            ab_prev = self.ac[ts[i + 1]]
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()          # consistent with the clipped x0
            sigma = eta * ((1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev)).clamp(min=0).sqrt()
            dir_xt = (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            noise = torch.randn(cond.shape, generator=generator, device=dev)
            x = ab_prev.sqrt() * x0 + dir_xt + sigma * noise
            x = x * mask + cond * (1 - mask)                    # keep measured pixels exact
        return x0 * mask + cond * (1 - mask)
