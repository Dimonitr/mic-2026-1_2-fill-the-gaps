from __future__ import annotations

import copy

import torch

from .model import UNet


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class EMA:
    """Exponential moving average of the weights. Sampling with EMA weights gives cleaner results."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, decay=None):
        d = self.decay if decay is None else decay
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.mul_(d).add_(p.detach(), alpha=1 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


def load_model(ckpt_path, device, use_ema=True):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = UNet(**ck["model_config"])
    sd = ck["ema"] if use_ema and ck.get("ema") is not None else ck["model"]
    model.load_state_dict(sd)
    return model.to(device).eval(), ck
