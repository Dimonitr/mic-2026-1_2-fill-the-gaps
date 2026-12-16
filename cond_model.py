"""Mask-conditional flow matching: model, initialisation from the unconditional prior, loss, sampler.

Model input channels (in order):
    [x_t (1), y*keep (1), keep (1), ctx_1..ctx_n (n), meas_1..meas_n (n)]   -> 3 + 2n channels
Output: velocity for the target frame only (1 channel).

Training objective (independent coupling; minibatch OT is NOT used because pairing noise with
data irrespective of the condition would break conditioning):
    x_t = t * x1 + (1 - t) * x0,  target u = x1 - x0,
    loss = weighted MSE with weight 1 on missing pixels and `known_weight` on measured pixels.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import EMA, ScaledTimeUNet, _autocast_ctx


def cond_in_channels(n_ctx: int) -> int:
    return 3 + 2 * int(n_ctx)


def build_cond_model(cfg: dict, device: torch.device) -> ScaledTimeUNet:
    model = ScaledTimeUNet(
        image_size=int(cfg.get("image_size", 256)),
        in_channels=cond_in_channels(int(cfg.get("n_ctx", 2))),
        out_channels=1,
        model_channels=int(cfg.get("model_channels", 64)),
        num_res_blocks=int(cfg.get("num_res_blocks", 2)),
        channel_mult=str(cfg.get("channel_mult", "1,1,2,2,4,4")),
        attention_resolutions=str(cfg.get("attention_resolutions", "16,8")),
        dropout=float(cfg.get("dropout", 0.1)),
        use_scale_shift_norm=bool(cfg.get("use_scale_shift_norm", True)),
        num_heads=int(cfg.get("num_heads", 4)),
        grad_checkpoint=bool(cfg.get("grad_checkpoint", False)),
    )
    return model.to(device)


@torch.no_grad()
def init_from_unconditional(model: ScaledTimeUNet, ckpt_path: str | Path, use_ema: bool = True) -> str:
    """
    Warm-start from an unconditional Restora-Flow checkpoint (2D or 2.5D).
    The x_t input channel and the single output channel copy the prior's target-channel weights;
    all conditioning input channels are zero-initialised, so at step 0 the network equals the prior.
    """
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src = ck["ema"]["shadow"] if (use_ema and "ema" in ck) else ck["model"]
    src_cfg = ck.get("config", {})
    S = int(src_cfg.get("stack_depth", src_cfg.get("in_channels", 1)))
    mode = str(src_cfg.get("stack_mode", "centered"))
    tc = 0 if S == 1 else (S // 2 if mode == "centered" else S - 1)

    dst = model.state_dict()
    loaded, skipped = 0, []
    for k, v in src.items():
        if k not in dst:
            skipped.append(k)
            continue
        if k == "unet.input_blocks.0.0.weight":
            w = torch.zeros_like(dst[k])
            w[:, 0] = v[:, tc]
            dst[k].copy_(w)
        elif k in ("unet.out.2.weight", "unet.out.2.bias"):
            dst[k].copy_(v[tc:tc + 1])
        elif dst[k].shape == v.shape:
            dst[k].copy_(v)
        else:
            skipped.append(k)
            continue
        loaded += 1
    return f"init from {ckpt_path} (S={S}, target_ch={tc}): loaded {loaded} tensors, skipped {len(skipped)}"


def compute_cond_cfm_loss(
    model: nn.Module,
    x1: torch.Tensor,
    keep: torch.Tensor,
    ctx: torch.Tensor,
    ctx_meas: torch.Tensor,
    known_weight: float = 0.1,
    t_repeats: int = 1,
    channels_last: bool = False,
) -> torch.Tensor:
    """x1, keep: (B,1,H,W); ctx, ctx_meas: (B,n,H,W)."""
    R = max(1, int(t_repeats))
    if R > 1:
        x1, keep, ctx, ctx_meas = (z.repeat(R, 1, 1, 1) for z in (x1, keep, ctx, ctx_meas))
    B = x1.shape[0]
    # stratified t across repeats for lower-variance gradients
    base = torch.rand(B, device=x1.device)
    strat = torch.arange(B, device=x1.device) // (B // R) if R > 1 else torch.zeros(B, device=x1.device)
    t = ((strat + base) / R).clamp(0.0, 1.0 - 1e-5)
    x0 = torch.randn_like(x1)
    tv = t.view(B, 1, 1, 1)
    xt = tv * x1 + (1.0 - tv) * x0
    inp = torch.cat([xt, x1 * keep, keep, ctx, ctx_meas], dim=1)
    if channels_last:
        inp = inp.contiguous(memory_format=torch.channels_last)
    v = model(inp, t).float()
    err = (v - (x1 - x0).float()) ** 2
    w = (1.0 - keep) + known_weight * keep
    return (err * w).sum() / w.sum().clamp_min(1.0)


def _set_mc_dropout(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train(enabled)


@torch.no_grad()
def sample_conditional(
    model: nn.Module,
    cond: torch.Tensor,
    ode_steps: int = 32,
    solver: str = "euler",
    generator: Optional[torch.Generator] = None,
    use_amp: bool = True,
    channels_last: bool = True,
    mc_dropout: bool = False,
) -> torch.Tensor:
    """
    Integrate the conditional ODE from noise (t=0) to data (t=1).
    cond: (N, 2+2n, H, W) = [y*keep, keep, ctx..., meas...], H and W multiples of 32.
    Returns (N, 1, H, W) samples with measured pixels replaced by observations.
    """
    model.eval()
    _set_mc_dropout(model, mc_dropout)
    dev = cond.device
    N, _, H, W = cond.shape
    x = torch.randn((N, 1, H, W), device=dev, dtype=torch.float32, generator=generator)
    ts = torch.linspace(0.0, 1.0, int(ode_steps) + 1, device=dev)
    use_cl = bool(channels_last and dev.type == "cuda")

    def vel(xc, tc):
        inp = torch.cat([xc, cond], dim=1)
        if use_cl:
            inp = inp.contiguous(memory_format=torch.channels_last)
        with _autocast_ctx(dev, use_amp=use_amp):
            return model(inp, tc.expand(N)).float()

    for i in range(len(ts) - 1):
        t0, t1 = ts[i], ts[i + 1]
        dt = t1 - t0
        v0 = vel(x, t0)
        if solver == "heun" and i < len(ts) - 2:
            x_pred = x + dt * v0
            v1 = vel(x_pred, t1)
            x = x + dt * 0.5 * (v0 + v1)
        else:
            x = x + dt * v0
    _set_mc_dropout(model, False)
    y, keep = cond[:, 0:1], cond[:, 1:2]
    return keep * y + (1.0 - keep) * x


def load_cond_model(ckpt_path: str | Path, device: torch.device, use_ema: bool = True):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    model = build_cond_model(cfg, device)
    if use_ema and "ema" in ck:
        ema = EMA(model, decay=float(cfg.get("ema_decay", 0.999)))
        ema.load_state_dict(ck["ema"], device)
        ema.copy_to(model)
    else:
        model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, ck
