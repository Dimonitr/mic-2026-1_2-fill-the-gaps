"""Restora-Flow UNet wrapper, EMA, OT-CFM loss, and mask-guided ODE sampler."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from config import add_repo_paths

add_repo_paths()


class ScaledTimeUNet(nn.Module):
    """Wraps Restora-Flow medical UNetModel and maps continuous t in [0, 1] -> [0, 1000]."""

    def __init__(
        self,
        image_size: int = 256,
        in_channels: int = 1,
        out_channels: int = 1,
        model_channels: int = 64,
        num_res_blocks: int = 2,
        channel_mult: str = "1,1,2,2,4,4",
        attention_resolutions: str = "16,8",
        dropout: float = 0.1,
        use_scale_shift_norm: bool = True,
        num_heads: int = 4,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        from generative_model.modules import AttentionBlock, ResBlock
        from generative_model.unet import create_model

        self.image_size = image_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.grad_checkpoint = bool(grad_checkpoint)
        self.unet = create_model(
            image_size=image_size,
            num_channels=model_channels,
            num_res_blocks=num_res_blocks,
            channel_mult=channel_mult,
            attention_resolutions=attention_resolutions,
            num_heads=num_heads,
            dropout=dropout,
            use_scale_shift_norm=use_scale_shift_norm,
            in_channels=in_channels,
            out_channels=out_channels,
            dims=2,
        )
        # AttentionBlock.forward hardcodes checkpoint(..., True), whose custom backward
        # does not preserve AMP autocast context and causes BFloat16/Float32 bias mismatches.
        for module in self.unet.modules():
            if isinstance(module, AttentionBlock) and not module.use_checkpoint:
                module.forward = module._forward

        if self.grad_checkpoint:
            def _make_amp_ckpt_forward(mod: nn.Module):
                orig_fn = mod._forward

                def _wrapped(*args):
                    if mod.training and torch.is_grad_enabled():
                        return torch_checkpoint(orig_fn, *args, use_reentrant=False)
                    return orig_fn(*args)

                return _wrapped

            for module in self.unet.modules():
                if isinstance(module, (ResBlock, AttentionBlock)):
                    module.forward = _make_amp_ckpt_forward(module)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        elif t.ndim > 1:
            t = t.view(x.shape[0])
        return self.unet(x, t.float() * 1000.0)


def build_model_from_config(cfg: dict, device: torch.device) -> ScaledTimeUNet:
    """Construct ScaledTimeUNet from a saved or active config dictionary."""
    channels = int(cfg.get("stack_depth", cfg.get("in_channels", 1)))
    model = ScaledTimeUNet(
        image_size=int(cfg.get("image_size", 256)),
        in_channels=channels,
        out_channels=channels,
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


class EMA:
    """Exponential moving average of model weights with warmup schedule."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.base_decay = float(decay)
        self.step = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    def update(self, model: nn.Module) -> None:
        self.step += 1
        decay = min(self.base_decay, (1.0 + self.step) / (10.0 + self.step))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k in self.shadow:
                    self.shadow[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)

    def copy_to(self, target_model: nn.Module) -> None:
        target_state = target_model.state_dict()
        for k, v in self.shadow.items():
            if k in target_state:
                target_state[k].copy_(v.to(target_state[k].device))

    def state_dict(self) -> dict:
        return {
            "base_decay": self.base_decay,
            "step": self.step,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict, device: torch.device) -> None:
        self.base_decay = float(state["base_decay"])
        self.step = int(state["step"])
        self.shadow = {k: v.to(device) for k, v in state["shadow"].items()}


def compute_ot_cfm_loss(
    model: nn.Module,
    x1: torch.Tensor,
    use_ot: bool = True,
    noise: Optional[torch.Tensor] = None,
    t: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Optimal-Transport Conditional Flow Matching objective:
      x_t = t * x_1 + (1 - t) * x_0,   target velocity u_t = x_1 - x_0.
    """
    B = x1.shape[0]
    x0 = noise.to(x1.device) if noise is not None else torch.randn_like(x1)

    if use_ot and B > 1:
        import ot

        x0_flat = x0.view(B, -1).float()
        x1_flat = x1.view(B, -1).float()
        # Pairwise squared Euclidean distances computed on GPU
        M = torch.cdist(x0_flat, x1_flat, p=2).pow(2).detach().cpu().numpy().astype(np.float64)
        a = np.full(B, 1.0 / B, dtype=np.float64)
        b = np.full(B, 1.0 / B, dtype=np.float64)
        plan = ot.emd(a, b, M)
        p = plan.ravel()
        p_sum = p.sum()
        if p_sum > 0:
            p = p / p_sum
            choices = np.random.choice(B * B, size=B, replace=True, p=p)
            idx0, idx1 = np.divmod(choices, B)
            x0 = x0[torch.as_tensor(idx0, device=x1.device, dtype=torch.long)]
            x1 = x1[torch.as_tensor(idx1, device=x1.device, dtype=torch.long)]

    if t is None:
        t = torch.rand(B, device=x1.device, dtype=x1.dtype)
    else:
        t = t.to(device=x1.device, dtype=x1.dtype)

    t_view = t.view(B, 1, 1, 1)
    xt = t_view * x1 + (1.0 - t_view) * x0
    target_v = x1 - x0
    pred_v = model(xt, t)
    return F.mse_loss(pred_v, target_v)


class RestoraFlowSampler:
    """Unconditional Euler ODE sampler and Restora-Flow mask-guided inpainting sampler."""

    @staticmethod
    @torch.no_grad()
    def sample_unconditional(
        model: nn.Module,
        n_samples: int,
        image_size: int,
        device: torch.device,
        ode_steps: int = 64,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        model.eval()
        in_channels = int(getattr(model, "in_channels", 1))
        x = torch.randn((n_samples, in_channels, image_size, image_size), device=device)
        if seed is not None:
            gen = torch.Generator(device=x.device)
            gen.manual_seed(int(seed))
            x = torch.randn(
                (n_samples, in_channels, image_size, image_size),
                device=x.device,
                generator=gen,
            )
        ts = torch.linspace(0.0, 1.0, int(ode_steps) + 1, device=device)
        for idx in range(len(ts) - 1):
            t_cur = ts[idx]
            dt = ts[idx + 1] - t_cur
            t_vec = t_cur.repeat(n_samples)
            x = x + dt * model(x, t_vec)
        return x.clamp(-1.0, 1.0)

    @staticmethod
    @torch.no_grad()
    def sample_inpaint_batch(
        model: nn.Module,
        x_obs: torch.Tensor,
        keep_mask: torch.Tensor,
        ode_steps: int = 64,
        correction_steps: int = 1,
        num_samples: int = 10,
        sample_batch_size: int = 10,
        seed: Optional[int] = None,
        clip_x1: float = 1.5,
        target_ch: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generate `num_samples` stochastic inpainting realizations for a single 2D or 2.5D stack.

        Args:
            x_obs:     (1, C, H, W) normalized observed image/stack in [-1, 1].
            keep_mask: (1, C, H, W) float mask where 1.0 = known pixel, 0.0 = missing.
            target_ch: if set, extract only channel `target_ch` -> shape (num_samples, H, W);
                       otherwise return all channels -> shape (num_samples, C, H, W).
        """
        from generative_model.scheduler import get_schedule_jump

        if correction_steps < 1:
            raise ValueError("correction_steps must be >= 1")

        model.eval()
        device = x_obs.device

        times = get_schedule_jump(
            t_T=int(ode_steps),
            n_sample=1,
            jump_length=1,
            jump_n_sample=int(correction_steps) + 1,
        )
        t_min, t_max = min(times), max(times)
        times = [(v - t_min) / (t_max - t_min) for v in times]
        times.reverse()
        time_pairs = list(zip(times[:-1], times[1:]))

        gen = torch.Generator(device=device) if seed is not None else None
        if gen is not None and seed is not None:
            gen.manual_seed(int(seed))

        outputs = []
        remaining = int(num_samples)
        while remaining > 0:
            bs = min(remaining, int(sample_batch_size))
            x_obs_b = x_obs.expand(bs, -1, -1, -1)
            mask_b = keep_mask.expand(bs, -1, -1, -1)

            x = torch.randn(x_obs_b.shape, device=device, generator=gen)
            pred_x_start = False
            out_sample = x

            for t_last, t_cur in time_pairs:
                if t_last < t_cur:
                    if pred_x_start:
                        eps = torch.randn(x.shape, device=device, generator=gen)
                        z_prim = t_last * x_obs_b + (1.0 - t_last) * eps
                        x = mask_b * z_prim + (1.0 - mask_b) * x

                    delta_t = t_cur - t_last
                    t_vec = torch.full((bs,), float(t_last), device=device, dtype=x.dtype)
                    x = x + delta_t * model(x, t_vec)
                    out_sample = x
                    pred_x_start = True
                else:
                    # Trajectory correction jump back to t_cur
                    t_vec = torch.full((bs,), float(t_last), device=device, dtype=x.dtype)
                    x_1_prim = (x + (1.0 - t_last) * model(x, t_vec)).clamp(-clip_x1, clip_x1)
                    eps = torch.randn(x.shape, device=device, generator=gen)
                    x = t_cur * x_1_prim + (1.0 - t_cur) * eps

            out_sample = out_sample.clamp(-1.0, 1.0)
            out_sample = mask_b * x_obs_b + (1.0 - mask_b) * out_sample
            if target_ch is not None:
                outputs.append(out_sample[:, target_ch].detach().cpu())
            else:
                outputs.append(out_sample.detach().cpu())
            remaining -= bs

        return torch.cat(outputs, dim=0)
