"""Native-resolution batched inference for the mask-conditional model (shared by train/eval)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from cond_data import build_condition, denormalize_np, normalize_measured_np, pad_to_multiple
from cond_model import sample_conditional


@dataclass
class CtxSlot:
    """One causal context frame.

    frames:   (H, W) shared by all K trajectories, or (K, H, W) per-trajectory (recursive mode).
    measured: (H, W) bool, True where the frame holds real measurements.
    filled:   True if unmeasured pixels hold an estimate (a reconstruction); False if they
              hold arbitrary scar fill values (they are zeroed after normalisation, as in training).
    """

    frames: np.ndarray
    measured: np.ndarray
    filled: bool


@dataclass
class InferItem:
    key: Any
    y: np.ndarray            # (H, W) raw native grayscale (scarred)
    miss: np.ndarray         # (H, W) bool, True = missing
    ctx: List[Optional[CtxSlot]] = field(default_factory=list)


def _norm_ctx(slot: Optional[CtxSlot], K: int, H: int, W: int, est_code: float = 0.5, norm_q=None):
    """Per-trajectory normalised context (K, H, W) and measured code map (H, W), or (None, None).
    Code: 1 measured, `est_code` for filled estimates, 0 for junk (scar fill values)."""
    if slot is None or slot.frames.shape[-2:] != (H, W):
        return None, None
    meas = slot.measured.astype(bool)
    frames = slot.frames if slot.frames.ndim == 3 else slot.frames[None]
    out = np.empty((frames.shape[0], H, W), np.float32)
    for k in range(frames.shape[0]):
        n, _, _ = normalize_measured_np(frames[k], meas, q=norm_q)
        if not slot.filled:
            n = np.where(meas, n, 0.0)
        out[k] = n
    if out.shape[0] == 1 and K > 1:
        out = np.broadcast_to(out, (K, H, W))
    code = np.where(meas, 1.0, est_code if slot.filled else 0.0).astype(np.float32)
    return out, code


@torch.no_grad()
def run_items(
    model: torch.nn.Module,
    items: Sequence[InferItem],
    n_ctx: int,
    num_samples: int,
    device: torch.device,
    ode_steps: int = 32,
    solver: str = "euler",
    max_batch: int = 256,
    seed: int = 0,
    mc_dropout: bool = False,
    use_amp: bool = True,
    channels_last: bool = True,
    est_code: float = 0.5,
    norm_q: Optional[Tuple[float, float]] = None,
) -> Dict[Any, np.ndarray]:
    """Returns {item.key: (K, H, W) float32 native-intensity samples (measured pixels exact)}."""
    K = int(num_samples)
    buckets: Dict[Tuple[int, int], List[InferItem]] = {}
    for it in items:
        buckets.setdefault(tuple(it.y.shape), []).append(it)

    def _cond(it: InferItem):
        H, W = it.y.shape
        keep = (~it.miss).astype(np.float32)
        yn, lo, hi = normalize_measured_np(it.y, ~it.miss, q=norm_q)
        slots = (list(it.ctx) + [None] * n_ctx)[:n_ctx]
        normed = [_norm_ctx(s, K, H, W, est_code, norm_q) for s in slots]
        per_traj = [build_condition(yn, keep, [None if c is None else c[k] for c, _ in normed],
                                    [m for _, m in normed]) for k in range(K)]
        return torch.stack(per_traj, 0), lo, hi  # (K, C, H, W)

    results: Dict[Any, np.ndarray] = {}
    call = 0
    per_chunk = max(1, int(max_batch) // K)
    for (H, W), group in buckets.items():
        for g0 in range(0, len(group), per_chunk):
            chunk = group[g0:g0 + per_chunk]
            built = [_cond(it) for it in chunk]
            conds = torch.cat([b[0] for b in built], 0)  # (m*K, C, H, W)
            outs = []
            for s in range(0, conds.shape[0], int(max_batch)):
                c = conds[s:s + int(max_batch)].to(device, non_blocking=True)
                c, _ = pad_to_multiple(c, 32)
                gen = torch.Generator(device=device)
                gen.manual_seed(int(seed) * 7919 + call)
                call += 1
                x = sample_conditional(model, c, ode_steps=ode_steps, solver=solver, generator=gen,
                                       use_amp=use_amp, channels_last=channels_last, mc_dropout=mc_dropout)
                outs.append(x[:, 0, :H, :W].float().cpu())
            allx = torch.cat(outs, 0).numpy().reshape(len(chunk), K, H, W)
            for it, (_, lo, hi), xs in zip(chunk, built, allx):
                native = denormalize_np(xs, lo, hi)
                native[:, ~it.miss] = it.y[~it.miss]
                results[it.key] = native
    return results


def to_native_layout(recon2d: np.ndarray, like: np.ndarray) -> np.ndarray:
    """Match the ground-truth channel layout ((H,W) or (H,W,C) with identical channels)."""
    if like.ndim == 3 and like.shape[-1] in (3, 4):
        out = np.repeat(recon2d[..., None], like.shape[-1], axis=-1).astype(np.float32)
        if like.shape[-1] == 4:
            out[..., 3] = like[..., 3]
        return out
    if like.ndim == 3 and like.shape[-1] == 1:
        return recon2d[..., None].astype(np.float32)
    return recon2d.astype(np.float32)
