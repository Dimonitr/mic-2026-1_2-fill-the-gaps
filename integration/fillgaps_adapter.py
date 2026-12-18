"""Adapter: our mask-conditional flow-matching models inside the fillgaps-diffusion pipeline.

Interface: fillgaps-diffusion/fillgaps/adapters.py. Their pipeline does the data handling for every
model (splits, scar.py masks, normalisation, padding, mean/std over samples, calibration, scoring);
this class only turns noise into one sample per batch element.

    python predict.py --adapter /path/to/mic-2026-1_2-fill-the-gaps/integration/fillgaps_adapter.py:FlowCondAdapter \
        --adapter-args '{"ckpt": "/path/to/mic-2026-1_2-fill-the-gaps/weights/flow_2d.pt"}' \
        --manifest scarred_test/manifest.csv --out pred_flow2d --n-samples 16 --steps 32 --batch 16

Translation between the two conventions (checked against cond_infer.run_items):
  * target: their normalize() maps the 0.5 / 99.5 percentiles of the measured pixels to -1 / 1
    (clip +-10); ours uses the same quantiles (norm_q = 0.005, 0.995), clipped to +-3.
    -> cond is clipped to +-3, otherwise identical. Output is in the same normalised units.
  * context: theirs = previous frames normalised with the TARGET's stats + validity planes
    (1 = frame exists). Ours = each frame normalised by its OWN quantiles (affine invariant, so
    re-normalising their planes reproduces ours exactly) + a per-pixel code
    (1 measured, 0.5 filled estimate, 0 unavailable). The interface gives no per-pixel mask for
    context frames, so an existing frame gets code `ctx_code` everywhere (default 1.0 = treated
    as fully measured, which is what clean / interpolated / recursive context look like here).
  * time: x_0 = noise at t = 0, data at t = 1, Euler (or Heun) steps; `steps` = ODE steps
    (override with "ode_steps" in --adapter-args).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from config import add_repo_paths  # noqa: E402

add_repo_paths()
from cond_model import load_cond_model, sample_conditional  # noqa: E402

THEIR_Q = (0.005, 0.995)  # fillgaps.data.normalize: np.percentile(known, (0.5, 99.5))


class FlowCondAdapter:
    downsample_factor = 32  # UNet channel_mult 1,1,2,2,4,4 -> 5 down-samplings
    max_gap_min = 60.0

    def __init__(self, device, ckpt, ode_steps=None, solver="euler", amp=True, ctx_code=1.0, clip=3.0,
                 use_context=True, max_gap_min=60.0, mc_dropout=False):
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        self.model, self.cfg, ck = load_cond_model(ckpt, self.device)
        del ck
        q = tuple(self.cfg.get("norm_q") or ())
        if not q or abs(q[0] - THEIR_Q[0]) > 1e-9 or abs(q[1] - THEIR_Q[1]) > 1e-9:
            raise SystemExit(f"{ckpt}: trained with norm_q={q or 'min/max'}; this adapter assumes "
                             f"{THEIR_Q} (the diffusion pipeline's normalisation)")
        self.n_ctx = int(self.cfg.get("n_ctx", 0))
        self.context_frames = self.n_ctx if use_context else 0
        self.ode_steps = int(ode_steps) if ode_steps else None
        self.solver, self.amp, self.ctx_code, self.clip = solver, bool(amp), float(ctx_code), float(clip)
        self.max_gap_min = float(max_gap_min)
        self.mc_dropout = bool(mc_dropout)
        print(f"[FlowCondAdapter] {Path(ckpt).parent.parent.name}: n_ctx={self.n_ctx} "
              f"(context {'on' if self.context_frames else 'off'}), solver={solver}, amp={self.amp}", flush=True)

    def _renorm(self, c: torch.Tensor) -> torch.Tensor:
        """(B, H, W) -> per-frame robust quantile normalisation (as in training), clipped."""
        B = c.shape[0]
        flat = c.reshape(B, -1).float()
        qs = torch.quantile(flat, torch.tensor(THEIR_Q, device=c.device), dim=1)  # (2, B)
        lo, hi = qs[0][:, None, None], qs[1][:, None, None]
        out = 2.0 * (c - lo) / (hi - lo).clamp_min(1e-6) - 1.0
        return out.clamp(-self.clip, self.clip)

    def _condition(self, cond, mask, context):
        keep = 1.0 - mask
        y = cond.clamp(-self.clip, self.clip) * keep
        chans = [y, keep]
        if self.n_ctx:
            B, _, H, W = cond.shape
            frames, codes = [], []
            for j in range(self.n_ctx):
                if context is not None and self.context_frames and j < context.shape[1] // 2:
                    k = context.shape[1] // 2
                    valid = (context[:, k + j] > 0.5).float()  # (B, H, W)
                    has = valid.flatten(1).amax(1) > 0  # frame exists
                    f = torch.where(has[:, None, None], self._renorm(context[:, j]), torch.zeros_like(valid))
                    frames.append((f * valid)[:, None])
                    codes.append((valid * self.ctx_code)[:, None])
                else:
                    frames.append(torch.zeros((B, 1, H, W), device=cond.device))
                    codes.append(torch.zeros((B, 1, H, W), device=cond.device))
            chans += frames + codes
        return torch.cat(chans, 1).float()

    @torch.no_grad()
    def sample(self, cond, mask, context, generator, steps):
        c = self._condition(cond, mask, context)
        x = sample_conditional(self.model, c, ode_steps=self.ode_steps or int(steps), solver=self.solver,
                               generator=generator, use_amp=self.amp and self.device.type == "cuda",
                               mc_dropout=self.mc_dropout)
        return x
