"""Example adapter: this repo's own diffusion model behind the adapter interface.
It gives the same results as --ckpt and is here to show (and test) the interface.

  python predict.py --adapter adapters/diffusion_adapter.py:DiffusionAdapter \
      --adapter-args '{"ckpt": "runs/sicm/last.pt"}' --manifest scarred_test/manifest.csv --out pred_x
"""
from fillgaps.common import load_model
from fillgaps.diffusion import Diffusion


class DiffusionAdapter:
    def __init__(self, device, ckpt, eta=1.0):
        self.model, ck = load_model(ckpt, device)
        self.diff = Diffusion(ck.get("T", 1000), device)
        self.context_frames = int(ck.get("context", 0))
        self.max_gap_min = float(ck.get("max_gap_min", 60.0))
        self.downsample_factor = self.model.downsample_factor
        self.eta = eta

    def sample(self, cond, mask, context, generator, steps):
        return self.diff.sample(self.model, cond, mask, steps=steps, eta=self.eta, generator=generator, extra=context)
