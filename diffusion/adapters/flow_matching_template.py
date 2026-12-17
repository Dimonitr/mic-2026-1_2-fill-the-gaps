"""Template: wrap a flow-matching inpainting model (2D or 2.5D) for this pipeline.

Fill in the three TODOs with your friend's code. Everything else (data, masks, normalisation,
mean/std from samples, calibration, evaluate.py scoring, figures, sweeps) is shared with the
diffusion models, so the numbers are directly comparable.

  python predict.py --adapter adapters/flow_matching_template.py:FlowAdapter \
      --adapter-args '{"ckpt": "runs/flow/last.pt", "context_frames": 0}' \
      --manifest scarred_test/manifest.csv --out pred_test_flow --n-samples 16 --steps 50

Training on the same splits and masks: build the training batches with
fillgaps.data.InpaintDataset + MaskSampler (as train.py does). Each item is
(clean, mask, context): clean (1,H,W) normalised, mask (1,H,W) 1 = missing, context (2k,H,W).
The network input should be built from cond = clean * (1 - mask), mask and context, exactly as
sample() below receives them.
"""
import torch


class FlowAdapter:
    downsample_factor = 8            # TODO: 2 ** (number of down-sampling levels of the network)

    def __init__(self, device, ckpt, context_frames=0, **kwargs):
        self.device = device
        self.context_frames = int(context_frames)     # 2 for the 2.5D version
        # TODO 1: build the network and load the weights, e.g.
        #   self.net = FriendsUNet(...); self.net.load_state_dict(torch.load(ckpt)["model"])
        #   self.net.to(device).eval()
        raise NotImplementedError("fill in adapters/flow_matching_template.py with the flow model")

    def velocity(self, x_t, t, cond, mask, context):
        # TODO 2: the network's velocity v(x_t, t | condition), shape (B,1,H,W)
        inp = [x_t, cond, mask] + ([context] if context is not None else [])
        return self.net(torch.cat(inp, 1), t)

    @torch.no_grad()
    def sample(self, cond, mask, context, generator, steps):
        # TODO 3: check the time convention of your friend's model. Here: x_0 = noise, x_1 = data,
        # Euler steps from t=0 to t=1, measured pixels kept fixed at every step.
        x = torch.randn(cond.shape, generator=generator, device=cond.device)
        for i in range(steps):
            t = torch.full((cond.shape[0],), i / steps, device=cond.device)
            x = x + self.velocity(x, t, cond, mask, context) / steps
            # put the measurement back, at the noise level of time t (rectified-flow path)
            tn = (i + 1) / steps
            x = x * mask + (tn * cond + (1 - tn) * torch.randn(cond.shape, generator=generator,
                                                                device=cond.device)) * (1 - mask)
        return x
