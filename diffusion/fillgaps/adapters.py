"""Plug any other inpainting model (e.g. a flow-matching model) into this pipeline.

Everything around the model is shared, so the comparison is fair: same splits, same masks,
same normalisation (fillgaps.data.normalize), same padding, same output files (recon/, std/,
samples/), same calibration and the same scoring. An adapter only has to turn noise into
samples for ONE batch:

    class MyAdapter:
        context_frames = 0          # 2 for a 2.5D model (previous frames as context), else 0
        downsample_factor = 8       # H and W are padded to a multiple of this
        max_gap_min = 60.0          # (2.5D) frames further apart do not count as previous

        def __init__(self, device, **kwargs):          # kwargs come from --adapter-args JSON
            ...load the checkpoint...

        def sample(self, cond, mask, context, generator, steps):
            # cond    (B,1,H,W)  measured image, normalised to about [-1, 1], 0 in the gaps
            # mask    (B,1,H,W)  1 = missing pixel, 0 = measured
            # context (B,2k,H,W) or None: k previous frames (same normalisation as cond), then
            #                    k validity planes (1 = that frame exists, 0 = no frame / empty)
            # generator          torch.Generator: use it for all noise, so runs are repeatable
            # steps              --steps from the command line (ODE/SDE steps for your sampler)
            # return  (B,1,H,W)  one sample per batch element (measured pixels are reset after)
            ...

Use it with  --adapter path/to/my_adapter.py:MyAdapter --adapter-args '{"ckpt": "..."}'
in predict.py, and as  --ckpt 'adapter:path/to/my_adapter.py:MyAdapter' --adapter-args '{...}'
in gap_sweep.py, scan_planning.py and rolling_eval.py.
adapters/diffusion_adapter.py wraps this repo's own diffusion model as an example, and
adapters/flow_matching_template.py is a starting point for a flow-matching model.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def load_adapter(spec: str, device, args="{}"):
    """spec: 'path/to/file.py:ClassName' (an optional 'adapter:' prefix is ignored)."""
    if spec.startswith("adapter:"):
        spec = spec[len("adapter:"):]
    path, _, cls = spec.rpartition(":")
    if not path or not cls:
        raise SystemExit(f"adapter must look like path/to/file.py:ClassName, got {spec!r}")
    p = Path(path).resolve()
    sys.path.insert(0, str(p.parent))            # so the adapter can import its own modules
    mod_spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    kwargs = json.loads(args) if isinstance(args, str) else dict(args or {})
    obj = getattr(mod, cls)(device=device, **kwargs)
    for attr, default in (("context_frames", 0), ("downsample_factor", 8), ("max_gap_min", 60.0)):
        if not hasattr(obj, attr):
            setattr(obj, attr, default)
    if not callable(getattr(obj, "sample", None)):
        raise SystemExit(f"{spec}: the adapter needs a sample(cond, mask, context, generator, steps) method")
    return obj
