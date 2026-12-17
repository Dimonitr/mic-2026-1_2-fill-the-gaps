"""Shared helpers for the experiment scripts (gap_sweep.py, scan_planning.py).

They work on CLEAN test images (e.g. data/test from prepare_splits.py), make masks themselves,
reconstruct with one or more trained models (+ the interpolation baseline) and score with the
starter kit's evaluate.py, on the missing pixels.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from .common import load_model
from .data import frame_time, list_images, previous_frames, read_image
from .diffusion import Diffusion


def load_evaluate(kit):
    spec = importlib.util.spec_from_file_location("evaluate", Path(kit) / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ImageCache:
    def __init__(self):
        self.c = {}

    def __call__(self, p):
        p = Path(p)
        if p not in self.c:
            self.c[p] = read_image(p)
        return self.c[p]


class Model:
    """A trained diffusion checkpoint + its calibration, ready to reconstruct one image."""

    has_uncertainty = True

    def __init__(self, ckpt, label, device, n_samples=8, steps=50, batch=8, amp=False, calibration=None,
                 cache=None, adapter_args="{}"):
        from predict import inpaint          # noqa: deferred import (predict.py lives in the repo root)
        self._inpaint = inpaint
        self.label = label
        self.device = device
        if str(ckpt).startswith("adapter:"):     # external model, e.g. flow matching (fillgaps/adapters.py)
            from .adapters import load_adapter
            self.model, self.diff = load_adapter(ckpt, device, adapter_args), None
            self.k = int(self.model.context_frames)
            self.max_gap = float(self.model.max_gap_min)
            default_cal = None
        else:
            self.model, ck = load_model(ckpt, device)
            self.diff = Diffusion(ck.get("T", 1000), device)
            self.k = int(ck.get("context", 0))
            self.max_gap = float(ck.get("max_gap_min", 60.0))
            default_cal = Path(ckpt).parent / "calibration.json"
        self.n_samples, self.steps, self.batch, self.amp = n_samples, steps, batch, amp
        cal = Path(calibration) if calibration else default_cal
        cal = cal if cal is not None else Path("__none__")
        self.scale = float(json.loads(cal.read_text())["std_scale"]) if cal.exists() else 1.0
        self.cal_file = cal if cal.exists() else None
        self.cache = cache or ImageCache()

    def context(self, path, folder_files):
        """Previous clean frames of `path` (list of arrays or None), or None for 2D models."""
        if not self.k:
            return None
        t = frame_time(path)
        if t is None:
            return [None] * self.k
        prev = previous_frames(t, folder_files, self.k, self.max_gap)
        return [self.cache(p) if p else None for p in prev]

    def reconstruct(self, img, missing, ctx=None, seed=0, return_samples=False):
        """img: 2-D array (values in the gaps are ignored), missing: bool. Returns mean, calibrated std
        (and the samples with return_samples=True)."""
        mean, std, samples, _ = self._inpaint(self.model, self.diff, img, missing, self.n_samples, self.batch, self.steps,
                                        1.0, self.device, self.amp, seed=seed, context=ctx, k=self.k)
        if return_samples:
            return mean, std * self.scale, samples
        return mean, std * self.scale


class PConvModel:
    """The partial-convolution U-Net baseline: one deterministic reconstruction, no std."""

    has_uncertainty = False
    k = 0
    scale = None
    cal_file = None

    def __init__(self, ckpt, label, device, **_):
        from .pconv import load_pconv
        self.label, self.device = label, device
        self.model, _ = load_pconv(ckpt, device)

    def context(self, path, folder_files):
        return None

    def reconstruct(self, img, missing, ctx=None, seed=0):
        from .pconv import pconv_inpaint
        return pconv_inpaint(self.model, img, missing, self.device), None


def is_pconv(ckpt):
    import torch
    return torch.load(ckpt, map_location="cpu", weights_only=False).get("arch") == "pconv"


def interpolate(img, missing):
    from baseline_interp import column_interp   # noqa: deferred import (repo root)
    return column_interp(np.where(missing, np.nan, img), missing)


def score(ev, gt, mean, missing, std=None):
    m = ev.compute_metrics(gt, mean, missing, std)
    keys = ("PSNR", "SSIM", "Pearson", "MAE", "gradient_Pearson", "distribution_distance", "spectrum_error",
            "uncertainty_vs_error_Pearson", "coverage_90")
    return {k: m.get(k, np.nan) for k in keys}


def pick_frames(folder, n, need_context=2, max_gap_min=60.0):
    """Time-stamped images in `folder` that have `need_context` previous frames, spread evenly.
    If none have context (no time series), all images are used."""
    files = list_images(folder, recursive=False)
    ok = []
    for f in files:
        t = frame_time(f)
        if t is None:
            continue
        prev = previous_frames(t, files, need_context, max_gap_min) if need_context else []
        if all(p is not None for p in prev):
            ok.append(f)
    pool = ok or files
    if n and n < len(pool):
        pool = [pool[i] for i in np.linspace(0, len(pool) - 1, n).round().astype(int)]
    return pool, files


def parse_models(ckpts, labels, calibrations, device, adapter_args=None, **kw):
    labels = labels or [Path(c).parent.name for c in ckpts]
    if len(labels) != len(ckpts):
        raise SystemExit("give one --label per --ckpt")
    cals = calibrations or [None] * len(ckpts)
    if len(cals) != len(ckpts):
        raise SystemExit("give one --calibration per --ckpt (or none)")
    cache = ImageCache()
    n_ad = sum(str(c).startswith("adapter:") for c in ckpts)
    ad_args = list(adapter_args or [])
    if len(ad_args) not in (0, n_ad):
        raise SystemExit("give one --adapter-args per 'adapter:' --ckpt, in the same order")
    ad_iter = iter(ad_args or ["{}"] * n_ad)
    models = []
    for c, l, cal in zip(ckpts, labels, cals):
        if str(c).startswith("adapter:"):
            models.append(Model(c, l, device, calibration=cal, cache=cache, adapter_args=next(ad_iter), **kw))
        elif is_pconv(c):
            models.append(PConvModel(c, l, device))
        else:
            models.append(Model(c, l, device, calibration=cal, cache=cache, **kw))
    for m in models:
        if not m.has_uncertainty:
            print(f"{m.label}: partial-conv U-Net baseline (no uncertainty)")
            continue
        print(f"{m.label}: {'2.5D, ' + str(m.k) + ' context frames' if m.k else '2D'}; std scale {m.scale:.3f}"
              + (f" from {m.cal_file}" if m.cal_file else " (no calibration.json found: raw std)"))
    return models, cache
