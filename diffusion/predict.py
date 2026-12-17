#!/usr/bin/env python3
"""Fill the gaps in scarred images: several diffusion samples per image -> mean + std map.

Inputs, either
  --manifest scarred/manifest.csv          (written by the starter kit's scar.py), or
  --input scarred/ --masks scarred/masks/  (mask files named <image>_mask.png, white = missing)

Outputs (same file names as the scarred images, so evaluate.py finds them):
  <out>/recon/<name>.tif     mean of the samples (float32, same units as the input image)
  <out>/std/<name>.tif       per-pixel standard deviation of the samples x --std-scale
  <out>/samples/<name>.npy   all samples, (N, H, W)      (only with --save-samples)
Measured pixels are copied unchanged into the reconstruction, and their std is 0.

  python predict.py --ckpt runs/sicm/last.pt --manifest scarred_test/manifest.csv --out pred_test
  python ../starter_kit/evaluate.py --manifest scarred_test/manifest.csv \
         --recon pred_test/recon --uncertainty pred_test/std
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fillgaps.adapters import load_adapter
from fillgaps.common import load_model, pick_device
from fillgaps.data import (EXTS, context_channels, denormalize, frame_time, list_images, match_layout, normalize,
                           previous_frames, read_image, read_mask, read_raw, write_float_tif)
from fillgaps.diffusion import Diffusion


def jobs_from_args(a):
    """List of (name, scarred image path, mask path, clean source path or None)."""
    jobs = []
    if a.manifest:
        base = Path(a.manifest).parent
        with open(a.manifest, newline="") as fh:
            for row in csv.DictReader(fh):
                img = base / row["output"]
                src = Path(row["source"])
                if not src.exists():
                    src = next((c for c in [base / src.name, base.parent / src] if c.exists()), None)
                jobs.append((img.stem, img, base / row["mask"], src))
    else:
        inp, mdir = Path(a.input), Path(a.masks)
        for p in sorted(q for q in inp.iterdir() if q.suffix.lower() in EXTS):
            m = next((mdir / f"{p.stem}_mask{e}" for e in (".png", ".npy", ".tif")
                      if (mdir / f"{p.stem}_mask{e}").exists()), None)
            if m is None:
                print(f"[skip] {p.name}: no mask in {mdir}")
                continue
            jobs.append((p.stem, p, m, None))
    if a.limit:
        jobs = jobs[:a.limit]
    return jobs


@torch.no_grad()
def inpaint(model, diff, img, missing, n_samples=16, batch=8, steps=50, eta=1.0, device="cpu",
            amp=False, seed=0, clip=3.0, context=None, k=0):
    """img: 2-D array (gaps can hold anything), missing: bool 2-D. context: list of k previous
    clean frames (or None) for a 2.5D model. Returns mean, std, samples in the units of img."""
    x, stats = normalize(img, missing)
    ex = None
    if k:
        ex = torch.from_numpy(context_channels(context or [], x.shape, stats, k))[None].to(device)
    H, W = x.shape
    f = model.downsample_factor
    ph, pw = (-H) % f, (-W) % f
    xt = torch.from_numpy(x)[None, None].to(device)
    mt = torch.from_numpy(missing.astype(np.float32))[None, None].to(device)
    if ph or pw:   # reflect-pad so every U-Net level divides evenly
        # The mask is padded the same way, so a padded pixel is "measured" only if the pixel it
        # mirrors was measured (otherwise the fill value of the gaps would leak in as fake data).
        mode = "reflect" if (ph < H and pw < W) else "replicate"
        xt = F.pad(xt * (1 - mt), (0, pw, 0, ph), mode=mode)
        mt = F.pad(mt, (0, pw, 0, ph), mode=mode)
        if ex is not None:
            ex = F.pad(ex, (0, pw, 0, ph), mode=mode)
    g = torch.Generator(device=device).manual_seed(seed)
    outs = []
    left = n_samples
    while left > 0:
        b = min(batch, left)
        cb, mb = xt.expand(b, -1, -1, -1), mt.expand(b, -1, -1, -1)
        eb = None if ex is None else ex.expand(b, -1, -1, -1)
        if diff is None:      # external model (fillgaps/adapters.py), e.g. flow matching
            s = model.sample(cb * (1 - mb), mb, eb, generator=g, steps=steps)
            s = s * mb + cb * (1 - mb)
        else:
            s = diff.sample(model, cb, mb, steps=steps, eta=eta, generator=g, amp=amp, clip=clip, extra=eb)
        outs.append(s[:, 0, :H, :W].float().cpu().numpy())
        left -= b
    samples = np.concatenate(outs)
    samples = denormalize(samples, stats)
    samples[:, ~missing] = img[~missing]          # measured pixels are exact
    mean = samples.mean(0)
    std = samples.std(0, ddof=1) if len(samples) > 1 else np.zeros_like(mean)
    std[~missing] = 0.0
    return mean, std, samples, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", help="diffusion checkpoint (or use --adapter)")
    ap.add_argument("--adapter", help="external model instead of --ckpt: path/to/file.py:ClassName "
                                      "(see fillgaps/adapters.py), e.g. a flow-matching model")
    ap.add_argument("--adapter-args", default="{}", help='JSON passed to the adapter, e.g. \'{"ckpt": "runs/flow/last.pt"}\'')
    ap.add_argument("--manifest", help="manifest.csv from scar.py")
    ap.add_argument("--input", help="folder of scarred images (instead of --manifest)")
    ap.add_argument("--masks", help="folder of masks <name>_mask.png (with --input)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-samples", type=int, default=16, help="samples per image (more = better std map)")
    ap.add_argument("--batch", type=int, default=8, help="samples processed together on the GPU")
    ap.add_argument("--steps", type=int, default=50, help="sampling steps (25 fast, 50 default, 100+ best)")
    ap.add_argument("--eta", type=float, default=1.0, help="1 = stochastic (DDPM-like), 0 = DDIM")
    ap.add_argument("--clip", type=float, default=3.0, help="clip predicted images to +-clip (normalised units)")
    ap.add_argument("--std-scale", type=float, default=None, help="multiply std by this (from calibrate.py)")
    ap.add_argument("--calibration", help="calibration.json from calibrate.py (sets --std-scale)")
    ap.add_argument("--save-samples", action="store_true")
    ap.add_argument("--context-dir", help="2.5D models: folder with the clean earlier frames (default: the folder of "
                                          "each clean source image in the manifest)")
    ap.add_argument("--no-context", action="store_true", help="2.5D models: ignore earlier frames (2D mode)")
    ap.add_argument("--no-ema", action="store_true", help="use raw weights instead of EMA weights")
    ap.add_argument("--amp", action="store_true", help="fp16 on CUDA (faster)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (quick tests)")
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if not a.ckpt and not a.adapter:
        ap.error("give --ckpt or --adapter")
    if not a.manifest and not (a.input and a.masks):
        ap.error("give --manifest, or --input and --masks")

    scale = 1.0
    if a.calibration:
        scale = float(json.loads(Path(a.calibration).read_text())["std_scale"])
    if a.std_scale is not None:
        scale = a.std_scale

    device = pick_device(a.device)
    if a.adapter:
        model = load_adapter(a.adapter, device, a.adapter_args)
        diff, ck = None, {"context": model.context_frames, "max_gap_min": getattr(model, "max_gap_min", 60.0)}
    else:
        model, ck = load_model(a.ckpt, device, use_ema=not a.no_ema)
        diff = Diffusion(ck.get("T", 1000), device)
    out = Path(a.out)
    jobs = jobs_from_args(a)
    k = int(ck.get("context", 0))
    max_gap = float(ck.get("max_gap_min", 60.0))
    folder_cache = {}
    if k:
        print(f"2.5D model with {k} context frames" + (" (switched off with --no-context)" if a.no_context else ""))
    print(f"{len(jobs)} images, {a.n_samples} samples x {a.steps} steps each, device {device}, std scale {scale:.3f}")
    meta = []
    n_ctx_used = 0
    for i, (name, ip, mp, src) in enumerate(jobs):
        t0 = time.time()
        img = read_image(ip)
        missing = read_mask(mp, img.shape)
        ctx, used = None, 0
        if k and not a.no_context:
            folder = Path(a.context_dir) if a.context_dir else (src.parent if src else None)
            t = frame_time(src if src else ip)
            if folder is not None and t is not None:
                if folder not in folder_cache:
                    folder_cache[folder] = list_images(folder, recursive=False)
                prev = previous_frames(t, folder_cache[folder], k, max_gap)
                ctx = [read_image(p) if p else None for p in prev]
                used = sum(c is not None and c.shape == img.shape for c in ctx)
        n_ctx_used += used > 0
        mean, std, samples, stats = inpaint(model, diff, img, missing, a.n_samples, a.batch, a.steps, a.eta,
                                            device, a.amp, seed=a.seed + i, clip=a.clip, context=ctx, k=k)
        write_float_tif(out / "recon" / f"{name}.tif", match_layout(mean, read_raw(ip)))
        write_float_tif(out / "std" / f"{name}.tif", std * scale)
        if a.save_samples:
            (out / "samples").mkdir(parents=True, exist_ok=True)
            np.save(out / "samples" / f"{name}.npy", samples.astype(np.float32))
        meta.append({"name": name, "lo": stats[0], "hi": stats[1], "missing": float(missing.mean()),
                     "context_frames": used})
        print(f"[{i + 1}/{len(jobs)}] {name}  missing {missing.mean():.1%}" + (f"  context {used}/{k}" if k else "")
              + f"  {time.time() - t0:.1f}s", flush=True)
    (out / "predict_info.json").write_text(json.dumps({"args": vars(a), "std_scale": scale, "images": meta},
                                                      indent=1))
    print(f"done -> {out / 'recon'}  and  {out / 'std'}")


if __name__ == "__main__":
    main()
