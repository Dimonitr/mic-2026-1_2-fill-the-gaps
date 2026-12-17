#!/usr/bin/env python3
"""Conformal calibration of the std maps.

The raw spread of diffusion samples is often too small or too large. This script finds ONE
number c so that, on a held-out calibration set, the truth lies within +-1.645 x (c x std)
for 90 % of the missing pixels (the coverage_90 that evaluate.py reports, averaged over images
the same way). Then apply c to the test std maps.

Step 1, on the calibration split (images the model never trained on, NOT the test split):
  python predict.py --ckpt runs/sicm/last.pt --manifest scarred_calib/manifest.csv --out pred_calib
  python calibrate.py --manifest scarred_calib/manifest.csv --recon pred_calib/recon \
                      --std pred_calib/std --out runs/sicm/calibration.json
Step 2, on the test split (no new sampling needed):
  python calibrate.py --apply pred_test/std pred_test/std_cal --calibration runs/sicm/calibration.json
  (or run predict.py with --calibration runs/sicm/calibration.json)

Note: pixels inside one image are not independent, so the 90 % guarantee is approximate;
check coverage_90 on the test set with evaluate.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fillgaps.data import EXTS, read_image, read_mask, write_float_tif

Z90 = 1.645


def find(folder, stem):
    for e in EXTS:
        p = Path(folder) / f"{stem}{e}"
        if p.exists():
            return p
    return None


def find_gt(row, base, gt_dir=None):
    src = Path(row["source"])
    cands = [src] + ([Path(gt_dir) / src.name] if gt_dir else []) + \
            [base / src.name, base.parent / src, base.parent / "images" / src.name]
    return next((c for c in cands if c.exists()), None)


def collect(manifest, recon_dir, std_dir, gt_dir=None):
    base = Path(manifest).parent
    ratios = []        # per image: |err| / std on missing pixels
    with open(manifest, newline="") as fh:
        for row in csv.DictReader(fh):
            stem = Path(row["output"]).stem
            rp, sp, gp = find(recon_dir, stem), find(std_dir, stem), find_gt(row, base, gt_dir)
            if not (rp and sp and gp):
                print(f"[skip] {stem}: missing recon/std/ground truth")
                continue
            gt = read_image(gp)
            m = read_mask(base / row["mask"], gt.shape)
            if not m.any():
                continue
            err = np.abs(gt - read_image(rp))[m]
            std = read_image(sp)[m]
            rng = float(gt.max() - gt.min()) or 1.0
            ratios.append(err / np.maximum(std, 1e-6 * rng))
    if not ratios:
        raise SystemExit("nothing to calibrate: check the paths")
    return ratios


def mean_coverage(ratios, c):
    return float(np.mean([np.mean(r <= Z90 * c) for r in ratios]))


def solve_scale(ratios, target=0.90):
    lo, hi = 1e-4, 1e4
    for _ in range(100):                       # bisection on log scale
        mid = np.sqrt(lo * hi)
        if mean_coverage(ratios, mid) < target:
            lo = mid
        else:
            hi = mid
    return float(hi)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", help="manifest.csv of the CALIBRATION set")
    ap.add_argument("--recon", help="reconstructions of the calibration set")
    ap.add_argument("--std", help="std maps of the calibration set (made with std scale 1)")
    ap.add_argument("--gt", help="folder with the clean images, if manifest paths do not resolve")
    ap.add_argument("--target", type=float, default=0.90)
    ap.add_argument("--out", default="calibration.json")
    ap.add_argument("--apply", nargs=2, metavar=("STD_IN", "STD_OUT"),
                    help="multiply every std map in STD_IN by the scale and write to STD_OUT")
    ap.add_argument("--calibration", help="calibration.json to use with --apply")
    a = ap.parse_args(argv)

    if a.apply:
        c = float(json.loads(Path(a.calibration or a.out).read_text())["std_scale"])
        src, dst = Path(a.apply[0]), Path(a.apply[1])
        files = [p for p in sorted(src.iterdir()) if p.suffix.lower() in EXTS]
        for p in files:
            write_float_tif(dst / f"{p.stem}.tif", read_image(p) * c)
        print(f"scaled {len(files)} std maps by {c:.4f} -> {dst}")
        return

    if not (a.manifest and a.recon and a.std):
        ap.error("give --manifest, --recon and --std (or --apply)")
    ratios = collect(a.manifest, a.recon, a.std, a.gt)
    before = mean_coverage(ratios, 1.0)
    c = solve_scale(ratios, a.target)
    after = mean_coverage(ratios, c)
    res = {"std_scale": c, "target": a.target, "coverage_before": before, "coverage_after": after,
           "n_images": len(ratios)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"{len(ratios)} calibration images: coverage_90 {before:.3f} -> {after:.3f} with std x {c:.3f}")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
