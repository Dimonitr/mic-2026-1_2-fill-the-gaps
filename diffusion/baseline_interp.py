#!/usr/bin/env python3
"""Classical baseline to compare against: LINEAR interpolation down each column (numpy.interp
between the nearest measured pixels above and below, constant beyond the first/last one), i.e.
across the missing scan lines; whole missing columns are filled the same way along the rows.
Writes recon/ in the same layout as predict.py (no uncertainty map).

  python baseline_interp.py --manifest scarred_test/manifest.csv --out pred_interp
  python ../starter_kit/evaluate.py --manifest scarred_test/manifest.csv --recon pred_interp/recon

If the diffusion model does not beat this on the missing pixels, something is wrong.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from fillgaps.data import match_layout, read_image, read_mask, read_raw, write_float_tif


def column_interp(img, missing):
    out = img.copy()
    rows = np.arange(img.shape[0])
    for j in range(img.shape[1]):
        k = ~missing[:, j]
        if k.sum() >= 2:
            out[missing[:, j], j] = np.interp(rows[missing[:, j]], rows[k], img[k, j])
        elif k.sum() == 1:
            out[missing[:, j], j] = img[k, j][0]
        else:
            out[:, j] = np.nan
    if np.isnan(out).any():                       # whole columns missing: interpolate along rows
        cols = np.arange(img.shape[1])
        for i in range(img.shape[0]):
            bad = np.isnan(out[i])
            if bad.any() and (~bad).any():
                out[i, bad] = np.interp(cols[bad], cols[~bad], out[i, ~bad])
    return np.nan_to_num(out, nan=float(np.nanmean(img[~missing])) if (~missing).any() else 0.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    base = Path(a.manifest).parent
    n = 0
    with open(a.manifest, newline="") as fh:
        for row in csv.DictReader(fh):
            ip = base / row["output"]
            img = read_image(ip)
            m = read_mask(base / row["mask"], img.shape)
            img = np.where(m, np.nan, img)
            write_float_tif(Path(a.out) / "recon" / f"{ip.stem}.tif", match_layout(column_interp(img, m), read_raw(ip)))
            n += 1
    print(f"{n} images -> {Path(a.out) / 'recon'}")


if __name__ == "__main__":
    main()
