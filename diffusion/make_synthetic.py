#!/usr/bin/env python3
"""Make fake SICM-like height images, only for testing that the code runs.

Each image: a tilted background + a few smooth cell-like bumps + fine membrane texture + noise,
saved as float32 TIFF (heights in "micrometres"). Not real data: use it to check the pipeline,
not to judge the model.

  python make_synthetic.py --out synthetic/ --n 40 --size 64
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from fillgaps.data import write_float_tif


def new_scene(rng):
    tilt = 0.3 * rng.normal(size=2)
    cells = [dict(c=rng.uniform(0.1, 0.9, 2), r=rng.uniform(0.08, 0.3, 2), th=rng.uniform(0, np.pi),
                  amp=rng.uniform(1, 4), p=rng.uniform(1, 2), v=rng.normal(0, 0.01, 2))
             for _ in range(rng.integers(1, 5))]
    return tilt, cells


def fake_sicm(rng, size, scene=None):
    """One frame. With a scene (from new_scene) the same cells are drawn; move_scene drifts them."""
    tilt, cells = scene or new_scene(rng)
    y, x = np.mgrid[0:size, 0:size] / size
    h = tilt[0] * x + tilt[1] * y                                     # sample tilt
    for c in cells:                                                   # cells
        cy, cx = c["c"]
        ry, rx = c["r"]
        th = c["th"]
        u = (x - cx) * np.cos(th) + (y - cy) * np.sin(th)
        v = -(x - cx) * np.sin(th) + (y - cy) * np.cos(th)
        h += c["amp"] * np.exp(-((u / rx) ** 2 + (v / ry) ** 2) ** c["p"])
    tex = gaussian_filter(rng.normal(size=(size, size)), rng.uniform(1, 3))
    h += 0.15 * tex / (tex.std() + 1e-9)                              # membrane roughness
    h += 0.02 * rng.normal(size=(size, size))                         # measurement noise
    return h.astype(np.float32)


def move_scene(scene, rng):
    for c in scene[1]:
        c["c"] = c["c"] + c["v"] + rng.normal(0, 0.003, 2)
        c["th"] += rng.normal(0, 0.02)
    return scene


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--series", type=int, default=0,
                    help="make time series of this many frames (8 min apart, time-stamped names like the "
                         "challenge PNGs) instead of independent images")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    if a.series:
        from datetime import datetime, timedelta
        n_series = max(1, a.n // a.series)
        for s in range(n_series):
            scene = new_scene(rng)
            t0 = datetime(2020, 1, 1 + s, 10, 0, 0)
            for j in range(a.series):
                name = (t0 + timedelta(minutes=8 * j)).strftime("%Y-%m-%d_%H-%M-%S") + f"__{j:04d}.tif"
                write_float_tif(Path(a.out) / name, fake_sicm(rng, a.size, scene))
                scene = move_scene(scene, rng)
        a.n = n_series * a.series
    else:
        for i in range(a.n):
            write_float_tif(Path(a.out) / f"synth_{i:03d}.tif", fake_sicm(rng, a.size))
    print(f"{a.n} synthetic images -> {a.out}")


if __name__ == "__main__":
    main()
