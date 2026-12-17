#!/usr/bin/env python3
"""More and more gaps: how do the metrics fall as the missing fraction grows?

For each damage family and each missing fraction (10 % ... 87.5 %), every test frame gets a mask
with exactly that kind and amount of damage, and is reconstructed by each model (+ interpolation).
Answers two parts of the challenge: "best reconstruction from the fewest scanned lines" (the
regular_rows / random_rows curves: keeping every 2nd line = 50 % missing, every 4th = 75 %,
every 8th = 87.5 %) and "how the skipping pattern and amount affect the reconstruction".

Damage families (all exact fractions, scan lines = image rows):
  regular_rows  keep evenly spaced rows only          (regular line skipping / fast scan)
  random_rows   drop randomly chosen rows              (random line skipping)
  pixel_runs    every row loses runs of ~10 px         (partial line dropouts)
  holes         round holes 6-20 px radius             (contamination / damage, like 'lakes')
  dust          small spots 1-4 px radius              (like 'blobs')

  python gap_sweep.py --images data/test --starter-kit "$KIT" \\
      --ckpt runs/sicm/last.pt --label 2D --ckpt runs/sicm25/last.pt --label 2.5D \\
      --n-frames 16 --out gap_sweep

Uses runs/.../calibration.json next to each checkpoint for the std scale (or --calibration).
Outputs: gap_sweep/results.csv (every frame), summary.csv (means), gap_sweep.png/.svg (slide:
rows = PSNR, SSIM, uncertainty vs error, coverage_90; columns = damage families),
gap_sweep_lines.png (headline: PSNR vs % missing for line skipping only).
Time ~ n-frames x families x fractions x models x n-samples x steps network passes.
"""
from __future__ import annotations

import argparse
import csv
import zlib
from pathlib import Path

import numpy as np

from fillgaps.common import pick_device
from fillgaps.experiments import interpolate, load_evaluate, parse_models, pick_frames, score

FAMILIES = ("regular_rows", "random_rows", "pixel_runs", "holes", "dust")


def make_mask(family, shape, frac, rng):
    H, W = shape
    m = np.zeros(shape, bool)
    if family == "regular_rows":
        n_keep = max(1, int(round((1 - frac) * H)))
        off = rng.uniform(0, H / n_keep)
        keep = np.unique(np.clip((off + np.arange(n_keep) * H / n_keep).astype(int), 0, H - 1))
        m[:] = True
        m[keep] = False
    elif family == "random_rows":
        m[rng.choice(H, int(round(frac * H)), replace=False)] = True
    elif family == "pixel_runs":
        L = 10
        gap = L * (1 - frac) / max(frac, 1e-6)
        for r in range(H):
            pos = int(rng.integers(0, int(gap) + L + 1))
            while pos < W:
                n = max(1, int(round(rng.uniform(0.6, 1.4) * L)))
                m[r, pos:pos + n] = True
                pos += n + max(1, int(round(rng.uniform(0.6, 1.4) * gap)))
    elif family in ("holes", "dust"):
        lo, hi = (6, 20) if family == "holes" else (1, 4)
        yy, xx = np.mgrid[0:H, 0:W]
        for _ in range(100000):
            if m.mean() >= frac:
                break
            r = rng.uniform(lo, hi)
            cy, cx = rng.uniform(0, H), rng.uniform(0, W)
            m |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    else:
        raise KeyError(family)
    return m


def plot(summary, methods, families, fracs, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [("PSNR", "PSNR (dB)"), ("SSIM", "SSIM"), ("uncertainty_vs_error_Pearson", "uncertainty vs error (r)"),
               ("coverage_90", "coverage_90 (ideal 0.90)")]
    colors = {"interpolation": "#888888"}
    palette = ["#1f6fb4", "#d9541e", "#2a9d55", "#8e44ad"]
    for i, m in enumerate([m for m in methods if m != "interpolation"]):
        colors[m] = palette[i % len(palette)]
    S = {(r["family"], r["method"], r["frac"]): r for r in summary}
    fig, axes = plt.subplots(len(metrics), len(families), figsize=(3.3 * len(families), 2.6 * len(metrics)),
                             squeeze=False, sharex=True)
    for j, fam in enumerate(families):
        for i, (key, ylabel) in enumerate(metrics):
            ax = axes[i, j]
            for meth in methods:
                if meth == "interpolation" and key in ("uncertainty_vs_error_Pearson", "coverage_90"):
                    continue
                xs, ys, es = [], [], []
                for f in fracs:
                    r = S.get((fam, meth, f))
                    if r and np.isfinite(r[key]):
                        xs.append(100 * f)
                        ys.append(r[key])
                        es.append(r[key + "_se"])
                if xs:
                    ax.errorbar(xs, ys, yerr=es, marker="o", ms=4, lw=1.8, capsize=2, label=meth,
                                color=colors[meth], ls="--" if meth == "interpolation" else "-")
            if key == "coverage_90":
                ax.axhline(0.9, color="k", lw=0.8, ls=":")
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(fam.replace("_", " "), fontsize=11)
            if i == len(metrics) - 1:
                ax.set_xlabel("% pixels missing")
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "gap_sweep.png", dpi=200)
    fig.savefig(out / "gap_sweep.svg")
    plt.close(fig)

    # headline: line skipping only
    fams = [f for f in ("regular_rows", "random_rows") if f in families]
    if fams:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for fam, ls in zip(fams, ["-", ":"]):
            for meth in methods:
                pts = [(100 * f, S[(fam, meth, f)]["PSNR"]) for f in fracs if (fam, meth, f) in S]
                if pts:
                    x, y = zip(*pts)
                    ax.plot(x, y, marker="o", ls=ls, lw=2, color=colors[meth],
                            label=f"{meth}, {'regular' if fam == 'regular_rows' else 'random'} lines")
        ax.set_xlabel("% scan lines skipped")
        ax.set_ylabel("PSNR on skipped lines (dB)")
        ax.set_title("Fewer scanned lines: reconstruction quality")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "gap_sweep_lines.png", dpi=200)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder of CLEAN held-out images, e.g. data/test")
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--ckpt", action="append", default=[], help="checkpoint; repeat for several models")
    ap.add_argument("--label", action="append", help="name per --ckpt")
    ap.add_argument("--adapter-args", action="append",
                    help="JSON args for each --ckpt 'adapter:file.py:Class' (external models, e.g. flow matching)")
    ap.add_argument("--calibration", action="append", help="calibration.json per --ckpt "
                                                           "(default: the one next to the checkpoint)")
    ap.add_argument("--families", default="regular_rows,random_rows,pixel_runs,holes,dust")
    ap.add_argument("--fracs", default="0.1,0.25,0.5,0.75,0.875", help="missing fractions")
    ap.add_argument("--n-frames", type=int, default=16, help="test frames (with 2 previous frames when possible)")
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-interp", action="store_true")
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="gap_sweep")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = load_evaluate(a.starter_kit)
    device = pick_device(a.device)
    models, cache = parse_models(a.ckpt, a.label, a.calibration, device, adapter_args=a.adapter_args, n_samples=a.n_samples, steps=a.steps,
                                 batch=a.batch, amp=a.amp)
    families = [f.strip() for f in a.families.split(",") if f.strip()]
    fracs = [float(x) for x in a.fracs.split(",")]
    frames, folder_files = pick_frames(a.images, a.n_frames, need_context=max([m.k for m in models] + [0]))
    print(f"{len(frames)} frames x {len(families)} families x {len(fracs)} fractions x "
          f"{len(models) + (not a.no_interp)} methods")
    methods = [m.label for m in models] + ([] if a.no_interp else ["interpolation"])

    res_path = out / "results.csv"
    done = set()
    if res_path.exists():   # resume
        for r in csv.DictReader(open(res_path)):
            done.add((r["frame"], r["family"], r["frac"], r["method"]))
    fh = open(res_path, "a", newline="")
    fields = ["frame", "family", "frac", "method", "missing_fraction", "PSNR", "SSIM", "Pearson", "MAE",
              "gradient_Pearson", "distribution_distance", "spectrum_error", "uncertainty_vs_error_Pearson",
              "coverage_90"]
    w = csv.DictWriter(fh, fieldnames=fields)
    if not done:
        w.writeheader()
    for fi, f in enumerate(frames):
        gt = cache(f)
        ctxs = {m.label: m.context(f, folder_files) for m in models}
        for fam in families:
            for frac in fracs:
                seed = zlib.crc32(f"{f.name}|{fam}|{frac}|{a.seed}".encode())
                miss = make_mask(fam, gt.shape, frac, np.random.default_rng(seed))
                for meth in methods:
                    if (f.name, fam, str(frac), meth) in done:
                        continue
                    if meth == "interpolation":
                        sc = score(ev, gt, interpolate(gt, miss), miss)
                    else:
                        m = next(mm for mm in models if mm.label == meth)
                        mean, std = m.reconstruct(gt, miss, ctxs[meth], seed=seed % 100000)
                        sc = score(ev, gt, mean, miss, std)
                    w.writerow({"frame": f.name, "family": fam, "frac": frac, "method": meth,
                                "missing_fraction": float(miss.mean()), **sc})
                    fh.flush()
                print(f"[{fi + 1}/{len(frames)}] {f.name}  {fam} {frac:.0%}", flush=True)
    fh.close()

    import pandas as pd
    df = pd.read_csv(res_path)
    keys = ["PSNR", "SSIM", "MAE", "gradient_Pearson", "uncertainty_vs_error_Pearson", "coverage_90"]
    g = df.groupby(["family", "method", "frac"])
    summ = g[keys].mean()
    se = (g[keys].std() / np.sqrt(g.size().to_numpy()[:, None])).add_suffix("_se")
    summ = summ.join(se).join(g["missing_fraction"].mean()).join(g.size().rename("n_frames")).reset_index()
    summ.round(4).to_csv(out / "summary.csv", index=False)
    print(summ.pivot_table(index=["family", "frac"], columns="method", values="PSNR").round(2).to_string())
    plot(summ.to_dict("records"), methods, families, fracs, out,
         f"More gaps, lower quality? {df['frame'].nunique()} held-out frames (mean ± s.e.)")
    print(f"saved {out / 'summary.csv'}, {out / 'gap_sweep.png'}, {out / 'gap_sweep_lines.png'}")


if __name__ == "__main__":
    main()
