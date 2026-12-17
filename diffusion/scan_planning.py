#!/usr/bin/env python3
"""Which lines should the microscope scan in the next frame?

Simulates a live time series: for each test frame, the microscope may scan only a fraction of the
rows (the budget, e.g. 50 % = half the scan time). Strategies for choosing the rows:

  regular    evenly spaced rows (the usual "skip every n-th line")
  random     randomly chosen rows
  adaptive   two passes on the current frame: scan half the budget evenly spaced, reconstruct,
             then spend the other half on the rows where the model's std map is highest
             (works with any model, 2D or 2.5D)
  forecast   2.5D only, uses the PREVIOUS frames: before scanning, the model predicts the new
             frame from the previous 2 frames alone (no row measured); the rows where its samples
             disagree most are where the sample is changing, so they get half the budget, the
             other half is evenly spaced. One scan pass, no extra scanning time.

Every strategy is reconstructed by the same model and scored on the rows it did NOT scan, with
the starter kit's evaluate.py. Interpolation of the regular and random scans is the baseline.

  python scan_planning.py --images data/test --starter-kit "$KIT" \\
      --ckpt runs/sicm/last.pt --label 2D --ckpt runs/sicm25/last.pt --label 2.5D \\
      --budgets 0.5,0.33,0.25 --n-frames 16 --out scan_planning

Outputs: scan_planning/results.csv (every frame), summary.csv, scan_planning.png (PSNR and
coverage vs budget per model and strategy) and examples/ (which rows each strategy chose, with the
uncertainty profile, for a few frames). Assumes the previous frames were fully scanned (clean).
"""
from __future__ import annotations

import argparse
import csv
import zlib
from pathlib import Path

import numpy as np

from fillgaps.common import pick_device
from fillgaps.experiments import interpolate, load_evaluate, parse_models, pick_frames, score


def even_rows(H, n, offset=0.0):
    n = max(1, min(H, int(n)))
    return set(np.clip((offset + np.arange(n) * H / n).astype(int), 0, H - 1).tolist())


def greedy_rows(row_score, n, taken, suppress=0.5):
    """Pick n more rows with the highest score; a chosen row halves its neighbours' scores so the
    picks spread out a little."""
    s = np.array(row_score, float).copy()
    s[list(taken)] = -np.inf
    chosen = set()
    for _ in range(max(0, int(n))):
        r = int(np.argmax(s))
        if not np.isfinite(s[r]):
            break
        chosen.add(r)
        s[r] = -np.inf
        for d in (-1, 1):
            if 0 <= r + d < len(s) and np.isfinite(s[r + d]):
                s[r + d] *= suppress
    return chosen


def rows_to_missing(shape, scanned):
    m = np.ones(shape, bool)
    m[sorted(scanned), :] = False
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder of CLEAN held-out frames, e.g. data/test")
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--label", action="append")
    ap.add_argument("--adapter-args", action="append",
                    help="JSON args for each --ckpt 'adapter:file.py:Class' (external models, e.g. flow matching)")
    ap.add_argument("--calibration", action="append")
    ap.add_argument("--budgets", default="0.5,0.33,0.25", help="fractions of rows scanned")
    ap.add_argument("--strategies", default="regular,random,adaptive,forecast")
    ap.add_argument("--n-frames", type=int, default=16)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--examples", type=int, default=4, help="frames to draw row-choice pictures for")
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="scan_planning")
    a = ap.parse_args(argv)

    out = Path(a.out)
    (out / "examples").mkdir(parents=True, exist_ok=True)
    ev = load_evaluate(a.starter_kit)
    device = pick_device(a.device)
    models, cache = parse_models(a.ckpt, a.label, a.calibration, device, adapter_args=a.adapter_args, n_samples=a.n_samples, steps=a.steps,
                                 batch=a.batch, amp=a.amp)
    budgets = [float(b) for b in a.budgets.split(",")]
    strategies = [s.strip() for s in a.strategies.split(",") if s.strip()]
    frames, folder_files = pick_frames(a.images, a.n_frames, need_context=max([m.k for m in models] + [0]))
    print(f"{len(frames)} frames, budgets {budgets}, strategies {strategies}")

    res_path = out / "results.csv"
    fields = ["frame", "budget", "model", "strategy", "rows_scanned", "missing_fraction", "PSNR", "SSIM", "Pearson",
              "MAE", "gradient_Pearson", "distribution_distance", "spectrum_error", "uncertainty_vs_error_Pearson",
              "coverage_90"]
    done = set()
    if res_path.exists():
        done = {(r["frame"], r["budget"], r["model"], r["strategy"]) for r in csv.DictReader(open(res_path))}
    fh = open(res_path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    if not done:
        w.writeheader()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for fi, f in enumerate(frames):
        gt = cache(f)
        H = gt.shape[0]
        for b in budgets:
            n_scan = max(2, int(round(b * H)))
            seed = zlib.crc32(f"{f.name}|{b}|{a.seed}".encode())
            rng = np.random.default_rng(seed)
            plans = {"regular": even_rows(H, n_scan, rng.uniform(0, H / n_scan)),
                     "random": set(rng.choice(H, n_scan, replace=False).tolist())}
            example = {}
            for m in models:
                ctx = m.context(f, folder_files)
                todo = [s for s in strategies if (f.name, str(b), m.label, s) not in done]
                if "forecast" in todo and not (m.k and ctx and ctx[0] is not None):
                    todo.remove("forecast")
                if not m.has_uncertainty:   # adaptive / forecast need a std map
                    todo = [s for s in todo if s in ("regular", "random")]
                for strat in todo:
                    profile = None
                    if strat in ("regular", "random"):
                        scanned = plans[strat]
                    elif strat == "adaptive":
                        pilot = even_rows(H, n_scan // 2, rng.uniform(0, H / max(1, n_scan // 2)))
                        _, std0 = m.reconstruct(gt, rows_to_missing(gt.shape, pilot), ctx, seed=seed % 100000)
                        profile = std0.mean(1)
                        scanned = pilot | greedy_rows(profile, n_scan - len(pilot), pilot)
                    else:  # forecast from previous frames only: no pixel of this frame is used
                        prev = ctx[0]
                        _, stdf = m.reconstruct(prev, np.ones(gt.shape, bool), ctx, seed=seed % 100000)
                        profile = stdf.mean(1)
                        base = even_rows(H, n_scan // 2, rng.uniform(0, H / max(1, n_scan // 2)))
                        scanned = base | greedy_rows(profile, n_scan - len(base), base)
                    miss = rows_to_missing(gt.shape, scanned)
                    mean, std = m.reconstruct(gt, miss, ctx, seed=(seed + 1) % 100000)
                    sc = score(ev, gt, mean, miss, std)
                    w.writerow({"frame": f.name, "budget": b, "model": m.label, "strategy": strat,
                                "rows_scanned": len(scanned), "missing_fraction": float(miss.mean()), **sc})
                    fh.flush()
                    example[(m.label, strat)] = (scanned, profile, sc["PSNR"])
            for strat in ("regular", "random"):
                if strat in strategies and (f.name, str(b), "interpolation", strat) not in done:
                    miss = rows_to_missing(gt.shape, plans[strat])
                    sc = score(ev, gt, interpolate(gt, miss), miss)
                    w.writerow({"frame": f.name, "budget": b, "model": "interpolation", "strategy": strat,
                                "rows_scanned": len(plans[strat]), "missing_fraction": float(miss.mean()), **sc})
                    fh.flush()
            if fi < a.examples and example:
                keys = sorted(example)
                fig, axes = plt.subplots(1, len(keys) + 1, figsize=(2.9 * (len(keys) + 1), 3.2))
                vmin, vmax = np.percentile(gt, [1, 99])
                axes[0].imshow(gt, cmap="gray", vmin=vmin, vmax=vmax)
                axes[0].set_title("frame (truth)", fontsize=8)
                for ax, key in zip(axes[1:], keys):
                    scanned, profile, psnr = example[key]
                    ax.imshow(gt, cmap="gray", vmin=vmin, vmax=vmax, alpha=0.35)
                    for r in scanned:
                        ax.axhline(r, color="tab:orange", lw=0.6)
                    if profile is not None:
                        p = profile / (profile.max() or 1)
                        ax.plot(gt.shape[1] * (1 - 0.25 * p), np.arange(H), color="tab:blue", lw=1)
                    ax.set_title(f"{key[0]} {key[1]}\nPSNR {psnr:.1f}", fontsize=8)
                for ax in axes:
                    ax.set_xticks([])
                    ax.set_yticks([])
                fig.suptitle(f"{f.name}: {b:.0%} of rows scanned (orange); blue = model uncertainty per row",
                             fontsize=9)
                fig.tight_layout()
                fig.savefig(out / "examples" / f"{Path(f.name).stem}__budget{int(round(100 * b))}.png", dpi=130)
                plt.close(fig)
        print(f"[{fi + 1}/{len(frames)}] {f.name}", flush=True)
    fh.close()

    import pandas as pd
    df = pd.read_csv(res_path)
    keys = ["PSNR", "SSIM", "gradient_Pearson", "uncertainty_vs_error_Pearson", "coverage_90"]
    g = df.groupby(["model", "strategy", "budget"])
    summ = g[keys].mean().join((g["PSNR"].std() / np.sqrt(g.size())).rename("PSNR_se")) \
        .join(g.size().rename("n_frames")).reset_index()
    summ.round(4).to_csv(out / "summary.csv", index=False)
    print(summ.pivot_table(index=["model", "budget"], columns="strategy", values="PSNR").round(2).to_string())

    mods = [m.label for m in models]
    colors = {"regular": "#1f6fb4", "random": "#888888", "adaptive": "#2a9d55", "forecast": "#d9541e"}
    fig, axes = plt.subplots(2, len(mods), figsize=(4.6 * len(mods), 7), squeeze=False, sharey="row")
    for j, mod in enumerate(mods):
        for strat in strategies:
            d = summ[(summ.model == mod) & (summ.strategy == strat)].sort_values("budget")
            if len(d):
                axes[0, j].errorbar(100 * d.budget, d.PSNR, yerr=d.PSNR_se, marker="o", lw=2, capsize=2,
                                    color=colors.get(strat), label=strat)
                axes[1, j].plot(100 * d.budget, d.coverage_90, marker="o", lw=2, color=colors.get(strat))
        for strat, ls in (("regular", "--"), ("random", ":")):
            d = summ[(summ.model == "interpolation") & (summ.strategy == strat)].sort_values("budget")
            if len(d):
                axes[0, j].plot(100 * d.budget, d.PSNR, ls=ls, color="k", lw=1.2, label=f"interpolation, {strat}")
        axes[0, j].set_title(mod)
        axes[1, j].axhline(0.9, color="k", lw=0.8, ls=":")
        for i in range(2):
            axes[i, j].set_xlabel("% of rows scanned")
            axes[i, j].grid(alpha=0.3)
    axes[0, 0].set_ylabel("PSNR on unscanned rows (dB)")
    axes[1, 0].set_ylabel("coverage_90")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Choosing the lines to scan: {df['frame'].nunique()} held-out frames", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "scan_planning.png", dpi=200)
    print(f"saved {out / 'summary.csv'}, {out / 'scan_planning.png'}, examples in {out / 'examples'}")


if __name__ == "__main__":
    main()
