#!/usr/bin/env python3
"""2.5D with DAMAGED previous frames: rolling (recursive) reconstruction of a time series.

So far the 2.5D models got the previous 2 frames clean (fully scanned). In a real fast-scan
experiment every frame is only partly scanned, so the previous frames are damaged too. Here,
along chains of consecutive frames of a held-out day, EVERY frame is damaged, and the 2.5D
model's context is filled in one of these ways ("modes"):

  clean       previous frames clean (ground truth)               -> upper bound, the earlier setting
  recursive   previous frames = the model's own reconstructions  -> rolling generation: frame t is
              (the mean of the samples, or one sample with          reconstructed, then used as context
              --recursive-input sample)                             for t+1 and t+2, and so on
  interp      previous frames = their damaged scans filled by linear interpolation (cheap)
  none        no context (the 2.5D model run as 2D)               -> lower bound

2D models and interpolation are run on the same damaged frames for reference. The chain starts
with --warmup clean frames (a full scan before going sparse; 0 = damaged from the start).

  python rolling_eval.py --images data/test --starter-kit "$KIT" \\
      --ckpt runs/sicm25/last.pt --label 2.5D --ckpt runs/sicm/last.pt --label 2D \\
      --damage regular_rows:0.5,random_rows:0.5,holes:0.3 --chain-len 8 --n-chains 4 --out rolling

External models (e.g. a 2.5D flow-matching model) work as
  --ckpt 'adapter:adapters/my_flow.py:FlowAdapter' --label Flow2.5D --adapter-args '{"ckpt": "..."}'

Outputs: rolling/results.csv (every frame, mode, model), summary.csv, rolling.png (PSNR and
coverage vs position in the chain, one panel per damage type), rolling_bars.png (mean over the
chain). Resumes if restarted with the same --out.
"""
from __future__ import annotations

import argparse
import csv
import zlib
from pathlib import Path

import numpy as np

from fillgaps.common import pick_device
from fillgaps.data import frame_time, list_images
from fillgaps.experiments import interpolate, load_evaluate, parse_models, score
from gap_sweep import make_mask


def chains(folder, length, n, warmup, max_gap_min=60.0):
    """Runs of consecutive time-stamped frames (gaps <= max_gap_min), cut into chains of
    warmup + length frames, spread over the days."""
    files = sorted((t, f) for f in list_images(folder, recursive=False) if (t := frame_time(f)) is not None)
    runs, cur = [], []
    for t, f in files:
        if cur and t - cur[-1][0] > max_gap_min * 60:
            runs.append(cur)
            cur = []
        cur.append((t, f))
    if cur:
        runs.append(cur)
    need = warmup + length
    cands = [[f for _, f in run[s:s + need]] for run in runs for s in range(0, len(run) - need + 1, need)]
    if not cands:
        raise SystemExit(f"no run of {need} consecutive frames in {folder}: lower --chain-len / --warmup")
    if n and n < len(cands):
        cands = [cands[i] for i in np.linspace(0, len(cands) - 1, n).round().astype(int)]
    return cands


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder of CLEAN held-out frames (a time series), e.g. data/test")
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--label", action="append")
    ap.add_argument("--calibration", action="append")
    ap.add_argument("--adapter-args", action="append")
    ap.add_argument("--damage", default="regular_rows:0.5,random_rows:0.5,holes:0.3",
                    help="family:fraction list (families as in gap_sweep.py)")
    ap.add_argument("--modes", default="clean,recursive,interp,none")
    ap.add_argument("--recursive-input", choices=["mean", "sample"], default="mean",
                    help="what is fed back as context: the mean of the samples or one sample")
    ap.add_argument("--chain-len", type=int, default=8, help="damaged frames per chain")
    ap.add_argument("--warmup", type=int, default=2, help="clean frames before the chain (0 = none)")
    ap.add_argument("--n-chains", type=int, default=4)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-interp", action="store_true")
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="rolling")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = load_evaluate(a.starter_kit)
    device = pick_device(a.device)
    models, cache = parse_models(a.ckpt, a.label, a.calibration, device, adapter_args=a.adapter_args,
                                 n_samples=a.n_samples, steps=a.steps, batch=a.batch, amp=a.amp)
    damages = [(d.split(":")[0], float(d.split(":")[1])) for d in a.damage.split(",") if d.strip()]
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    max_gap = max([getattr(m, "max_gap", 60.0) for m in models] + [60.0])
    chs = chains(a.images, a.chain_len, a.n_chains, a.warmup, max_gap)
    print(f"{len(chs)} chains of {a.warmup} clean + {a.chain_len} damaged frames; damage {damages}; modes {modes}")

    res_path = out / "results.csv"
    fields = ["chain", "step", "frame", "damage", "model", "mode", "missing_fraction", "PSNR", "SSIM", "Pearson",
              "MAE", "gradient_Pearson", "distribution_distance", "spectrum_error",
              "uncertainty_vs_error_Pearson", "coverage_90"]
    done = set()
    if res_path.exists():
        done = {(r["chain"], r["damage"], r["model"], r["mode"]) for r in csv.DictReader(open(res_path))}
    fh = open(res_path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    if not done:
        w.writeheader()

    for ci, chain in enumerate(chs):
        cid = f"{ci}:{chain[a.warmup].name}"
        gts = [cache(f) for f in chain]
        for fam, frac in damages:
            dname = f"{fam}:{frac}"
            masks = [None] * a.warmup + [
                make_mask(fam, gts[i].shape, frac, np.random.default_rng(zlib.crc32(f"{chain[i].name}|{dname}|{a.seed}".encode())))
                for i in range(a.warmup, len(chain))]

            def emit(i, model, mode, sc, miss):
                w.writerow({"chain": cid, "step": i - a.warmup + 1, "frame": chain[i].name, "damage": dname,
                            "model": model, "mode": mode, "missing_fraction": float(miss.mean()), **sc})

            jobs = []
            for m in models:
                for mode in (modes if m.k else ["2D"]):
                    if (cid, dname, m.label, mode) not in done:
                        jobs.append((m, mode))
            if not a.no_interp and (cid, dname, "interpolation", "-") not in done:
                jobs.append((None, "-"))
            for m, mode in jobs:
                recon = list(gts[:a.warmup])          # what the "microscope + model" has for each frame
                for i in range(a.warmup, len(chain)):
                    miss = masks[i]
                    if m is None:
                        mean = interpolate(gts[i], miss)
                        emit(i, "interpolation", "-", score(ev, gts[i], mean, miss), miss)
                        recon.append(mean)
                        continue
                    if not m.k or mode == "none":
                        ctx = [None] * m.k if m.k else None
                    else:
                        prev = []
                        for j in range(i - 1, i - 1 - m.k, -1):
                            if j < 0:
                                prev.append(None)
                            elif mode == "clean" or j < a.warmup:
                                prev.append(gts[j])
                            elif mode == "recursive":
                                prev.append(recon[j])
                            elif mode == "interp":
                                prev.append(interpolate(gts[j], masks[j]))
                            else:
                                raise SystemExit(f"unknown mode {mode}")
                        ctx = prev
                    seed = zlib.crc32(f"{cid}|{dname}|{i}|{a.seed}".encode()) % 100000
                    if m.has_uncertainty:
                        mean, std, samples = m.reconstruct(gts[i], miss, ctx, seed=seed, return_samples=True)
                        fed = samples[0] if a.recursive_input == "sample" else mean
                    else:
                        mean, std = m.reconstruct(gts[i], miss, ctx, seed=seed)
                        fed = mean
                    emit(i, m.label, mode, score(ev, gts[i], mean, miss, std), miss)
                    recon.append(fed)
                fh.flush()
                print(f"[chain {ci + 1}/{len(chs)}] {dname}  {m.label if m else 'interpolation'} {mode}", flush=True)
    fh.close()

    import pandas as pd
    df = pd.read_csv(res_path)
    df["method"] = np.where(df["mode"].isin(["-", "2D"]), df["model"], df["model"] + " " + df["mode"])
    keys = ["PSNR", "SSIM", "gradient_Pearson", "uncertainty_vs_error_Pearson", "coverage_90"]
    summ = df.groupby(["damage", "method", "step"])[keys].mean().reset_index()
    summ.round(4).to_csv(out / "summary.csv", index=False)
    overall = df.groupby(["damage", "method"])[keys].mean()
    print(overall["PSNR"].unstack("damage").round(2).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = sorted(df["method"].unique())
    style = {}
    pal = ["#1f6fb4", "#d9541e", "#2a9d55", "#8e44ad", "#c0392b", "#16a085", "#b7950b", "#2c3e50"]
    for i, mth in enumerate(methods):
        style[mth] = dict(color="#888888", ls="--") if mth == "interpolation" else dict(color=pal[i % len(pal)], ls="-")
    dmg = sorted(df["damage"].unique())
    fig, axes = plt.subplots(2, len(dmg), figsize=(4.4 * len(dmg), 6.6), squeeze=False, sharex=True)
    for j, d in enumerate(dmg):
        for mth in methods:
            s = summ[(summ.damage == d) & (summ.method == mth)].sort_values("step")
            if not len(s):
                continue
            axes[0, j].plot(s.step, s.PSNR, marker="o", ms=3, lw=1.8, label=mth, **style[mth])
            if s.coverage_90.notna().any():
                axes[1, j].plot(s.step, s.coverage_90, marker="o", ms=3, lw=1.8, **style[mth])
        axes[0, j].set_title(d.replace("_", " ").replace(":", ", ") + " missing")
        axes[1, j].axhline(0.9, color="k", lw=0.8, ls=":")
        axes[1, j].set_xlabel("damaged frame in the chain")
        axes[1, j].xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        for i in range(2):
            axes[i, j].grid(alpha=0.3)
    axes[0, 0].set_ylabel("PSNR (dB)")
    axes[1, 0].set_ylabel("coverage_90")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Rolling reconstruction with damaged previous frames ({df['chain'].nunique()} chains, "
                 f"{a.warmup} clean warm-up frames)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "rolling.png", dpi=180)
    plt.close(fig)

    piv = overall["PSNR"].unstack("damage")
    fig, ax = plt.subplots(figsize=(1.6 + 1.1 * len(piv.index) * len(dmg) / 2, 4))
    xs = np.arange(len(dmg))
    wdt = 0.8 / len(piv.index)
    for i, mth in enumerate(piv.index):
        ax.bar(xs + i * wdt, piv.loc[mth, dmg].to_numpy(), wdt, label=mth, color=style[mth]["color"])
    ax.set_xticks(xs + 0.4 - wdt / 2)
    ax.set_xticklabels([d.replace(":", "\n") for d in dmg])
    ax.set_ylabel("mean PSNR over the chain (dB)")
    ax.set_ylim(np.nanmin(piv.to_numpy()) - 3, np.nanmax(piv.to_numpy()) + 1)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "rolling_bars.png", dpi=180)
    print(f"saved {out / 'summary.csv'}, {out / 'rolling.png'}, {out / 'rolling_bars.png'}")


if __name__ == "__main__":
    main()
