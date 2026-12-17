#!/usr/bin/env python3
"""How many diffusion samples per image are enough? Compare K = 4, 8, 16, 32.

For every image, it draws the largest K (e.g. 32) samples ONCE, then builds the mean and std map
from the first K of them for each K, so all K use the same samples and the comparison is fair.
Calibration is redone for every K on a calibration subset (the std scale depends on K).

Reports per K, on the missing pixels of the test subset:
  PSNR, SSIM, MAE, gradient correlation       (accuracy of the mean)
  coverage_90 raw and calibrated              (is the std map honest? ideal 0.90)
  uncertainty vs error (Pearson)              (does the std map point at the real errors?)
  std scale from calibration, seconds per image

  python sample_count_study.py --ckpt runs/sicm/last.pt --starter-kit "$KIT" \\
      --calib-manifest scarred_calib/manifest.csv --test-manifest scarred_test/manifest.csv \\
      --ks 4,8,16,32 --n-calib 40 --n-test 60 --out k_study --amp

Outputs in --out: summary.csv, per_image.csv, k_study.png. Samples are cached in --out/cache, so a
rerun (e.g. with other --ks up to the same maximum) does not sample again.
Time: n_images x max(K) x steps network passes; about (n-calib + n-test) x 16 s on a fast GPU for
K = 32 and 50 steps.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import time
import zlib
from pathlib import Path

import numpy as np

from calibrate import Z90, solve_scale
from fillgaps.common import load_model, pick_device
from fillgaps.data import read_image, read_mask
from fillgaps.diffusion import Diffusion
from predict import inpaint


def load_evaluate(kit):
    spec = importlib.util.spec_from_file_location("evaluate", Path(kit) / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_jobs(manifest, n, seed):
    """Spread the subset over the whole manifest (every k-th row), so all damage types appear."""
    base = Path(manifest).parent
    rows = list(csv.DictReader(open(manifest, newline="")))
    if n and n < len(rows):
        idx = np.linspace(0, len(rows) - 1, n).round().astype(int)
        rows = [rows[i] for i in idx]
    jobs = []
    for r in rows:
        src = Path(r["source"])
        if not src.exists():
            src = next((c for c in [base / src.name, base.parent / src, base.parent / "images" / src.name]
                        if c.exists()), src)
        jobs.append(dict(name=Path(r["output"]).stem, img=base / r["output"], mask=base / r["mask"], gt=src,
                         label=r.get("label", "")))
    return jobs


def get_samples(job, model, diff, kmax, a, device, cache):
    """(kmax, H, W) samples in image units; cached on disk."""
    cf = cache / f"{job['name']}.npy"
    if cf.exists():
        s = np.load(cf)
        if len(s) >= kmax:
            return s[:kmax], None
    img = read_image(job["img"])
    missing = read_mask(job["mask"], img.shape)
    t0 = time.time()
    _, _, samples, _ = inpaint(model, diff, img, missing, n_samples=kmax, batch=a.batch, steps=a.steps,
                               eta=a.eta, device=device, amp=a.amp, seed=a.seed + zlib.crc32(job["name"].encode()) % 10000)
    dt = time.time() - t0
    np.save(cf, samples.astype(np.float32))
    return samples, dt


def mean_std(samples, k, missing, measured_img):
    s = samples[:k]
    mean = s.mean(0)
    std = s.std(0, ddof=1)
    mean[~missing] = measured_img[~missing]
    std[~missing] = 0.0
    return mean, std


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--starter-kit", required=True, help="for evaluate.py (metrics computed exactly the same way)")
    ap.add_argument("--calib-manifest", required=True)
    ap.add_argument("--test-manifest", required=True)
    ap.add_argument("--ks", default="4,8,16,32")
    ap.add_argument("--n-calib", type=int, default=40, help="calibration images used (0 = all)")
    ap.add_argument("--n-test", type=int, default=60, help="test images used (0 = all)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="k_study")
    a = ap.parse_args(argv)

    ks = sorted(int(k) for k in a.ks.split(","))
    if ks[0] < 2:
        ap.error("every K must be at least 2 (a std needs 2 samples)")
    kmax = ks[-1]
    out = Path(a.out)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    ev = load_evaluate(a.starter_kit)
    device = pick_device(a.device)
    model, ck = load_model(a.ckpt, device)
    diff = Diffusion(ck.get("T", 1000), device)

    sets = {"calib": read_jobs(a.calib_manifest, a.n_calib, a.seed),
            "test": read_jobs(a.test_manifest, a.n_test, a.seed)}
    data = {s: [] for s in sets}
    times = []
    for split, jobs in sets.items():
        for i, j in enumerate(jobs):
            samples, dt = get_samples(j, model, diff, kmax, a, device, cache)
            if dt is not None:
                times.append(dt / kmax)
            img = read_image(j["img"])
            missing = read_mask(j["mask"], img.shape)
            gt = read_image(j["gt"])
            data[split].append((j, samples, missing, img, gt))
            print(f"[{split} {i + 1}/{len(jobs)}] {j['name']}" + (f"  {dt:.1f}s" if dt else "  (cached)"), flush=True)
    sec_per_sample = float(np.mean(times)) if times else float("nan")

    summary, per_image = [], []
    for k in ks:
        # calibration for this K, same rule as calibrate.py (mean per-image coverage = 0.90)
        ratios = []
        for j, samples, missing, img, gt in data["calib"]:
            if not missing.any():
                continue
            mean, std = mean_std(samples, k, missing, img)
            rng = float(gt.max() - gt.min()) or 1.0
            ratios.append(np.abs(gt - mean)[missing] / np.maximum(std[missing], 1e-6 * rng))
        scale = solve_scale(ratios) if ratios else 1.0
        rows = []
        for j, samples, missing, img, gt in data["test"]:
            if not missing.any():
                continue
            mean, std = mean_std(samples, k, missing, img)
            m = ev.compute_metrics(gt, mean, missing, std * scale)
            err = np.abs(gt - mean)[missing]
            m["coverage_90_raw"] = float(np.mean(err <= Z90 * std[missing]))
            rows.append(m)
            per_image.append({"K": k, "image": j["name"], "label": j["label"], **m})
        agg = {key: float(np.nanmean([r[key] for r in rows if np.isfinite(r[key])]))
               for key in ("PSNR", "SSIM", "MAE", "gradient_Pearson", "coverage_90_raw", "coverage_90",
                           "uncertainty_vs_error_Pearson")}
        agg.update(K=k, std_scale=scale, sec_per_image=sec_per_sample * k, n_test=len(rows))
        summary.append(agg)
        print(f"K={k:3d}  PSNR {agg['PSNR']:.2f}  SSIM {agg['SSIM']:.4f}  coverage raw {agg['coverage_90_raw']:.3f}"
              f" -> calibrated {agg['coverage_90']:.3f} (std x {scale:.2f})  unc-vs-err "
              f"{agg['uncertainty_vs_error_Pearson']:.3f}  ~{agg['sec_per_image']:.1f} s/image")

    def write(path, rows):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    cols = ["K", "PSNR", "SSIM", "MAE", "gradient_Pearson", "coverage_90_raw", "coverage_90",
            "uncertainty_vs_error_Pearson", "std_scale", "sec_per_image", "n_test"]
    write(out / "summary.csv", [{c: s[c] for c in cols} for s in summary])
    write(out / "per_image.csv", per_image)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    K = [s["K"] for s in summary]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    ax[0].plot(K, [s["PSNR"] for s in summary], "o-")
    ax[0].set_title("PSNR of the mean (missing pixels)")
    ax[1].plot(K, [s["coverage_90_raw"] for s in summary], "o-", label="raw std")
    ax[1].plot(K, [s["coverage_90"] for s in summary], "o-", label="calibrated std")
    ax[1].axhline(0.9, color="grey", ls="--", lw=1)
    ax[1].set_title("coverage_90 (ideal 0.90)")
    ax[1].legend()
    ax[2].plot(K, [s["uncertainty_vs_error_Pearson"] for s in summary], "o-")
    ax[2].set_title("uncertainty vs error (Pearson)")
    ax[3].plot(K, [s["std_scale"] for s in summary], "o-")
    ax[3].set_title("calibration std scale")
    for x in ax:
        x.set_xscale("log", base=2)
        x.set_xticks(K)
        x.set_xticklabels(K)
        x.set_xlabel("samples per image K")
        x.grid(alpha=0.3)
    fig.suptitle(f"{len(data['test'])} test / {len(data['calib'])} calibration images, {a.steps} steps; "
                 f"~{sec_per_sample:.2f} s per sample")
    fig.tight_layout()
    fig.savefig(out / "k_study.png", dpi=110)
    print(f"saved {out / 'summary.csv'}, {out / 'per_image.csv'}, {out / 'k_study.png'}")


if __name__ == "__main__":
    main()
