#!/usr/bin/env python3
"""Picture panels + numbers for reconstructions made by predict.py.

One PNG per image, one row per model:
  Ground truth | Scarred (damage type) | Mean (PSNR) | Single sample | |GT - Mean| | Std (r, coverage)
r = Pearson correlation between the std map and the real error on the missing pixels (higher =
the model knows where it is wrong). Error and std maps share one colour scale across the models in
a figure, so 2D and 2.5D can be compared by eye.

Numbers (computed with the starter kit's evaluate.py on the missing pixels, for ALL images in the
manifest, not only the plotted ones):
  <out>/per_image.csv     one row per image and model
  <out>/per_damage.csv    mean per damage type and model (an image with lines+blobs counts for both)
  <out>/per_level.csv     mean per amount of damage (0-10 %, 10-25 %, 25-50 %, 50-100 % missing)

One model:
  python visualize.py --manifest scarred_test/manifest.csv --starter-kit "$KIT" \\
      --pred pred_test --label 2D --out figures_2d
2D vs 2.5D side by side (same scarred images):
  python visualize.py --manifest scarred_test/manifest.csv --starter-kit "$KIT" \\
      --pred pred_test --label 2D --pred pred25_test --label 2.5D --out figures_2d_vs_25d

The "Single sample" column needs predict.py --save-samples; without it the column is left out.
--n sets how many panels are drawn (spread evenly over the manifest; 0 = all);
--worst draws the images where the first model has the lowest PSNR instead.
--only-context keeps only the images where the 2.5D model had previous frames (a fair 2D vs 2.5D
comparison: on the other images 2.5D runs as plain 2D).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import re
from pathlib import Path

import numpy as np

from fillgaps.data import EXTS, read_image, read_mask


def load_evaluate(kit):
    spec = importlib.util.spec_from_file_location("evaluate", Path(kit) / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find(folder, stem):
    for e in EXTS:
        p = Path(folder) / f"{stem}{e}"
        if p.exists():
            return p
    return None


def damage_of(stem):
    """'Images__008.gwy__random_cols+lines__v0' -> 'random_cols+lines'."""
    parts = stem.split("__")
    if len(parts) > 1 and re.fullmatch(r"v\d+", parts[-1]):
        parts = parts[:-1]
    return parts[-1] if len(parts) > 1 else "?"


def find_gt(row, base, gt_dir=None):
    src = Path(row["source"])
    cands = [src] + ([Path(gt_dir) / src.name] if gt_dir else []) + \
            [base / src.name, base.parent / src, base.parent / "images" / src.name]
    return next((c for c in cands if c.exists()), None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="manifest.csv of the scarred test set")
    ap.add_argument("--starter-kit", required=True, help="for evaluate.py")
    ap.add_argument("--pred", action="append", required=True,
                    help="predict.py output folder (with recon/, std/, samples/); repeat for several models")
    ap.add_argument("--label", action="append", help="name of each model, in the same order as --pred")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--n", type=int, default=30, help="number of panels to draw (0 = all)")
    ap.add_argument("--worst", action="store_true", help="draw the images with the lowest PSNR (first model)")
    ap.add_argument("--sample", type=int, default=0, help="which saved sample to show")
    ap.add_argument("--gt", help="folder with the clean images, if manifest paths do not resolve")
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--only-context", action="store_true",
                    help="keep only the images where the 2.5D model had at least one previous frame "
                         "(read from predict_info.json in the 2.5D --pred folder)")
    a = ap.parse_args(argv)

    labels = a.label or [Path(p).name for p in a.pred]
    if len(labels) != len(a.pred):
        ap.error("give one --label per --pred")
    ev = load_evaluate(a.starter_kit)
    base = Path(a.manifest).parent
    out = Path(a.out)
    (out / "panels").mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.manifest, newline="")))
    if a.only_context:
        import json
        keep, found = set(), False
        for pdir in a.pred:
            info = Path(pdir) / "predict_info.json"
            if info.exists():
                imgs = json.loads(info.read_text()).get("images", [])
                if any("context_frames" in r for r in imgs):
                    found = True
                    keep |= {r["name"] for r in imgs if r.get("context_frames", 0) > 0}
        if not found:
            raise SystemExit("--only-context: no predict_info.json with context information in the --pred "
                             "folders (make the 2.5D predictions with the current predict.py)")
        rows = [r for r in rows if Path(r["output"]).stem in keep]
        print(f"--only-context: {len(rows)} images had previous frames")

    # ---- numbers for every image
    records, items = [], []
    for row in rows:
        stem = Path(row["output"]).stem
        gp = find_gt(row, base, a.gt)
        if gp is None:
            print(f"[skip] {stem}: ground truth not found")
            continue
        gt = read_image(gp)
        miss = read_mask(base / row["mask"], gt.shape)
        preds = []
        for pdir, lab in zip(a.pred, labels):
            rp, sp = find(Path(pdir) / "recon", stem), find(Path(pdir) / "std", stem)
            if rp is None:
                preds.append(None)
                continue
            mean = read_image(rp)
            std = read_image(sp) if sp else None
            m = ev.compute_metrics(gt, mean, miss, std)
            rec = {"image": stem, "damage": damage_of(stem), "model": lab, "missing_fraction": float(miss.mean()),
                   **{k: m.get(k, np.nan) for k in ("PSNR", "SSIM", "Pearson", "MAE", "gradient_Pearson",
                                                    "distribution_distance", "spectrum_error",
                                                    "uncertainty_vs_error_Pearson", "coverage_90")}}
            records.append(rec)
            preds.append((lab, pdir, mean, std, rec))
        if any(p is not None for p in preds):
            items.append((stem, row, gt, miss, preds))
    if not records:
        raise SystemExit("no reconstructions found: check --pred folders and --manifest")

    import pandas as pd
    df = pd.DataFrame(records)
    df.to_csv(out / "per_image.csv", index=False)
    cols = ["PSNR", "SSIM", "MAE", "gradient_Pearson", "distribution_distance", "spectrum_error",
            "coverage_90", "uncertainty_vs_error_Pearson"]
    ex = df.assign(damage=df["damage"].str.split("+")).explode("damage")
    per_damage = ex.groupby(["damage", "model"], sort=True)[cols].mean().round(4)
    per_damage["n_images"] = ex.groupby(["damage", "model"]).size()
    per_damage.to_csv(out / "per_damage.csv")
    df["damage_level"] = pd.cut(df["missing_fraction"], [0, .1, .25, .5, 1.0],
                                labels=["0-10%", "10-25%", "25-50%", "50-100%"], include_lowest=True)
    per_level = df.groupby(["damage_level", "model"], observed=True)[cols].mean().round(4)
    per_level["n_images"] = df.groupby(["damage_level", "model"], observed=True).size()
    per_level.to_csv(out / "per_level.csv")
    pd.set_option("display.width", 200)
    print("\nMean per model:\n", df.groupby("model")[cols].mean().round(4).to_string())
    print("\nPSNR per damage type:\n", per_damage["PSNR"].unstack("model").round(2).to_string())

    # ---- panels
    if a.worst:
        first = {r["image"]: r["PSNR"] for r in records if r["model"] == labels[0]}
        items.sort(key=lambda it: first.get(it[0], np.inf))
        chosen = items[: a.n or len(items)]
    elif a.n and a.n < len(items):
        idx = np.linspace(0, len(items) - 1, a.n).round().astype(int)
        chosen = [items[i] for i in idx]
    else:
        chosen = items

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for stem, row, gt, miss, preds in chosen:
        preds = [p for p in preds if p is not None]
        samples = []
        for lab, pdir, mean, std, rec in preds:
            sf = Path(pdir) / "samples" / f"{stem}.npy"
            if sf.exists():
                arr = np.load(sf, mmap_mode="r")
                samples.append(np.asarray(arr[min(a.sample, len(arr) - 1)]))
            else:
                samples.append(None)
        show_sample = any(s is not None for s in samples)
        ncol = 6 if show_sample else 5
        vmin, vmax = np.percentile(gt, [1, 99])
        errs = [np.abs(gt - (p[2].mean(-1) if p[2].ndim == 3 else p[2])) for p in preds]
        emax = max(float(np.percentile(e[miss], 99.5)) if miss.any() else 1.0 for e in errs) or 1.0
        stds = [p[3] for p in preds if p[3] is not None]
        smax = max((float(np.percentile(s[miss], 99.5)) if miss.any() else 1.0) for s in stds) if stds else 1.0
        smax = smax or 1.0
        H, W = gt.shape
        fig, axes = plt.subplots(len(preds), ncol, figsize=(ncol * 2.6 * W / max(H, W) + 0.4,
                                                          len(preds) * (2.6 * H / max(H, W) + 0.35) + 0.6), squeeze=False)
        gray = plt.get_cmap("gray").copy()
        gray.set_bad("tab:blue")
        for r, ((lab, pdir, mean, std, rec), smp, err) in enumerate(zip(preds, samples, errs)):
            mean2 = mean.mean(-1) if mean.ndim == 3 else mean
            panels = [(gt, "Ground truth", gray, vmin, vmax),
                      (np.where(miss, np.nan, gt), f"Scarred ({damage_of(stem)})", gray, vmin, vmax),
                      (mean2, f"Mean (PSNR={rec['PSNR']:.2f})", gray, vmin, vmax)]
            if show_sample:
                panels.append((smp if smp is not None else np.full_like(gt, np.nan),
                               "Single sample" if smp is not None else "no samples saved", gray, vmin, vmax))
            panels.append((np.where(miss, err, 0), "|GT - Mean|", "inferno", 0, emax))
            if std is not None:
                s2 = std.mean(-1) if std.ndim == 3 else std
                panels.append((s2, f"Std (r={rec['uncertainty_vs_error_Pearson']:.2f}, "
                                   f"cov={rec['coverage_90']:.2f})", "viridis", 0, smax))
            else:
                panels.append((np.zeros_like(gt), "no std map", "viridis", 0, 1))
            for c, (im, title, cmap, lo, hi) in enumerate(panels):
                ax = axes[r, c]
                ax.imshow(im, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
                ax.set_title(title, fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
            if len(preds) > 1:
                axes[r, 0].set_ylabel(lab, fontsize=10)
        fig.suptitle(f"{stem}   ({miss.mean():.0%} missing)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "panels" / f"{stem}.png", dpi=a.dpi)
        plt.close(fig)
    print(f"\n{len(chosen)} panels -> {out / 'panels'}")
    print(f"numbers -> {out / 'per_image.csv'}, {out / 'per_damage.csv'}, {out / 'per_level.csv'}")


if __name__ == "__main__":
    main()
