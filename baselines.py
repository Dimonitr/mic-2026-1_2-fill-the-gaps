"""Learning-free reference baselines on an existing scarred test set (CPU only).

Methods:
  biharmonic   single-frame skimage.restoration.inpaint_biharmonic
  prev_scarred causal: fill from the previous frame *as acquired* (same recipe, its own holes),
               intensity-matched by a linear fit on co-measured pixels; leftover holes -> biharmonic
  prev_clean   causal upper bound: fill from the clean previous frame (linear fit), first frame -> biharmonic

    python baselines.py --eval-dir runs/X/eval_test_recursive --methods biharmonic,prev_scarred,prev_clean --workers 16
Writes <eval-dir>/baselines/<method>/ (float32 reconstructions + evaluation.csv + summary).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from config import DEFAULT_SPLITS_PATH, STARTER_KIT_DIR, add_repo_paths
from cond_data import causal_context_index, load_gray
from cond_infer import to_native_layout

add_repo_paths()


def _biharmonic(y: np.ndarray, miss: np.ndarray) -> np.ndarray:
    from skimage.restoration import inpaint_biharmonic

    lo, hi = float(y[~miss].min()), float(y[~miss].max())
    s = max(hi - lo, 1e-6)
    out = inpaint_biharmonic((y - lo) / s, miss)
    return (out * s + lo).astype(np.float32)


def _fit_fill(y, miss, ref, ref_meas):
    both = (~miss) & ref_meas
    if both.sum() < 10:
        return None
    a, b = np.polyfit(ref[both], y[both], 1)
    out = y.copy()
    use = miss & ref_meas
    out[use] = a * ref[use] + b
    rest = miss & ~ref_meas
    if rest.any():
        out = np.where(rest, _biharmonic(np.where(rest, 0, out), rest), out)
    return out.astype(np.float32)


def _job(args):
    method, y, miss, ref, ref_meas, out_path, like = args
    rec = None
    if method != "biharmonic" and ref is not None:
        rec = _fit_fill(y, miss, ref, ref_meas)
    if rec is None:
        rec = _biharmonic(y, miss)
    tifffile.imwrite(out_path, to_native_layout(rec, like))
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--splits", default=str(DEFAULT_SPLITS_PATH))
    ap.add_argument("--split", default="test")
    ap.add_argument("--methods", default="biharmonic,prev_scarred,prev_clean")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    import json
    import scar
    import evaluate as ev

    E = Path(a.eval_dir)
    sd = E / "test_scarred"
    rows = pd.read_csv(sd / "manifest.csv", dtype=str).fillna("").to_dict("records")
    paths = [Path(p).resolve() for p in json.load(open(a.splits))["splits"][a.split]]
    by_name = {p.name: p for p in paths}
    ctx = causal_context_index(paths, 1)
    recs = {}
    for r in rows:
        src = by_name[Path(r["source"]).name]
        recs[(src, r.get("label", ""), r.get("variant", "0"))] = r

    for method in [m for m in a.methods.split(",") if m]:
        od = E / "baselines" / method
        od.mkdir(parents=True, exist_ok=True)
        jobs = []
        for (src, lab, var), r in recs.items():
            like = scar.read_image(src)
            gt = load_gray(src)
            miss = ev.load_mask(sd / r["mask"], gt.shape)
            y = np.where(miss, 0.0, load_gray(sd / r["output"])).astype(np.float32)
            ref = ref_meas = None
            q = ctx.get(src, [None])[0]
            if q is not None and method == "prev_clean":
                ref = load_gray(q)
                ref_meas = np.ones(ref.shape, bool)
            elif q is not None and method == "prev_scarred" and (q, lab, var) in recs:
                pr = recs[(q, lab, var)]
                ref = load_gray(sd / pr["output"])
                ref_meas = ~ev.load_mask(sd / pr["mask"], ref.shape)
            if ref is not None and ref.shape != y.shape:
                ref = ref_meas = None
            jobs.append((method, y, miss, ref, ref_meas, od / f"{Path(r['output']).stem}.tif", like))
        with Pool(a.workers) as pool:
            for i, _ in enumerate(pool.imap_unordered(_job, jobs, chunksize=4)):
                if (i + 1) % 50 == 0:
                    print(f"  {method}: {i + 1}/{len(jobs)}", flush=True)
        cmd = [sys.executable, str(STARTER_KIT_DIR / "evaluate.py"), "--manifest", str(sd / "manifest.csv"),
               "--recon", str(od), "--out", str(od / "evaluation.csv")]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        df = pd.read_csv(od / "evaluation.csv")
        cols = ["PSNR", "SSIM", "Pearson", "gradient_Pearson", "distribution_distance", "spectrum_error"]
        summ = df.groupby("label")[cols].mean()
        summ.loc["OVERALL"] = df[cols].mean()
        summ.to_csv(od / "summary_by_recipe.csv")
        print(f"\n=== baseline: {method} ===\n{summ.round(4).to_string()}", flush=True)


if __name__ == "__main__":
    main()
