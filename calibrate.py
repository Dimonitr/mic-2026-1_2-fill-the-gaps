"""Post-hoc uncertainty calibration: fit a scalar std multiplier alpha on VALIDATION outputs and
apply it to a TEST evaluation directory.

alpha is chosen so the mean per-image coverage_90 (|gt - recon| <= 1.645 * alpha * std over
missing pixels, exactly as in evaluate.py) equals --target on the validation set. Scaling leaves
reconstructions and uncertainty_vs_error_Pearson unchanged; it only fixes the average coverage.

Works on outputs of both evaluate_cond.py and evaluate_and_visualize.py
(<dir>/test_scarred/manifest.csv, <dir>/reconstructions/, <dir>/uncertainties/).

    python calibrate.py --val-dir runs/X/eval_val_recursive --test-dir runs/X/eval_test_recursive
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from config import add_repo_paths

add_repo_paths()
import evaluate as ev  # noqa: E402


def load_ratios(eval_dir: Path):
    """Per image: |err|/std over missing pixels (np.inf where std == 0)."""
    man = eval_dir / "test_scarred" / "manifest.csv"
    rows = pd.read_csv(man, dtype=str).to_dict("records")
    out = []
    for r in rows:
        stem = Path(r["output"]).stem
        gt_p = Path(r["source"])
        if not gt_p.exists():
            gt_p = eval_dir / "test_clean" / gt_p.name
        gt = ev._channels_last(ev.load(gt_p))
        rec_p = ev.find_file(eval_dir / "reconstructions", stem)
        unc_p = ev.find_file(eval_dir / "uncertainties", stem)
        if rec_p is None or unc_p is None:
            continue
        rec = ev._channels_last(ev.load(rec_p))
        u = ev._channels_last(ev.load(unc_p))
        u = u.mean(-1) if u.ndim == 3 else u
        m = ev.load_mask(eval_dir / "test_scarred" / r["mask"], gt.shape[:2])
        err = np.abs(gt - rec)
        err = err.mean(-1) if err.ndim == 3 else err
        e, s = err[m], u[m]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(s > 0, e / s, np.where(e > 0, np.inf, 0.0))
        out.append((r.get("label", ""), stem, ratio))
    return out


def mean_coverage(ratios, alpha):
    return float(np.mean([np.mean(r <= 1.645 * alpha) for _, _, r in ratios if r.size]))


def fit_alpha(ratios, target=0.90, lo=0.05, hi=100.0, iters=60):
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        if mean_coverage(ratios, mid) < target:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--target", type=float, default=0.90)
    a = ap.parse_args()
    val, test = Path(a.val_dir), Path(a.test_dir)

    vr = load_ratios(val)
    alpha = fit_alpha(vr, a.target)
    tr = load_ratios(test)
    labels = sorted({l for l, _, _ in tr})
    report = {
        "alpha": alpha, "target": a.target, "n_val": len(vr), "n_test": len(tr),
        "val_cov_before": mean_coverage(vr, 1.0), "val_cov_after": mean_coverage(vr, alpha),
        "test_cov_before": mean_coverage(tr, 1.0), "test_cov_after": mean_coverage(tr, alpha),
        "test_cov_after_by_recipe": {l: mean_coverage([x for x in tr if x[0] == l], alpha) for l in labels},
    }
    print(json.dumps(report, indent=2))

    cal_dir = test / "uncertainties_cal"
    cal_dir.mkdir(exist_ok=True)
    for f in sorted((test / "uncertainties").glob("*.tif")):
        tifffile.imwrite(cal_dir / f.name, (tifffile.imread(f).astype(np.float32) * alpha).astype(np.float32))
    json.dump(report, open(test / "calibration.json", "w"), indent=2)

    import subprocess, sys
    from config import STARTER_KIT_DIR
    cmd = [sys.executable, str(STARTER_KIT_DIR / "evaluate.py"), "--manifest", str(test / "test_scarred" / "manifest.csv"),
           "--recon", str(test / "reconstructions"), "--uncertainty", str(cal_dir), "--out", str(test / "evaluation_cal.csv")]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(proc.stdout)
    (test / "evaluation_cal.txt").write_text(proc.stdout + proc.stderr)


if __name__ == "__main__":
    main()
