"""Build the report figures and tables (CPU only; reads existing evaluation outputs).

Three dedicated conditional flow-matching models are compared:
    2d        single frame                         runs/cond_2d            eval_test_none
    clean     2.5D, clean past frames t-1, t-2     runs/cond_clean_c2      eval_test_oracle   (upper bound)
    recursive 2.5D, own reconstructions of t-1,t-2 runs/cond_causal_c2_v3  eval_test_recursive (deployment)
If a dedicated run has not been evaluated yet, the matching context mode of v3 is used and labelled "(v3)".

    python make_report.py            # everything that exists (sweeps are picked up automatically)

Writes report/figures/*.png and report/tables/*.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from config import add_repo_paths  # noqa: E402

add_repo_paths()
import evaluate as ev  # noqa: E402

V3 = Path("runs/cond_causal_c2_v3")
V1_2D = Path("runs/restora_flow_2d_strict/eval_each")
V1_25D = Path("runs/restora_flow_25d_s3/eval_each_clean_nbr")

# key -> (run dir, eval subdir, sweep method, fallback v3 eval subdir, display name)
MODELS = {
    "2d": (Path("runs/cond_2d"), "eval_test_none", "single", "eval_test_none", "2D (single frame)"),
    "recursive": (V3, "eval_test_recursive", "recursive", "eval_test_recursive",
                  "2.5D recursive (own reconstructions of t-1, t-2)"),
    "clean": (Path("runs/cond_clean_c2"), "eval_test_oracle", "oracle", "eval_test_oracle",
              "2.5D clean past frames t-1, t-2 (upper bound)"),
}
ORDER = ["2d", "recursive", "clean"]

# One colour per method, identical in every figure (validated categorical slots, light mode).
C = {"2d": "#257de0", "recursive": "#f47230", "clean": "#6a4ce2", "biharmonic": "#7a7a7a",
     "v1": "#00b894", "v1_25d": "#f2a600"}
MARK = {"2d": "o", "recursive": "o", "clean": "^", "biharmonic": "D", "v1": "s", "v1_25d": "v"}
NAME = {"biharmonic": "Biharmonic interpolation", "v1": "v1 Restora-Flow 2D (zero-shot)",
        "v1_25d": "v1 Restora-Flow 2.5D, clean t-1, t+1"}
MISSING_RGB = "#ee7fac"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
RECIPES = ["pixel_dropouts", "afm_scan", "detector_dust", "structured_lines", "undersampled_2x", "undersampled_4x",
           "stem_mixed", "torn", "aborted_scan", "everything"]
SIX = ["aborted_scan", "afm_scan", "detector_dust", "pixel_dropouts", "torn", "undersampled_2x"]
GALLERY_RECIPES = ["pixel_dropouts", "afm_scan", "undersampled_4x", "detector_dust", "torn", "aborted_scan",
                   "everything"]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.titlesize": 10, "axes.titleweight": "bold", "figure.dpi": 110,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def model_dir(k: str):
    """(eval dir, dedicated?) for model k."""
    run, sub, _, fb, _ = MODELS[k]
    e = run / sub
    if (e / "evaluation.csv").exists():
        return e, True
    return V3 / fb, False


def model_name(k: str) -> str:
    return MODELS[k][4] + ("" if model_dir(k)[1] else " (v3)")


def _short(k):
    return {"2d": "2D", "recursive": "2.5D recursive", "clean": "2.5D clean"}[k]


def _grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _gray(a):
    a = ev._channels_last(a)
    return a.mean(-1) if a.ndim == 3 else a


def _summ(e: Path, sample=False):
    return pd.read_csv(e / f"summary_by_recipe{'_sample' if sample else ''}.csv", index_col=0)


def _blank(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def _cmap(name, bad):
    cm = plt.get_cmap(name).copy()
    cm.set_bad(bad)
    return cm


# ----------------------------------------------------------------------------
# 1. per-recipe accuracy
# ----------------------------------------------------------------------------

def recipe_tables(out: Path, tables: Path):
    S = {k: _summ(model_dir(k)[0]) for k in ORDER}
    SS = {k: _summ(model_dir(k)[0], sample=True) for k in ORDER}
    base = {b: _summ(V3 / f"eval_test_recursive/baselines/{b}") for b in ["biharmonic", "prev_scarred", "prev_clean"]}
    v1 = pd.read_csv(V1_2D / "evaluation.csv").groupby("label").mean(numeric_only=True)
    rows_all = RECIPES + ["OVERALL"]

    fig, ax = plt.subplots(figsize=(7.4, 5.1))
    ys = np.arange(len(RECIPES))[::-1]
    series = [("biharmonic", base["biharmonic"].PSNR, NAME["biharmonic"])] + \
             [(k, S[k].PSNR, model_name(k)) for k in ORDER]
    offs = np.linspace(-0.27, 0.27, len(series))
    for (k, s, lab), o in zip(series, offs):
        vals = np.array([s.get(r, np.nan) for r in RECIPES])
        ax.scatter(vals, ys + o, s=36, color=C[k], marker=MARK[k], edgecolor="white", linewidth=1.4, zorder=3,
                   label=lab)
    ax.set_yticks(ys)
    ax.set_yticklabels([r.replace("_", " ") for r in RECIPES])
    ax.set_xlabel("PSNR on missing pixels (dB), mean over 64 held-out frames")
    _grid(ax, "x")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, ncol=2)
    ax.set_title("Accuracy per damage recipe (test set)", loc="left", pad=40)
    fig.tight_layout()
    fig.savefig(out / "fig1_recipe_psnr.png", dpi=150)
    plt.close(fig)

    def col(df, m, r):
        return df[m].get(r, np.nan) if m in df else np.nan

    t = pd.DataFrame({"recipe": [r.replace("_", " ") for r in rows_all],
                      "missing": [S["recursive"].missing_fraction.get(r) for r in rows_all],
                      "biharmonic": [base["biharmonic"].PSNR.get(r) for r in rows_all],
                      "copy scarred t-1": [base["prev_scarred"].PSNR.get(r) for r in rows_all],
                      "copy clean t-1": [base["prev_clean"].PSNR.get(r) for r in rows_all],
                      "v1 2D": [v1.PSNR.get(r, np.nan) if r != "OVERALL" else np.nan for r in rows_all],
                      **{model_name(k): [S[k].PSNR.get(r) for r in rows_all] for k in ORDER}})
    t.to_csv(tables / "psnr_by_recipe.csv", index=False, float_format="%.4f")

    metrics = [("PSNR", "PSNR"), ("SSIM", "SSIM"), ("Pearson", "Pearson"), ("gradient_Pearson", "gradient r"),
               ("spectrum_error", "spectrum err"), ("uncertainty_vs_error_Pearson", "unc vs err r"),
               ("coverage_90", "coverage 90")]
    long = []
    for k in ORDER:
        for r in rows_all:
            long.append({"model": model_name(k), "recipe": r.replace("_", " "),
                         **{lab: col(S[k], m, r) for m, lab in metrics}})
    pd.DataFrame(long).to_csv(tables / "all_metrics_by_model.csv", index=False, float_format="%.4f")

    cov = pd.DataFrame({"recipe": [r.replace("_", " ") for r in rows_all],
                        "v1 2D": [v1.coverage_90.get(r, np.nan) if r != "OVERALL" else np.nan for r in rows_all],
                        **{model_name(k): [S[k].coverage_90.get(r) for r in rows_all] for k in ORDER}})
    cov.to_csv(tables / "coverage_by_recipe.csv", index=False, float_format="%.4f")

    ms = []
    for k in ORDER:
        for r in rows_all:
            ms.append({"model": model_name(k), "recipe": r.replace("_", " "),
                       "PSNR mean": S[k].PSNR[r], "PSNR sample": SS[k].PSNR[r],
                       "gradient r mean": S[k].gradient_Pearson[r], "gradient r sample": SS[k].gradient_Pearson[r],
                       "spectrum err mean": S[k].spectrum_error[r], "spectrum err sample": SS[k].spectrum_error[r]})
    pd.DataFrame(ms).to_csv(tables / "mean_vs_sample.csv", index=False, float_format="%.4f")

    sub = []
    for k in ORDER:
        s_ = pd.read_csv(model_dir(k)[0] / "summary_by_subtype.csv", index_col=0)
        s_ = s_[["n", "missing_fraction", "PSNR", "SSIM", "coverage_90", "uncertainty_vs_error_Pearson"]]
        sub.append(s_.assign(model=model_name(k)))
    pd.concat(sub).to_csv(tables / "by_subtype.csv", float_format="%.4f")
    return S


# ----------------------------------------------------------------------------
# 2. galleries
# ----------------------------------------------------------------------------

def _load_case(E: Path, frame: str, rcp: str):
    man = pd.read_csv(E / "test_scarred/manifest.csv", dtype=str)
    r = man[(man.source.map(lambda s: Path(s).name) == frame) & (man.label == rcp)].iloc[0]
    stem = Path(r.output).stem
    src = Path(r.source)
    if not src.exists():
        src = E / "test_clean" / src.name
    gt = _gray(ev.load(src))
    miss = ev.load_mask(E / "test_scarred" / r["mask"], gt.shape)
    mean = _gray(ev.load(ev.find_file(E / "reconstructions", stem)))
    smp = _gray(ev.load(ev.find_file(E / "samples", stem)))
    std = ev.load(E / "uncertainties" / f"{stem}.tif").astype(float)
    return gt, miss, mean, smp, std


def gallery_detail(k: str, out: Path, frame: str, fname: str, title: str):
    """One model: GT, observed, mean, one sample, std, |error| for every gallery recipe."""
    E = model_dir(k)[0]
    cols = ["Ground truth", "Observed (pink = missing)", "Posterior mean (K=16)", "One posterior sample",
            "Predicted std", "|error| of mean"]
    fig, axes = plt.subplots(len(GALLERY_RECIPES), len(cols),
                             figsize=(2.15 * len(cols), 1.62 * len(GALLERY_RECIPES) + 0.5))
    for i, rcp in enumerate(GALLERY_RECIPES):
        gt, miss, mean, smp, std = _load_case(E, frame, rcp)
        err = np.abs(mean - gt) * miss
        lo, hi = np.percentile(gt, [0.5, 99.5])
        em = max(np.percentile(err[miss], 99), np.percentile(std[miss], 99), 1e-9)
        psnr = ev.compute_metrics(gt, mean, miss)["PSNR"]
        g = _cmap("gray", MISSING_RGB)
        ims = [(gt, g, lo, hi), (np.where(miss, np.nan, gt), g, lo, hi), (mean, g, lo, hi), (smp, g, lo, hi),
               (np.where(miss, std, np.nan), _cmap("Blues", "#f2f2f2"), 0, em),
               (np.where(miss, err, np.nan), _cmap("Blues", "#f2f2f2"), 0, em)]
        for j, (im, cm, a, b) in enumerate(ims):
            ax = axes[i, j]
            ax.imshow(im, cmap=cm, vmin=a, vmax=b, interpolation="nearest")
            _blank(ax)
            if i == 0:
                ax.set_title(cols[j], fontsize=8.5, fontweight="bold")
        axes[i, 0].set_ylabel(f"{rcp.replace('_', ' ')}\n{miss.mean():.0%} missing\n{psnr:.1f} dB", fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.005, "Std and |error| share one colour scale per row (white = 0, light grey = measured pixel); "
             "the two maps should look alike where the uncertainty is informative.", fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    fig.savefig(out / fname, dpi=140)
    plt.close(fig)


def gallery_compare(out: Path, frame: str, recipes, fname: str, title: str):
    """Same frame and masks, three models side by side: posterior mean and predicted std."""
    cols = ["Ground truth", "Observed"] + [c for k in ORDER for c in (f"{_short(k)}: mean", f"{_short(k)}: std")]
    fig, axes = plt.subplots(len(recipes), len(cols), figsize=(1.95 * len(cols), 1.55 * len(recipes) + 0.7))
    axes = np.atleast_2d(axes)
    for i, rcp in enumerate(recipes):
        cases = {k: _load_case(model_dir(k)[0], frame, rcp) for k in ORDER}
        gt, miss = cases["recursive"][0], cases["recursive"][1]
        lo, hi = np.percentile(gt, [0.5, 99.5])
        sm = max(max(np.percentile(c[4][miss], 99) for c in cases.values()), 1e-9)
        g = _cmap("gray", MISSING_RGB)
        ims = [(gt, g, lo, hi, None), (np.where(miss, np.nan, gt), g, lo, hi, None)]
        for k in ORDER:
            _, _, mean, _, std = cases[k]
            ims += [(mean, g, lo, hi, ev.compute_metrics(gt, mean, miss)["PSNR"]),
                    (np.where(miss, std, np.nan), _cmap("Blues", "#f2f2f2"), 0, sm, None)]
        for j, (im, cm, a, b, ps) in enumerate(ims):
            ax = axes[i, j]
            ax.imshow(im, cmap=cm, vmin=a, vmax=b, interpolation="nearest")
            _blank(ax)
            if ps is not None:
                ax.set_xlabel(f"{ps:.1f} dB", fontsize=8, labelpad=1)
            if i == 0:
                ax.set_title(cols[j], fontsize=8, fontweight="bold",
                             color=C[ORDER[(j - 2) // 2]] if j >= 2 else TXT)
        axes[i, 0].set_ylabel(f"{rcp.replace('_', ' ')}\n{miss.mean():.0%} missing", fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.005, "Same scarred input for all three models. dB = PSNR on missing pixels. Std maps share one "
             "colour scale per row (white = 0, light grey = measured).", fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    fig.savefig(out / fname, dpi=140)
    plt.close(fig)


def _pick_frame(kind: str) -> str:
    """A mid-sequence test frame (has 2 frames of history) of the requested kind, median difficulty."""
    from cond_data import sequence_positions
    paths = json.load(open("splits.json"))["splits"]["test"]
    pos = sequence_positions(paths)

    def is_kind(p):
        return p.suffix.lower() == ".png" if kind == "png" else (p.suffix.lower() in (".tif", ".tiff") and ".gwy" in p.name)
    cand = [Path(p) for p in paths if is_kind(Path(p)) and pos[Path(p).resolve()][1] >= 2]
    if not cand:
        cand = [Path(p) for p in paths if is_kind(Path(p))]
    df = pd.read_csv(V3 / "eval_test_recursive/evaluation.csv")
    score = df[df.ground_truth.isin([c.name for c in cand])].groupby("ground_truth").PSNR.mean()
    return score.index[np.argsort(score.values)[len(score) // 2]]


# ----------------------------------------------------------------------------
# 3. calibration
# ----------------------------------------------------------------------------

def _pool(E: Path, recipes):
    man = pd.read_csv(E / "test_scarred/manifest.csv", dtype=str)
    man = man[man.label.isin(recipes)]
    per_img, pooled_e, pooled_s = [], [], []
    for _, r in man.iterrows():
        stem = Path(r.output).stem
        src = Path(r.source)
        if not src.exists():
            src = E / "test_clean" / src.name
        gt = _gray(ev.load(src))
        m = ev.load_mask(E / "test_scarred" / r["mask"], gt.shape)
        rec = _gray(ev.load(ev.find_file(E / "reconstructions", stem)))
        s = _gray(ev.load(ev.find_file(E / "uncertainties", stem)))
        rng = gt.max() - gt.min()
        e, sd = np.abs(rec - gt)[m] / rng, s[m] / rng
        per_img.append((e, sd))
        idx = np.random.default_rng(0).choice(e.size, size=min(e.size, 3000), replace=False)
        pooled_e.append(e[idx])
        pooled_s.append(sd[idx])
    return per_img, np.concatenate(pooled_e), np.concatenate(pooled_s)


def calibration(out: Path):
    sets = {"v1": (_pool(V1_2D, SIX), NAME["v1"])}
    for k in ORDER:
        sets[k] = (_pool(model_dir(k)[0], RECIPES), model_name(k))
    ps = np.linspace(0.5, 0.99, 25)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1))
    ax = axes[0]
    ax.plot([0.5, 1], [0.5, 1], color=C["biharmonic"], lw=1, ls="--")
    ax.text(0.93, 0.965, "ideal", color=TXT2, fontsize=8, rotation=37)
    for k, ((per, _, _), lab) in sets.items():
        z = norm.ppf(0.5 + ps / 2)
        cov = [np.mean([np.mean(e <= zz * s) for e, s in per]) for zz in z]
        ax.plot(ps, cov, color=C[k], lw=2, label=lab)
        ax.scatter([0.9], [np.interp(0.9, ps, cov)], color=C[k], s=40, zorder=4, edgecolor="white", linewidth=1.5)
    ax.axvline(0.9, color=GRID, lw=1)
    ax.set_xlabel("nominal coverage of the ±z·std interval")
    ax.set_ylabel("empirical coverage (mean over images)")
    ax.set_title("Reliability: is the std the right size?", loc="left")
    _grid(ax, "both")
    ax.legend(loc="upper left", fontsize=7.5)

    ax = axes[1]
    for k, ((_, e, s), lab) in sets.items():
        q = np.quantile(s, np.linspace(0, 1, 13))
        b = np.clip(np.digitize(s, q[1:-1]), 0, 11)
        xs = np.array([s[b == i].mean() for i in range(12)])
        ys = np.array([e[b == i].mean() for i in range(12)])
        ax.plot(xs * 100, ys * 100, "o-", color=C[k], lw=2, ms=5, mec="white", mew=1.2)
    mx = max(ax.get_xlim()[1], 1e-3)
    xx = np.linspace(0, mx, 10)
    ax.plot(xx, xx * np.sqrt(2 / np.pi), color=C["biharmonic"], lw=1, ls="--")
    ax.text(mx * 0.62, mx * 0.62 * np.sqrt(2 / np.pi) * 0.82, "ideal (Gaussian)", color=TXT2, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("predicted std (% of data range), 12 equal-count bins")
    ax.set_ylabel("mean |error| (% of data range)")
    ax.set_title("Does a larger std mean a larger error?", loc="left")
    _grid(ax, "both")
    fig.text(0.01, 0.01, "Missing pixels of the test set, pooled per bin. Conditional models: all 10 recipes (640 "
             "images); v1 zero-shot Restora-Flow (K=16, C=4): its 6 evaluated recipes (384 images).",
             fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig4_calibration.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. training curves
# ----------------------------------------------------------------------------

def training(out: Path):
    runs = [(MODELS["2d"][0], "2d", "2D (val: no context)"),
            (V3, "recursive", "v3 = 2.5D recursive (val: scarred context)"),
            (MODELS["clean"][0], "clean", "2.5D clean (val: clean context; fine-tuned from v3)")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharex=True)
    for run, k, lab in runs:
        f = run / "metrics_history.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        x0 = 20.0 if k == "clean" else 0.0  # the fine-tune continues after v3's 20k steps
        for ax, colname in zip(axes, ["val_PSNR", "val_PSNR_aborted_scan"]):
            ax.plot(x0 + d.step / 1000, d[colname], color=C[k], lw=2, label=lab)
    axes[0].set_title("Validation PSNR, 5 recipes", loc="left")
    axes[1].set_title("Validation PSNR, aborted scan", loc="left")
    for ax in axes:
        ax.set_xlabel("training step (thousands)")
        _grid(ax)
    axes[0].set_ylabel("PSNR (dB), K=4, 16 val frames")
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig5_training.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 5. degradation sweep
# ----------------------------------------------------------------------------

FAM_TITLE = {"regular_rows": "regular rows", "random_rows": "random rows", "pixel_runs": "pixel runs",
             "holes": "holes", "dust": "dust"}
SWEEP_KEY = {"single": "2d", "recursive": "recursive", "oracle": "clean", "biharmonic": "biharmonic"}


def sweep_sources():
    """(results.csv, method, dedicated) triples: each method from its dedicated run, else from the v3 sweep."""
    src = []
    for k in ORDER:
        run, _, meth, _, _ = MODELS[k]
        for cand in [run / "gap_sweep/results.csv", V3 / "gap_sweep/results.csv"]:
            if cand.exists() and meth in set(pd.read_csv(cand, usecols=["method"]).method):
                src.append((cand, meth, cand.parent.parent == run))
                break
    b = V3 / "gap_sweep_biharmonic/results.csv"
    if b.exists():
        src.append((b, "biharmonic", True))
    return src


def sweep(out: Path, tables: Path, psnr_ok=35.0, ssim_ok=0.95, cov_ok=0.85):
    srcs = sweep_sources()
    if not srcs:
        print("no sweep results yet")
        return
    parts = []
    for f, meth, dedicated in srcs:
        d = pd.read_csv(f)
        parts.append(d[d.method == meth].assign(key=SWEEP_KEY[meth]))
    d = pd.concat(parts)
    label = {}
    for f, meth, dedicated in srcs:
        k = SWEEP_KEY[meth]
        label[k] = NAME["biharmonic"] if k == "biharmonic" else MODELS[k][4] + ("" if dedicated else " (v3)")
    fams = [f for f in FAM_TITLE if f in set(d.family)]
    keys = [k for k in ORDER + ["biharmonic"] if k in set(d.key)]
    num = [c for c in d.columns if c not in ("method", "family", "target_frac", "image", "subtype", "key")
           and pd.api.types.is_numeric_dtype(d[c])]
    g = d.groupby(["key", "family", "target_frac"])
    agg = g[num].agg(["mean", "sem"])
    n_img = int(g.size().max())
    metrics = [("PSNR", "PSNR (dB)"), ("SSIM", "SSIM"), ("uncertainty_vs_error_Pearson", "uncertainty vs error (r)"),
               ("coverage_90", "coverage 90 (ideal 0.90)")]
    fig, axes = plt.subplots(len(metrics), len(fams), figsize=(3.0 * len(fams), 2.35 * len(metrics) + 0.5),
                             sharex=True)
    axes = np.atleast_2d(axes)
    for j, f in enumerate(fams):
        for i, (mk, ml) in enumerate(metrics):
            ax = axes[i, j]
            for k in keys:
                if k == "biharmonic" and mk in ("uncertainty_vs_error_Pearson", "coverage_90"):
                    continue
                try:
                    sub = agg.loc[(k, f)]
                except KeyError:
                    continue
                x = sub["missing_fraction"]["mean"] * 100
                ax.errorbar(x, sub[mk]["mean"], yerr=sub[mk]["sem"], color=C[k], lw=2 if k != "biharmonic" else 1.5,
                            ls="--" if k == "biharmonic" else "-", marker=MARK[k], ms=4.5, capsize=2.5,
                            mec="white", mew=1, label=label[k])
            if mk == "coverage_90":
                ax.axhline(0.9, color=TXT2, lw=0.8, ls=":")
            if mk == "PSNR":
                ax.axhline(psnr_ok, color=GRID, lw=1.2)
            if mk == "SSIM":
                ax.axhline(ssim_ok, color=GRID, lw=1.2)
            _grid(ax, "both")
            if i == 0:
                ax.set_title(FAM_TITLE[f])
            if j == 0:
                ax.set_ylabel(ml)
            if i == len(metrics) - 1:
                ax.set_xlabel("% pixels missing")
    seen = {}
    for ax in axes[0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(ll, hh)
    lab = sorted(seen, key=lambda l_: [label[k] for k in keys].index(l_))
    fig.legend([seen[l_] for l_ in lab], lab, loc="upper left", bbox_to_anchor=(0.01, 0.968), ncol=2, fontsize=8)
    fig.suptitle(f"How much can be missing? {n_img} held-out frames per point (mean ± s.e.)", fontsize=11,
                 fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.005, f"Grey reference lines: PSNR {psnr_ok:.0f} dB, SSIM {ssim_ok}, coverage 0.90 (dotted).",
             fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.015, 1, 0.935))
    fig.savefig(out / "fig6_gap_sweep.png", dpi=150)
    plt.close(fig)

    def limit(xs, ys, thr):
        xs, ys = np.asarray(xs), np.asarray(ys)
        ok = ys >= thr
        if not ok[0]:
            return 0.0
        if ok.all():
            return float(xs[-1])
        i = int(np.argmin(ok))
        x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
        return float(x0 + (thr - y0) * (x1 - x0) / (y1 - y0)) if y1 != y0 else float(x0)

    rows = []
    for f in fams:
        row = {"artefact": FAM_TITLE[f]}
        for k in keys:
            try:
                sub = agg.loc[(k, f)]
            except KeyError:
                continue
            x = sub["missing_fraction"]["mean"].values
            lim = min(limit(x, sub["PSNR"]["mean"].values, psnr_ok), limit(x, sub["SSIM"]["mean"].values, ssim_ok))
            row[label[k]] = f"{lim:.0%}" if lim > 0 else f"< {x[0]:.0%}"
            if k != "biharmonic":
                lc = limit(x, sub["coverage_90"]["mean"].values, cov_ok)
                row[label[k] + " | calibrated up to"] = f"{lc:.0%}" if lc > 0 else f"< {x[0]:.0%}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(tables / "recoverability.csv", index=False)
    tab = agg.xs("mean", axis=1, level=1)[["missing_fraction", "PSNR", "SSIM", "uncertainty_vs_error_Pearson",
                                            "coverage_90"]].reset_index()
    tab.to_csv(tables / "sweep_means.csv", index=False, float_format="%.4f")

    # example strips: one frame per figure; per family: observed + every model's reconstruction, across fractions
    ex_dirs = {SWEEP_KEY[m]: f.parent / "examples" for f, m, _ in srcs if m != "biharmonic"}
    meth_of = {v: k for k, v in SWEEP_KEY.items()}
    if "recursive" not in ex_dirs or not (ex_dirs["recursive"] / "frames.json").exists():
        return
    frames = json.load(open(ex_dirs["recursive"] / "frames.json"))
    fracs = sorted(d.target_frac.unique())
    rows_ = ["obs"] + [k for k in ORDER if k in ex_dirs]
    for fr_path in frames[:2]:
        stem = Path(fr_path).stem
        nr = len(rows_) * len(fams)
        fig, axes = plt.subplots(nr, len(fracs), figsize=(1.75 * len(fracs) + 0.8, 1.2 * nr + 0.4))
        for i, f in enumerate(fams):
            for j, fr in enumerate(fracs):
                p_obs = ex_dirs["recursive"] / f"recursive__{f}__{fr}__{stem}.npz"
                obs_miss = np.load(p_obs)["miss"] if p_obs.exists() else None
                for r_, k in enumerate(rows_):
                    ax = axes[i * len(rows_) + r_, j]
                    _blank(ax)
                    kk = "recursive" if k == "obs" else k
                    p = ex_dirs[kk] / f"{meth_of[kk]}__{f}__{fr}__{stem}.npz"
                    if not p.exists():
                        continue
                    z = np.load(p)
                    gt, miss, mean = z["gt"], z["miss"], z["mean"]
                    if obs_miss is not None and not np.array_equal(miss, obs_miss):
                        continue  # stale example from an older mask definition
                    lo, hi = np.percentile(gt, [0.5, 99.5])
                    if k == "obs":
                        ax.imshow(np.where(miss, np.nan, gt), cmap=_cmap("gray", MISSING_RGB), vmin=lo, vmax=hi,
                                  interpolation="nearest")
                        if i == 0:
                            ax.set_title(f"{fr:.1%} missing".replace(".0%", "%"), fontsize=8.5)
                    else:
                        ax.imshow(mean, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
                        ax.set_xlabel(f"{ev.compute_metrics(gt, mean, miss)['PSNR']:.1f} dB", fontsize=7, labelpad=1)
            for r_, k in enumerate(rows_):
                axes[i * len(rows_) + r_, 0].set_ylabel(f"{FAM_TITLE[f]}\nobserved" if k == "obs" else _short(k),
                                                        fontsize=7.5, color=TXT if k == "obs" else C[k])
        fig.suptitle(f"{stem}: observed (pink = missing) and reconstructions", x=0.01, ha="left", fontsize=10,
                     fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(out / f"fig7_sweep_examples_{stem.replace(' ', '_').replace('(', '').replace(')', '')}.png",
                    dpi=120)
        plt.close(fig)


# ----------------------------------------------------------------------------
# 6. neighbouring frames vs v1 2.5D (paired, leak-free frames)
# ----------------------------------------------------------------------------

def clean_context(out: Path, tables: Path):
    from cond_data import sequence_positions
    paths = json.load(open("splits.json"))["splits"]["test"]
    pos = sequence_positions(paths)
    seqlen = pd.Series([sid for sid, _ in pos.values()]).value_counts()
    info = {p.name: (i, int(seqlen[sid])) for p, (sid, i) in pos.items()}

    D = {"v1": V1_2D / "evaluation.csv", "v1_25d": V1_25D / "evaluation.csv",
         "biharmonic": V3 / "eval_test_recursive/baselines/biharmonic/evaluation.csv",
         "prev_clean": V3 / "eval_test_recursive/baselines/prev_clean/evaluation.csv",
         **{k: model_dir(k)[0] / "evaluation.csv" for k in ORDER}}
    D = {k: pd.read_csv(p).set_index("image") for k, p in D.items()}
    common = sorted(set.intersection(*[set(d.index) for d in D.values()]))
    ref = D["recursive"].loc[common]
    for k, d in D.items():
        if "seed" in d:
            assert (d.loc[common, "seed"].values == ref.seed.values).all(), f"{k}: scar seeds differ (not paired)"
    i_t = ref.ground_truth.map(lambda g: info[g][0])
    n_t = ref.ground_truth.map(lambda g: info[g][1])
    leak = ((i_t == 0) | (i_t == n_t - 1)).values
    metrics = ["PSNR", "SSIM", "gradient_Pearson", "spectrum_error", "uncertainty_vs_error_Pearson", "coverage_90"]
    rows = []
    for sname, msk in {"all 64 frames": np.ones(len(common), bool), "leak-free frames": ~leak}.items():
        ids = np.array(common)[msk]
        for k in ["biharmonic", "prev_clean", "v1", "v1_25d"] + ORDER:
            d = D[k].loc[ids]
            for rcp, gg in list(d.groupby("label")) + [("OVERALL", d)]:
                r = {"subset": sname, "n_frames": int(gg.ground_truth.nunique()), "method": k, "recipe": rcp}
                r.update({m: gg[m].mean() if m in gg else np.nan for m in metrics})
                rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(tables / "clean_context_comparison.csv", index=False, float_format="%.4f")

    sub = t[t.subset == "leak-free frames"].set_index(["method", "recipe"])
    order = ["pixel_dropouts", "afm_scan", "detector_dust", "undersampled_2x", "torn", "aborted_scan", "OVERALL"]
    series = [("v1_25d", NAME["v1_25d"]), ("clean", model_name("clean")), ("recursive", model_name("recursive")),
              ("2d", model_name("2d"))]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), sharey=True, gridspec_kw={"width_ratios": [1.6, 1]})
    ys = np.arange(len(order))[::-1]
    offs = np.linspace(-0.27, 0.27, len(series))
    for ax, mk in zip(axes, ["PSNR", "coverage_90"]):
        for (k, lab), o_ in zip(series, offs):
            vals = np.array([sub[mk].get((k, r), np.nan) for r in order])
            ax.scatter(vals, ys + o_, s=38, color=C[k], marker=MARK[k], edgecolor="white", linewidth=1.3, zorder=3,
                       label=lab)
        _grid(ax, "x")
        ax.axhline(0.5, color=GRID, lw=1)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r.replace("_", " ") for r in order])
    axes[0].set_xlabel("PSNR on missing pixels (dB)")
    axes[1].set_xlabel("coverage of the 90 % interval")
    axes[1].axvline(0.9, color=TXT2, lw=0.8, ls=":")
    axes[1].text(0.9, ys[0] + 0.55, " ideal", color=TXT2, fontsize=7.5)
    n_lf = int((~leak).sum() / 6)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, ncol=2)
    axes[0].set_title(f"Our three models vs v1 2.5D ({n_lf} leak-free test frames)", loc="left", pad=40)
    fig.text(0.01, 0.01, "Same scarred images (identical scar seeds). Leak-free = not the first or last frame of its "
             "sequence (where v1 2.5D's clamped neighbour was the clean target itself).", fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig8_clean_context.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report-dir", default="report")
    ap.add_argument("--only", default="", help="Comma list of parts: tables,galleries,calibration,training,sweep,clean")
    a = ap.parse_args()
    out = Path(a.report_dir) / "figures"
    tables = Path(a.report_dir) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    parts = set(a.only.split(",")) if a.only else {"tables", "galleries", "calibration", "training", "sweep", "clean"}
    print("models:", {k: (str(model_dir(k)[0]), "dedicated" if model_dir(k)[1] else "v3 fallback") for k in ORDER},
          flush=True)
    if "tables" in parts:
        recipe_tables(out, tables)
        print("fig1 + tables", flush=True)
    if "galleries" in parts:
        fp, ft = _pick_frame("png"), _pick_frame("gwy")
        gallery_compare(out, fp, GALLERY_RECIPES, "fig2_compare_png.png",
                        "Three models on the same damaged frame (dated PNG series)")
        gallery_compare(out, ft, GALLERY_RECIPES, "fig3_compare_tiff.png",
                        "Three models on the same damaged frame (.gwy TIFF series)")
        for k in ORDER:
            gallery_detail(k, out, fp, f"figA_detail_{k}_png.png",
                           f"{model_name(k)}: generations and uncertainty (PNG frame)")
        print("galleries", flush=True)
    if "calibration" in parts:
        calibration(out)
        print("calibration", flush=True)
    if "training" in parts:
        training(out)
        print("training", flush=True)
    if "sweep" in parts:
        sweep(out, tables)
        print("sweep", flush=True)
    if "clean" in parts:
        clean_context(out, tables)
        print("clean context", flush=True)


if __name__ == "__main__":
    main()
