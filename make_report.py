"""Build the report figures and tables (CPU only; reads existing evaluation outputs).

    python make_report.py                       # figures from the v3 test evaluations
    python make_report.py --sweep runs/cond_causal_c2_v3/gap_sweep \
        --sweep-baseline runs/cond_causal_c2_v3/gap_sweep_biharmonic   # + degradation sweep figures

Writes report/figures/*.png and report/tables/*.md.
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
from data_utils import _read_header_subtype  # noqa: E402

# One colour per method, used identically in every figure (validated categorical slots, light mode).
C = {"single": "#257de0", "recursive": "#f47230", "v1": "#00b894", "biharmonic": "#7a7a7a", "v2": "#257de0",
     "oracle": "#6a4ce2", "v1_25d": "#f2a600"}
NAME = {"single": "Conditional FM, single frame", "recursive": "Conditional FM, recursive history",
        "v1": "v1 Restora-Flow 2D (zero-shot)", "biharmonic": "Biharmonic interpolation",
        "oracle": "Conditional FM, clean t-1, t-2 (causal)",
        "v1_25d": "v1 Restora-Flow 2.5D, clean t-1, t+1 (centred)"}
MARK = {"single": "o", "recursive": "o", "v1": "s", "biharmonic": "D", "oracle": "^", "v1_25d": "v"}
MISSING_RGB = "#ee7fac"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
RECIPES = ["pixel_dropouts", "afm_scan", "detector_dust", "structured_lines", "undersampled_2x", "undersampled_4x",
           "stem_mixed", "torn", "aborted_scan", "everything"]
SIX = ["aborted_scan", "afm_scan", "detector_dust", "pixel_dropouts", "torn", "undersampled_2x"]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.titlesize": 10, "axes.titleweight": "bold", "figure.dpi": 110,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def _grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _gray(a):
    a = ev._channels_last(a)
    return a.mean(-1) if a.ndim == 3 else a


# ----------------------------------------------------------------------------
# 1. per-recipe accuracy
# ----------------------------------------------------------------------------

def recipe_table(R: Path, out: Path, tables: Path):
    def summ(p):
        return pd.read_csv(p, index_col=0)

    modes = {m: summ(R / f"eval_test_{m}/summary_by_recipe.csv") for m in ["none", "scarred", "recursive", "oracle"]}
    base = {b: summ(R / f"eval_test_recursive/baselines/{b}/summary_by_recipe.csv")
            for b in ["biharmonic", "prev_scarred", "prev_clean"]}
    v1 = pd.read_csv("runs/restora_flow_2d_strict/eval_each/evaluation.csv").groupby("label").mean(numeric_only=True)

    # dot plot
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ys = np.arange(len(RECIPES))[::-1]
    series = [("biharmonic", base["biharmonic"].PSNR), ("v1", v1.PSNR), ("single", modes["none"].PSNR),
              ("recursive", modes["recursive"].PSNR)]
    offs = np.linspace(-0.24, 0.24, len(series))
    for (k, s), o in zip(series, offs):
        vals = np.array([s.get(r, np.nan) for r in RECIPES])
        ax.scatter(vals, ys + o, s=34, color=C[k], edgecolor="white", linewidth=1.5, zorder=3, label=NAME[k],
                   marker="D" if k == "biharmonic" else "o")
    ax.set_yticks(ys)
    ax.set_yticklabels([r.replace("_", " ") for r in RECIPES])
    ax.set_xlabel("PSNR on missing pixels (dB), mean over 64 held-out frames")
    _grid(ax, "x")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, ncol=2)
    ax.set_title("Accuracy per damage recipe (test set)", loc="left", pad=34)
    fig.tight_layout()
    fig.savefig(out / "fig1_recipe_psnr.png", dpi=150)
    plt.close(fig)

    # markdown tables
    rows = []
    for r in RECIPES + ["OVERALL"]:
        rows.append([r.replace("_", " "), modes["none"].missing_fraction.get(r, np.nan),
                     base["biharmonic"].PSNR.get(r, np.nan), v1.PSNR.get(r, np.nan),
                     modes["none"].PSNR.get(r), modes["scarred"].PSNR.get(r), modes["recursive"].PSNR.get(r),
                     modes["oracle"].PSNR.get(r)])
    t = pd.DataFrame(rows, columns=["recipe", "missing", "biharmonic", "v1 2D", "single frame", "scarred history",
                                    "recursive history", "clean history (upper bound)"])
    t.loc[t.recipe == "OVERALL", "v1 2D"] = np.nan
    t.to_csv(tables / "psnr_by_recipe.csv", index=False, float_format="%.4f")

    m = modes["recursive"]
    t2 = pd.DataFrame({"recipe": [r.replace("_", " ") for r in RECIPES + ["OVERALL"]],
                       "PSNR": [m.PSNR[r] for r in RECIPES + ["OVERALL"]],
                       "SSIM": [m.SSIM[r] for r in RECIPES + ["OVERALL"]],
                       "Pearson": [m.Pearson[r] for r in RECIPES + ["OVERALL"]],
                       "gradient r": [m.gradient_Pearson[r] for r in RECIPES + ["OVERALL"]],
                       "spectrum err": [m.spectrum_error[r] for r in RECIPES + ["OVERALL"]],
                       "unc vs err r": [m.uncertainty_vs_error_Pearson[r] for r in RECIPES + ["OVERALL"]],
                       "coverage 90": [m.coverage_90[r] for r in RECIPES + ["OVERALL"]]})
    t2.to_csv(tables / "recursive_all_metrics.csv", index=False, float_format="%.4f")

    s_ = pd.read_csv(R / "eval_test_recursive/summary_by_subtype.csv", index_col=0)
    s_ = s_[["n", "missing_fraction", "PSNR", "SSIM", "coverage_90", "uncertainty_vs_error_Pearson"]]
    s_.to_csv(tables / "recursive_by_subtype.csv", float_format="%.4f")

    ms = pd.read_csv(R / "eval_test_recursive/summary_by_recipe_sample.csv", index_col=0)
    t3 = pd.DataFrame({"recipe": [r.replace("_", " ") for r in RECIPES + ["OVERALL"]],
                       "PSNR mean": [m.PSNR[r] for r in RECIPES + ["OVERALL"]],
                       "PSNR sample": [ms.PSNR[r] for r in RECIPES + ["OVERALL"]],
                       "gradient r mean": [m.gradient_Pearson[r] for r in RECIPES + ["OVERALL"]],
                       "gradient r sample": [ms.gradient_Pearson[r] for r in RECIPES + ["OVERALL"]],
                       "spectrum err mean": [m.spectrum_error[r] for r in RECIPES + ["OVERALL"]],
                       "spectrum err sample": [ms.spectrum_error[r] for r in RECIPES + ["OVERALL"]]})
    t3.to_csv(tables / "mean_vs_sample.csv", index=False, float_format="%.4f")

    cov = pd.DataFrame({"recipe": [r.replace("_", " ") for r in RECIPES + ["OVERALL"]],
                        "v1 2D": [v1.coverage_90.get(r, np.nan) for r in RECIPES] + [np.nan],
                        "single frame": [modes["none"].coverage_90[r] for r in RECIPES + ["OVERALL"]],
                        "recursive history": [m.coverage_90[r] for r in RECIPES + ["OVERALL"]]})
    cov.to_csv(tables / "coverage_by_recipe.csv", index=False, float_format="%.4f")
    return modes, base, v1


# ----------------------------------------------------------------------------
# 2. gallery of generations + uncertainty
# ----------------------------------------------------------------------------

def gallery(R: Path, out: Path, frame: str, recipes, fname: str, title: str, mode: str = "recursive"):
    E = R / f"eval_test_{mode}"
    man = pd.read_csv(E / "test_scarred/manifest.csv", dtype=str)
    man = man[man.source.map(lambda s: Path(s).name) == frame].set_index("label")
    cols = ["Ground truth", "Observed (pink = missing)", "Posterior mean (K=16)", "One posterior sample",
            "Predicted std", "|error| of mean"]
    fig, axes = plt.subplots(len(recipes), len(cols), figsize=(2.15 * len(cols), 1.62 * len(recipes) + 0.5))
    for i, rcp in enumerate(recipes):
        r = man.loc[rcp]
        stem = Path(r.output).stem
        gt = _gray(ev.load(r.source))
        miss = ev.load_mask(E / "test_scarred" / r["mask"], gt.shape)
        mean = _gray(ev.load(ev.find_file(E / "reconstructions", stem)))
        smp = _gray(ev.load(ev.find_file(E / "samples", stem)))
        std = ev.load(E / "uncertainties" / f"{stem}.tif").astype(float)
        err = np.abs(mean - gt) * miss
        lo, hi = np.percentile(gt, [0.5, 99.5])
        em = max(np.percentile(err[miss], 99), np.percentile(std[miss], 99), 1e-9)
        psnr = ev.compute_metrics(gt, mean, miss)["PSNR"]
        cmap_g = plt.get_cmap("gray").copy()
        cmap_g.set_bad(MISSING_RGB)
        ims = [(gt, cmap_g, lo, hi), (np.where(miss, np.nan, gt), cmap_g, lo, hi), (mean, cmap_g, lo, hi),
               (smp, cmap_g, lo, hi), (np.where(miss, std, np.nan), "Blues", 0, em), (np.where(miss, err, np.nan), "Blues", 0, em)]
        for j, (im, cm, a, b) in enumerate(ims):
            ax = axes[i, j]
            cmo = plt.get_cmap(cm).copy() if isinstance(cm, str) else cm
            if isinstance(cm, str):
                cmo.set_bad("#f2f2f2")
            ax.imshow(im, cmap=cmo, vmin=a, vmax=b, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(cols[j], fontsize=8.5, fontweight="bold")
        axes[i, 0].set_ylabel(f"{rcp.replace('_', ' ')}\n{miss.mean():.0%} missing\n{psnr:.1f} dB", fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.005, "Std and |error| share one colour scale per row (white = 0, light grey = measured pixel); "
             "the two maps should look alike where the uncertainty is informative.", fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    fig.savefig(out / fname, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 2b. clean auxiliary frames (2.5D upper-bound setting, as in the teammate's diffusion study)
# ----------------------------------------------------------------------------

def _per_image(p: Path) -> pd.DataFrame:
    d = pd.read_csv(p)
    return d.set_index("image")


def clean_context(R: Path, out: Path, tables: Path):
    """Paired comparison on identical scarred test images (same scar seeds) of every method that sees clean
    neighbouring frames. Also flags the frames where v1 2.5D (centred, clamped indices) saw the clean target
    itself as a 'neighbour' (first/last frame of a sequence)."""
    from cond_data import sequence_positions
    paths = json.load(open("splits.json"))["splits"]["test"]
    pos = sequence_positions(paths)
    seqlen = pd.Series([sid for sid, _ in pos.values()]).value_counts()
    info = {p.name: (i, int(seqlen[sid])) for p, (sid, i) in pos.items()}

    runs = {"v1": Path("runs/restora_flow_2d_strict/eval_each/evaluation.csv"),
            "v1_25d": Path("runs/restora_flow_25d_s3/eval_each_clean_nbr/evaluation.csv"),
            "single": R / "eval_test_none/evaluation.csv",
            "recursive": R / "eval_test_recursive/evaluation.csv",
            "oracle": R / "eval_test_oracle/evaluation.csv",
            "biharmonic": R / "eval_test_recursive/baselines/biharmonic/evaluation.csv",
            "prev_clean": R / "eval_test_recursive/baselines/prev_clean/evaluation.csv"}
    D = {k: _per_image(p) for k, p in runs.items()}
    common = sorted(set.intersection(*[set(d.index) for d in D.values()]))  # the 6 original recipes
    ref = D["oracle"].loc[common]
    for k in ["v1", "v1_25d"]:
        same = (D[k].loc[common, "seed"].values == ref.seed.values).all()
        assert same, f"{k}: scar seeds differ from the v3 test set; comparison would not be paired"
    i_t = ref.ground_truth.map(lambda g: info[g][0])
    n_t = ref.ground_truth.map(lambda g: info[g][1])
    leak = (i_t == 0) | (i_t == n_t - 1)
    full_hist = i_t >= 2
    subsets = {"all 64 frames": np.ones(len(common), bool), "leak-free frames": ~leak.values}

    metrics = ["PSNR", "SSIM", "gradient_Pearson", "spectrum_error", "uncertainty_vs_error_Pearson", "coverage_90"]
    rows = []
    for sname, msk in subsets.items():
        ids = np.array(common)[msk]
        for k in ["biharmonic", "prev_clean", "v1", "v1_25d", "single", "recursive", "oracle"]:
            d = D[k].loc[ids]
            for rcp, g in list(d.groupby("label")) + [("OVERALL", d)]:
                r = {"subset": sname, "n_frames": int(len(set(g.ground_truth))), "method": k, "recipe": rcp}
                r.update({m: g[m].mean() if m in g else np.nan for m in metrics})
                rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(tables / "clean_context_comparison.csv", index=False, float_format="%.4f")

    # all 10 recipes for the v3 clean-history model, split by how much history the frame has
    o = D["oracle"]
    o_i = o.ground_truth.map(lambda g: info[g][0]).clip(upper=2)
    full = pd.concat([o.groupby("label")[metrics].mean().assign(subset="all frames"),
                      o[o_i == 2].groupby("label")[metrics].mean().assign(subset="frames with 2 previous frames")])
    full.to_csv(tables / "oracle_all_recipes.csv", float_format="%.4f")

    # figure: PSNR and coverage on leak-free frames, 6 recipes
    sub = t[t.subset == "leak-free frames"].set_index(["method", "recipe"])
    order = ["pixel_dropouts", "afm_scan", "detector_dust", "undersampled_2x", "torn", "aborted_scan", "OVERALL"]
    series = ["v1", "v1_25d", "recursive", "oracle"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True, gridspec_kw={"width_ratios": [1.6, 1]})
    ys = np.arange(len(order))[::-1]
    offs = np.linspace(-0.27, 0.27, len(series))
    for ax, mk in zip(axes, ["PSNR", "coverage_90"]):
        for k, o_ in zip(series, offs):
            vals = np.array([sub[mk].get((k, r), np.nan) for r in order])
            ax.scatter(vals, ys + o_, s=38, color=C[k], marker=MARK[k], edgecolor="white", linewidth=1.3, zorder=3,
                       label=NAME[k])
        _grid(ax, "x")
        ax.axhline(0.5, color=GRID, lw=1)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r.replace("_", " ") for r in order])
    axes[0].set_xlabel("PSNR on missing pixels (dB)")
    axes[1].set_xlabel("coverage of the 90 % interval")
    axes[1].axvline(0.9, color=TXT2, lw=0.8, ls=":")
    axes[1].text(0.9, ys[0] + 0.55, " ideal", color=TXT2, fontsize=7.5)
    n_lf = int(t[(t.subset == "leak-free frames") & (t.recipe == "OVERALL") & (t.method == "oracle")].n_frames.iloc[0])
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, ncol=2)
    axes[0].set_title(f"Clean neighbouring frames: v1 vs v3 ({n_lf} leak-free test frames)", loc="left", pad=38)
    fig.text(0.01, 0.01, "Same scarred images (identical scar seeds). Leak-free = not the first or last frame of its "
             "sequence (where v1 2.5D's clamped neighbour was the clean target itself).", fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig8_clean_context.png", dpi=150)
    plt.close(fig)
    return int(leak.sum() / 6), int(full_hist.sum() / 6)


# ----------------------------------------------------------------------------
# 3. calibration
# ----------------------------------------------------------------------------

def _pool(E: Path, recipes, recon="reconstructions", unc="uncertainties"):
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
        rec = _gray(ev.load(ev.find_file(E / recon, stem)))
        s = _gray(ev.load(ev.find_file(E / unc, stem)))
        rng = gt.max() - gt.min()
        e, sd = np.abs(rec - gt)[m] / rng, s[m] / rng
        per_img.append((e, sd))
        idx = np.random.default_rng(0).choice(e.size, size=min(e.size, 3000), replace=False)
        pooled_e.append(e[idx])
        pooled_s.append(sd[idx])
    return per_img, np.concatenate(pooled_e), np.concatenate(pooled_s)


def calibration(R: Path, out: Path):
    sets = {"v1": _pool(Path("runs/restora_flow_2d_strict/eval_each"), SIX),
            "recursive": _pool(R / "eval_test_recursive", SIX)}
    ps = np.linspace(0.5, 0.99, 25)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    ax = axes[0]
    ax.plot([0.5, 1], [0.5, 1], color=C["biharmonic"], lw=1, ls="--")
    ax.text(0.93, 0.965, "ideal", color=TXT2, fontsize=8, rotation=37)
    for k, (per, _, _) in sets.items():
        z = norm.ppf(0.5 + ps / 2)
        cov = [np.mean([np.mean(e <= zz * s) for e, s in per]) for zz in z]
        ax.plot(ps, cov, color=C[k], lw=2, label=NAME[k])
        ax.scatter([0.9], [np.interp(0.9, ps, cov)], color=C[k], s=40, zorder=4, edgecolor="white", linewidth=1.5)
    ax.axvline(0.9, color=GRID, lw=1)
    ax.set_xlabel("nominal coverage of the ±z·std interval")
    ax.set_ylabel("empirical coverage (mean over images)")
    ax.set_title("Reliability: is the std the right size?", loc="left")
    _grid(ax, "both")
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    for k, (_, e, s) in sets.items():
        q = np.quantile(s, np.linspace(0, 1, 13))
        b = np.clip(np.digitize(s, q[1:-1]), 0, 11)
        xs = np.array([s[b == i].mean() for i in range(12)])
        ys = np.array([e[b == i].mean() for i in range(12)])
        ax.plot(xs * 100, ys * 100, "o-", color=C[k], lw=2, ms=5, label=NAME[k], mec="white", mew=1.2)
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
    fig.text(0.01, 0.01, "Six original recipes, 384 test images each; pixels pooled per bin. v1 = zero-shot "
             "Restora-Flow (K=16, C=4); conditional = v3 recursive (K=16).", fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig4_calibration.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. training curves
# ----------------------------------------------------------------------------

def training(out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharex=True)
    for run, k, lab in [("runs/cond_causal_c2_v2", "v2", "v2 (min/max norm.)"),
                        ("runs/cond_causal_c2_v3", "recursive", "v3 (robust norm.)")]:
        d = pd.read_csv(Path(run) / "metrics_history.csv")
        for ax, col in zip(axes, ["val_PSNR", "val_PSNR_aborted_scan"]):
            ax.plot(d.step / 1000, d[col], color=C[k], lw=2)
            ax.text(d.step.iloc[-1] / 1000 + 0.3, d[col].iloc[-1], lab, color=TXT, fontsize=8, va="center")
    axes[0].set_title("Validation PSNR, 5 recipes", loc="left")
    axes[1].set_title("Validation PSNR, aborted scan", loc="left")
    for ax in axes:
        ax.set_xlabel("training step (thousands)")
        ax.set_xlim(0, 25.5)
        _grid(ax)
    axes[0].set_ylabel("PSNR (dB), K=4, scarred history")
    fig.tight_layout()
    fig.savefig(out / "fig5_training.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 5. degradation sweep
# ----------------------------------------------------------------------------

FAM_TITLE = {"regular_rows": "regular rows", "random_rows": "random rows", "pixel_runs": "pixel runs",
             "holes": "holes", "dust": "dust"}


def sweep(paths, out: Path, tables: Path, psnr_ok=35.0, ssim_ok=0.95, cov_ok=0.85):
    d = pd.concat([pd.read_csv(Path(p) / "results.csv") for p in paths if (Path(p) / "results.csv").exists()])
    fams = [f for f in FAM_TITLE if f in set(d.family)]
    meths = [m for m in ["single", "recursive", "biharmonic"] if m in set(d.method)]
    g = d.groupby(["method", "family", "target_frac"])
    agg = g.agg(["mean", "sem"], numeric_only=True)
    n_img = int(g.size().max())
    metrics = [("PSNR", "PSNR (dB)"), ("SSIM", "SSIM"), ("uncertainty_vs_error_Pearson", "uncertainty vs error (r)"),
               ("coverage_90", "coverage 90 (ideal 0.90)")]
    fig, axes = plt.subplots(len(metrics), len(fams), figsize=(3.0 * len(fams), 2.35 * len(metrics)), sharex=True)
    axes = np.atleast_2d(axes)
    for j, f in enumerate(fams):
        for i, (mk, ml) in enumerate(metrics):
            ax = axes[i, j]
            for m in meths:
                if m == "biharmonic" and mk in ("uncertainty_vs_error_Pearson", "coverage_90"):
                    continue
                try:
                    sub = agg.loc[(m, f)]
                except KeyError:
                    continue
                x = sub["missing_fraction"]["mean"] * 100
                y, e = sub[mk]["mean"], sub[mk]["sem"]
                ax.errorbar(x, y, yerr=e, color=C[m], lw=2 if m != "biharmonic" else 1.5,
                            ls="--" if m == "biharmonic" else "-", marker="o", ms=4.5, capsize=2.5,
                            mec="white", mew=1, label=NAME[m])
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
    axes[0, 0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle(f"How much can be missing? {n_img} held-out frames per point (mean ± s.e.)", fontsize=11,
                 fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.005, f"Grey reference lines: PSNR {psnr_ok:.0f} dB, SSIM {ssim_ok}, coverage 0.90.",
             fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    fig.savefig(out / "fig6_gap_sweep.png", dpi=150)
    plt.close(fig)

    # recoverability table: largest missing fraction still meeting the criteria (linear interpolation)
    def limit(curve_x, curve_ok_val, thr, higher_better=True):
        xs, ys = np.asarray(curve_x), np.asarray(curve_ok_val)
        ok = ys >= thr if higher_better else ys <= thr
        if not ok[0]:
            return 0.0
        if ok.all():
            return float(xs[-1])
        k = int(np.argmin(ok))  # first failing point
        x0, x1, y0, y1 = xs[k - 1], xs[k], ys[k - 1], ys[k]
        return float(x0 + (thr - y0) * (x1 - x0) / (y1 - y0)) if y1 != y0 else float(x0)

    rows = []
    for f in fams:
        row = {"artefact": FAM_TITLE[f]}
        for m in meths:
            try:
                sub = agg.loc[(m, f)]
            except KeyError:
                continue
            x = sub["missing_fraction"]["mean"].values
            lp = limit(x, sub["PSNR"]["mean"].values, psnr_ok)
            ls = limit(x, sub["SSIM"]["mean"].values, ssim_ok)
            lim = min(lp, ls)
            if m != "biharmonic":
                lc = limit(x, sub["coverage_90"]["mean"].values, cov_ok)
                lim = min(lim, lc) if lc > 0 else lim
            row[NAME[m]] = f"{lim:.0%}" if lim > 0 else f"< {x[0]:.0%}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(tables / "recoverability.csv", index=False, float_format="%.4f")
    tab = agg.xs("mean", axis=1, level=1)[["missing_fraction", "PSNR", "SSIM", "uncertainty_vs_error_Pearson",
                                            "coverage_90"]].reset_index()
    tab.to_csv(tables / "sweep_means.csv", index=False, float_format="%.4f")

    # example strip: one frame, recursive reconstructions across fractions for every family
    exdir = Path(paths[0]) / "examples"
    frames = json.load(open(exdir / "frames.json")) if (exdir / "frames.json").exists() else []
    for fr_path in frames[:2]:
        stem = Path(fr_path).stem
        fracs = sorted(d.target_frac.unique())
        fig, axes = plt.subplots(2 * len(fams), len(fracs), figsize=(1.9 * len(fracs), 1.35 * 2 * len(fams) + 0.4))
        for i, f in enumerate(fams):
            for j, fr in enumerate(fracs):
                p = exdir / f"recursive__{f}__{fr}__{stem}.npz"
                for k in (0, 1):
                    ax = axes[2 * i + k, j]
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                if not p.exists():
                    continue
                z = np.load(p)
                gt, miss, mean = z["gt"], z["miss"], z["mean"]
                lo, hi = np.percentile(gt, [0.5, 99.5])
                cm = plt.get_cmap("gray").copy()
                cm.set_bad(MISSING_RGB)
                axes[2 * i, j].imshow(np.where(miss, np.nan, gt), cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
                axes[2 * i + 1, j].imshow(mean, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
                ps = ev.compute_metrics(gt, mean, miss)["PSNR"]
                axes[2 * i + 1, j].set_xlabel(f"{ps:.1f} dB", fontsize=7.5, labelpad=1)
                if i == 0:
                    axes[0, j].set_title(f"{fr:.1%} missing".replace(".0%", "%"), fontsize=8.5)
            axes[2 * i, 0].set_ylabel(f"{FAM_TITLE[f]}\nobserved", fontsize=8)
            axes[2 * i + 1, 0].set_ylabel("reconstruction", fontsize=8)
        fig.suptitle(f"{stem}: observed (pink = missing) and recursive reconstruction", x=0.01, ha="left",
                     fontsize=10, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.975))
        fig.savefig(out / f"fig7_sweep_examples_{stem.replace(' ', '_').replace('(', '').replace(')', '')}.png", dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/cond_causal_c2_v3")
    ap.add_argument("--report-dir", default="report")
    ap.add_argument("--sweep", default=None)
    ap.add_argument("--sweep-baseline", default=None)
    ap.add_argument("--skip-static", action="store_true", help="Only (re)build the sweep figures")
    a = ap.parse_args()
    R = Path(a.run)
    out = Path(a.report_dir) / "figures"
    tables = Path(a.report_dir) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    if not a.skip_static:
        recipe_table(R, out, tables)
        print("fig1 + tables", flush=True)
        gallery(R, out, _pick_frame(R, "png"),
                ["pixel_dropouts", "afm_scan", "undersampled_4x", "detector_dust", "torn", "aborted_scan", "everything"],
                "fig2_gallery_png.png", "Generations and uncertainty: test frame from a dated PNG series, recursive history")
        gallery(R, out, _pick_frame(R, "gwy"),
                ["pixel_dropouts", "afm_scan", "undersampled_4x", "detector_dust", "torn", "aborted_scan", "everything"],
                "fig3_gallery_tiff.png", "Generations and uncertainty: test frame from a .gwy TIFF series, recursive history")
        gallery(R, out, _pick_frame(R, "png"),
                ["pixel_dropouts", "afm_scan", "undersampled_4x", "detector_dust", "torn", "aborted_scan", "everything"],
                "fig9_gallery_png_clean_history.png",
                "Generations and uncertainty: same PNG frame, clean previous frames t-1, t-2", mode="oracle")
        print("galleries", flush=True)
        print("clean context: leaked frames, frames with 2 previous", clean_context(R, out, tables), flush=True)
        calibration(R, out)
        print("calibration", flush=True)
        training(out)
        print("training", flush=True)
    if a.sweep:
        sweep([a.sweep] + ([a.sweep_baseline] if a.sweep_baseline else []), out, tables)
        print("sweep", flush=True)


def _pick_frame(R: Path, kind: str) -> str:
    """A mid-sequence test frame (has 2 frames of history) of the requested kind, median difficulty."""
    from cond_data import sequence_positions
    paths = json.load(open("splits.json"))["splits"]["test"]
    pos = sequence_positions(paths)
    def is_kind(p):
        return p.suffix.lower() == ".png" if kind == "png" else (p.suffix.lower() in (".tif", ".tiff") and ".gwy" in p.name)
    cand = [Path(p) for p in paths if is_kind(Path(p)) and pos[Path(p).resolve()][1] >= 2]
    if not cand:
        cand = [Path(p) for p in paths if is_kind(Path(p))]
    df = pd.read_csv(R / "eval_test_recursive/evaluation.csv")
    df["src"] = df.ground_truth
    score = df[df.src.isin([c.name for c in cand])].groupby("src").PSNR.mean()
    return score.index[np.argsort(score.values)[len(score) // 2]]


if __name__ == "__main__":
    main()
