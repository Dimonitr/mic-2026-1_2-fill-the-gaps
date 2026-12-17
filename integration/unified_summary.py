"""Tables and figures for the unified flow-matching vs diffusion comparison (CPU, seconds).

Reads the outputs of REPRODUCE.md §3 (diffusion/ pipeline) and writes report/unified/:
  main_table.{csv,md}, paired.csv, by_damage.csv, by_missing.csv, by_type.csv,
  sweep_psnr.csv, sweep_cov90.csv, planning_psnr.csv, planning_cov90.csv, rolling_psnr.csv, rolling_cov90.csv,
  figU1_damage_diff.png, figU2_cut_examples.png, and copies of the pipeline's own figures.

    python integration/unified_summary.py               # after REPRODUCE.md §3a-3b
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
# label -> prediction folder pred_u/test_<name>; first name = REPRODUCE.md, second = original run names
MODELS = {"Interp": ("interp",), "Diff-2D": ("diffusion_2d", "sicm"), "Diff-2.5D": ("diffusion_25d", "sicm25"),
          "Flow-2D": ("flow_2d", "u_cond_2d"), "Flow-2.5D": ("flow_25d_clean", "u_cond_clean"),
          "Flow-2.5D-rec": ("flow_25d_rec", "u_cond_c2")}
OPTIONAL = {"PConv": ("pconv",)}
COLS = ["PSNR", "SSIM", "Pearson", "NRMSE", "gradient_Pearson", "distribution_distance", "spectrum_error",
        "uncertainty_vs_error_Pearson", "coverage_90"]
SHORT = {"gradient_Pearson": "grad r", "distribution_distance": "dist. dist.", "spectrum_error": "spectrum err",
         "uncertainty_vs_error_Pearson": "unc-err r", "coverage_90": "cov90"}
C2D, C25 = "#257de0", "#6a4ce2"  # report palette: 2D, 2.5D clean


def md_table(df, fmt="{:.3f}"):
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for i, r in df.iterrows():
        out.append("| " + " | ".join([str(i)] + ["–" if pd.isna(v) else (fmt.format(v) if isinstance(v, float) else str(v))
                                                for v in r]) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fg", default=str(REPO / "diffusion"), help="folder where the fillgaps pipeline was run")
    ap.add_argument("--out", default=str(REPO / "report/unified"))
    a = ap.parse_args()
    FG, out = Path(a.fg).resolve(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(FG))
    from fillgaps.data import read_image, read_mask

    def find(names):
        for n in names:
            if (FG / f"pred_u/test_{n}/recon/evaluation.csv").exists():
                return n
        return None

    models = {}
    for k, names in {**MODELS, **OPTIONAL}.items():
        n = find(names)
        if n is None and k in MODELS:
            raise SystemExit(f"{k}: no pred_u/test_{{{','.join(names)}}}/recon/evaluation.csv under {FG}")
        if n is not None:
            models[k] = n
    D = {k: pd.read_csv(FG / f"pred_u/test_{v}/recon/evaluation.csv").set_index("image") for k, v in models.items()}
    T = pd.DataFrame({k: d.reindex(columns=COLS).mean() for k, d in D.items()}).T
    T.insert(1, "PSNR median", [d.PSNR.median() for d in D.values()])
    T.insert(2, "worse than Interp", [np.nan] + [float(((d.PSNR - D["Interp"].PSNR).dropna() < 0).mean())
                                                 for k, d in list(D.items())[1:]])
    T.index.name = "model (n = 201)"
    T.to_csv(out / "main_table.csv")
    (out / "main_table.md").write_text(md_table(T.rename(columns=SHORT)) + "\n")

    P = pd.DataFrame({k: d.PSNR for k, d in D.items()})
    rows = []
    for a_, b_ in (("Flow-2D", "Diff-2D"), ("Flow-2.5D", "Diff-2.5D"), ("Flow-2.5D-rec", "Diff-2.5D"),
                   ("Flow-2.5D", "Flow-2D"), ("Diff-2.5D", "Diff-2D"), ("Flow-2.5D-rec", "Flow-2.5D"),
                   ("Flow-2D", "PConv"), ("Diff-2D", "PConv"), ("PConv", "Interp")):
        if a_ not in P or b_ not in P:
            continue
        d = (P[a_] - P[b_]).dropna()
        rows.append(dict(pair=f"{a_} − {b_}", mean_dB=d.mean(), se_dB=d.std(ddof=1) / np.sqrt(len(d)),
                         median_dB=d.median(), win_frac=(d > 0).mean(), n=len(d)))
    pd.DataFrame(rows).to_csv(out / "paired.csv", index=False)

    name = P.index.to_series()
    dmg = name.str.split("__").str[-2].str.split("+")
    types = sorted({t for L in dmg for t in L})
    bd = pd.DataFrame({f"{t} (n={int(dmg.apply(lambda L: t in L).sum())})": P[dmg.apply(lambda L: t in L)].mean()
                       for t in types}).T
    bd.index.name = "damage type (any combo containing it)"
    bd.to_csv(out / "by_damage.csv")
    miss = D["Diff-2D"].missing_fraction
    bm = P.groupby(pd.cut(miss, [0, .1, .2, .3, .45, .6]), observed=True).mean()
    bm["n"] = P.groupby(pd.cut(miss, [0, .1, .2, .3, .45, .6]), observed=True).size()
    bm.index = [f"{iv.left:.0%}–{iv.right:.0%}" for iv in bm.index]
    bm.index.name = "missing fraction"
    bm.to_csv(out / "by_missing.csv")
    nm = name.str.replace("Images__", "", regex=False)
    typ = np.select([nm.str.match(r"\d{4}-.*gwy16bit"), nm.str.match(r"\d{4}-.*r__"), nm.str.match(r"\d+\.gwy")],
                    ["dated PNG (.gwy16bit)", "dated TIFF (…r)", "numbered .gwy TIFF"], "other")
    bt = P.groupby(typ).mean()
    bt["n"] = P.groupby(typ).size()
    bt.index.name = "image type"
    bt.to_csv(out / "by_type.csv")

    # fig U1: Flow − Diffusion per damage type (paired, ±1 SE)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    y = np.arange(len(types))
    for off, (fa, da, lab, col) in zip((-0.15, 0.15), (("Flow-2D", "Diff-2D", "2D: Flow − Diffusion", C2D),
                                                        ("Flow-2.5D", "Diff-2.5D", "2.5D clean: Flow − Diffusion", C25))):
        m, s = [], []
        for t in types:
            d = (P[fa] - P[da])[dmg.apply(lambda L: t in L)]
            m.append(d.mean())
            s.append(d.std(ddof=1) / np.sqrt(len(d)))
        ax.errorbar(m, y + off, xerr=s, fmt="o", ms=8, color=col, ecolor=col, elinewidth=2, capsize=0, label=lab,
                    markeredgecolor="white", markeredgewidth=1.5)
    ax.axvline(0, color="#7a7a7a", lw=1)
    ax.set_yticks(y, [f"{t} (n={int(dmg.apply(lambda L: t in L).sum())})" for t in types])
    ax.invert_yaxis()
    ax.set_xlabel("PSNR difference on missing pixels, dB (> 0: flow matching better)   mean ± 1 SE")
    ax.grid(axis="x", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Unified test set (201 scarred images): per damage type", loc="left")
    fig.tight_layout()
    fig.savefig(out / "figU1_damage_diff.png", dpi=160)
    plt.close(fig)

    # fig U2: large-cut examples, all four models
    man = pd.read_csv(FG / "scarred_u_test/manifest.csv")
    man["stem"] = man.output.str.rsplit(".", n=1).str[0]
    cand = [s for s in P.index if "cut" in s.split("__")[-2]]
    cand = sorted(cand, key=lambda s: P.loc[s, "Flow-2D"] - P.loc[s, "Diff-2D"], reverse=True)[:3]
    show = ["Diff-2D", "Flow-2D", "Diff-2.5D", "Flow-2.5D"]
    fig, axs = plt.subplots(len(cand), 2 + 2 * len(show), figsize=(2.0 * (2 + 2 * len(show)), 1.55 * len(cand) + 0.6))
    for r, stem in enumerate(cand):
        row = man[man.stem == stem].iloc[0]
        gt = read_image(FG / row.source)
        miss_m = read_mask(FG / "scarred_u_test" / row["mask"], gt.shape)
        lo, hi = np.percentile(gt, (0.5, 99.5))
        recs = {k: read_image(FG / f"pred_u/test_{models[k]}/recon/{stem}.tif") for k in show}
        stds = {k: read_image(FG / f"pred_u/test_{models[k]}/std/{stem}.tif") for k in show}
        smax = max(np.percentile(s[miss_m], 99) for s in stds.values())
        inp = np.where(miss_m, np.nan, gt)
        panels = [("ground truth", gt, "gray", lo, hi), ("input (gaps white)", inp, "gray", lo, hi)]
        for k in show:
            panels.append((f"{k}\n{P.loc[stem, k]:.1f} dB", recs[k], "gray", lo, hi))
        for k in show:
            panels.append((f"{k} std", np.where(miss_m, stds[k], np.nan), "magma", 0, smax))
        for c, (t, im, cm, vmin, vmax) in enumerate(panels):
            ax = axs[r, c]
            cmap = plt.get_cmap(cm).copy()
            cmap.set_bad("white")
            ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(t, fontsize=7.5)
        axs[r, 0].set_ylabel(stem.split("__")[1][:19] + "\n" + stem.split("__")[-2], fontsize=7)
    fig.suptitle("Large cuts: single-frame diffusion fails, flow matching and 2.5D context recover "
                 "(std maps share one colour scale per row)", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "figU2_cut_examples.png", dpi=150)
    plt.close(fig)

    s = pd.read_csv(FG / "sweep_u/summary.csv")
    s.pivot_table(index=["family", "frac"], columns="method", values="PSNR").to_csv(out / "sweep_psnr.csv")
    s.pivot_table(index=["family"], columns="method", values="coverage_90").to_csv(out / "sweep_cov90.csv")
    p = pd.read_csv(FG / "planning_u/summary.csv")
    p.pivot_table(index=["strategy", "budget"], columns="model", values="PSNR").to_csv(out / "planning_psnr.csv")
    p.pivot_table(index=["strategy", "budget"], columns="model", values="coverage_90").to_csv(out / "planning_cov90.csv")
    r = pd.read_csv(FG / "rolling_u/summary.csv")
    r.groupby(["method", "damage"]).PSNR.mean().unstack().to_csv(out / "rolling_psnr.csv")
    r.groupby(["method", "damage"]).coverage_90.mean().unstack().to_csv(out / "rolling_cov90.csv")
    for src in ("sweep_u/gap_sweep.png", "sweep_u/gap_sweep_lines.png", "planning_u/scan_planning.png",
                "rolling_u/rolling.png", "rolling_u/rolling_bars.png"):
        shutil.copy2(FG / src, out / ("figU_" + src.replace("/", "_")))
    print(T.round(3).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
