"""Evaluate the mask-conditional causal model at native resolution with the official evaluate.py.

Context modes (how the previous frames t-1..t-n are supplied):
  none       no temporal context (pure single-frame / 2D inpainting)
  scarred    previous frames as acquired: scarred with the same recipe (holes unmeasured)
  recursive  REALISTIC DEPLOYMENT: previous frames are the model's own earlier reconstructions;
             trajectory k of frame t uses trajectory k of frames t-1.. (ancestral / particle-style),
             so upstream uncertainty propagates into the std map
  oracle     clean previous frames (upper bound only; not achievable when every frame is damaged)

Outputs in --out-dir:
  test_scarred/ (scar.py output + manifest), reconstructions/ (K-mean, float32),
  samples/ (single posterior draw, float32), uncertainties/ (K-std, float32), sample_draws/,
  evaluation.csv / evaluation_sample.csv, summary_by_recipe.csv, summary_by_subtype.csv, eval_config.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch

from config import DEFAULT_SPLITS_PATH, STARTER_KIT_DIR, add_repo_paths
from cond_data import causal_context_index, load_gray, sequence_positions
from cond_infer import CtxSlot, InferItem, run_items, to_native_layout
from cond_model import load_cond_model
from data_utils import _read_header_subtype

add_repo_paths()

ALL_RECIPES = ["afm_scan", "undersampled_2x", "undersampled_4x", "aborted_scan", "detector_dust",
               "torn", "stem_mixed", "everything", "structured_lines", "pixel_dropouts"]
METRICS = ["missing_fraction", "PSNR", "SSIM", "Pearson", "NRMSE", "MAE", "gradient_Pearson",
           "distribution_distance", "spectrum_error", "uncertainty_vs_error_Pearson", "coverage_90"]


def official_eval(manifest: Path, recon_dir: Path, unc_dir: Path, out_csv: Path) -> pd.DataFrame:
    import subprocess

    cmd = [sys.executable, str(STARTER_KIT_DIR / "evaluate.py"), "--manifest", str(manifest),
           "--recon", str(recon_dir), "--uncertainty", str(unc_dir), "--out", str(out_csv)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    (out_csv.with_suffix(".txt")).write_text(proc.stdout + proc.stderr)
    print(proc.stdout)
    return pd.read_csv(out_csv)


def summarize(df: pd.DataFrame, manifest_rows: list, out_dir: Path, tag: str) -> None:
    src = {Path(r["output"]).stem: r["source"] for r in manifest_rows}
    df = df.copy()
    df["subtype"] = [_read_header_subtype(Path(src.get(n, ""))) if n in src else "?" for n in df["image"]]
    cols = [c for c in METRICS if c in df.columns]
    by_r = df.groupby("label")[cols].mean()
    by_r.loc["OVERALL"] = df[cols].mean()
    by_r.insert(0, "n", list(df.groupby("label").size()) + [len(df)])
    by_r.to_csv(out_dir / f"summary_by_recipe{tag}.csv")
    by_s = df.groupby("subtype")[cols].mean()
    by_s.insert(0, "n", df.groupby("subtype").size())
    by_s.to_csv(out_dir / f"summary_by_subtype{tag}.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(f"\n=== per-recipe ({tag or 'mean'}) ===\n{by_r.round(4).to_string()}")
        print(f"\n=== per-subtype ({tag or 'mean'}) ===\n{by_s.round(4).to_string()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits", default=str(DEFAULT_SPLITS_PATH))
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--context-mode", choices=["none", "scarred", "recursive", "oracle"], default="recursive")
    ap.add_argument("--scar-mode", choices=["each", "random"], default="each")
    ap.add_argument("--recipes", default=",".join(ALL_RECIPES))
    ap.add_argument("--variants", type=int, default=1)
    ap.add_argument("--scar-k", default="1-3")
    ap.add_argument("--min-coverage", type=float, default=0.05)
    ap.add_argument("--max-coverage", type=float, default=0.50)
    ap.add_argument("--scar-pool", default="")
    ap.add_argument("--scar-seed", type=int, default=2026)
    ap.add_argument("--num-samples", type=int, default=16)
    ap.add_argument("--ode-steps", type=int, default=32)
    ap.add_argument("--solver", choices=["euler", "heun"], default="euler")
    ap.add_argument("--mc-dropout", action="store_true", help="Keep dropout active at inference (epistemic spread)")
    ap.add_argument("--max-infer-batch", type=int, default=256)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    ap.add_argument("--use-raw-weights", action="store_true")
    ap.add_argument("--max-test-images", type=int, default=None)
    ap.add_argument("--save-draws", type=int, default=4, help="Store this many draws for the first images per recipe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--norm-quantiles", default=None,
                    help="Override normalisation: 'a,b' quantiles or '' for min/max (default: from checkpoint config)")
    ap.add_argument("--skip-inference", action="store_true")
    a = ap.parse_args()

    import scar
    import evaluate as ev
    from evaluate_and_visualize import run_test_scarring, stage_test_images

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "eval_config.json", "w"), indent=2)
    paths = json.load(open(a.splits))["splits"][a.split]
    if a.max_test_images:
        paths = paths[: a.max_test_images]
    clean_dir, scar_dir = out / "test_clean", out / "test_scarred"
    rec_dir, smp_dir, unc_dir, drw_dir = (out / d for d in ("reconstructions", "samples", "uncertainties", "sample_draws"))

    if not a.skip_inference:
        stage_test_images(paths, clean_dir)
        manifest = run_test_scarring(clean_dir, scar_dir, [r for r in a.recipes.split(",") if r], a.variants,
                                     a.scar_seed, a.scar_mode, a.scar_k, a.min_coverage, a.max_coverage, a.scar_pool)
    manifest = scar_dir / "manifest.csv"
    rows = pd.read_csv(manifest, dtype=str).fillna("").to_dict("records")

    if not a.skip_inference:
        for d in (rec_dir, smp_dir, unc_dir, drw_dir):
            d.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, cfg, ck = load_cond_model(a.checkpoint, device, use_ema=not a.use_raw_weights)
        n_ctx = int(cfg.get("n_ctx", 2))
        # models trained before the tri-state context code used 0 for every unmeasured pixel
        est_code = 0.5 if cfg.get("ctx_meas_encoding") == "tri" else 0.0
        norm_q = cfg.get("norm_q") or None
        if a.norm_quantiles is not None:  # override (e.g. to test robust normalisation on old checkpoints)
            norm_q = tuple(float(v) for v in a.norm_quantiles.split(",")) if a.norm_quantiles else None
        print(f"normalisation: {'min/max' if norm_q is None else f'quantiles {norm_q}'}", flush=True)
        if a.compile:
            model = torch.compile(model)
        print(f"Loaded {a.checkpoint} (step {ck.get('global_step')}), n_ctx={n_ctx}, mode={a.context_mode}, "
              f"K={a.num_samples}, steps={a.ode_steps}, solver={a.solver}, mc_dropout={a.mc_dropout}", flush=True)

        # Resolve every scarred row: source frame, sequence position, scar group (label, variant).
        def src_of(r):
            p = Path(r["source"])
            return (p if p.is_absolute() else (Path.cwd() / p)).resolve()

        all_src = [Path(p).resolve() for p in paths]
        clean_by_name = {p.name: p for p in all_src}
        pos = sequence_positions(all_src)
        ctx_idx = causal_context_index(all_src, n_ctx)
        recs = []
        for r in rows:
            sp = clean_by_name.get(src_of(r).name, src_of(r))
            miss = ev.load_mask(scar_dir / r["mask"], load_gray(sp).shape)
            recs.append(dict(row=r, src=sp, group=(r.get("label", ""), r.get("variant", "0")),
                             key=Path(r["output"]).stem, miss=miss, pos=pos.get(sp, (-1, 0))[1]))
        by_src_group = {(x["src"], x["group"]): x for x in recs}

        cache_gray = {}

        def gray(p):
            if p not in cache_gray:
                cache_gray[p] = load_gray(p)
            return cache_gray[p]

        def scarred_gray(x):
            return load_gray(scar_dir / x["row"]["output"])

        samples_store = {}  # (src, group) -> (K, H, W) native samples, for recursive mode

        def make_item(x):
            y = np.where(x["miss"], 0.0, scarred_gray(x)).astype(np.float32)
            ctx = []
            for q in ctx_idx.get(x["src"], [None] * n_ctx):
                if q is None or a.context_mode == "none":
                    ctx.append(None)
                elif a.context_mode == "oracle":
                    g = gray(q)
                    ctx.append(CtxSlot(g, np.ones(g.shape, bool), filled=True))
                else:
                    prev = by_src_group.get((q, x["group"]))
                    if prev is None:
                        ctx.append(None)
                    elif a.context_mode == "scarred":
                        ctx.append(CtxSlot(np.where(prev["miss"], 0.0, scarred_gray(prev)).astype(np.float32),
                                           ~prev["miss"], filled=False))
                    else:  # recursive
                        s = samples_store.get((q, x["group"]))
                        ctx.append(None if s is None else CtxSlot(s, ~prev["miss"], filled=True))
            return InferItem((x["src"], x["group"]), y, x["miss"], ctx)

        t0 = time.time()
        results = {}
        if a.context_mode == "recursive":
            max_pos = max(x["pos"] for x in recs)
            for p in range(max_pos + 1):
                todo = [x for x in recs if x["pos"] == p]
                if not todo:
                    continue
                res = run_items(model, [make_item(x) for x in todo], n_ctx, a.num_samples, device,
                                ode_steps=a.ode_steps, solver=a.solver, max_batch=a.max_infer_batch,
                                seed=a.seed * 100003 + p, mc_dropout=a.mc_dropout, use_amp=a.amp, est_code=est_code, norm_q=norm_q)
                results.update(res)
                samples_store.update(res)
                # keep only the history window that future frames can still reference
                for k in [k for k, v in samples_store.items() if by_src_group[k]["pos"] < p - n_ctx + 1]:
                    del samples_store[k]
                print(f"  position {p}/{max_pos}: {len(todo)} frames | {time.time() - t0:.1f}s", flush=True)
        else:
            chunk = max(1, (a.max_infer_batch // a.num_samples) * 8)
            for c0 in range(0, len(recs), chunk):
                part = recs[c0:c0 + chunk]
                results.update(run_items(model, [make_item(x) for x in part], n_ctx, a.num_samples, device,
                                         ode_steps=a.ode_steps, solver=a.solver, max_batch=a.max_infer_batch,
                                         seed=a.seed * 100003 + c0, mc_dropout=a.mc_dropout, use_amp=a.amp, est_code=est_code, norm_q=norm_q))
                print(f"  [{min(c0 + chunk, len(recs))}/{len(recs)}] {time.time() - t0:.1f}s", flush=True)
        dt = time.time() - t0
        print(f"Inference: {len(recs)} images in {dt:.1f}s ({len(recs) / max(dt, 1e-6):.2f} img/s)", flush=True)

        saved = {}
        for x in recs:
            s = results[(x["src"], x["group"])]
            like = scar.read_image(x["src"])
            mean, std = s.mean(0), s.std(0, ddof=1 if s.shape[0] > 1 else 0).astype(np.float32)
            std[~x["miss"]] = 0.0
            tifffile.imwrite(rec_dir / f"{x['key']}.tif", to_native_layout(mean, like))
            tifffile.imwrite(smp_dir / f"{x['key']}.tif", to_native_layout(s[0], like))
            tifffile.imwrite(unc_dir / f"{x['key']}.tif", std)
            lab = x["group"][0]
            if saved.get(lab, 0) < a.save_draws:
                np.save(drw_dir / f"{x['key']}.npy", s[: min(4, s.shape[0])].astype(np.float32))
                saved[lab] = saved.get(lab, 0) + 1

    df = official_eval(manifest, rec_dir, unc_dir, out / "evaluation.csv")
    summarize(df, rows, out, "")
    dfs = official_eval(manifest, smp_dir, unc_dir, out / "evaluation_sample.csv")
    summarize(dfs, rows, out, "_sample")


if __name__ == "__main__":
    main()
