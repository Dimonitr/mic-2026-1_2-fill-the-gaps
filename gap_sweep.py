"""Degradation sweep: how much of an image can be missing, per artefact family, and still be recovered?

For every held-out test frame, every artefact family and every target missing fraction, a scar.py
mask is generated (one scalar knob per family is tuned per frame to hit the target fraction), then
reconstructed by:
  single     the conditional model with no temporal context (single-frame / 2D use)
  recursive  the conditional model conditioned on its own reconstructions of frames t-1, t-2
             (every frame in a sequence is damaged with the same family / fraction)
  oracle     the conditional model conditioned on the clean (undamaged) frames t-1, t-2 (upper bound)
  biharmonic skimage.restoration.inpaint_biharmonic (classical interpolation baseline, CPU)

Metrics are computed with the official starter-kit `evaluate.compute_metrics` (missing pixels).
Results are appended to <out>/results.csv per (method, family, fraction) block; rerunning with the
same --out resumes. Example arrays for a few frames are stored in <out>/examples/ for figures.

    python -u gap_sweep.py --checkpoint runs/cond_causal_c2_v3/checkpoints/best_val_psnr.pt \
        --out runs/cond_causal_c2_v3/gap_sweep --workers 24
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import DEFAULT_SPLITS_PATH, add_repo_paths
from cond_data import causal_context_index, load_gray, sequence_positions
from cond_infer import CtxSlot, InferItem, run_items

add_repo_paths()

FAMILIES = ["regular_rows", "random_rows", "pixel_runs", "holes", "dust"]
METRIC_KEYS = ["missing_fraction", "PSNR", "SSIM", "Pearson", "NRMSE", "gradient_Pearson",
               "distribution_distance", "spectrum_error", "uncertainty_vs_error_Pearson", "coverage_90"]


# ----------------------------------------------------------------------------
# masks at a target missing fraction
# ----------------------------------------------------------------------------

def _tuned(shape, target, seed, build, lo, hi, iters=22, log=True):
    """Bisect a scalar knob (monotone in expectation) so that coverage ~= target; fixed rng per call."""
    import scar

    best, best_err = None, 1e9
    a, b = lo, hi
    for _ in range(iters):
        k = float(np.sqrt(a * b)) if log else 0.5 * (a + b)
        m = scar.make_mask(shape, build(k), seed=seed)
        cov = float(m.mean())
        if abs(cov - target) < best_err:
            best, best_err = m, abs(cov - target)
        if best_err < 0.005:
            break
        if cov < target:
            a = k
        else:
            b = k
    return best


def make_family_mask(family: str, shape, target: float, seed: int) -> np.ndarray:
    import scar

    if family == "regular_rows":
        # Offset uniform over the whole interval, so every row is equally likely to be missing. This matters:
        # row 0 of the .gwy TIFF exports is an artefact (differs from row 1 by ~19 % of the range vs ~1 % between
        # interior rows) and the PNGs carry a marker pixel at (0, 0); a fixed offset would always (or never) drop it.
        if target <= 0.5:
            iv = max(2, int(round(1 / target)))
            spec = [("regular_rows", {"interval": iv, "offset": seed % iv})]
        else:
            iv = max(2, int(round(1 / (1 - target))))
            spec = [("regular_rows", {"interval": iv, "keep_every": True, "offset": seed % iv})]
        return scar.make_mask(shape, spec, seed=seed)
    if family == "random_rows":
        return scar.make_mask(shape, [("random_rows", {"fraction": target})], seed=seed)
    if family == "pixel_runs":
        def build(g):  # mean gap length g between 8-14 px runs on every scan line
            g = max(1.0, g)
            return [("pixel_runs", {"fraction_lines": 1.0, "length_range": (8, 14), "direction": "horizontal",
                                    "gap_range": (max(1, int(round(0.7 * g))), max(1, int(round(1.3 * g))))})]
        # coverage decreases with g -> bisect on 1/g
        return _tuned(shape, target, seed, lambda k: build(1.0 / k), 1.0 / 400, 1.0, log=True)
    if family == "holes":
        return _tuned(shape, target, seed,
                      lambda k: [("lakes", {"n_lakes": 8, "size_range": (max(1, int(10 * k)), max(2, int(220 * k))),
                                            "roughness": 0.5})], 0.02, 20.0)
    if family == "dust":
        return _tuned(shape, target, seed,
                      lambda k: [("blobs", {"n_blobs": max(1, int(round(k))), "size_range": (1, 24)})], 1.0, 60000.0)
    raise ValueError(family)


def _mask_job(args):
    family, shape, frac, seed = args
    return make_family_mask(family, shape, frac, seed)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def _metrics(gt, recon, miss, std=None):
    import evaluate as ev
    m = ev.compute_metrics(gt, recon, miss, std)
    return {k: m.get(k, np.nan) for k in METRIC_KEYS}


def _biharm_job(args):
    import evaluate as ev  # noqa: F401  (ensures starter kit importable in worker)
    from baselines import _biharmonic
    key, gt, miss = args
    y = np.where(miss, 0.0, gt).astype(np.float32)
    rec = _biharmonic(y, miss)
    return key, _metrics(gt, rec, miss), rec


def _done_blocks(csv_path: Path):
    if not csv_path.exists():
        return set()
    d = pd.read_csv(csv_path)
    return set(zip(d.method, d.family, d.target_frac.round(4)))


def _append(csv_path: Path, rows):
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default=str(DEFAULT_SPLITS_PATH))
    ap.add_argument("--split", default="test")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--fracs", default="0.1,0.25,0.5,0.75,0.875")
    ap.add_argument("--methods", default="single,recursive,biharmonic")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--num-samples", type=int, default=16)
    ap.add_argument("--ode-steps", type=int, default=32)
    ap.add_argument("--max-infer-batch", type=int, default=512)
    ap.add_argument("--workers", type=int, default=16, help="CPU processes for masks and biharmonic")
    ap.add_argument("--n-examples", type=int, default=4, help="Frames (one per subtype first) saved for figures")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    a = ap.parse_args()

    out = Path(a.out)
    (out / "examples").mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "sweep_config.json", "w"), indent=2)
    csv_path = out / "results.csv"
    done = _done_blocks(csv_path)

    from data_utils import _read_header_subtype
    paths = [Path(p).resolve() for p in json.load(open(a.splits))["splits"][a.split]]
    if a.max_images:
        paths = paths[: a.max_images]
    gts = {p: load_gray(p) for p in paths}
    sub = {p: _read_header_subtype(p) for p in paths}
    # example frames: first frame of each subtype that has history (position >= 2), then fill up
    pos = sequence_positions(paths)
    ex = []
    for s in sorted(set(sub.values())):
        cand = [p for p in paths if sub[p] == s and pos[p][1] >= 2] or [p for p in paths if sub[p] == s]
        ex.append(cand[0])
    ex = (ex + [p for p in paths if p not in ex])[: a.n_examples]
    json.dump([str(p) for p in ex], open(out / "examples" / "frames.json", "w"), indent=2)

    families = [f for f in a.families.split(",") if f]
    fracs = [float(f) for f in a.fracs.split(",") if f]
    methods = [m for m in a.methods.split(",") if m]
    groups = [(f, fr) for f in families for fr in fracs]

    t0 = time.time()
    jobs = [(f, gts[p].shape, fr, (a.seed * 1_000_003 + zlib.crc32(f"{p.name}|{f}|{fr}".encode())) % (2 ** 31))
            for (f, fr) in groups for p in paths]
    with Pool(a.workers) as pool:
        mlist = pool.map(_mask_job, jobs, chunksize=4)
    masks = {}
    i = 0
    for g in groups:
        for p in paths:
            masks[(g, p)] = mlist[i]
            i += 1
    print(f"masks ready in {time.time() - t0:.1f}s ({len(mlist)} masks)", flush=True)
    covs = pd.DataFrame([(g[0], g[1], float(m.mean())) for (g, _), m in masks.items()], columns=["family", "target", "cov"])
    print(covs.groupby(["family", "target"])["cov"].agg(["mean", "min", "max"]).round(3).to_string(), flush=True)

    def save_example(method, g, p, mean, std, sample):
        arrs = dict(gt=gts[p], miss=masks[(g, p)], mean=mean.astype(np.float32))
        if std is not None:
            arrs["std"] = std.astype(np.float32)
        if sample is not None:
            arrs["sample"] = sample.astype(np.float32)
        np.savez_compressed(out / "examples" / f"{method}__{g[0]}__{g[1]}__{p.stem}.npz", **arrs)

    def rows_for(method, g, p, met):
        return dict(method=method, family=g[0], target_frac=g[1], image=p.name, subtype=sub[p], **met)

    # ---------------- classical baseline ----------------
    if "biharmonic" in methods:
        todo = [g for g in groups if ("biharmonic", g[0], round(g[1], 4)) not in done]
        if todo:
            t1 = time.time()
            bj = [((g, p), gts[p], masks[(g, p)]) for g in todo for p in paths]
            res = {}
            with Pool(a.workers) as pool:
                for key, met, rec in pool.imap_unordered(_biharm_job, bj, chunksize=2):
                    res[key] = met
                    g, p = key
                    if p in ex:
                        save_example("biharmonic", g, p, rec, None, None)
            for g in todo:
                _append(csv_path, [rows_for("biharmonic", g, p, res[(g, p)]) for p in paths])
            print(f"biharmonic done in {time.time() - t1:.1f}s", flush=True)

    # ---------------- model ----------------
    mods = [m for m in methods if m in ("single", "recursive", "oracle")]
    if not mods:
        return
    from cond_model import load_cond_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, ck = load_cond_model(a.checkpoint, device)
    del ck
    n_ctx = int(cfg.get("n_ctx", 2))
    est_code = 0.5 if cfg.get("ctx_meas_encoding") == "tri" else 0.0
    norm_q = cfg.get("norm_q") or None
    kw = dict(ode_steps=a.ode_steps, max_batch=a.max_infer_batch, use_amp=a.amp, est_code=est_code, norm_q=norm_q)
    ctx_idx = causal_context_index(paths, n_ctx)
    print(f"model step {cfg.get('steps')} n_ctx={n_ctx} norm_q={norm_q} K={a.num_samples} steps={a.ode_steps}", flush=True)

    def item(g, p, ctx):
        miss = masks[(g, p)]
        return InferItem((g, p), np.where(miss, 0.0, gts[p]).astype(np.float32), miss, ctx)

    def score(method, res, todo_groups):
        rows = {g: [] for g in todo_groups}
        for (g, p), s in res.items():
            mean, std = s.mean(0), s.std(0, ddof=1)
            std[~masks[(g, p)]] = 0.0
            rows[g].append(rows_for(method, g, p, _metrics(gts[p], mean, masks[(g, p)], std)))
            if p in ex:
                save_example(method, g, p, mean, std, s[0])
        return rows

    if "single" in mods:
        todo = [g for g in groups if ("single", g[0], round(g[1], 4)) not in done]
        for g in todo:
            t1 = time.time()
            res = run_items(model, [item(g, p, []) for p in paths], n_ctx, a.num_samples, device,
                            seed=zlib.crc32(f"single{g}".encode()), **kw)
            _append(csv_path, score("single", res, [g])[g])
            print(f"single {g}: {time.time() - t1:.1f}s", flush=True)

    if "oracle" in mods:
        if n_ctx == 0:
            raise SystemExit("oracle needs a model with context frames (n_ctx > 0)")
        ones = {}
        for g in [g for g in groups if ("oracle", g[0], round(g[1], 4)) not in done]:
            t1 = time.time()
            its = []
            for p in paths:
                ctx = []
                for q in ctx_idx[p]:
                    if q is None or q not in gts or gts[q].shape != gts[p].shape:
                        ctx.append(None)
                        continue
                    if gts[q].shape not in ones:
                        ones[gts[q].shape] = np.ones(gts[q].shape, bool)
                    ctx.append(CtxSlot(gts[q], ones[gts[q].shape], filled=False))
                its.append(item(g, p, ctx))
            res = run_items(model, its, n_ctx, a.num_samples, device, seed=zlib.crc32(f"oracle{g}".encode()), **kw)
            _append(csv_path, score("oracle", res, [g])[g])
            print(f"oracle {g}: {time.time() - t1:.1f}s", flush=True)

    if "recursive" in mods:
        todo = [g for g in groups if ("recursive", g[0], round(g[1], 4)) not in done]
        if todo:
            t1 = time.time()
            positions = {p: pos[p][1] for p in paths}
            store = {}
            all_rows = {g: [] for g in todo}
            for step in range(max(positions.values()) + 1):
                frames = [p for p in paths if positions[p] == step]
                its = []
                for g in todo:
                    for p in frames:
                        ctx = []
                        for q in ctx_idx[p]:
                            s = store.get((g, q)) if q is not None else None
                            ctx.append(None if s is None else CtxSlot(s, ~masks[(g, q)], filled=True))
                        its.append(item(g, p, ctx))
                res = run_items(model, its, n_ctx, a.num_samples, device, seed=a.seed * 101 + step, **kw)
                store.update(res)
                for k in [k for k in store if positions[k[1]] < step - n_ctx + 1]:
                    del store[k]
                for g, r in score("recursive", res, todo).items():
                    all_rows[g].extend(r)
                print(f"recursive position {step}: {len(its)} items, {time.time() - t1:.1f}s", flush=True)
            for g in todo:
                _append(csv_path, all_rows[g])
    print(f"sweep finished in {(time.time() - t0) / 60:.1f} min -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
