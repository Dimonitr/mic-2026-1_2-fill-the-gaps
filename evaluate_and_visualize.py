"""End-to-end test scarring, probabilistic Restora-Flow inference, evaluate.py scoring, and visualization."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
import torch
from scipy.special import erf

from config import (
    DEFAULT_SPLITS_PATH,
    DEFAULT_TEST_RECIPES,
    STARTER_KIT_DIR,
    add_repo_paths,
    resolve_gpu_batch_config,
    resolve_speed_config,
)
from data_utils import (
    build_25d_inference_tensors,
    build_neighbor_lookup,
    map_samples_to_native,
    normalize_to_model,
    to_grayscale_float,
)
from model import EMA, RestoraFlowSampler, build_model_from_config

add_repo_paths()


def load_trained_model(checkpoint_path: Path, device: torch.device, use_ema: bool = True):
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt.get("config", {})
    model = build_model_from_config(cfg, device)
    if use_ema and "ema" in ckpt:
        ema = EMA(model, decay=float(cfg.get("ema_decay", 0.999)))
        ema.load_state_dict(ckpt["ema"], device)
        ema.copy_to(model)
        print(f"Loaded EMA weights from {checkpoint_path} (epoch {ckpt.get('epoch', '?')})")
    else:
        model.load_state_dict(ckpt["model"])
        print(f"Loaded raw model weights from {checkpoint_path} (epoch {ckpt.get('epoch', '?')})")
    model.eval()
    return model, cfg


def stage_test_images(test_paths: List[str], clean_dir: Path) -> None:
    if clean_dir.exists():
        shutil.rmtree(clean_dir)
    clean_dir.mkdir(parents=True, exist_ok=True)
    for p_str in test_paths:
        src = Path(p_str).resolve()
        dst = clean_dir / src.name
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def run_test_scarring(
    clean_dir: Path,
    scarred_dir: Path,
    recipes: List[str],
    variants: int,
    seed: int,
    scar_mode: str = "each",
    scar_k: str = "1-3",
    min_coverage: float = 0.05,
    max_coverage: float = 0.50,
    scar_pool: str = "",
) -> Path:
    if scarred_dir.exists():
        shutil.rmtree(scarred_dir)
    cmd = [
        sys.executable,
        str(STARTER_KIT_DIR / "scar.py"),
        str(clean_dir),
        str(scarred_dir),
        "--mode",
        scar_mode,
        "--variants",
        str(variants),
        "--seed",
        str(seed),
    ]
    if scar_mode == "each":
        for r in recipes:
            cmd.extend(["--recipe", r.strip()])
    elif scar_mode == "random":
        cmd.extend([
            "--k", str(scar_k),
            "--min-coverage", str(min_coverage),
            "--max-coverage", str(max_coverage),
        ])
        if scar_pool.strip():
            cmd.extend(["--pool", scar_pool.strip()])
    else:
        raise ValueError(f"Unsupported scar_mode: {scar_mode!r}")

    print("Running scar.py:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    manifest = scarred_dir / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"Expected manifest not created: {manifest}")
    return manifest


def _resolve_gt_path(row: dict, manifest_base: Path, clean_dir: Path) -> Path:
    src = Path(row["source"])
    if src.exists():
        return src
    cand = clean_dir / src.name
    if cand.exists():
        return cand
    cand2 = manifest_base / src.name
    if cand2.exists():
        return cand2
    raise FileNotFoundError(f"Cannot locate ground truth image: {row['source']}")


def run_probabilistic_inference(
    model: torch.nn.Module,
    cfg: dict,
    manifest_path: Path,
    clean_dir: Path,
    test_paths: List[str],
    recon_dir: Path,
    unc_dir: Path,
    draws_dir: Path,
    device: torch.device,
    num_samples: int,
    ode_steps: int,
    correction_steps: int,
    max_infer_batch: int,
    base_seed: int,
    neighbor_mode: str = "clean",
    use_amp: bool = True,
    amp_dtype: Optional[torch.dtype] = None,
    channels_last: bool = True,
) -> None:
    import evaluate as eval_kit
    import scar as scar_kit

    recon_dir.mkdir(parents=True, exist_ok=True)
    unc_dir.mkdir(parents=True, exist_ok=True)
    draws_dir.mkdir(parents=True, exist_ok=True)

    image_size = int(cfg.get("image_size", 256))
    clip_x1 = float(cfg.get("clip_x1", 1.5))
    stack_depth = int(cfg.get("stack_depth", cfg.get("in_channels", 1)))
    stack_mode = str(cfg.get("stack_mode", "centered"))
    manifest_base = manifest_path.parent

    neighbor_lookup = build_neighbor_lookup(test_paths, stack_depth, stack_mode)
    neighbor_by_name = {p.name: v for p, v in neighbor_lookup.items()}

    with open(manifest_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    manifest_by_key = {
        (Path(r["source"]).name, r.get("label", ""), r.get("variant", "0")): r
        for r in rows
    }

    images_per_chunk = max(1, int(max_infer_batch) // max(1, int(num_samples)))
    saved_draws_per_recipe: Dict[str, int] = {}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()

    print(
        f"Running Restora-Flow inference on {len(rows)} scarred images "
        f"(stack_depth={stack_depth} [{stack_mode}], neighbor_mode={neighbor_mode}, "
        f"K={num_samples}, ode_steps={ode_steps}, C={correction_steps}, "
        f"chunk_imgs={images_per_chunk}, max_infer_bs={max_infer_batch}, amp={use_amp})..."
    )

    processed = 0
    for chunk_start in range(0, len(rows), images_per_chunk):
        chunk_rows = rows[chunk_start : chunk_start + images_per_chunk]
        x_obs_list = []
        keep_mask_list = []
        chunk_meta = []
        target_ch_val = 0

        for local_idx, row in enumerate(chunk_rows):
            idx = chunk_start + local_idx
            out_name = row["output"]
            stem = Path(out_name).stem
            label = row.get("label", "unknown")
            variant = row.get("variant", "0")

            scarred_path = manifest_base / out_name
            mask_path = manifest_base / row["mask"]
            gt_path = _resolve_gt_path(row, manifest_base, clean_dir)

            scarred_orig = scar_kit.read_image(scarred_path)
            gt_orig = scar_kit.read_image(gt_path)
            damaged_mask = eval_kit.load_mask(mask_path, to_grayscale_float(gt_orig).shape)

            gray_scarred = to_grayscale_float(scarred_orig)
            norm_scarred, lo, hi = normalize_to_model(gray_scarred, damaged_mask=damaged_mask)

            stack_entry = neighbor_lookup.get(gt_path.resolve()) or neighbor_by_name.get(gt_path.name)
            if stack_entry is None:
                stack_paths = [gt_path] * stack_depth
                target_ch_val = (stack_depth // 2) if stack_mode == "centered" else (stack_depth - 1)
            else:
                stack_paths, target_ch_val = stack_entry

            norm_frames, damaged_masks = [], []
            for c_idx, nb_path in enumerate(stack_paths):
                if c_idx == target_ch_val:
                    norm_frames.append(norm_scarred)
                    damaged_masks.append(damaged_mask)
                elif Path(nb_path).resolve() == gt_path.resolve():
                    # Sequence boundary: build_stack_indices clamped this neighbour onto the
                    # target frame itself. Never feed the (clean) target as context; mark the
                    # channel fully unknown so the generative prior marginalises over it.
                    norm_frames.append(np.zeros_like(norm_scarred))
                    damaged_masks.append(np.ones(damaged_mask.shape, dtype=bool))
                elif neighbor_mode == "scarred":
                    nb_row = manifest_by_key.get((nb_path.name, label, variant))
                    if nb_row is not None:
                        nb_sc = to_grayscale_float(scar_kit.read_image(manifest_base / nb_row["output"]))
                        nb_mask = eval_kit.load_mask(manifest_base / nb_row["mask"], nb_sc.shape)
                        nb_norm, _, _ = normalize_to_model(nb_sc, damaged_mask=nb_mask)
                    else:
                        nb_gt = scar_kit.read_image(nb_path)
                        nb_gray = to_grayscale_float(nb_gt)
                        nb_rng = np.random.default_rng(base_seed + idx * 31 + c_idx)
                        nb_specs = scar_kit.random_specs(nb_rng, k=(1, 3))
                        nb_mask = scar_kit.make_mask(nb_gray.shape, nb_specs, seed=int(nb_rng.integers(2**31)))
                        nb_sc = to_grayscale_float(scar_kit.apply_scar(nb_gt, nb_mask, fill="black"))
                        nb_norm, _, _ = normalize_to_model(nb_sc, damaged_mask=nb_mask)
                    norm_frames.append(nb_norm)
                    damaged_masks.append(nb_mask)
                else:
                    nb_gray = to_grayscale_float(scar_kit.read_image(nb_path))
                    nb_norm, _, _ = normalize_to_model(nb_gray, damaged_mask=None)
                    norm_frames.append(nb_norm)
                    damaged_masks.append(np.zeros(nb_gray.shape, dtype=bool))

            x_obs, keep_mask = build_25d_inference_tensors(norm_frames, damaged_masks, image_size)
            x_obs_list.append(x_obs)
            keep_mask_list.append(keep_mask)
            chunk_meta.append((out_name, stem, label, gt_path, scarred_orig, damaged_mask, lo, hi))

        x_obs_batch = torch.cat(x_obs_list, dim=0).to(device)
        keep_mask_batch = torch.cat(keep_mask_list, dim=0).to(device)

        all_samples = RestoraFlowSampler.sample_inpaint_multi_image(
            model,
            x_obs_batch,
            keep_mask_batch,
            ode_steps=ode_steps,
            correction_steps=correction_steps,
            num_samples=num_samples,
            max_batch_size=max_infer_batch,
            seed=base_seed + chunk_start * 1000,
            clip_x1=clip_x1,
            target_ch=target_ch_val,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            channels_last=channels_last,
        ).numpy()

        for m_idx, (out_name, stem, label, gt_path, scarred_orig, damaged_mask, lo, hi) in enumerate(chunk_meta):
            recon_native, std_native, samples_native = map_samples_to_native(
                all_samples[m_idx], scarred_orig, damaged_mask, lo, hi
            )

            tmeta = scar_kit.read_tiff_meta(gt_path) if gt_path.suffix.lower() in (".tif", ".tiff") else {}
            scar_kit.write_image(recon_dir / out_name, recon_native, tiff_meta=tmeta, verify=True)
            tifffile.imwrite(unc_dir / f"{stem}.tif", std_native.astype(np.float32))

            if saved_draws_per_recipe.get(label, 0) < 4:
                np.save(draws_dir / f"{stem}.npy", samples_native[:4].astype(np.float32))
                saved_draws_per_recipe[label] = saved_draws_per_recipe.get(label, 0) + 1
            else:
                np.save(draws_dir / f"{stem}__s0.npy", samples_native[:1].astype(np.float32))

            processed += 1
            if processed % 20 == 0 or processed == len(rows):
                print(f"  [{processed}/{len(rows)}] {out_name}", flush=True)

    elapsed = time.time() - t_start
    rate = len(rows) / max(elapsed, 1e-6)
    vram_msg = (
        f" | peak_VRAM={torch.cuda.max_memory_allocated(device) / (1024 ** 3):.2f}GB"
        if device.type == "cuda"
        else ""
    )
    print(f"Inference finished in {elapsed:.1f}s ({rate:.2f} img/s){vram_msg}", flush=True)


def run_official_evaluation(
    manifest_path: Path,
    recon_dir: Path,
    unc_dir: Path,
    out_csv: Path,
    summary_txt: Path,
    by_recipe_csv: Path,
) -> pd.DataFrame:
    cmd = [
        sys.executable,
        str(STARTER_KIT_DIR / "evaluate.py"),
        "--manifest",
        str(manifest_path),
        "--recon",
        str(recon_dir),
        "--uncertainty",
        str(unc_dir),
        "--out",
        str(out_csv),
    ]
    print("Running official evaluate.py:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    summary_txt.write_text(proc.stdout + ("\n" + proc.stderr if proc.stderr else ""), encoding="utf-8")

    df = pd.read_csv(out_csv)
    if "label" in df.columns:
        metric_cols = [
            c
            for c in [
                "missing_fraction",
                "MSE",
                "MAE",
                "NRMSE",
                "PSNR",
                "SSIM",
                "Pearson",
                "gradient_Pearson",
                "distribution_distance",
                "spectrum_error",
                "uncertainty_vs_error_Pearson",
                "coverage_90",
            ]
            if c in df.columns
        ]
        grouped = df.groupby("label")[metric_cols].agg(["mean", "std"])
        grouped.columns = [f"{a}_{b}" for a, b in grouped.columns]
        grouped.insert(0, "count", df.groupby("label").size())
        grouped.to_csv(by_recipe_csv)
        print("\nPer-recipe mean metrics:")
        print(df.groupby("label")[metric_cols].mean().round(4).to_string())
    return df


def plot_training_curves(history_csv: Optional[Path], out_path: Path) -> None:
    if history_csv is None or not history_csv.exists():
        return
    df = pd.read_csv(history_csv)
    if df.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(df["epoch"], df["train_fm_loss"], label="Train FM Loss", alpha=0.8)
    val_df = df.dropna(subset=["val_fm_loss"])
    if not val_df.empty:
        axes[0].plot(val_df["epoch"], val_df["val_fm_loss"], "o-", label="Val FM Loss (EMA)", markersize=3)
    axes[0].set_title("Flow Matching Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Velocity Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    inp_df = df.dropna(subset=["val_inpaint_PSNR"])
    if not inp_df.empty:
        axes[1].plot(inp_df["epoch"], inp_df["val_inpaint_PSNR"], "o-", color="tab:blue", label="Val PSNR (dB)")
        axes[1].set_title("Validation Inpainting PSNR")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("PSNR (dB)")
        axes[1].grid(alpha=0.3)

        ax2 = axes[1].twinx()
        ax2.plot(inp_df["epoch"], inp_df["val_inpaint_SSIM"], "s--", color="tab:orange", label="Val SSIM")
        ax2.set_ylabel("SSIM", color="tab:orange")

        axes[2].plot(
            inp_df["epoch"],
            inp_df["val_inpaint_uncertainty_vs_error_Pearson"],
            "o-",
            color="tab:green",
            label="Unc vs Err Pearson",
        )
        axes[2].plot(
            inp_df["epoch"],
            inp_df["val_inpaint_coverage_90"],
            "s--",
            color="tab:purple",
            label="Coverage 90% (ideal=0.90)",
        )
        axes[2].axhline(0.90, color="gray", linestyle=":", linewidth=1)
        axes[2].set_title("Validation Uncertainty Calibration")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylim(-0.05, 1.05)
        axes[2].grid(alpha=0.3)
        axes[2].legend(fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "No inpaint val points", ha="center", va="center")
        axes[2].text(0.5, 0.5, "No uncertainty val points", ha="center", va="center")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


@torch.no_grad()
def plot_unconditional_samples(
    model: torch.nn.Module,
    image_size: int,
    device: torch.device,
    ode_steps: int,
    out_path: Path,
    stack_depth: int = 1,
    stack_mode: str = "centered",
    use_amp: bool = True,
    amp_dtype: Optional[torch.dtype] = None,
    channels_last: bool = True,
    seed: int = 777,
) -> None:
    samples = RestoraFlowSampler.sample_unconditional(
        model,
        n_samples=16,
        image_size=image_size,
        device=device,
        ode_steps=ode_steps,
        seed=seed,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        channels_last=channels_last,
    ).cpu().numpy()
    target_ch = (stack_depth // 2) if stack_mode == "centered" else (stack_depth - 1)
    target_ch = min(max(0, target_ch), samples.shape[1] - 1)

    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for ax, img in zip(axes.ravel(), samples[:, target_ch]):
        ax.imshow((img + 1.0) * 0.5, cmap="gray", vmin=0.0, vmax=1.0)
        ax.axis("off")
    fig.suptitle(f"Unconditional Generated Microscopy Prior (ODE steps={ode_steps})", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

    if samples.shape[1] > 1:
        n_seq = min(4, samples.shape[0])
        S = samples.shape[1]
        fig2, axes2 = plt.subplots(n_seq, S, figsize=(2.4 * S, 2.4 * n_seq))
        if n_seq == 1:
            axes2 = axes2[None, :]
        for r in range(n_seq):
            for c in range(S):
                ax = axes2[r, c]
                ax.imshow((samples[r, c] + 1.0) * 0.5, cmap="gray", vmin=0.0, vmax=1.0)
                if r == 0:
                    lbl = f"t{c - target_ch:+d}" if c != target_ch else "t (target)"
                    ax.set_title(lbl, fontsize=9)
                ax.axis("off")
        fig2.suptitle(f"Unconditional 2.5D Sequences (ODE steps={ode_steps}, S={S})", fontsize=11)
        fig2.tight_layout()
        fig2.savefig(out_path.parent / "unconditional_25d_sequences.png", dpi=120)
        plt.close(fig2)


def plot_metrics_by_recipe(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty or "label" not in df.columns:
        return
    metrics = [
        ("PSNR", "PSNR (dB) ↑"),
        ("SSIM", "SSIM ↑"),
        ("Pearson", "Pearson r ↑"),
        ("NRMSE", "NRMSE ↓"),
        ("spectrum_error", "Spectrum Error ↓"),
        ("uncertainty_vs_error_Pearson", "Unc vs Err r ↑"),
    ]
    metrics = [(c, lbl) for c, lbl in metrics if c in df.columns]
    recipes = sorted(df["label"].unique())

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    if len(recipes) >= 2:
        for ax, (col, ylabel) in zip(axes.ravel(), metrics):
            data = [df.loc[df["label"] == r, col].dropna().values for r in recipes]
            ax.boxplot(data, tick_labels=recipes, showmeans=True)
            ax.set_title(ylabel, fontsize=10)
            ax.tick_params(axis="x", rotation=25, labelsize=8)
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle("Restora-Flow Inpainting Metrics Across Scar Recipes (Missing Pixels)", fontsize=12)
    elif "missing_fraction" in df.columns and len(df) >= 4:
        cov_pct = df["missing_fraction"] * 100.0
        bins = pd.qcut(cov_pct, q=min(4, cov_pct.nunique()), duplicates="drop")
        bin_labels = [f"{iv.left:.0f}-{iv.right:.0f}%" for iv in bins.cat.categories]
        for ax, (col, ylabel) in zip(axes.ravel(), metrics):
            data = [df.loc[bins == cat, col].dropna().values for cat in bins.cat.categories]
            ax.boxplot(data, tick_labels=bin_labels, showmeans=True)
            ax.set_title(ylabel, fontsize=10)
            ax.set_xlabel("Missing Pixel Coverage (%)", fontsize=8)
            ax.tick_params(axis="x", labelsize=8)
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle("Restora-Flow Metrics by Missing Coverage (Random k=1-3 Scars)", fontsize=12)
    else:
        cov_pct = df["missing_fraction"] * 100.0 if "missing_fraction" in df.columns else np.arange(len(df))
        for ax, (col, ylabel) in zip(axes.ravel(), metrics):
            ax.scatter(cov_pct, df[col], alpha=0.8)
            ax.set_title(ylabel, fontsize=10)
            ax.set_xlabel("Missing Pixel Coverage (%)", fontsize=8)
            ax.grid(alpha=0.3)
        fig.suptitle("Restora-Flow Metrics vs. Missing Coverage", fontsize=12)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_inpainting_panels_and_calibration(
    df: pd.DataFrame,
    manifest_path: Path,
    clean_dir: Path,
    recon_dir: Path,
    unc_dir: Path,
    draws_dir: Path,
    vis_dir: Path,
) -> None:
    import evaluate as eval_kit
    import scar as scar_kit

    manifest_base = manifest_path.parent
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        manifest_rows = {Path(r["output"]).stem: r for r in csv.DictReader(fh)}

    # 1. Pick representative cases per recipe: best, median, worst by PSNR
    panels_dir = vis_dir / "inpainting_panels"
    diversity_dir = vis_dir / "sample_diversity"
    panels_dir.mkdir(parents=True, exist_ok=True)
    diversity_dir.mkdir(parents=True, exist_ok=True)

    selected_stems = set()
    if "label" in df.columns and "PSNR" in df.columns:
        for _recipe, grp in df.groupby("label"):
            grp_sorted = grp.sort_values("PSNR")
            if len(grp_sorted) == 0:
                continue
            idxs = sorted({0, len(grp_sorted) // 2, len(grp_sorted) - 1})
            for i in idxs:
                selected_stems.add(str(grp_sorted.iloc[i]["image"]))

    # Collect missing-pixel (std, abs_err) pairs across test images for calibration curve
    all_std_samples = []
    all_err_samples = []
    rng = np.random.default_rng(123)

    for _, eval_row in df.iterrows():
        stem = str(eval_row["image"])
        mrow = manifest_rows.get(stem)
        if mrow is None:
            continue
        gt_path = _resolve_gt_path(mrow, manifest_base, clean_dir)
        sc_path = manifest_base / mrow["output"]
        mask_path = manifest_base / mrow["mask"]
        rec_path = eval_kit.find_file(recon_dir, stem)
        unc_path = eval_kit.find_file(unc_dir, stem)
        if rec_path is None or unc_path is None:
            continue

        gt = to_grayscale_float(scar_kit.read_image(gt_path))
        sc = to_grayscale_float(scar_kit.read_image(sc_path))
        rec = to_grayscale_float(eval_kit.load(rec_path))
        unc = eval_kit.load(unc_path).astype(np.float32)
        mask = eval_kit.load_mask(mask_path, gt.shape)

        err = np.abs(gt - rec)
        u_m = unc[mask]
        e_m = err[mask]
        if u_m.size > 0:
            # Subsample up to 4000 pixels per image to keep plotting fast and memory light
            if u_m.size > 4000:
                sel = rng.choice(u_m.size, size=4000, replace=False)
                u_m, e_m = u_m[sel], e_m[sel]
            all_std_samples.append(u_m)
            all_err_samples.append(e_m)

        # Render 6-panel inpainting figure for representative stems
        if stem in selected_stems:
            s0_path = draws_dir / f"{stem}.npy"
            s0_alt = draws_dir / f"{stem}__s0.npy"
            single_sample = None
            if s0_path.exists():
                single_sample = np.load(s0_path)[0]
            elif s0_alt.exists():
                single_sample = np.load(s0_alt)[0]

            vlo, vhi = np.percentile(gt, [0.5, 99.5])
            vmax_err = max(float(np.percentile(err[mask], 99.0)) if mask.any() else 1.0, 1e-6)
            vmax_std = max(float(np.percentile(unc[mask], 99.0)) if mask.any() else 1.0, 1e-6)

            cols = 6 if single_sample is not None else 5
            fig, axes = plt.subplots(1, cols, figsize=(3.2 * cols, 3.6))
            items = [
                (gt, "gray", vlo, vhi, "Ground Truth"),
                (sc, "gray", vlo, vhi, f"Scarred ({mrow.get('label', '')})"),
                (rec, "gray", vlo, vhi, f"Mean (PSNR={eval_row.get('PSNR', float('nan')):.2f})"),
            ]
            if single_sample is not None:
                items.append((single_sample, "gray", vlo, vhi, "Single Sample"))
            items.extend([
                (err, "inferno", 0.0, vmax_err, "|GT - Mean|"),
                (unc, "viridis", 0.0, vmax_std, f"Std (r={eval_row.get('uncertainty_vs_error_Pearson', float('nan')):.2f})"),
            ])
            for ax, (arr, cmap, vmin, vmax, title) in zip(axes, items):
                ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
                ax.set_title(title, fontsize=9)
                ax.axis("off")
            fig.suptitle(stem, fontsize=10)
            fig.tight_layout()
            fig.savefig(panels_dir / f"{stem}.png", dpi=130)
            plt.close(fig)

        # Render diversity panel whenever multi-sample draws were saved
        multi_path = draws_dir / f"{stem}.npy"
        if multi_path.exists():
            draws = np.load(multi_path)
            vlo, vhi = np.percentile(gt, [0.5, 99.5])
            vmax_std = max(float(np.percentile(unc[mask], 99.0)) if mask.any() else 1.0, 1e-6)
            n_show = min(4, draws.shape[0])
            fig, axes = plt.subplots(1, 3 + n_show, figsize=(3.0 * (3 + n_show), 3.4))
            axes[0].imshow(gt, cmap="gray", vmin=vlo, vmax=vhi, interpolation="nearest")
            axes[0].set_title("Ground Truth", fontsize=9)
            axes[1].imshow(sc, cmap="gray", vmin=vlo, vmax=vhi, interpolation="nearest")
            axes[1].set_title("Scarred", fontsize=9)
            for k in range(n_show):
                axes[2 + k].imshow(draws[k], cmap="gray", vmin=vlo, vmax=vhi, interpolation="nearest")
                axes[2 + k].set_title(f"Sample {k + 1}", fontsize=9)
            axes[-1].imshow(unc, cmap="viridis", vmin=0.0, vmax=vmax_std, interpolation="nearest")
            axes[-1].set_title("Uncertainty (Std)", fontsize=9)
            for ax in axes:
                ax.axis("off")
            fig.suptitle(f"Stochastic Sample Diversity: {stem}", fontsize=10)
            fig.tight_layout()
            fig.savefig(diversity_dir / f"{stem}.png", dpi=130)
            plt.close(fig)

    # 2. Uncertainty calibration plot
    if all_std_samples:
        u_all = np.concatenate(all_std_samples)
        e_all = np.concatenate(all_err_samples)
        valid = np.isfinite(u_all) & np.isfinite(e_all) & (u_all > 0)
        u_all, e_all = u_all[valid], e_all[valid]

        if u_all.size >= 20:
            fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

            # Left: quantile-binned predicted std vs empirical mean |error|
            qs = np.linspace(0, 100, 13)
            edges = np.unique(np.percentile(u_all, qs))
            bin_u, bin_e = [], []
            for lo_e, hi_e in zip(edges[:-1], edges[1:]):
                sel = (u_all >= lo_e) & (u_all <= hi_e)
                if sel.sum() > 0:
                    bin_u.append(float(np.mean(u_all[sel])))
                    bin_e.append(float(np.mean(e_all[sel])))
            axes[0].plot(bin_u, bin_e, "o-", label="Empirical bin mean")
            max_u = max(bin_u) if bin_u else 1.0
            xs = np.linspace(0, max_u, 50)
            axes[0].plot(xs, np.sqrt(2.0 / np.pi) * xs, "--", color="gray", label="Ideal Gaussian E[|e|]=0.798*std")
            axes[0].set_xlabel("Predicted Uncertainty (Std)")
            axes[0].set_ylabel("Mean Absolute Error |GT - Mean|")
            axes[0].set_title("Binned Error vs. Uncertainty")
            axes[0].grid(alpha=0.3)
            axes[0].legend(fontsize=8)

            # Right: empirical coverage curve P(|err| <= z * std) vs Gaussian expectation
            zs = np.linspace(0.2, 3.0, 29)
            emp_cov = [float(np.mean(e_all <= z * u_all)) for z in zs]
            nom_cov = [float(erf(z / np.sqrt(2.0))) for z in zs]
            axes[1].plot(nom_cov, emp_cov, "o-", markersize=3, label="Restora-Flow Empirical")
            axes[1].plot([0, 1], [0, 1], "--", color="gray", label="Ideal Calibration")
            cov90_emp = float(np.mean(e_all <= 1.645 * u_all))
            axes[1].scatter([0.90], [cov90_emp], color="red", zorder=5, label=f"90% target -> {cov90_emp:.3f}")
            axes[1].set_xlabel("Nominal Gaussian Coverage")
            axes[1].set_ylabel("Empirical Coverage")
            axes[1].set_title("Uncertainty Interval Calibration")
            axes[1].grid(alpha=0.3)
            axes[1].legend(fontsize=8)

            fig.tight_layout()
            fig.savefig(vis_dir / "uncertainty_calibration.png", dpi=140)
            plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate & visualize Restora-Flow on Challenge 1.2")
    ap.add_argument("--checkpoint", required=True, help="Path to trained checkpoint (.pt)")
    ap.add_argument("--splits", default=str(DEFAULT_SPLITS_PATH), help="Path to splits.json")
    ap.add_argument("--out-dir", required=True, help="Output directory for evaluation & plots")
    ap.add_argument("--scar-mode", choices=["each", "random"], default="each", help="scar.py mode: named recipes ('each') or random 1-k combos ('random')")
    ap.add_argument(
        "--recipes",
        default=",".join(DEFAULT_TEST_RECIPES),
        help="Comma-separated scar.py recipes to evaluate (used when --scar-mode each)",
    )
    ap.add_argument("--scar-k", default="1-3", help="Number of scar methods combined in --scar-mode random")
    ap.add_argument("--min-coverage", type=float, default=0.05, help="Min damaged pixel fraction in --scar-mode random")
    ap.add_argument("--max-coverage", type=float, default=0.50, help="Max damaged pixel fraction in --scar-mode random")
    ap.add_argument("--scar-pool", default="", help="Optional comma-separated scar method pool for --scar-mode random")
    ap.add_argument("--neighbor-mode", choices=["clean", "scarred"], default="clean", help="2.5D neighbor frame conditioning mode")
    ap.add_argument("--variants", type=int, default=1, help="Scar variants per image per recipe")
    ap.add_argument("--scar-seed", type=int, default=2026, help="Seed passed to scar.py")
    ap.add_argument("--num-samples", type=int, default=10, help="K stochastic samples per scarred image")
    ap.add_argument("--ode-steps", type=int, default=64, help="Restora-Flow ODE steps")
    ap.add_argument("--correction-steps", type=int, default=1, help="Restora-Flow correction jumps")
    ap.add_argument("--sample-batch-size", default="auto", help="Legacy per-image K batch size or 'auto'")
    ap.add_argument("--max-infer-batch", default="auto", help="Total (images*K) GPU trajectory batch size or 'auto'")
    ap.add_argument("--amp", dest="amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--channels-last", dest="channels_last", action="store_true", default=True)
    ap.add_argument("--no-channels-last", dest="channels_last", action="store_false")
    ap.add_argument("--compile", action="store_true", help="Compile UNet with torch.compile for faster inference")
    ap.add_argument("--max-test-images", type=int, default=None, help="Optional cap on held-out test images")
    ap.add_argument("--metrics-history", default=None, help="Optional metrics_history.csv for training curves")
    ap.add_argument("--use-raw-weights", action="store_true", help="Use raw model weights instead of EMA")
    ap.add_argument("--skip-inference", action="store_true", help="Skip scarring/inference and regenerate eval/plots")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_dir = out_dir / "test_clean"
    scarred_dir = out_dir / "test_scarred"
    recon_dir = out_dir / "reconstructions"
    unc_dir = out_dir / "uncertainties"
    draws_dir = out_dir / "sample_draws"
    vis_dir = out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        torch.cuda.empty_cache()

    _, _, resolved_sbs, gpu_info = resolve_gpu_batch_config(
        device=device,
        batch_size="auto",
        sample_batch_size=args.sample_batch_size,
    )
    _, resolved_mib = resolve_speed_config(
        device=device,
        t_repeats="auto",
        max_infer_batch=args.max_infer_batch,
    )
    # Honor explicit --sample-batch-size if caller lowered/raised it while leaving --max-infer-batch auto
    if str(args.sample_batch_size).strip().lower() != "auto" and str(args.max_infer_batch).strip().lower() == "auto":
        max_infer_batch = resolved_sbs
    else:
        max_infer_batch = resolved_mib

    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    use_cl = bool(args.channels_last and device.type == "cuda")

    print(
        f"Device: {device} [{gpu_info}] | max_infer_batch={max_infer_batch} | "
        f"amp={use_amp} ({amp_dtype if use_amp else 'fp32'}) | channels_last={use_cl} | compile={args.compile}"
    )
    recipes = [r.strip() for r in args.recipes.split(",") if r.strip()]

    with open(args.splits, "r", encoding="utf-8") as fh:
        splits_data = json.load(fh)
    test_paths = list(splits_data["splits"]["test"])
    if args.max_test_images is not None:
        test_paths = test_paths[: args.max_test_images]
    if not test_paths:
        raise RuntimeError(f"No test images found in {args.splits}")

    manifest_path = scarred_dir / "manifest.csv"
    model = None
    cfg = {}

    if not args.skip_inference:
        model, cfg = load_trained_model(ckpt_path, device, use_ema=not args.use_raw_weights)
        if use_cl:
            model = model.to(memory_format=torch.channels_last)
        if args.compile and device.type == "cuda" and hasattr(torch, "compile"):
            try:
                model = torch.compile(model, mode="default")
            except Exception as exc:
                print(f"[warn] torch.compile failed ({exc}); using eager execution.")
        stage_test_images(test_paths, clean_dir)
        manifest_path = run_test_scarring(
            clean_dir,
            scarred_dir,
            recipes,
            variants=args.variants,
            seed=args.scar_seed,
            scar_mode=args.scar_mode,
            scar_k=args.scar_k,
            min_coverage=args.min_coverage,
            max_coverage=args.max_coverage,
            scar_pool=args.scar_pool,
        )
        run_probabilistic_inference(
            model=model,
            cfg=cfg,
            manifest_path=manifest_path,
            clean_dir=clean_dir,
            test_paths=test_paths,
            recon_dir=recon_dir,
            unc_dir=unc_dir,
            draws_dir=draws_dir,
            device=device,
            num_samples=args.num_samples,
            ode_steps=args.ode_steps,
            correction_steps=args.correction_steps,
            max_infer_batch=max_infer_batch,
            base_seed=args.scar_seed + 50_000,
            neighbor_mode=args.neighbor_mode,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            channels_last=use_cl,
        )
    else:
        if not manifest_path.exists():
            raise FileNotFoundError(f"--skip-inference set but missing {manifest_path}")

    df = run_official_evaluation(
        manifest_path=manifest_path,
        recon_dir=recon_dir,
        unc_dir=unc_dir,
        out_csv=out_dir / "evaluation.csv",
        summary_txt=out_dir / "evaluation_summary.txt",
        by_recipe_csv=out_dir / "evaluation_by_recipe.csv",
    )

    history_csv = Path(args.metrics_history) if args.metrics_history else ckpt_path.parent.parent / "metrics_history.csv"
    plot_training_curves(history_csv, vis_dir / "training_curves.png")

    if model is not None:
        plot_unconditional_samples(
            model,
            image_size=int(cfg.get("image_size", 256)),
            device=device,
            ode_steps=args.ode_steps,
            out_path=vis_dir / "unconditional_samples.png",
            stack_depth=int(cfg.get("stack_depth", cfg.get("in_channels", 1))),
            stack_mode=str(cfg.get("stack_mode", "centered")),
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            channels_last=use_cl,
        )

    plot_metrics_by_recipe(df, vis_dir / "metrics_by_recipe.png")
    plot_inpainting_panels_and_calibration(
        df=df,
        manifest_path=manifest_path,
        clean_dir=clean_dir,
        recon_dir=recon_dir,
        unc_dir=unc_dir,
        draws_dir=draws_dir,
        vis_dir=vis_dir,
    )
    print(f"\nAll evaluation tables and visualizations saved under: {out_dir}")


if __name__ == "__main__":
    main()
