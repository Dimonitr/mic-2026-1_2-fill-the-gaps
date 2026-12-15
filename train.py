"""Train Restora-Flow (OT Flow Matching) with online validation, EMA, and inpainting checks."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import TrainConfig, add_repo_paths, resolve_gpu_batch_config, resolve_speed_config
from data_utils import (
    GPUMicroscopyLoader,
    MicroscopyCleanDataset,
    build_25d_inference_tensors,
    build_neighbor_lookup,
    create_or_load_splits,
    map_samples_to_native,
    normalize_to_model,
    to_grayscale_float,
)
from model import EMA, RestoraFlowSampler, build_model_from_config, compute_ot_cfm_loss

add_repo_paths()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def make_autocast(device: torch.device, enabled: bool, dtype: torch.dtype):
    if not enabled or device.type != "cuda":
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=dtype, enabled=True)
    return torch.cuda.amp.autocast(dtype=dtype, enabled=True)


def lr_lambda(epoch: int, total_epochs: int, warmup_epochs: int) -> float:
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return float(epoch + 1) / float(warmup_epochs)
    denom = max(1, total_epochs - warmup_epochs)
    progress = min(1.0, float(epoch - warmup_epochs) / float(denom))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    ema: EMA,
    optimizer: torch.optim.Optimizer,
    scaler,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    best_val_psnr: float,
    cfg: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_val_loss": best_val_loss,
            "best_val_psnr": best_val_psnr,
            "config": cfg,
        },
        path,
    )


@torch.no_grad()
def evaluate_val_fm_loss(
    ema_model: torch.nn.Module,
    val_loader,
    device: torch.device,
    num_draws: int = 4,
    seed: int = 1234,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    channels_last: bool = True,
) -> float:
    ema_model.eval()
    total_loss = 0.0
    total_items = 0
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    use_cl = bool(channels_last and device.type == "cuda")

    for _draw in range(num_draws):
        for x1 in val_loader:
            bs = x1.shape[0]
            noise = torch.randn(x1.shape, generator=gen, dtype=torch.float32)
            t = torch.rand((bs,), generator=gen, dtype=torch.float32)
            x1_dev = x1.to(device, non_blocking=True)
            with make_autocast(device, use_amp, amp_dtype):
                loss = compute_ot_cfm_loss(
                    ema_model,
                    x1_dev,
                    use_ot=False,
                    noise=noise,
                    t=t,
                    t_repeats=1,
                    channels_last=use_cl,
                )
            total_loss += float(loss.item()) * bs
            total_items += bs
    return total_loss / max(1, total_items)


@torch.no_grad()
def save_unconditional_grid(
    ema_model: torch.nn.Module,
    out_path: Path,
    image_size: int,
    device: torch.device,
    ode_steps: int,
    epoch: int,
    stack_depth: int = 1,
    stack_mode: str = "centered",
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    channels_last: bool = True,
    seed: int = 999,
) -> None:
    samples = RestoraFlowSampler.sample_unconditional(
        ema_model,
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
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for ax, img in zip(axes.ravel(), samples[:, target_ch]):
        ax.imshow((img + 1.0) * 0.5, cmap="gray", vmin=0.0, vmax=1.0)
        ax.axis("off")
    fig.suptitle(f"Unconditional Restora-Flow Samples (Epoch {epoch})", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

    if stack_depth > 1:
        n_seq = min(4, samples.shape[0])
        fig2, axes2 = plt.subplots(n_seq, stack_depth, figsize=(2.4 * stack_depth, 2.4 * n_seq))
        if n_seq == 1:
            axes2 = axes2[None, :]
        for r in range(n_seq):
            for c in range(stack_depth):
                ax = axes2[r, c]
                ax.imshow((samples[r, c] + 1.0) * 0.5, cmap="gray", vmin=0.0, vmax=1.0)
                if r == 0:
                    lbl = f"t{c - target_ch:+d}" if c != target_ch else "t (target)"
                    ax.set_title(lbl, fontsize=9)
                ax.axis("off")
        fig2.suptitle(f"Unconditional 2.5D Sequences (Epoch {epoch}, S={stack_depth})", fontsize=11)
        fig2.tight_layout()
        fig2.savefig(out_path.parent / f"uncond_25d_ep{epoch:04d}.png", dpi=120)
        plt.close(fig2)


@torch.no_grad()
def run_inpainting_validation(
    ema_model: torch.nn.Module,
    val_paths: List[str],
    cfg: TrainConfig,
    device: torch.device,
    epoch: int,
    vis_path: Path,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, float]:
    import evaluate as eval_kit
    import scar as scar_kit

    ema_model.eval()
    subset = val_paths[: max(1, min(len(val_paths), cfg.val_inpaint_max_images))]
    specs = [
        ("lakes", {"n_lakes": 3}),
        ("blobs", {"n_blobs": 80}),
        ("random_rows", {"fraction": 0.10}),
    ]
    neighbor_lookup = build_neighbor_lookup(val_paths, cfg.stack_depth, cfg.stack_mode)

    prepared = []
    x_obs_list = []
    keep_mask_list = []
    target_ch_val = 0

    for idx, p_str in enumerate(subset):
        p_res = Path(p_str).resolve()
        gt_orig = scar_kit.read_image(p_res)
        gray_gt = to_grayscale_float(gt_orig)
        shape = gray_gt.shape
        damaged_mask = scar_kit.make_mask(shape, specs, seed=10_000 + idx)
        scarred_orig = scar_kit.apply_scar(gt_orig, damaged_mask, fill="black")

        gray_scarred = to_grayscale_float(scarred_orig)
        norm_scarred, lo, hi = normalize_to_model(gray_scarred, damaged_mask=damaged_mask)

        stack_paths, target_ch_val = neighbor_lookup[p_res]
        norm_frames, damaged_masks = [], []
        for c_idx, nb_path in enumerate(stack_paths):
            if c_idx == target_ch_val:
                norm_frames.append(norm_scarred)
                damaged_masks.append(damaged_mask)
            else:
                nb_gray = to_grayscale_float(scar_kit.read_image(nb_path))
                nb_norm, _, _ = normalize_to_model(nb_gray, damaged_mask=None)
                norm_frames.append(nb_norm)
                damaged_masks.append(np.zeros(nb_gray.shape, dtype=bool))

        x_obs, keep_mask = build_25d_inference_tensors(norm_frames, damaged_masks, cfg.image_size)
        x_obs_list.append(x_obs)
        keep_mask_list.append(keep_mask)
        prepared.append((p_str, gt_orig, gray_gt, scarred_orig, gray_scarred, damaged_mask, lo, hi))

    x_obs_batch = torch.cat(x_obs_list, dim=0).to(device)
    keep_mask_batch = torch.cat(keep_mask_list, dim=0).to(device)

    all_samples = RestoraFlowSampler.sample_inpaint_multi_image(
        ema_model,
        x_obs_batch,
        keep_mask_batch,
        ode_steps=cfg.ode_steps,
        correction_steps=cfg.correction_steps,
        num_samples=cfg.val_inpaint_samples,
        max_batch_size=cfg.max_infer_batch,
        seed=20_000 + epoch,
        clip_x1=cfg.clip_x1,
        target_ch=target_ch_val,
        use_amp=cfg.amp,
        amp_dtype=amp_dtype,
        channels_last=cfg.channels_last,
    ).numpy()  # (M, K, H, W)

    metrics_list: List[Dict[str, float]] = []
    vis_rows = []
    for idx, (p_str, gt_orig, gray_gt, scarred_orig, gray_scarred, damaged_mask, lo, hi) in enumerate(prepared):
        recon_native, std_native, _ = map_samples_to_native(
            all_samples[idx], scarred_orig, damaged_mask, lo, hi
        )
        m = eval_kit.compute_metrics(gt_orig, recon_native, mask=damaged_mask, uncertainty=std_native)
        metrics_list.append(m)

        if len(vis_rows) < 4:
            rec_gray = to_grayscale_float(recon_native)
            err_gray = np.abs(gray_gt - rec_gray)
            vis_rows.append((Path(p_str).name, gray_gt, gray_scarred, rec_gray, err_gray, std_native))

    if vis_rows:
        fig, axes = plt.subplots(len(vis_rows), 5, figsize=(15, 3.0 * len(vis_rows)))
        if len(vis_rows) == 1:
            axes = axes[None, :]
        headers = ["Ground Truth", "Scarred Input", "Restora-Flow Mean", "|Error|", "Uncertainty (Std)"]
        for r_idx, (name, gt_g, sc_g, rec_g, err_g, std_g) in enumerate(vis_rows):
            vlo, vhi = np.percentile(gt_g, [0.5, 99.5])
            vmax_err = max(float(np.percentile(err_g, 99.0)), 1e-6)
            vmax_std = max(float(np.percentile(std_g, 99.0)), 1e-6)
            panels = [
                (gt_g, "gray", vlo, vhi),
                (sc_g, "gray", vlo, vhi),
                (rec_g, "gray", vlo, vhi),
                (err_g, "inferno", 0.0, vmax_err),
                (std_g, "viridis", 0.0, vmax_std),
            ]
            for c_idx, (arr, cmap, vmin, vmax) in enumerate(panels):
                ax = axes[r_idx, c_idx]
                ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
                if r_idx == 0:
                    ax.set_title(headers[c_idx], fontsize=10)
                if c_idx == 0:
                    ax.set_ylabel(name[:22], fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(f"Validation Inpainting (Epoch {epoch}, K={cfg.val_inpaint_samples})", fontsize=12)
        fig.tight_layout()
        vis_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(vis_path, dpi=120)
        plt.close(fig)

    agg_keys = [
        "PSNR",
        "SSIM",
        "Pearson",
        "NRMSE",
        "gradient_Pearson",
        "spectrum_error",
        "uncertainty_vs_error_Pearson",
        "coverage_90",
    ]
    out: Dict[str, float] = {}
    for k in agg_keys:
        vals = [m[k] for m in metrics_list if k in m and np.isfinite(m[k])]
        out[f"val_inpaint_{k}"] = float(np.mean(vals)) if vals else float("nan")
    return out


def append_history_csv(csv_path: Path, row: dict, fieldnames: List[str]) -> None:
    write_header = not csv_path.exists()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def parse_args() -> argparse.Namespace:
    d = TrainConfig()
    ap = argparse.ArgumentParser(description="Train Restora-Flow (OT-CFM) for Challenge 1.2")
    ap.add_argument("--images-dir", default=d.images_dir)
    ap.add_argument("--out-dir", default=d.out_dir)
    ap.add_argument("--splits", default=d.splits_path)
    ap.add_argument("--overwrite-splits", action="store_true")

    ap.add_argument("--image-size", type=int, default=d.image_size)
    ap.add_argument("--stack-depth", type=int, default=d.stack_depth, help="2.5D temporal stack depth (1=2D, 3 or 5=2.5D)")
    ap.add_argument("--stack-mode", choices=["centered", "causal"], default=d.stack_mode, help="2.5D window alignment")
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--batch-size", default="auto", help="Batch size or 'auto' (scales to GPU VRAM)")
    ap.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps (auto when batch-size=auto)")
    ap.add_argument("--t-repeats", default="auto", help="Stratified timestep repeats per OT batch or 'auto'")
    ap.add_argument("--sample-batch-size", default="auto", help="Validation/eval sampling batch size or 'auto'")
    ap.add_argument("--max-infer-batch", default="auto", help="Max (images*samples) trajectory batch size or 'auto'")
    ap.add_argument("--grad-checkpoint", action="store_true", help="Enable AMP-safe activation checkpointing")
    ap.add_argument("--gpu-cache", dest="gpu_cache", action="store_true", default=d.gpu_cache)
    ap.add_argument("--no-gpu-cache", dest="gpu_cache", action="store_false")
    ap.add_argument("--channels-last", dest="channels_last", action="store_true", default=d.channels_last)
    ap.add_argument("--no-channels-last", dest="channels_last", action="store_false")
    ap.add_argument("--compile", action="store_true", help="Compile UNet with torch.compile for faster throughput")
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--weight-decay", type=float, default=d.weight_decay)
    ap.add_argument("--warmup-epochs", type=int, default=d.warmup_epochs)
    ap.add_argument("--grad-clip", type=float, default=d.grad_clip)
    ap.add_argument("--ema-decay", type=float, default=d.ema_decay)
    ap.add_argument("--no-ot", action="store_true")
    ap.add_argument("--no-preload", action="store_true")
    ap.add_argument("--no-crop-aug", action="store_true")

    ap.add_argument("--model-channels", type=int, default=d.model_channels)
    ap.add_argument("--num-res-blocks", type=int, default=d.num_res_blocks)
    ap.add_argument("--channel-mult", default=d.channel_mult)
    ap.add_argument("--attention-resolutions", default=d.attention_resolutions)
    ap.add_argument("--num-heads", type=int, default=d.num_heads)
    ap.add_argument("--dropout", type=float, default=d.dropout)

    ap.add_argument("--val-every", type=int, default=d.val_every)
    ap.add_argument("--inpaint-val-every", type=int, default=d.inpaint_val_every)
    ap.add_argument("--save-every", type=int, default=d.save_every)
    ap.add_argument("--val-inpaint-max-images", type=int, default=d.val_inpaint_max_images)
    ap.add_argument("--val-inpaint-samples", type=int, default=d.val_inpaint_samples)
    ap.add_argument("--ode-steps", type=int, default=d.ode_steps)
    ap.add_argument("--correction-steps", type=int, default=d.correction_steps)
    ap.add_argument("--num-workers", type=int, default=d.num_workers)
    ap.add_argument("--seed", type=int, default=d.seed)

    ap.add_argument("--amp", dest="amp", action="store_true", default=d.amp)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    ap.add_argument("--smoke-test", action="store_true", help="Fast 2-epoch sanity check")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    resolved_bs, resolved_accum, resolved_sbs, gpu_info = resolve_gpu_batch_config(
        device=device,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        sample_batch_size=args.sample_batch_size,
        grad_checkpoint=args.grad_checkpoint,
    )
    resolved_tr, resolved_mib = resolve_speed_config(
        device=device,
        t_repeats=args.t_repeats,
        max_infer_batch=args.max_infer_batch,
        grad_checkpoint=args.grad_checkpoint,
    )

    if args.stack_depth < 1:
        raise ValueError("--stack-depth must be >= 1")
    if args.stack_depth > 1 and args.stack_mode == "centered" and args.stack_depth % 2 != 1:
        raise ValueError("--stack-mode centered requires an odd --stack-depth (e.g. 3 or 5)")

    cfg = TrainConfig(
        images_dir=args.images_dir,
        out_dir=args.out_dir,
        splits_path=args.splits,
        image_size=args.image_size,
        in_channels=args.stack_depth,
        out_channels=args.stack_depth,
        stack_depth=args.stack_depth,
        stack_mode=args.stack_mode,
        epochs=args.epochs,
        batch_size=resolved_bs,
        grad_accum=resolved_accum,
        grad_checkpoint=args.grad_checkpoint,
        t_repeats=resolved_tr,
        gpu_cache=bool(args.gpu_cache and device.type == "cuda"),
        channels_last=bool(args.channels_last and device.type == "cuda"),
        compile_model=bool(args.compile and device.type == "cuda"),
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        grad_clip=args.grad_clip,
        ema_decay=args.ema_decay,
        use_ot=not args.no_ot,
        preload_data=not args.no_preload,
        use_crop_aug=not args.no_crop_aug,
        model_channels=args.model_channels,
        num_res_blocks=args.num_res_blocks,
        channel_mult=args.channel_mult,
        attention_resolutions=args.attention_resolutions,
        num_heads=args.num_heads,
        dropout=args.dropout,
        val_every=args.val_every,
        inpaint_val_every=args.inpaint_val_every,
        save_every=args.save_every,
        val_inpaint_max_images=args.val_inpaint_max_images,
        val_inpaint_samples=args.val_inpaint_samples,
        ode_steps=args.ode_steps,
        correction_steps=args.correction_steps,
        sample_batch_size=resolved_sbs,
        max_infer_batch=resolved_mib,
        amp=args.amp,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    if args.smoke_test:
        cfg.epochs = 2
        cfg.warmup_epochs = 1
        cfg.val_every = 1
        cfg.inpaint_val_every = 2
        cfg.save_every = 2
        cfg.val_inpaint_max_images = 2
        cfg.val_inpaint_samples = 2
        cfg.ode_steps = 8

    set_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    val_samples_dir = out_dir / "val_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    val_samples_dir.mkdir(parents=True, exist_ok=True)

    # Create or load leak-free splits and mirror into run directory
    splits_data = create_or_load_splits(
        cfg.images_dir,
        cfg.splits_path,
        train_frac=cfg.train_frac,
        val_frac=cfg.val_frac,
        test_frac=cfg.test_frac,
        seed=cfg.seed,
        overwrite=args.overwrite_splits,
    )
    with open(out_dir / "splits.json", "w", encoding="utf-8") as fh:
        json.dump(splits_data, fh, indent=2)
    with open(out_dir / "config.json", "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)

    print(f"Split counts: {splits_data['counts']}")
    train_paths = splits_data["splits"]["train"]
    val_paths = splits_data["splits"]["val"]

    if cfg.gpu_cache and device.type == "cuda":
        train_loader = GPUMicroscopyLoader(
            train_paths,
            device=device,
            batch_size=cfg.batch_size,
            image_size=cfg.image_size,
            train=True,
            drop_last=len(train_paths) >= cfg.batch_size,
            use_crop_aug=cfg.use_crop_aug,
            stack_depth=cfg.stack_depth,
            stack_mode=cfg.stack_mode,
        )
        val_loader = GPUMicroscopyLoader(
            val_paths,
            device=device,
            batch_size=cfg.batch_size,
            image_size=cfg.image_size,
            train=False,
            drop_last=False,
            use_crop_aug=False,
            stack_depth=cfg.stack_depth,
            stack_mode=cfg.stack_mode,
        )
    else:
        train_ds = MicroscopyCleanDataset(
            train_paths,
            image_size=cfg.image_size,
            train=True,
            preload=cfg.preload_data,
            use_crop_aug=cfg.use_crop_aug,
            stack_depth=cfg.stack_depth,
            stack_mode=cfg.stack_mode,
        )
        val_ds = MicroscopyCleanDataset(
            val_paths,
            image_size=cfg.image_size,
            train=False,
            preload=cfg.preload_data,
            use_crop_aug=False,
            stack_depth=cfg.stack_depth,
            stack_mode=cfg.stack_mode,
        )

        pin = device.type == "cuda"
        train_loader = DataLoader(
            train_ds,
            batch_size=min(cfg.batch_size, len(train_ds)),
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=pin,
            drop_last=len(train_ds) >= cfg.batch_size,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=min(cfg.batch_size, len(val_ds)),
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin,
            drop_last=False,
        )

    raw_model = build_model_from_config(cfg.to_dict(), device)
    raw_ema_model = build_model_from_config(cfg.to_dict(), device)
    if cfg.channels_last and device.type == "cuda":
        raw_model = raw_model.to(memory_format=torch.channels_last)
        raw_ema_model = raw_ema_model.to(memory_format=torch.channels_last)
    raw_ema_model.eval()
    ema = EMA(raw_model, decay=cfg.ema_decay)

    train_model = raw_model
    infer_model = raw_ema_model
    if cfg.compile_model and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            train_model = torch.compile(raw_model, mode="default")
            infer_model = torch.compile(raw_ema_model, mode="default")
        except Exception as exc:
            print(f"[warn] torch.compile failed ({exc}); using eager execution.")
            cfg.compile_model = False

    n_params = sum(p.numel() for p in raw_model.parameters())
    eff_bs = cfg.batch_size * cfg.grad_accum
    print(
        f"Device: {device} [{gpu_info}] | Params: {n_params:,} | "
        f"stack_depth={cfg.stack_depth} ({cfg.stack_mode}) | "
        f"bs={cfg.batch_size} x t_rep={cfg.t_repeats} (fwd={cfg.batch_size * cfg.t_repeats}), "
        f"grad_accum={cfg.grad_accum} (eff_bs={eff_bs}), max_infer_bs={cfg.max_infer_batch}, "
        f"gpu_cache={cfg.gpu_cache}, cl={cfg.channels_last}, compile={cfg.compile_model}, "
        f"grad_ckpt={cfg.grad_checkpoint} | Train batches/epoch: {len(train_loader)}"
    )

    optimizer = torch.optim.AdamW(
        raw_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda ep: lr_lambda(ep, cfg.epochs, cfg.warmup_epochs)
    )

    use_amp = bool(cfg.amp and device.type == "cuda")
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = make_grad_scaler(enabled=(use_amp and amp_dtype == torch.float16))

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    best_val_psnr = float("-inf")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        raw_model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"], device)
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler") is not None and scaler is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_val_psnr = float(ckpt.get("best_val_psnr", float("-inf")))
        for _ in range(start_epoch - 1):
            scheduler.step()
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    history_fields = [
        "epoch",
        "global_step",
        "lr",
        "train_fm_loss",
        "val_fm_loss",
        "val_inpaint_PSNR",
        "val_inpaint_SSIM",
        "val_inpaint_Pearson",
        "val_inpaint_NRMSE",
        "val_inpaint_gradient_Pearson",
        "val_inpaint_spectrum_error",
        "val_inpaint_uncertainty_vs_error_Pearson",
        "val_inpaint_coverage_90",
        "epoch_sec",
    ]
    history_csv = out_dir / "metrics_history.csv"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    n_train_batches = len(train_loader)
    accum_steps = max(1, cfg.grad_accum)

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()
        raw_model.train()
        running_loss = 0.0
        running_items = 0
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, x1 in enumerate(train_loader):
            x1 = x1.to(device, non_blocking=True)
            window_start = (batch_idx // accum_steps) * accum_steps
            window_len = min(accum_steps, n_train_batches - window_start)

            with make_autocast(device, use_amp, amp_dtype):
                loss = compute_ot_cfm_loss(
                    train_model,
                    x1,
                    use_ot=cfg.use_ot,
                    t_repeats=cfg.t_repeats,
                    channels_last=cfg.channels_last,
                )
                scaled_loss = loss / float(window_len)

            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            is_step_boundary = ((batch_idx + 1) % accum_steps == 0) or (
                batch_idx + 1 == n_train_batches
            )
            if is_step_boundary:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip)
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                ema.update(raw_model)
                global_step += 1

            bs = x1.shape[0]
            running_loss += float(loss.item()) * bs
            running_items += bs

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_loss = running_loss / max(1, running_items)

        row: Dict[str, object] = {
            "epoch": epoch,
            "global_step": global_step,
            "lr": f"{current_lr:.6e}",
            "train_fm_loss": round(train_loss, 6),
        }

        is_val_epoch = (epoch % cfg.val_every == 0) or (epoch == cfg.epochs)
        is_inpaint_epoch = (epoch % cfg.inpaint_val_every == 0) or (epoch == cfg.epochs)

        if is_val_epoch or is_inpaint_epoch:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            ema.copy_to(raw_ema_model)

        if is_val_epoch:
            val_loss = evaluate_val_fm_loss(
                infer_model,
                val_loader,
                device,
                num_draws=cfg.val_fm_draws,
                seed=cfg.seed + 100,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                channels_last=cfg.channels_last,
            )
            row["val_fm_loss"] = round(val_loss, 6)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    ckpt_dir / "best_val_loss.pt",
                    raw_model, ema, optimizer, scaler, epoch, global_step,
                    best_val_loss, best_val_psnr, cfg.to_dict(),
                )
            save_unconditional_grid(
                infer_model,
                val_samples_dir / f"uncond_ep{epoch:04d}.png",
                cfg.image_size,
                device,
                ode_steps=min(cfg.ode_steps, 64),
                epoch=epoch,
                stack_depth=cfg.stack_depth,
                stack_mode=cfg.stack_mode,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                channels_last=cfg.channels_last,
            )

        if is_inpaint_epoch:
            inp_metrics = run_inpainting_validation(
                infer_model,
                val_paths,
                cfg,
                device,
                epoch,
                val_samples_dir / f"inpaint_ep{epoch:04d}.png",
                amp_dtype=amp_dtype,
            )
            for k, v in inp_metrics.items():
                row[k] = round(v, 5) if np.isfinite(v) else ""
            val_psnr = inp_metrics.get("val_inpaint_PSNR", float("nan"))
            if np.isfinite(val_psnr) and val_psnr > best_val_psnr:
                best_val_psnr = val_psnr
                save_checkpoint(
                    ckpt_dir / "best_val_psnr.pt",
                    raw_model, ema, optimizer, scaler, epoch, global_step,
                    best_val_loss, best_val_psnr, cfg.to_dict(),
                )

        elapsed = time.time() - t0
        row["epoch_sec"] = round(elapsed, 2)
        append_history_csv(history_csv, row, history_fields)

        msg = f"[Epoch {epoch:04d}/{cfg.epochs}] train_loss={train_loss:.5f} lr={current_lr:.2e} ({elapsed:.1f}s)"
        if "val_fm_loss" in row:
            msg += f" | val_loss={row['val_fm_loss']:.5f}"
        if "val_inpaint_PSNR" in row and row["val_inpaint_PSNR"] != "":
            msg += (
                f" | val_PSNR={row['val_inpaint_PSNR']:.2f}"
                f" SSIM={row['val_inpaint_SSIM']:.3f}"
                f" unc_r={row['val_inpaint_uncertainty_vs_error_Pearson']}"
            )
        if device.type == "cuda" and (epoch == start_epoch or is_inpaint_epoch):
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            msg += f" | peak_VRAM={peak_gb:.2f}GB"
        print(msg, flush=True)

        if (epoch % cfg.save_every == 0) or (epoch == cfg.epochs):
            save_checkpoint(
                ckpt_dir / "latest.pt",
                raw_model, ema, optimizer, scaler, epoch, global_step,
                best_val_loss, best_val_psnr, cfg.to_dict(),
            )

    save_checkpoint(
        ckpt_dir / "final.pt",
        raw_model, ema, optimizer, scaler, cfg.epochs, global_step,
        best_val_loss, best_val_psnr, cfg.to_dict(),
    )
    print(f"Training complete. Best val FM loss={best_val_loss:.5f}, best val PSNR={best_val_psnr:.2f}")


if __name__ == "__main__":
    main()
