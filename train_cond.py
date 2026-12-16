"""Train the mask-conditional causal flow-matching model (native resolution, scar.py masks on the fly).

Typical B200 run (warm start from the unconditional 2D prior):
    python -u train_cond.py --init-from runs/restora_flow_2d_strict/checkpoints/best_val_loss.pt \
        --n-ctx 2 --compile --out-dir runs/cond_causal_c2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import zlib
from pathlib import Path
from typing import List

import numpy as np
import torch

from config import DEFAULT_SPLITS_PATH, IMAGES_DIR, add_repo_paths
from cond_data import CondTrainLoader, GPUMaskBuffer, causal_context_index, load_gray
from cond_infer import CtxSlot, InferItem, run_items
from cond_model import build_cond_model, compute_cond_cfm_loss, init_from_unconditional
from data_utils import create_or_load_splits
from model import EMA
from train import make_autocast, set_seed

add_repo_paths()

VAL_RECIPES = ["afm_scan", "undersampled_4x", "torn", "aborted_scan", "pixel_dropouts"]


def auto_batch_size(device: torch.device, crop: int, grad_checkpoint: bool) -> int:
    if device.type != "cuda":
        return 4
    gb = torch.cuda.get_device_properties(device).total_memory / 1024 ** 3
    # calibrated relative to ~108 GB for 128 x 256^2 forwards without checkpointing
    per_256 = (0.55 if grad_checkpoint else 0.85)  # GB per 256^2 sample (bf16, conservative)
    per = per_256 * (crop / 256.0) ** 2
    bs = int((gb * 0.65) / per)
    for cand in (256, 192, 128, 96, 64, 48, 32, 24, 16, 8, 4):
        if bs >= cand:
            return cand
    return 2


def build_val_items(val_paths: List[str], n_ctx: int, max_images: int, seed: int = 777, ctx_mode: str = "scarred"):
    """Fixed validation inpainting items: recipe masks + previous frames as context
    (ctx_mode "scarred": damaged with the same recipe; "clean": undamaged)."""
    import scar

    ctx_idx = causal_context_index(val_paths, n_ctx)
    rng = np.random.default_rng(seed)
    paths = [Path(p).resolve() for p in val_paths]
    pick = sorted(rng.choice(len(paths), size=min(max_images, len(paths)), replace=False).tolist())
    items, gts = [], {}
    for i in pick:
        p = paths[i]
        gt = load_gray(p)
        for r in VAL_RECIPES:
            s = zlib.crc32(f"{p.name}|{r}".encode())
            miss = scar.make_mask(gt.shape, scar.RECIPES[r], seed=s)
            y = np.where(miss, 0.0, gt).astype(np.float32)
            ctx = []
            for j, q in enumerate(ctx_idx[p]):
                if q is None:
                    ctx.append(None)
                    continue
                g = load_gray(q)
                if g.shape != gt.shape:
                    ctx.append(None)
                    continue
                if ctx_mode == "clean":
                    ctx.append(CtxSlot(g.astype(np.float32), np.ones(g.shape, bool), filled=False))
                    continue
                m = scar.make_mask(g.shape, scar.RECIPES[r], seed=s + 101 * (j + 1))
                ctx.append(CtxSlot(np.where(m, 0.0, g).astype(np.float32), ~m, filled=False))
            key = (p.name, r)
            items.append(InferItem(key, y, miss, ctx))
            gts[key] = gt
    return items, gts


@torch.no_grad()
def run_val_inpaint(model, items, gts, n_ctx, device, K=4, steps=16, use_amp=True, norm_q=None):
    import evaluate as ev

    out = run_items(model, items, n_ctx, K, device, ode_steps=steps, max_batch=256, seed=1, use_amp=use_amp,
                    norm_q=norm_q)
    rows = []
    for it in items:
        s = out[it.key]
        m = ev.compute_metrics(gts[it.key], s.mean(0), it.miss, s.std(0, ddof=1))
        rows.append((it.key[1], m["PSNR"], m["SSIM"], m["coverage_90"], m["uncertainty_vs_error_Pearson"]))
    arr = np.array([r[1:] for r in rows], float)
    per = {r: float(np.mean([x[1] for x in rows if x[0] == r])) for r in VAL_RECIPES}
    return dict(val_PSNR=float(np.nanmean(arr[:, 0])), val_SSIM=float(np.nanmean(arr[:, 1])),
                val_cov90=float(np.nanmean(arr[:, 2])), val_unc_r=float(np.nanmean(arr[:, 3])),
                **{f"val_PSNR_{k}": v for k, v in per.items()})


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits", default=str(DEFAULT_SPLITS_PATH))
    ap.add_argument("--init-from", default=None, help="Unconditional Restora-Flow checkpoint for warm start")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--finetune-from", default=None,
                    help="Conditional checkpoint (same n_ctx) to start from: EMA weights, fresh optimizer/schedule")
    ap.add_argument("--val-context", default="scarred", choices=["scarred", "clean"],
                    help="Context given to the validation inpainting items (select 'clean' for an oracle-context model)")
    ap.add_argument("--n-ctx", type=int, default=2, help="Number of causal context frames (0 = pure 2D)")
    ap.add_argument("--crop", type=int, default=192)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", default="auto")
    ap.add_argument("--t-repeats", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--known-weight", type=float, default=0.1)
    ap.add_argument("--p-ctx-drop", type=float, default=0.15)
    ap.add_argument("--p-ctx-clean", type=float, default=0.35)
    ap.add_argument("--p-ctx-fill", type=float, default=0.5)
    ap.add_argument("--p-ctx-same-mask", type=float, default=0.5,
                    help="Probability a partially measured context frame shares the target's damage pattern")
    ap.add_argument("--norm-quantiles", default="0.005,0.995",
                    help="Robust per-frame normalisation quantiles over measured pixels ('' = min/max)")
    ap.add_argument("--rot90", action="store_true", help="Enable transposition augmentation (off: scan lines are directional)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-mode", default="default",
                    help="torch.compile mode: default | max-autotune-no-cudagraphs | max-autotune")
    ap.add_argument("--benchmark-bs", default="",
                    help="Comma list of batch sizes: time --benchmark-steps steps for each, print throughput, exit")
    ap.add_argument("--benchmark-steps", type=int, default=60)
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    ap.add_argument("--mask-workers", type=int, default=8)
    ap.add_argument("--mask-buffer", type=int, default=4096)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-images", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-test", action="store_true", help="Tiny run: 60 steps, val every 30")
    return ap.parse_args()


def main():
    a = parse_args()
    if a.smoke_test:
        a.steps, a.val_every, a.save_every, a.val_images, a.mask_buffer = 60, 30, 30, 2, 256
        a.warmup_steps = 10
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if a.benchmark_bs:
        return benchmark(a, device)
    out = Path(a.out_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    splits = create_or_load_splits(IMAGES_DIR, a.splits)["splits"]
    bs = auto_batch_size(device, a.crop, a.grad_checkpoint) if str(a.batch_size) == "auto" else int(a.batch_size)
    if a.smoke_test:
        bs = min(bs, 8)
    norm_q = tuple(float(v) for v in a.norm_quantiles.split(",")) if a.norm_quantiles else None
    cfg = dict(vars(a), batch_size=bs, norm_q=list(norm_q) if norm_q else None, image_size=256, model_type="conditional_cfm", ctx_meas_encoding="tri",
               model_channels=64, num_res_blocks=2, channel_mult="1,1,2,2,4,4",
               attention_resolutions="16,8", use_scale_shift_norm=True, num_heads=4)
    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    json.dump({"splits": splits}, open(out / "splits.json", "w"), indent=2)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"[cond] device={gpu} bs={bs} crop={a.crop} n_ctx={a.n_ctx} steps={a.steps} t_rep={a.t_repeats}", flush=True)

    t0 = time.time()
    masks = GPUMaskBuffer(device, a.crop, size=a.mask_buffer, num_workers=a.mask_workers, seed=a.seed)
    train_loader = CondTrainLoader(splits["train"], device, bs, crop=a.crop, n_ctx=a.n_ctx,
                                   p_ctx_drop=a.p_ctx_drop, p_ctx_clean=a.p_ctx_clean,
                                   p_ctx_fill=a.p_ctx_fill, p_ctx_same_mask=a.p_ctx_same_mask, norm_q=norm_q,
                                   allow_rot90=a.rot90, mask_buffer=masks)
    val_loader = CondTrainLoader(splits["val"], device, min(bs, 32), crop=a.crop, n_ctx=a.n_ctx,
                                 mask_buffer=masks, norm_q=norm_q)
    val_items, val_gts = build_val_items(splits["val"], a.n_ctx, a.val_images, ctx_mode=a.val_context)
    print(f"[cond] data ready in {time.time() - t0:.1f}s: train={train_loader.n} val={val_loader.n} "
          f"val_inpaint_items={len(val_items)}", flush=True)

    model = build_cond_model(cfg, device)
    if a.finetune_from and not a.resume:
        from cond_model import load_cond_model
        src, src_cfg, _ = load_cond_model(a.finetune_from, device, use_ema=True)
        if int(src_cfg.get("n_ctx", -1)) != a.n_ctx:
            raise SystemExit(f"--finetune-from has n_ctx={src_cfg.get('n_ctx')}, but --n-ctx={a.n_ctx}")
        model.load_state_dict(src.state_dict())
        del src
        print(f"[cond] fine-tuning from {a.finetune_from} (EMA weights, step {src_cfg.get('steps')})", flush=True)
    elif a.init_from and not a.resume:
        print("[cond]", init_from_unconditional(model, a.init_from), flush=True)
    ema_model = build_cond_model(cfg, device)
    ema_model.load_state_dict(model.state_dict())
    ema = EMA(model, decay=a.ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay,
                            fused=device.type == "cuda")

    def lr_at(step):
        if step < a.warmup_steps:
            return (step + 1) / a.warmup_steps
        p = min(1.0, (step - a.warmup_steps) / max(1, a.steps - a.warmup_steps))
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    step, best_psnr, best_loss = 0, -1e9, 1e9
    if a.resume:
        ck = torch.load(a.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"], device)
        opt.load_state_dict(ck["optimizer"])
        step = int(ck["global_step"])
        best_psnr, best_loss = ck.get("best_val_psnr", best_psnr), ck.get("best_val_loss", best_loss)
        for _ in range(step):
            sched.step()
        print(f"[cond] resumed from {a.resume} at step {step}", flush=True)

    model = model.to(memory_format=torch.channels_last)
    train_model = model
    if a.compile:
        try:
            train_model = torch.compile(model, mode=a.compile_mode)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] torch.compile failed: {exc}")
    amp_dtype = torch.bfloat16

    def save(name):
        torch.save({"global_step": step, "epoch": step, "model": model.state_dict(), "ema": ema.state_dict(),
                    "optimizer": opt.state_dict(), "best_val_psnr": best_psnr, "best_val_loss": best_loss,
                    "config": cfg}, out / "checkpoints" / name)

    hist_path = out / "metrics_history.csv"
    fields = None
    run_loss, run_n, t_last = torch.zeros((), device=device), 0, time.time()
    t_loop, step0 = time.time(), step

    def eta_str():
        # wall-clock rate since the loop started (includes validation and compile overhead)
        done = step - step0
        if done <= 0:
            return "?"
        sec = (time.time() - t_loop) / done * (a.steps - step)
        h, rem = divmod(int(sec), 3600)
        return f"{h}h{rem // 60:02d}m" if h else f"{rem // 60}m{rem % 60:02d}s"
    while step < a.steps:
        for x1, keep, ctx, ctx_m in train_loader:
            if step >= a.steps:
                break
            model.train()
            with make_autocast(device, a.amp, amp_dtype):
                loss = compute_cond_cfm_loss(train_model, x1, keep, ctx, ctx_m, known_weight=a.known_weight,
                                             t_repeats=a.t_repeats, channels_last=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            opt.step()
            sched.step()
            ema.update(model)
            masks.refresh(2)
            step += 1
            run_loss += loss.detach()  # stays on GPU: no host sync per step
            run_n += 1

            if step % 100 == 0:
                dt = time.time() - t_last
                print(f"step {step:6d} | loss {float(run_loss) / run_n:.5f} | lr {sched.get_last_lr()[0]:.2e} | "
                      f"{dt / 100:.3f} s/step | ETA {eta_str()}", flush=True)
                t_last = time.time()

            if step % a.val_every == 0 or step == a.steps:
                ema.copy_to(ema_model)
                ema_model.eval()
                with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == "cuda" else []):
                    torch.manual_seed(1234)
                    vl, vn = 0.0, 0
                    with torch.no_grad():
                        for _ in range(2):
                            for b in val_loader:
                                with make_autocast(device, a.amp, amp_dtype):
                                    l = compute_cond_cfm_loss(ema_model, *b, known_weight=a.known_weight)
                                vl += float(l) * b[0].shape[0]
                                vn += b[0].shape[0]
                vloss = vl / max(1, vn)
                vm = run_val_inpaint(ema_model, val_items, val_gts, a.n_ctx, device, use_amp=a.amp, norm_q=norm_q)
                row = dict(step=step, train_loss=float(run_loss) / max(1, run_n), val_loss=vloss, **vm,
                           elapsed_min=(time.time() - t0) / 60)
                print("[val] " + " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                            for k, v in row.items()) + f" | ETA {eta_str()}", flush=True)
                if fields is None:
                    fields = list(row)
                    if a.resume is None or not hist_path.exists():
                        with open(hist_path, "w", newline="") as fh:
                            csv.DictWriter(fh, fieldnames=fields).writeheader()
                with open(hist_path, "a", newline="") as fh:
                    csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore").writerow(row)
                if vm["val_PSNR"] > best_psnr:
                    best_psnr = vm["val_PSNR"]
                    save("best_val_psnr.pt")
                if vloss < best_loss:
                    best_loss = vloss
                    save("best_val_loss.pt")
                run_loss, run_n = torch.zeros((), device=device), 0
            if step % a.save_every == 0:
                save("latest.pt")
    save("final.pt")
    save("latest.pt")
    print(f"[cond] done in {(time.time() - t0) / 60:.1f} min | best val PSNR {best_psnr:.3f} | best val loss {best_loss:.5f}")


def benchmark(a, device):
    """Throughput vs batch size on the current GPU (compiled, AMP, real data + masks)."""
    splits = create_or_load_splits(IMAGES_DIR, a.splits)["splits"]
    cfg = dict(n_ctx=a.n_ctx, dropout=a.dropout, grad_checkpoint=a.grad_checkpoint)
    masks = GPUMaskBuffer(device, a.crop, size=a.mask_buffer, num_workers=a.mask_workers, seed=a.seed)
    print(f"{'bs':>5} {'t_rep':>5} {'s/step':>8} {'crops/s':>9} {'peak_GB':>8}", flush=True)
    for bs in [int(b) for b in a.benchmark_bs.split(",") if b]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = build_cond_model(cfg, device).to(memory_format=torch.channels_last)
        ema = EMA(model, decay=a.ema_decay)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, fused=True)
        tm = torch.compile(model, mode=a.compile_mode) if a.compile else model
        loader = CondTrainLoader(splits["train"], device, bs, crop=a.crop, n_ctx=a.n_ctx, mask_buffer=masks)
        it, n, t0 = None, 0, None
        try:
            while n < a.benchmark_steps + 15:
                for x1, keep, ctx, ctx_m in loader:
                    if n == 15:  # exclude compile / warm-up
                        torch.cuda.synchronize()
                        t0 = time.time()
                    with make_autocast(device, a.amp, torch.bfloat16):
                        loss = compute_cond_cfm_loss(tm, x1, keep, ctx, ctx_m, t_repeats=a.t_repeats, channels_last=True)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    ema.update(model)
                    masks.refresh(2)
                    n += 1
                    if n >= a.benchmark_steps + 15:
                        break
            torch.cuda.synchronize()
            dt = (time.time() - t0) / a.benchmark_steps
            print(f"{bs:5d} {a.t_repeats:5d} {dt:8.3f} {bs * a.t_repeats / dt:9.1f} "
                  f"{torch.cuda.max_memory_allocated(device) / 1024 ** 3:8.1f}", flush=True)
        except torch.OutOfMemoryError:
            print(f"{bs:5d} {a.t_repeats:5d}      OOM", flush=True)
        del model, ema, opt, tm, loader
        torch._dynamo.reset()


if __name__ == "__main__":
    main()
