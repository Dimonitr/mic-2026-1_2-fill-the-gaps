#!/usr/bin/env python3
"""Train the diffusion inpainting model on clean images.

Masks are drawn fresh for every training example, so you only need a folder of CLEAN images
(the training split made by prepare_splits.py). Example:

  python train.py --data data/train --out runs/sicm --starter-kit ../starter_kit \
                  --steps 60000 --batch 8

Resume after a disconnect (Colab):   add --resume runs/sicm/last.pt
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fillgaps.common import EMA, pick_device
from fillgaps.data import DEFAULT_POOL, InpaintDataset, MaskSampler, list_images
from fillgaps.diffusion import Diffusion
from fillgaps.model import UNet


def save_preview(path, model, diff, ds, device, n=4, steps=25):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = torch.Generator(device=device).manual_seed(0)
    torch.manual_seed(0)
    idx = list(range(len(ds.files)))
    if ds.k:   # show frames that have previous frames first
        idx.sort(key=lambda i: ds.ctx[ds.files[i]][0] is None)
    items = [ds[i] for i in idx[:n]]
    gt, m, ex = (torch.stack(z).to(device) for z in zip(*items))
    out = diff.sample(model, gt, m, steps=steps, generator=g, extra=ex).cpu().numpy()
    gt, m = gt.cpu().numpy(), m.cpu().numpy()
    fig, ax = plt.subplots(len(out), 3, figsize=(9, 3 * len(out)), squeeze=False)
    for i in range(len(out)):
        cmap = plt.get_cmap("afmhot").copy()
        cmap.set_bad("tab:blue")                     # missing pixels shown in blue
        for j, (im, title) in enumerate([(np.where(m[i, 0] > 0.5, np.nan, gt[i, 0]), "input (blue = missing)"),
                                         (out[i, 0], "diffusion sample"), (gt[i, 0], "ground truth")]):
            ax[i, j].imshow(im, cmap=cmap, vmin=-1, vmax=1)
            ax[i, j].set_title(title)
            ax[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder of clean training images")
    ap.add_argument("--val-data", help="optional folder of clean images for preview pictures")
    ap.add_argument("--out", required=True, help="run folder (checkpoints, previews, log)")
    ap.add_argument("--starter-kit", help="starter_kit folder, to use scar.py for the masks")
    ap.add_argument("--mask-pool", default=DEFAULT_POOL,
                    help=f"comma-separated damage types (default {DEFAULT_POOL}). With --starter-kit, "
                         "any scar.py type also works, e.g. lines,blobs,lakes; 'all' = every scar.py type")
    ap.add_argument("--k", default="1-2", help="how many damage types to combine per mask, e.g. 1-2")
    ap.add_argument("--min-coverage", type=float, default=0.05)
    ap.add_argument("--max-coverage", type=float, default=0.8)
    ap.add_argument("--size", type=int, default=256, help="training crop size")
    ap.add_argument("--context", type=int, default=0,
                    help="2.5D: number of previous frames of the time series given as context (0 = plain 2D)")
    ap.add_argument("--context-drop", type=float, default=0.2,
                    help="share of training examples where the context is hidden, so the model also works without it")
    ap.add_argument("--max-gap-min", type=float, default=60.0,
                    help="frames further apart than this (minutes) do not count as consecutive")
    ap.add_argument("--rot90", action="store_true", help="also transpose images (mixes scan directions)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--base", type=int, default=64, help="U-Net width (64 default, 32 for a small/fast model)")
    ap.add_argument("--mults", default="1,2,4,8", help="channel multipliers per level")
    ap.add_argument("--num-res", type=int, default=2)
    ap.add_argument("--attn-levels", default="3", help="levels with self-attention (0 = full res)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--T", type=int, default=1000, help="diffusion steps during training")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--amp", action="store_true", help="mixed precision on CUDA (faster, less memory)")
    ap.add_argument("--amp-dtype", choices=["fp16", "bf16"], default="fp16",
                    help="bf16 is more robust (no overflow) on GPUs that support it: A100, H100, RTX 30xx/40xx, L4")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--preview-every", type=int, default=5000)
    ap.add_argument("--resume", help="checkpoint to continue from (e.g. runs/x/last.pt)")
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = pick_device(a.device)
    out = Path(a.out)
    (out / "previews").mkdir(parents=True, exist_ok=True)

    files = list_images(a.data)
    k = tuple(int(x) for x in a.k.split("-")) if "-" in a.k else (int(a.k), int(a.k))
    masks = MaskSampler(a.mask_pool, k=k, starter_kit=a.starter_kit,
                        min_cov=a.min_coverage, max_cov=a.max_coverage)
    ctx_kw = dict(context=a.context, context_drop=a.context_drop, max_gap_min=a.max_gap_min)
    ds = InpaintDataset(files, size=a.size, masks=masks, rot90=a.rot90,
                        length=max(len(files), a.batch * 50), seed=a.seed, **ctx_kw)
    pv_files = list_images(a.val_data) if a.val_data else files
    preview_ds = InpaintDataset(pv_files, size=a.size, masks=masks, augment=False, seed=12345, **ctx_kw)
    if a.context:
        print(f"2.5D: {a.context} context frames; {ds.frames_with_context()} of {len(files)} training "
              f"images have a previous frame")
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                    pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    print(f"{len(files)} training images, device {device}, masks from "
          f"{'scar.py' if masks.scar else 'built-in'}: {masks.pool}")

    cfg = dict(in_ch=3 + 2 * a.context, out_ch=1, base=a.base, mults=tuple(int(x) for x in a.mults.split(",")),
               num_res=a.num_res, attn_levels=tuple(int(x) for x in a.attn_levels.split(",") if x != ""),
               dropout=a.dropout)
    model = UNet(**cfg).to(device)
    ema = EMA(model, a.ema)
    diff = Diffusion(a.T, device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    use_amp = a.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if a.amp_dtype == "bf16" else torch.float16
    if use_amp and a.amp_dtype == "bf16" and not torch.cuda.is_bf16_supported():
        print("[warn] this GPU has no bf16, using fp16")
        amp_dtype = torch.float16
    # the gradient scaler is only needed for fp16 (bf16 has the same range as fp32)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    bad = bad_total = 0
    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from {a.resume} at step {step}")
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters")
    (out / "config.json").write_text(json.dumps({**vars(a), "model_config": cfg}, indent=2))

    def save(name):
        torch.save({"model": model.state_dict(), "ema": ema.model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "model_config": cfg, "T": a.T, "context": a.context,
                    "max_gap_min": a.max_gap_min, "train_args": vars(a)}, out / name)

    log = open(out / "log.csv", "a")
    t0, running = time.time(), []
    model.train()
    while step < a.steps:
        for gt, m, ex in dl:
            gt, m, ex = (z.to(device, non_blocking=True) for z in (gt, m, ex))
            lr = a.lr * min(1.0, (step + 1) / a.warmup)
            for gparam in opt.param_groups:
                gparam["lr"] = lr
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = diff.loss(model, gt, m, ex)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                # skip this batch instead of crashing; stop only if it keeps happening
                bad += 1
                bad_total += 1
                print(f"[warn] step {step}: non-finite loss, batch skipped ({bad_total} so far)", flush=True)
                if bad >= 20:
                    raise RuntimeError("loss is NaN/inf for 20 batches in a row: try --amp-dtype bf16, "
                                       "no --amp, or a lower --lr (e.g. 5e-5)")
                continue
            bad = 0
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            # short EMA warm-up so early checkpoints are usable
            ema.update(model, decay=min(a.ema, (1 + step) / (10 + step)))
            step += 1
            running.append(loss.item())
            if step % a.log_every == 0:
                dt = time.time() - t0
                msg = f"step {step:7d}  loss {np.mean(running):.4f}  lr {lr:.2e}  {a.log_every / dt:.2f} it/s"
                print(msg, flush=True)
                log.write(f"{step},{np.mean(running):.6f},{lr:.3e}\n")
                log.flush()
                running, t0 = [], time.time()
            if step % a.ckpt_every == 0 or step == a.steps:
                save("last.pt")
            if step % a.preview_every == 0 or step == a.steps:
                save_preview(out / "previews" / f"step{step:07d}.png", ema.model, diff, preview_ds, device)
            if step >= a.steps:
                break
    save("last.pt")
    print(f"done: {out / 'last.pt'}")


if __name__ == "__main__":
    main()
