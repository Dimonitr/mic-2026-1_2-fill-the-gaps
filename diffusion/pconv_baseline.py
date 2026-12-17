#!/usr/bin/env python3
"""Partial-convolution U-Net baseline (the challenge authors' approach, re-implemented).

Trains on the same clean split and the same on-the-fly masks as train.py, and writes predictions
in the same recon/ layout as predict.py, so evaluate.py, visualize.py (as another --pred),
gap_sweep.py and scan_planning.py (as another --ckpt) can score it. It gives ONE deterministic
reconstruction and no uncertainty map, like the original method. See fillgaps/pconv.py for what
follows the paper and what had to be assumed (no code was published with it).

Train:
  python pconv_baseline.py train --data data/train --val-data data/calib --out runs/pconv \\
      --starter-kit "$KIT" --mask-pool all --k 1-3 --max-coverage 0.6 --size 192 --steps 30000
Predict a scarred test set:
  python pconv_baseline.py predict --ckpt runs/pconv/last.pt --manifest scarred_test/manifest.csv \\
      --out pred_test_pconv
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fillgaps.common import pick_device
from fillgaps.data import (DEFAULT_POOL, EXTS, InpaintDataset, MaskSampler, list_images, match_layout,
                           read_image, read_mask, read_raw, write_float_tif)
from fillgaps.pconv import PConvUNet, load_pconv, pconv_inpaint, pconv_loss


def train(a):
    torch.manual_seed(a.seed)
    device = pick_device(a.device)
    out = Path(a.out)
    (out / "previews").mkdir(parents=True, exist_ok=True)
    k = tuple(int(x) for x in a.k.split("-")) if "-" in a.k else (int(a.k), int(a.k))
    masks = MaskSampler(a.mask_pool, k=k, starter_kit=a.starter_kit, min_cov=a.min_coverage,
                        max_cov=a.max_coverage)
    files = list_images(a.data)
    ds = InpaintDataset(files, size=a.size, masks=masks, length=max(len(files), a.batch * 50), seed=a.seed)
    pv = InpaintDataset(list_images(a.val_data) if a.val_data else files[:4], size=a.size, masks=masks,
                        augment=False, seed=12345)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                    pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    model = PConvUNet(base=a.base, dropout=a.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=a.decay_every, gamma=a.decay)
    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step = ck["step"]
        print(f"resumed at step {step}")
    print(f"{len(files)} training images, device {device}, masks from "
          f"{'scar.py' if masks.scar else 'built-in'}: {masks.pool}; "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters")
    (out / "config.json").write_text(json.dumps(vars(a), indent=2, default=str))

    def save():
        torch.save({"arch": "pconv", "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": step, "model_config": model.config,
                    "train_args": vars(a)}, out / "last.pt")

    def preview():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        model.eval()
        items = [pv[i] for i in range(min(4, len(pv.files)))]
        gt, m, _ = (torch.stack(z).to(device) for z in zip(*items))
        with torch.no_grad():
            pred = model(gt * (1 - m), m)
        comp = (pred * m + gt * (1 - m)).cpu().numpy()
        gt, m = gt.cpu().numpy(), m.cpu().numpy()
        cmap = plt.get_cmap("afmhot").copy()
        cmap.set_bad("tab:blue")
        fig, ax = plt.subplots(len(comp), 3, figsize=(9, 3 * len(comp)), squeeze=False)
        for i in range(len(comp)):
            for j, (im, t) in enumerate([(np.where(m[i, 0] > .5, np.nan, gt[i, 0]), "input (blue = missing)"),
                                         (comp[i, 0], "partial-conv U-Net"), (gt[i, 0], "ground truth")]):
                ax[i, j].imshow(im, cmap=cmap, vmin=-1, vmax=1)
                ax[i, j].set_title(t)
                ax[i, j].axis("off")
        fig.tight_layout()
        fig.savefig(out / "previews" / f"step{step:07d}.png", dpi=80)
        plt.close(fig)
        model.train()

    log = open(out / "log.csv", "a")
    model.train()
    t0, run = time.time(), []
    while step < a.steps:
        for gt, m, _ in dl:
            gt, m = gt.to(device), m.to(device)
            pred = model(gt * (1 - m), m)
            loss = pconv_loss(pred, gt, m, a.w_hole, a.w_valid, a.w_ssim)
            if not torch.isfinite(loss):
                print(f"[warn] step {step}: non-finite loss, batch skipped")
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run.append(loss.item())
            if step % a.log_every == 0:
                print(f"step {step:7d}  loss {np.mean(run):.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                      f"{a.log_every / (time.time() - t0):.2f} it/s", flush=True)
                log.write(f"{step},{np.mean(run):.6f}\n")
                log.flush()
                run, t0 = [], time.time()
            if step % a.ckpt_every == 0 or step == a.steps:
                save()
            if step % a.preview_every == 0 or step == a.steps:
                preview()
            if step >= a.steps:
                break
    save()
    print(f"done: {out / 'last.pt'}")


def predict(a):
    device = pick_device(a.device)
    model, _ = load_pconv(a.ckpt, device)
    out = Path(a.out)
    jobs = []
    if a.manifest:
        base = Path(a.manifest).parent
        for r in csv.DictReader(open(a.manifest, newline="")):
            jobs.append((Path(r["output"]).stem, base / r["output"], base / r["mask"]))
    else:
        for p in sorted(q for q in Path(a.input).iterdir() if q.suffix.lower() in EXTS):
            mp = Path(a.masks) / f"{p.stem}_mask.png"
            if mp.exists():
                jobs.append((p.stem, p, mp))
    info = []
    t0 = time.time()
    for i, (name, ip, mp) in enumerate(jobs):
        img = read_image(ip)
        miss = read_mask(mp, img.shape)
        rec = pconv_inpaint(model, img, miss, device)
        write_float_tif(out / "recon" / f"{name}.tif", match_layout(rec, read_raw(ip)))
        info.append({"name": name, "missing": float(miss.mean())})
        if (i + 1) % 25 == 0 or i + 1 == len(jobs):
            print(f"[{i + 1}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    (out / "predict_info.json").write_text(json.dumps({"args": vars(a), "images": info}, indent=1))
    print(f"done -> {out / 'recon'}  (no std map: this method has no uncertainty)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--val-data")
    t.add_argument("--out", required=True)
    t.add_argument("--starter-kit")
    t.add_argument("--mask-pool", default=DEFAULT_POOL)
    t.add_argument("--k", default="1-2")
    t.add_argument("--min-coverage", type=float, default=0.05)
    t.add_argument("--max-coverage", type=float, default=0.8)
    t.add_argument("--size", type=int, default=192)
    t.add_argument("--batch", type=int, default=16, help="16 as in the paper")
    t.add_argument("--steps", type=int, default=30000)
    t.add_argument("--lr", type=float, default=5e-4, help="5e-4 as in the paper")
    t.add_argument("--decay", type=float, default=0.96, help="exponential lr decay factor (paper: 0.96)")
    t.add_argument("--decay-every", type=int, default=1000, help="steps between decays")
    t.add_argument("--base", type=int, default=64)
    t.add_argument("--dropout", type=float, default=0.2)
    t.add_argument("--w-hole", type=float, default=1.0)
    t.add_argument("--w-valid", type=float, default=0.1)
    t.add_argument("--w-ssim", type=float, default=0.5)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--ckpt-every", type=int, default=2000)
    t.add_argument("--preview-every", type=int, default=5000)
    t.add_argument("--resume")
    t.add_argument("--device")
    t.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("predict")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--manifest")
    p.add_argument("--input")
    p.add_argument("--masks")
    p.add_argument("--out", required=True)
    p.add_argument("--device")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a)
    else:
        if not a.manifest and not (a.input and a.masks):
            ap.error("give --manifest, or --input and --masks")
        predict(a)


if __name__ == "__main__":
    main()
