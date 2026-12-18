# Reproducing the results

There are two routes.
- **Route A** evaluates the released checkpoints. It takes about 1 h on one GPU and reproduces every number and figure in [`report/report.md`](report/report.md).
- **Route B** retrains all models from scratch. It takes about 3 h on one B200, or about 1.5 h with the jobs spread over several GPUs.

All commands are plain shell. Run them from the repository root unless a step says `cd $FG`.

## 0. Setup

**Data.** The data is not in this repo; both items come with the challenge.
- `Images/`: the 590 clean SICM images of Challenge 1.2, from [Zenodo record 24306933](https://zenodo.org/records/24306933) (`Images.zip`, CC BY-SA 4.0).
- The challenge `starter_kit/`, which provides `scar.py` and `evaluate.py`.

```bash
git clone https://github.com/Dimonitr/mic-2026-1_2-fill-the-gaps.git && cd mic-2026-1_2-fill-the-gaps
RF=$PWD; FG=$RF/diffusion

# UNet definition used by the flow-matching models (public; only torch + numpy are needed from it)
git clone https://github.com/imigraz/Restora-Flow.git external/Restora-Flow && git -C external/Restora-Flow checkout 00e04a9

export RESTORA_MEDICAL_DIR=$RF/external/Restora-Flow/medical
export IMAGES_DIR=/path/to/Images                 # the 590 challenge images
export STARTER_KIT_DIR=/path/to/starter_kit       # contains scar.py and evaluate.py
KIT=$STARTER_KIT_DIR
A=$RF/integration/fillgaps_adapter.py:FlowCondAdapter   # flow models inside the fillgaps pipeline
W=$RF/weights; C=$RF/weights/calibration

pip install -r requirements.txt                   # after installing PyTorch for your GPU
```
Tested with Python 3.11, PyTorch 2.15 (CUDA 13.2) on an NVIDIA B200. The code needs PyTorch ≥ 2.2.

`config.py` reads `IMAGES_DIR`, `RESTORA_MEDICAL_DIR` and `STARTER_KIT_DIR` from the environment. To change all three at once, set `MIC_ROOT` to a folder containing `Images/`, `Restora-Flow/` and the challenge folder. You can also put `MIC_ROOT = "/your/path"` in a file `local_paths.py` at the repo root; it is gitignored. Environment variables take precedence over it.

## 1. Split (seconds, CPU)

```bash
python integration/make_unified_split.py
```
- **Input:** `diffusion/data/splits.json`. Whole imaging days, or blocks of 20 numbered frames, are never split across sets.
  - train 457: 2020-06-04, 06-09, 06-10, 06-11; 2022-01-25, 02-18, 03-11, 04-12, 04-13, 04-14, 04-20, 04-26; num0000-0039, num0060-0079
  - calib 66: 2020-06-05, 06-17; 2022-04-25; num0040-0059
  - test 67: 2020-06-16; 2022-04-19, 04-22; num0080-0099
- **Output:**
  - `diffusion/data_clean/{train,calib,test}/`: symlinks into `$IMAGES_DIR`, read by the `diffusion/` scripts.
  - `splits_unified.json`: the same lists with absolute paths, read by `train.py` and `train_cond.py` at the repo root. It is generated here and not tracked by git.

## 2. Damaged calibration and test sets (seconds, CPU)

The exact sets used for the report are a release asset:
```bash
cd $FG
curl -L -O https://github.com/Dimonitr/mic-2026-1_2-fill-the-gaps/releases/download/v1.0/unified_scarred_sets.zip
unzip -o unified_scarred_sets.zip    # -> scarred_u_calib/ (132 images), scarred_u_test/ (201 images)
```
Or regenerate them with the starter kit:
```bash
cd $FG
python "$KIT/scar.py" data_clean/calib scarred_u_calib --mode random --k 1-3 --max-coverage 0.6 --variants 2 --seed 1
python "$KIT/scar.py" data_clean/test  scarred_u_test  --mode random --k 1-3 --max-coverage 0.6 --variants 3 --seed 2
```
Each set has 1–3 combined `scar.py` damage types per image, covering at most 60 %. The test set is 67 frames × 3 variants = 201 images.

## 3. Route A: evaluate the released checkpoints

Download the release assets into `weights/`: `flow_2d.pt`, `flow_25d_clean.pt`, `flow_25d_rec.pt`, `diffusion_2d.pt`, `diffusion_25d.pt` and `pconv.pt`. The fitted std multipliers are already in `weights/calibration/`. For example:
```bash
gh release download v1.0 --repo Dimonitr/mic-2026-1_2-fill-the-gaps --dir $W --pattern '*.pt'
# or, without the GitHub CLI:
for f in flow_2d flow_25d_clean flow_25d_rec diffusion_2d diffusion_25d pconv; do
  curl -L -o $W/$f.pt https://github.com/Dimonitr/mic-2026-1_2-fill-the-gaps/releases/download/v1.0/$f.pt
done
```

### 3a. Main table (201 test images)
```bash
cd $FG
# diffusion: 16 samples x 50 sampling steps
for M in diffusion_2d diffusion_25d; do
  python predict.py --ckpt $W/$M.pt --manifest scarred_u_test/manifest.csv --out pred_u/test_$M \
      --batch 16 --amp --calibration $C/$M.json --save-samples
  python "$KIT/evaluate.py" --manifest scarred_u_test/manifest.csv --recon pred_u/test_$M/recon --uncertainty pred_u/test_$M/std
done
# flow matching: 16 samples x 32 Euler steps
for M in flow_2d flow_25d_clean flow_25d_rec; do
  python predict.py --adapter $A --adapter-args "{\"ckpt\": \"$W/$M.pt\"}" --manifest scarred_u_test/manifest.csv \
      --out pred_u/test_$M --steps 32 --batch 16 --calibration $C/$M.json --save-samples
  python "$KIT/evaluate.py" --manifest scarred_u_test/manifest.csv --recon pred_u/test_$M/recon --uncertainty pred_u/test_$M/std
done
# baselines (no uncertainty map)
python baseline_interp.py --manifest scarred_u_test/manifest.csv --out pred_u/test_interp
python "$KIT/evaluate.py" --manifest scarred_u_test/manifest.csv --recon pred_u/test_interp/recon
python pconv_baseline.py predict --ckpt $W/pconv.pt --manifest scarred_u_test/manifest.csv --out pred_u/test_pconv
python "$KIT/evaluate.py" --manifest scarred_u_test/manifest.csv --recon pred_u/test_pconv/recon
```
- **Context:** in `predict.py`, 2.5D models read the clean previous frames from the source image's folder (`data_clean/test`). Frames are matched by the time stamp in the file name, at most 60 min apart.
- **Expected numbers:** see Table U1 in the report. Sampling is stochastic and GPU kernels differ, so expect differences of a few hundredths of a dB.
- **PConv** is deterministic. On CPU its released checkpoint gives the reported 39.71 dB, SSIM 0.9642.

### 3b. Gap sweep, scan planning, rolling time series, panels
```bash
cd $FG
F2="{\"ckpt\": \"$W/flow_2d.pt\", \"ode_steps\": 32}"
F25="{\"ckpt\": \"$W/flow_25d_clean.pt\", \"ode_steps\": 32}"
FR="{\"ckpt\": \"$W/flow_25d_rec.pt\", \"ode_steps\": 32}"
MODELS=(--ckpt $W/diffusion_2d.pt --label Diff-2D --ckpt $W/diffusion_25d.pt --label Diff-2.5D
        --ckpt "adapter:$A" --label Flow-2D --ckpt "adapter:$A" --label Flow-2.5D
        --ckpt $W/pconv.pt --label PConv
        --adapter-args "$F2" --adapter-args "$F25"
        --calibration $C/diffusion_2d.json --calibration $C/diffusion_25d.json
        --calibration $C/flow_2d.json --calibration $C/flow_25d_clean.json --calibration none)

python gap_sweep.py     --images data_clean/test --starter-kit "$KIT" "${MODELS[@]}" --n-frames 16 --steps 50 --amp --out sweep_u
python scan_planning.py --images data_clean/test --starter-kit "$KIT" "${MODELS[@]}" --n-frames 16 --steps 50 --amp --out planning_u
python rolling_eval.py  --images data_clean/test --starter-kit "$KIT" \
    --ckpt $W/diffusion_25d.pt --label Diff-2.5D --ckpt "adapter:$A" --label Flow-2.5D-rec \
    --ckpt "adapter:$A" --label Flow-2.5D --ckpt $W/diffusion_2d.pt --label Diff-2D \
    --adapter-args "$FR" --adapter-args "$F25" \
    --calibration $C/diffusion_25d.json --calibration $C/flow_25d_rec.json \
    --calibration $C/flow_25d_clean.json --calibration $C/diffusion_2d.json \
    --chain-len 8 --n-chains 4 --steps 50 --amp --out rolling_u
python visualize.py --manifest scarred_u_test/manifest.csv --starter-kit "$KIT" --out figures_u --n 30 \
    --pred pred_u/test_diffusion_2d --label Diff-2D --pred pred_u/test_diffusion_25d --label Diff-2.5D \
    --pred pred_u/test_flow_2d --label Flow-2D --pred pred_u/test_flow_25d_clean --label Flow-2.5D
```
- **Steps:** `--steps` applies to all models; the flow models override it with `ode_steps` in `--adapter-args`.
- **Argument order:** give one `--adapter-args` per `adapter:` checkpoint and one `--calibration` per `--ckpt`, in the order of the checkpoints.
- **PConv:** it has no std map. `--calibration none` is ignored for it, and scan planning runs only the regular and random strategies for it.
- **Resuming:** `gap_sweep.py` and `scan_planning.py` resume from `results.csv` if restarted with the same `--out`.

### 3c. Report tables and figures (seconds, CPU)
```bash
cd $RF && python integration/unified_summary.py      # reads diffusion/pred_u, sweep_u, planning_u, rolling_u -> report/unified/
```

### 3d. Optional: re-fit the std multipliers on the calibration split
The files in `weights/calibration/` were fitted as follows. Each model gets one multiplier, chosen so that 90 % of the missing pixels of the 132 calibration images lie within ±1.645 σ.
```bash
cd $FG
python predict.py --ckpt $W/diffusion_2d.pt --manifest scarred_u_calib/manifest.csv --out pred_u/calib_diffusion_2d --batch 16 --amp
python calibrate.py --manifest scarred_u_calib/manifest.csv --recon pred_u/calib_diffusion_2d/recon \
    --std pred_u/calib_diffusion_2d/std --out $C/diffusion_2d.json
# flow models: the same with --adapter $A --adapter-args "{\"ckpt\": \"$W/flow_2d.pt\"}" --steps 32 instead of --ckpt/--amp
```

## 4. Route B: retrain everything (B200 times)

Flow matching is trained at the repo root, and the jobs depend on each other in order:
```bash
cd $RF
# warm-start prior: unconditional flow matching, 600 epochs (~20 min)
python -u train.py --stack-depth 1 --compile --epochs 600 --splits splits_unified.json --out-dir runs/u_prior_2d
# Flow-2.5D-rec (~50 min)
python -u train_cond.py --n-ctx 2 --steps 14000 --init-from runs/u_prior_2d/checkpoints/best_val_loss.pt --compile \
    --splits splits_unified.json --out-dir runs/u_cond_c2
# Flow-2.5D: fine-tune of Flow-2.5D-rec on clean history (~22 min)
python -u train_cond.py --n-ctx 2 --finetune-from runs/u_cond_c2/checkpoints/best_val_psnr.pt \
    --p-ctx-drop 0.05 --p-ctx-clean 0.95 --p-ctx-fill 0 --val-context clean \
    --steps 6000 --warmup-steps 200 --lr 5e-5 --compile --splits splits_unified.json --out-dir runs/u_cond_clean
# Flow-2D (~45 min; needs only the prior, can run in parallel with the two above)
python -u train_cond.py --n-ctx 0 --steps 12000 --init-from runs/u_prior_2d/checkpoints/best_val_loss.pt --compile \
    --splits splits_unified.json --out-dir runs/u_cond_2d
```
- **Checkpoint:** use `checkpoints/best_val_psnr.pt`. It is chosen by validation inpainting PSNR on the calib split.
- **Batch size:** set automatically from GPU memory (about 88 GB on a B200). Pass `--batch-size 96` to fit two runs on one GPU.

Diffusion and PConv are trained in `diffusion/`. All three runs are independent of each other:
```bash
cd $FG
python train.py --data data_clean/train --val-data data_clean/calib --out runs_u/sicm --starter-kit "$KIT" \
    --mask-pool all --k 1-3 --max-coverage 0.6 --size 192 --steps 30000 --batch 8 --amp --amp-dtype bf16          # ~20 min
python train.py --data data_clean/train --val-data data_clean/calib --out runs_u/sicm25 --starter-kit "$KIT" \
    --mask-pool all --k 1-3 --max-coverage 0.6 --size 192 --steps 30000 --batch 8 --amp --amp-dtype bf16 \
    --context 2 --context-drop 0.2                                                                              # ~20 min
python pconv_baseline.py train --data data_clean/train --val-data data_clean/calib --out runs_u/pconv --starter-kit "$KIT" \
    --mask-pool all --k 1-3 --max-coverage 0.6 --size 192 --batch 16 --steps 30000                               # ~8 min
```

Then point `weights/` at the new checkpoints, re-fit the calibration (3d), and run Route A (3a–3c):
```bash
ln -sf $RF/runs/u_cond_2d/checkpoints/best_val_psnr.pt    $W/flow_2d.pt
ln -sf $RF/runs/u_cond_clean/checkpoints/best_val_psnr.pt $W/flow_25d_clean.pt
ln -sf $RF/runs/u_cond_c2/checkpoints/best_val_psnr.pt    $W/flow_25d_rec.pt
ln -sf $FG/runs_u/sicm/last.pt   $W/diffusion_2d.pt
ln -sf $FG/runs_u/sicm25/last.pt $W/diffusion_25d.pt
ln -sf $FG/runs_u/pconv/last.pt  $W/pconv.pt
```
The released checkpoints are these files with the optimiser state (and, for EMA models, the raw non-EMA weights) removed. The inference weights are bit-identical.

## Release assets

| File | Size | What |
|---|---:|---|
| `flow_2d.pt` | 124 MB | Flow-2D, EMA weights, step 12000 |
| `flow_25d_clean.pt` | 124 MB | Flow-2.5D (clean history), EMA weights, step 6000 of the fine-tune |
| `flow_25d_rec.pt` | 124 MB | Flow-2.5D-rec (recursive history), EMA weights, step 14000 |
| `diffusion_2d.pt` | 253 MB | Diff-2D, EMA weights, step 30000 |
| `diffusion_25d.pt` | 253 MB | Diff-2.5D, EMA weights, step 30000 |
| `pconv.pt` | 46 MB | PConv baseline, step 30000 |
| `unified_scarred_sets.zip` | 22 MB | the exact damaged calibration (132) and test (201) sets, with masks and manifests. Derived from the SICM images dataset (Ayar et al., Zenodo 24306933) and shared under CC BY-SA 4.0 |
| `SHA256SUMS` | – | checksums of the files above |
