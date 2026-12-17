# Unified comparison: flow matching vs diffusion (one split, one pipeline)

Goal: all models are trained on the same frames, scored on the same scarred test images, and
evaluated with the same code (the diffusion repo's `predict.py` / `calibrate.py` / `gap_sweep.py` /
`scan_planning.py` / `rolling_eval.py`, plus the starter kit's `evaluate.py`).

| Label | Model | Trained by | Checkpoint |
|---|---|---|---|
| `Diff-2D` | diffusion, single frame | `fillgaps train.py` | `$FG/runs_u/sicm/last.pt` |
| `Diff-2.5D` | diffusion, clean t-1, t-2 | `fillgaps train.py --context 2` | `$FG/runs_u/sicm25/last.pt` |
| `Flow-2D` | flow matching, single frame | `train_cond.py --n-ctx 0` | `$RF/runs/u_cond_2d/checkpoints/best_val_psnr.pt` |
| `Flow-2.5D` | flow matching, clean t-1, t-2 | `train_cond.py` fine-tune, clean history | `$RF/runs/u_cond_clean/checkpoints/best_val_psnr.pt` |
| `Flow-2.5D-rec` | flow matching, mixed history (deployment) | `train_cond.py --n-ctx 2` | `$RF/runs/u_cond_c2/checkpoints/best_val_psnr.pt` |
| `Interp` | column-wise linear interpolation | `baseline_interp.py` | none |

`Diff-2.5D` and `Flow-2.5D` are the direct pair: both use clean previous frames.
`Flow-2.5D-rec` uses its own earlier reconstructions as history; it belongs in `rolling_eval.py`.

## 0. Why the folders were rebuilt (read first)

`fillgaps-diffusion_for_Dima/data/{train,calib,test}` do **not** match `data/splits.json`.
- `prepare_splits.py` copies into existing folders and never clears them, so files from earlier split runs stay behind.
- The folders hold 562 / 116 / 117 files; `splits.json` lists 457 / 66 / 67.
- 54 of the 67 `splits.json` test frames are also in `data/train`. test ∩ train = 98 files, calib ∩ train = 97.
- The current diffusion checkpoints (`runs/sicm`, `runs/sicm25`, trained on `data/train`) and the
  test numbers in the deck (351 = 117 × 3 scarred images) are therefore affected by leakage.
- `splits.json` itself is clean: 590 unique files, each in exactly one split.

`integration/make_unified_split.py` rebuilds everything from `splits.json` only:
- `fillgaps-diffusion_for_Dima/data_clean/{train,calib,test}/`: symlinks to `MIC_2026/Images`, named as in `splits.json`.
- `restora_flow_1_2/splits_unified.json`: the same lists in our format, with `strict_date_split: true` and val = calib.

**Do not use any older checkpoint (ours or the diffusion ones) for unified numbers.** All of them
saw some unified test frames during training. Our old split had 2020-06-16 and 2022-04-22 in train;
both are unified test dates.

Unified split (whole days / blocks of 20 frames):
- train 457: 2020-06-04, 06-09, 06-10, 06-11; 2022-01-25, 02-18, 03-11, 04-12, 04-13, 04-14, 04-20, 04-26; num0000-0039, num0060-0079
- calib 66: 2020-06-05, 06-17; 2022-04-25; num0040-0059
- test 67: 2020-06-16; 2022-04-19, 04-22; num0080-0099

## 1. Setup (every shell)

```bash
module load any/python/3.8.3-conda; conda activate hackathon
MIC=/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026
RF=$MIC/restora_flow_1_2
FG=$MIC/fillgaps-diffusion_for_Dima
KIT="$MIC/2026_ML_for_Microscopy/1. Data Analysis & Reconstruction/1.2_Fill the Gaps: Probabilistic Microscopy Inpainting and Scan Prediction/starter_kit"
A=$RF/integration/fillgaps_adapter.py:FlowCondAdapter
SPLITS=$RF/splits_unified.json
```

The split files are already built. To rebuild them (login node, seconds):
```bash
cd $RF && python integration/make_unified_split.py --diffusion-dir $FG
```
On another machine: first edit `MIC_ROOT` in `config.py`, then run the same command.

## 2. Training (B200)

Times are from earlier runs on one B200. The step counts are trimmed to the earlier best steps
(14k for 2.5D, 11k for 2D) to save time. Two runs can share the B200.
- Flow-matching runs use ~88 GB at the auto batch size. Add `--batch-size 96` to run two at once.
- The diffusion runs (batch 8) are small.

**Terminal 1: flow matching** (run in order; each step needs the one before it)
```bash
cd $RF
# A. unconditional prior, used only as the warm start (~20 min at 600 epochs)
python -u train.py --stack-depth 1 --compile --epochs 600 --splits $SPLITS --out-dir runs/u_prior_2d
# B. smoke test (~2 min)
python -u train_cond.py --smoke-test --n-ctx 2 --init-from runs/u_prior_2d/checkpoints/best_val_loss.pt --splits $SPLITS --out-dir runs/u_smoke
# C. Flow-2.5D-rec (~55 min)
python -u train_cond.py --n-ctx 2 --steps 14000 --init-from runs/u_prior_2d/checkpoints/best_val_loss.pt --compile --splits $SPLITS --out-dir runs/u_cond_c2
# D. Flow-2.5D (clean history), fine-tuned from C (~25 min)
python -u train_cond.py --n-ctx 2 --finetune-from runs/u_cond_c2/checkpoints/best_val_psnr.pt \
    --p-ctx-drop 0.05 --p-ctx-clean 0.95 --p-ctx-fill 0 --val-context clean \
    --steps 6000 --warmup-steps 200 --lr 5e-5 --compile --splits $SPLITS --out-dir runs/u_cond_clean
# E. Flow-2D (~45 min); can run in a second terminal together with C (add --batch-size 96 to both)
python -u train_cond.py --n-ctx 0 --steps 12000 --init-from runs/u_prior_2d/checkpoints/best_val_loss.pt --compile --splits $SPLITS --out-dir runs/u_cond_2d
```
After A, check that `runs/u_prior_2d/splits.json` has 457 / 66 / 67 entries:
```bash
python -c "import json;s=json.load(open('runs/u_prior_2d/splits.json'));s=s.get('splits',s);print({k:len(v) for k,v in s.items() if isinstance(v,list)})"
```

**Terminal 2: diffusion** (same settings as the deck's `runs/sicm*`, only the data folders change)
```bash
cd $FG
python train.py --data data_clean/train --val-data data_clean/calib --out runs_u/sicm --starter-kit "$KIT" \
    --mask-pool all --k 1-3 --max-coverage 0.6 --size 192 --steps 30000 --batch 8 --amp
python train.py --data data_clean/train --val-data data_clean/calib --out runs_u/sicm25 --starter-kit "$KIT" \
    --mask-pool all --k 1-3 --max-coverage 0.6 --size 192 --steps 30000 --batch 8 --amp \
    --context 2 --context-drop 0.2
```
- The two diffusion runs are independent, so they can also run at the same time.
- Check the it/s in the first log lines. If 30k steps do not fit before the deadline, lower `--steps`.
- `--resume runs_u/sicm/last.pt` continues a stopped run.

## 3. Scarred calibration and test sets (once, CPU, seconds)

```bash
cd $FG
python "$KIT/scar.py" data_clean/calib scarred_u_calib --mode random --k 1-3 --max-coverage 0.6 --variants 2 --seed 1
python "$KIT/scar.py" data_clean/test  scarred_u_test  --mode random --k 1-3 --max-coverage 0.6 --variants 3 --seed 2
```
- This gives 132 calibration and 201 test scarred images.
- The masks are drawn from all `scar.py` types, 1–3 combined, covering at most 60 %. Both model families were trained on this range.

## 4. Predict → calibrate → evaluate (every model, same files)

**Diffusion** (50 DDIM steps, as in the deck):
```bash
cd $FG
for M in sicm sicm25; do
  python predict.py --ckpt runs_u/$M/last.pt --manifest scarred_u_calib/manifest.csv --out pred_u/calib_$M --amp
  python calibrate.py --manifest scarred_u_calib/manifest.csv --recon pred_u/calib_$M/recon --std pred_u/calib_$M/std --out runs_u/$M/calibration.json
  python predict.py --ckpt runs_u/$M/last.pt --manifest scarred_u_test/manifest.csv --out pred_u/test_$M --amp \
      --calibration runs_u/$M/calibration.json --save-samples
  python "$KIT/evaluate.py" --manifest scarred_u_test/manifest.csv --recon pred_u/test_$M/recon --uncertainty pred_u/test_$M/std
done
```

**Flow matching** (32 Euler steps, K = 16; `--steps` sets the ODE steps):
```bash
cd $FG
for M in u_cond_2d u_cond_clean u_cond_c2; do
  ARGS="{\"ckpt\": \"$RF/runs/$M/checkpoints/best_val_psnr.pt\"}"
  python predict.py --adapter $A --adapter-args "$ARGS" --manifest scarred_u_calib/manifest.csv --out pred_u/calib_$M --steps 32 --batch 16
  python calibrate.py --manifest scarred_u_calib/manifest.csv --recon pred_u/calib_$M/recon --std pred_u/calib_$M/std --out $RF/runs/$M/calibration_fillgaps.json
  python predict.py --adapter $A --adapter-args "$ARGS" --manifest scarred_u_test/manifest.csv --out pred_u/test_$M --steps 32 --batch 16 \
      --calibration $RF/runs/$M/calibration_fillgaps.json --save-samples
  python "$KIT/evaluate.py" --manifest scarred_u_test/manifest.csv --recon pred_u/test_$M/recon --uncertainty pred_u/test_$M/std
done
```
- In `predict.py` every 2.5D model gets **clean** previous frames, taken from the source image's folder (`data_clean/test`). This is the clean-context setting for both families.
- `u_cond_c2` here is "the deployment model given clean history". Its recursive use is tested in §6.

**Baseline and figures:**
```bash
cd $FG
python baseline_interp.py --manifest scarred_u_test/manifest.csv --out pred_u/test_interp
python "$KIT/evaluate.py" --manifest scarred_u_test/manifest.csv --recon pred_u/test_interp/recon
python visualize.py --manifest scarred_u_test/manifest.csv --starter-kit "$KIT" --out figures_u --n 30 \
    --pred pred_u/test_sicm --label Diff-2D --pred pred_u/test_sicm25 --label Diff-2.5D \
    --pred pred_u/test_u_cond_2d --label Flow-2D --pred pred_u/test_u_cond_clean --label Flow-2.5D
```
Each `evaluate.py` run writes `<pred>/recon/evaluation.csv`, one row per image. Use these for the main table.
`figures_u/per_damage.csv` and `figures_u/per_level.csv` give the per-damage breakdown.

## 5. Gap sweep and scan planning (all models in one run)

`--steps` applies to every model. The flow models override it with `ode_steps` in `--adapter-args`.
- Give one `--adapter-args` per adapter checkpoint, in order.
- Give one `--calibration` per `--ckpt`, in order.

```bash
cd $FG
F2="{\"ckpt\": \"$RF/runs/u_cond_2d/checkpoints/best_val_psnr.pt\", \"ode_steps\": 32}"
F25="{\"ckpt\": \"$RF/runs/u_cond_clean/checkpoints/best_val_psnr.pt\", \"ode_steps\": 32}"
MODELS=(--ckpt runs_u/sicm/last.pt --label Diff-2D --ckpt runs_u/sicm25/last.pt --label Diff-2.5D
        --ckpt "adapter:$A" --label Flow-2D --ckpt "adapter:$A" --label Flow-2.5D
        --adapter-args "$F2" --adapter-args "$F25"
        --calibration runs_u/sicm/calibration.json --calibration runs_u/sicm25/calibration.json
        --calibration $RF/runs/u_cond_2d/calibration_fillgaps.json --calibration $RF/runs/u_cond_clean/calibration_fillgaps.json)
python gap_sweep.py     --images data_clean/test --starter-kit "$KIT" "${MODELS[@]}" --n-frames 16 --steps 50 --amp --out sweep_u
python scan_planning.py --images data_clean/test --starter-kit "$KIT" "${MODELS[@]}" --n-frames 16 --steps 50 --amp --out planning_u
```

## 6. Recursive (rolling) evaluation

This compares the 2.5D models when their history is their own earlier output.

```bash
cd $FG
FR="{\"ckpt\": \"$RF/runs/u_cond_c2/checkpoints/best_val_psnr.pt\", \"ode_steps\": 32}"
python rolling_eval.py --images data_clean/test --starter-kit "$KIT" \
    --ckpt runs_u/sicm25/last.pt --label Diff-2.5D --ckpt "adapter:$A" --label Flow-2.5D-rec \
    --ckpt "adapter:$A" --label Flow-2.5D --ckpt runs_u/sicm/last.pt --label Diff-2D \
    --adapter-args "$FR" --adapter-args "$F25" \
    --calibration runs_u/sicm25/calibration.json --calibration $RF/runs/u_cond_c2/calibration_fillgaps.json \
    --calibration $RF/runs/u_cond_clean/calibration_fillgaps.json --calibration runs_u/sicm/calibration.json \
    --chain-len 8 --n-chains 4 --steps 50 --amp --out rolling_u
```
- In this pipeline, previous frames carry no per-pixel mask. The adapter therefore marks every pixel of an existing context frame as measured (code 1), and the diffusion models see the same thing. Pass `"ctx_code": 0.5` in the adapter args to mark recursive history as "filled" instead. That is an ablation; the default matches the diffusion setting.
- The masks are drawn independently per frame, so a gap rarely overlaps the gap in the previous frame. That is the easy case for 2.5D.

## 7. Time budget (one B200, start ~20:30 EET, deadline 06:59 EET on Dec 18)

| Block | Time | Run with |
|---|---|---|
| A prior + B smoke test | ~25 min | diffusion training (terminal 2) |
| C Flow-2.5D-rec, then D Flow-2.5D | ~80 min | E Flow-2D (`--batch-size 96` on both) |
| Diffusion 2D + 2.5D, 30k steps each | measure the it/s; ~1–2 h | the flow-matching block |
| §4 predictions, 5 models × (132 + 201) images × 16 samples | ~30–60 min | — |
| §5 sweep + planning, §6 rolling | ~1 h | — |

## 8. Adapter notes (`integration/fillgaps_adapter.py`)

- **Target normalisation.** The diffusion pipeline maps the 0.5 / 99.5 % percentiles of the measured pixels to ±1. That is our `norm_q = (0.005, 0.995)`. The adapter only clips to ±3, as in our training. Checked on the login node: the condition tensor equals ours (max difference 2e-7).
- **Context normalisation.** The pipeline normalises context frames with the target's statistics. The adapter re-normalises each frame by its own quantiles, as in our training (an affine-invariant step). It computes the quantiles on the padded frame, so the reflected border rows enter them; the effect is negligible.
- **Padding.** `downsample_factor = 32`. `max_gap_min = 60`, so context frames are previous frames at most 60 min apart, found by the time stamp in the file name.
- **CPU check passed.** One slide example, K = 2, 16 steps, clean context 2/2, `cond_clean_c2` (old split, so this frame was in that model's training set): 44.5 dB on the missing pixels.
- **Adapter args.** `ckpt` (required), `ode_steps`, `solver` (`euler`/`heun`), `amp` (bf16 on CUDA, default true), `ctx_code`, `use_context` (false = run a 2.5D model as 2D), `mc_dropout`.

## 9. Parallel version: one block per B200 node

Paste each block into its own live shell on a GPU node. All nodes see the same GPFS paths.
- Blocks wait for each other through files (`final.pt`, `manifest.csv`, `calibration*.json`), so they can be pasted at the same time.
- Logs go to `$FG/logs_u/`.
- The blocks do not use `set -e`, so an error does not close your shell. Steps are chained with `&&`; when one fails, the steps after it are skipped.

### Common header (paste first on EVERY node)
```bash
module load any/python/3.8.3-conda; conda activate hackathon
set -o pipefail
MIC=/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026
RF=$MIC/restora_flow_1_2
FG=$MIC/fillgaps-diffusion_for_Dima
KIT="$MIC/2026_ML_for_Microscopy/1. Data Analysis & Reconstruction/1.2_Fill the Gaps: Probabilistic Microscopy Inpainting and Scan Prediction/starter_kit"
A=$RF/integration/fillgaps_adapter.py:FlowCondAdapter
SPLITS=$RF/splits_unified.json
L=$FG/logs_u; mkdir -p $L
waitfor() { for f in "$@"; do echo "waiting for $f"; while [ ! -f "$f" ]; do sleep 60; done; done; }
flow_eval() {  # $1 = run name under $RF/runs
  local M=$1 ARGS="{\"ckpt\": \"$RF/runs/$1/checkpoints/best_val_psnr.pt\"}"
  waitfor $FG/scarred_u_calib/manifest.csv $FG/scarred_u_test/manifest.csv
  cd $FG && \
  python predict.py --adapter $A --adapter-args "$ARGS" --manifest scarred_u_calib/manifest.csv --out pred_u/calib_$M --steps 32 --batch 16 && \
  python calibrate.py --manifest scarred_u_calib/manifest.csv --recon pred_u/calib_$M/recon --std pred_u/calib_$M/std --out $RF/runs/$M/calibration_fillgaps.json && \
  python predict.py --adapter $A --adapter-args "$ARGS" --manifest scarred_u_test/manifest.csv --out pred_u/test_$M --steps 32 --batch 16 \
      --calibration $RF/runs/$M/calibration_fillgaps.json --save-samples && \
  python "$KIT/evaluate.py" --manifest scarred_u_test/manifest.csv --recon pred_u/test_$M/recon --uncertainty pred_u/test_$M/std
}
diff_eval() {  # $1 = sicm | sicm25
  local M=$1
  waitfor $FG/scarred_u_calib/manifest.csv $FG/scarred_u_test/manifest.csv
  cd $FG && \
  python predict.py --ckpt runs_u/$M/last.pt --manifest scarred_u_calib/manifest.csv --out pred_u/calib_$M --batch 16 --amp && \
  python calibrate.py --manifest scarred_u_calib/manifest.csv --recon pred_u/calib_$M/recon --std pred_u/calib_$M/std --out runs_u/$M/calibration.json && \
  python predict.py --ckpt runs_u/$M/last.pt --manifest scarred_u_test/manifest.csv --out pred_u/test_$M --batch 16 --amp \
      --calibration runs_u/$M/calibration.json --save-samples && \
  python "$KIT/evaluate.py" --manifest scarred_u_test/manifest.csv --recon pred_u/test_$M/recon --uncertainty pred_u/test_$M/std
}
```

### Node 1: flow prior → Flow-2.5D-rec → Flow-2.5D (clean) + their evaluations (~2.5 h)
```bash
cd $RF && \
python -u train.py --stack-depth 1 --compile --epochs 600 --splits $SPLITS --out-dir runs/u_prior_2d 2>&1 | tee $L/u_prior_2d.log && \
python -u train_cond.py --n-ctx 2 --steps 14000 --init-from runs/u_prior_2d/checkpoints/best_val_loss.pt --compile \
    --splits $SPLITS --out-dir runs/u_cond_c2 2>&1 | tee $L/u_cond_c2.log && \
python -u train_cond.py --n-ctx 2 --finetune-from runs/u_cond_c2/checkpoints/best_val_psnr.pt \
    --p-ctx-drop 0.05 --p-ctx-clean 0.95 --p-ctx-fill 0 --val-context clean \
    --steps 6000 --warmup-steps 200 --lr 5e-5 --compile --splits $SPLITS --out-dir runs/u_cond_clean 2>&1 | tee $L/u_cond_clean.log && \
flow_eval u_cond_clean 2>&1 | tee $L/eval_u_cond_clean.log && \
flow_eval u_cond_c2 2>&1 | tee $L/eval_u_cond_c2.log
```

### Node 2: damaged sets + Diff-2D + interpolation baseline
```bash
cd $FG && \
python "$KIT/scar.py" data_clean/calib scarred_u_calib --mode random --k 1-3 --max-coverage 0.6 --variants 2 --seed 1 && \
python "$KIT/scar.py" data_clean/test  scarred_u_test  --mode random --k 1-3 --max-coverage 0.6 --variants 3 --seed 2 && \
python baseline_interp.py --manifest scarred_u_test/manifest.csv --out pred_u/test_interp && \
python "$KIT/evaluate.py" --manifest scarred_u_test/manifest.csv --recon pred_u/test_interp/recon 2>&1 | tee $L/eval_interp.log
cd $FG && \
python train.py --data data_clean/train --val-data data_clean/calib --out runs_u/sicm --starter-kit "$KIT" \
    --mask-pool all --k 1-3 --max-coverage 0.6 --size 192 --steps 30000 --batch 8 --amp --amp-dtype bf16 2>&1 | tee $L/sicm.log && \
diff_eval sicm 2>&1 | tee $L/eval_sicm.log
```

### Node 3: Diff-2.5D
```bash
cd $FG && \
python train.py --data data_clean/train --val-data data_clean/calib --out runs_u/sicm25 --starter-kit "$KIT" \
    --mask-pool all --k 1-3 --max-coverage 0.6 --size 192 --steps 30000 --batch 8 --amp --amp-dtype bf16 \
    --context 2 --context-drop 0.2 2>&1 | tee $L/sicm25.log && \
diff_eval sicm25 2>&1 | tee $L/eval_sicm25.log
```

### Node 4: Flow-2D (waits for the prior from node 1, ~20 min)
```bash
waitfor $RF/runs/u_prior_2d/checkpoints/final.pt && cd $RF && \
python -u train_cond.py --n-ctx 0 --steps 12000 --init-from runs/u_prior_2d/checkpoints/best_val_loss.pt --compile \
    --splits $SPLITS --out-dir runs/u_cond_2d 2>&1 | tee $L/u_cond_2d.log && \
flow_eval u_cond_2d 2>&1 | tee $L/eval_u_cond_2d.log
```

### Nodes 5–7: run after everything is trained and calibrated (each waits by itself; can be pasted now)
Common to all three (paste after the header):
```bash
F2="{\"ckpt\": \"$RF/runs/u_cond_2d/checkpoints/best_val_psnr.pt\", \"ode_steps\": 32}"
F25="{\"ckpt\": \"$RF/runs/u_cond_clean/checkpoints/best_val_psnr.pt\", \"ode_steps\": 32}"
FR="{\"ckpt\": \"$RF/runs/u_cond_c2/checkpoints/best_val_psnr.pt\", \"ode_steps\": 32}"
CAL=($FG/runs_u/sicm/calibration.json $FG/runs_u/sicm25/calibration.json $RF/runs/u_cond_2d/calibration_fillgaps.json \
     $RF/runs/u_cond_clean/calibration_fillgaps.json $RF/runs/u_cond_c2/calibration_fillgaps.json)
MODELS=(--ckpt runs_u/sicm/last.pt --label Diff-2D --ckpt runs_u/sicm25/last.pt --label Diff-2.5D
        --ckpt "adapter:$A" --label Flow-2D --ckpt "adapter:$A" --label Flow-2.5D
        --adapter-args "$F2" --adapter-args "$F25"
        --calibration ${CAL[0]} --calibration ${CAL[1]} --calibration ${CAL[2]} --calibration ${CAL[3]})
```
Node 5, gap sweep plus the side-by-side figures:
```bash
waitfor "${CAL[@]}" $FG/pred_u/test_sicm/recon/evaluation.csv $FG/pred_u/test_sicm25/recon/evaluation.csv \
        $FG/pred_u/test_u_cond_2d/recon/evaluation.csv $FG/pred_u/test_u_cond_clean/recon/evaluation.csv && cd $FG && \
python visualize.py --manifest scarred_u_test/manifest.csv --starter-kit "$KIT" --out figures_u --n 30 \
    --pred pred_u/test_sicm --label Diff-2D --pred pred_u/test_sicm25 --label Diff-2.5D \
    --pred pred_u/test_u_cond_2d --label Flow-2D --pred pred_u/test_u_cond_clean --label Flow-2.5D 2>&1 | tee $L/visualize.log && \
python gap_sweep.py --images data_clean/test --starter-kit "$KIT" "${MODELS[@]}" --n-frames 16 --steps 50 --amp --out sweep_u 2>&1 | tee $L/sweep.log
```
Node 6, scan planning:
```bash
waitfor "${CAL[@]}" && cd $FG && \
python scan_planning.py --images data_clean/test --starter-kit "$KIT" "${MODELS[@]}" --n-frames 16 --steps 50 --amp --out planning_u 2>&1 | tee $L/planning.log
```
Node 7, recursive (rolling) evaluation:
```bash
waitfor "${CAL[@]}" && cd $FG && \
python rolling_eval.py --images data_clean/test --starter-kit "$KIT" \
    --ckpt runs_u/sicm25/last.pt --label Diff-2.5D --ckpt "adapter:$A" --label Flow-2.5D-rec \
    --ckpt "adapter:$A" --label Flow-2.5D --ckpt runs_u/sicm/last.pt --label Diff-2D \
    --adapter-args "$FR" --adapter-args "$F25" \
    --calibration ${CAL[1]} --calibration ${CAL[4]} --calibration ${CAL[3]} --calibration ${CAL[0]} \
    --chain-len 8 --n-chains 4 --steps 50 --amp --out rolling_u 2>&1 | tee $L/rolling.log
```
If fewer nodes are free, paste blocks 5–7 one after another on one node.

## 10. Partial-convolution U-Net baseline (pconv) on the unified split

The old `MIC_2026/pconv/last.pt` was trained on the stale `data/train`, which contains 54 of the 67 unified test frames, so it must be retrained. The settings below are the same as its `config.json`; only the data folders change. First paste the §9 header, then the §9 "Nodes 5–7" common part, which defines `MODELS`.

```bash
cd $FG && \
python pconv_baseline.py train --data data_clean/train --val-data data_clean/calib --out runs_u/pconv --starter-kit "$KIT" \
    --mask-pool all --k 1-3 --max-coverage 0.6 --size 192 --batch 16 --steps 30000 2>&1 | tee $L/pconv.log && \
python pconv_baseline.py predict --ckpt runs_u/pconv/last.pt --manifest scarred_u_test/manifest.csv --out pred_u/test_pconv && \
python "$KIT/evaluate.py" --manifest scarred_u_test/manifest.csv --recon pred_u/test_pconv/recon 2>&1 | tee $L/eval_pconv.log && \
python gap_sweep.py --images data_clean/test --starter-kit "$KIT" "${MODELS[@]}" \
    --ckpt runs_u/pconv/last.pt --label PConv --calibration none \
    --n-frames 16 --steps 50 --amp --out sweep_u 2>&1 | tee $L/sweep_pconv.log && \
python scan_planning.py --images data_clean/test --starter-kit "$KIT" "${MODELS[@]}" \
    --ckpt runs_u/pconv/last.pt --label PConv --calibration none \
    --n-frames 16 --steps 50 --amp --out planning_u 2>&1 | tee $L/planning_pconv.log
```
- `pconv` produces no uncertainty map: there is no calibration (`--calibration none` is ignored for it), no `--uncertainty` in `evaluate.py`, and only the regular and random strategies in scan planning.
- `gap_sweep.py` and `scan_planning.py` resume from the existing `results.csv`. The models already in it are loaded but skipped, so only the PConv rows are computed, on the same masks (seeded by frame, family and fraction). All models are passed only so that the regenerated figures still show every model.
- Then rebuild the tables on the login node: `cd $RF && python integration/unified_summary.py --fg $FG`.
