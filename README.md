# Restora-Flow for Challenge 1.2: Fill the Gaps

Self-contained Optimal-Transport Flow Matching + Restora-Flow mask-guided probabilistic inpainting pipeline for Challenge 1.2 (`2026_ML_for_Microscopy`).

## Architecture & Design

- **Model**: Reuses `UNetModel` (`create_model`) and `get_schedule_jump` from `../Restora-Flow/medical/generative_model/` with `ScaledTimeUNet` ($t \in [0, 1] \to [0, 1000]$) and EMA (`decay=0.999`).
- **Data & Strict No-Leakage Splits**: Uses all 590 images in `../Images/` normalized per-image (known pixels only during inference) to `[-1, 1]` at `256x256`.
  - **Strict acquisition-date splits (`80% / 10% / 10%`)**: Dated sequences (`2020-06-*`, `2022-*`) are partitioned strictly by **whole acquisition date** (zero same-date overlap between train, val, and test), and non-dated ordered `.gwy.tiff` sequences are split into contiguous chronological blocks.
  - **2.5D Temporal Mode (`--stack-depth 3` or `5`)**: Stacks consecutive frames (`centered` `[t-1, t, t+1]` or `causal` `[t-2, t-1, t]`) along the channel axis (`in_channels = out_channels = stack_depth`), fusing temporal context from neighboring frames via Restora-Flow's mask-guided ODE sampling (`--neighbor-mode clean|scarred`).
  - Mask-safe normalized convolution resizing prevents scar fill values from bleeding into valid pixels when resizing `300x200 -> 256x256`.
  - Outputs are mapped back to native resolution, bit depth (`uint8`/`uint16`), and channel layout (`(H, W)` or `(H, W, 3)`) with exact data consistency on unmasked pixels.
- **Probabilistic Inpainting & Scoring**: Runs `K=10` stochastic Restora-Flow trajectories per test image, uses the pixelwise mean as the reconstruction and pixelwise std as the uncertainty map, and scores with `../2026_ML_for_Microscopy/.../starter_kit/evaluate.py --uncertainty` across either named recipes (`--scar-mode each`) or random 1–3 scar combinations (`--scar-mode random --scar-k 1-3`).

## Files

- `config.py`: Central paths and `TrainConfig` defaults.
- `data_utils.py`: Image discovery, group-stratified splitting, mask-safe resizing, native inverse mapping, and `MicroscopyCleanDataset`.
- `model.py`: `ScaledTimeUNet`, `EMA`, `compute_ot_cfm_loss`, and `RestoraFlowSampler`.
- `train.py`: Training loop with AdamW + cosine warmup + AMP + EMA + periodic validation FM loss and validation inpainting checks.
- `evaluate_and_visualize.py`: Test scarring via `scar.py`, `K`-sample Restora-Flow inference, official `evaluate.py` scoring, per-recipe breakdowns, and calibration/diversity/panel plots.
- `train_restora_flow.sbatch`: Slurm submission script for full-length jobs matching `../example_job.sbatch`.

## VRAM-Adaptive Batch Sizing (`--batch-size auto`)

`train.py` and `evaluate_and_visualize.py` automatically inspect `torch.cuda.get_device_properties()` and scale batch size, gradient accumulation, and sampling batch size to the GPU (calibrated to ~18.25 GB at `batch_size=16`):

| GPU VRAM Tier | Default (`--batch-size auto`) | With `--grad-checkpoint` |
|---|---|---|
| `< 18 GB` (16 GB V100 `falcon3`) | `bs=8, grad_accum=2` (eff. 16), `sample_bs=8` | `bs=16, grad_accum=1`, `sample_bs=8` |
| `18–28 GB` (24 GB GPU) | `bs=16, grad_accum=1`, `sample_bs=10` | `bs=24, grad_accum=1`, `sample_bs=10` |
| `28–44 GB` (32 GB V100 / 40 GB A100) | `bs=24, grad_accum=1`, `sample_bs=16` | `bs=38, grad_accum=1`, `sample_bs=16` |
| `>= 44 GB` (48 / 80 GB GPU) | `bs=32, grad_accum=1`, `sample_bs=16` | `bs=48, grad_accum=1`, `sample_bs=16` |

You can always override manually with `--batch-size N --grad-accum M --sample-batch-size S` or add `--grad-checkpoint`.

## Interactive Testing on a Compute Node (CLI)

Run directly in an interactive compute-node terminal session:

```bash
cd /gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/restora_flow_1_2
module load any/python/3.8.3-conda
conda activate hackathon

# 1. Fast 2-epoch 2.5D smoke test (strict whole-date splits, stack_depth=3)
python -u train.py \
    --smoke-test \
    --stack-depth 3 \
    --stack-mode centered \
    --overwrite-splits \
    --out-dir runs/smoke_test_25d \
    --splits runs/smoke_test_25d/splits.json

# 2. Smoke-test evaluation with random 1-3 scar combinations (matching collaborator)
python -u evaluate_and_visualize.py \
    --checkpoint runs/smoke_test_25d/checkpoints/best_val_psnr.pt \
    --splits runs/smoke_test_25d/splits.json \
    --out-dir runs/smoke_test_25d/eval_random_k1_3 \
    --scar-mode random \
    --scar-k 1-3 \
    --min-coverage 0.05 \
    --max-coverage 0.50 \
    --neighbor-mode clean \
    --max-test-images 6 \
    --num-samples 4 \
    --sample-batch-size auto \
    --ode-steps 16
```

## Full-Length Jobs on Slurm (`sbatch`)

```bash
cd /gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/restora_flow_1_2

# 1. Full training + online validation + test evaluation + visualizations
sbatch train_restora_flow.sbatch all

# 2. Monitor job & logs
squeue -u "$USER"
tail -f out/restora_flow_1_2.<JOB_ID>.out

# 3. Resume training from latest checkpoint
sbatch train_restora_flow.sbatch train --resume runs/restora_flow_v1/checkpoints/latest.pt

# 4. Re-run evaluation & visualization on an existing checkpoint (e.g. custom recipes or K=20)
sbatch train_restora_flow.sbatch eval runs/restora_flow_v1/checkpoints/best_val_psnr.pt \
    --num-samples 20 --ode-steps 64 --recipes afm_scan,undersampled_2x,undersampled_4x,torn,detector_dust,pixel_dropouts,aborted_scan
```

## Outputs

- `runs/restora_flow_v1/checkpoints/`: `best_val_psnr.pt`, `best_val_loss.pt`, `latest.pt`, `final.pt`.
- `runs/restora_flow_v1/metrics_history.csv`: Per-epoch train/val loss and validation inpainting metrics.
- `runs/restora_flow_v1/val_samples/`: Periodic unconditional & validation inpainting grids.
- `runs/restora_flow_v1/eval_test/`:
  - `test_scarred/` (`manifest.csv`, `masks/`), `reconstructions/`, `uncertainties/`
  - `evaluation.csv`, `evaluation_summary.txt`, `evaluation_by_recipe.csv`
  - `visualizations/`: `training_curves.png`, `unconditional_samples.png`, `metrics_by_recipe.png`, `uncertainty_calibration.png`, `inpainting_panels/`, `sample_diversity/`
