# CLAUDE.md — MIC 2026 Challenge 1.2: Restora-Flow (2D & 2.5D)

Comprehensive handoff knowledge base for continuing development, experiments, and analysis in `restora_flow_1_2`.

---

## 1. Project Overview & Goal

- **Task**: **MIC 2026 Challenge 1.2 — *Fill the Gaps: Probabilistic Microscopy Inpainting and Scan Prediction***.
- **Method**: Unconditional Optimal-Transport Conditional Flow Matching (**OT-CFM**) prior using the upstream `Restora-Flow` medical 2D `UNetModel` (~31.05M parameters), trained **solely on clean microscopy images** (without masks during training).
- **Zero-Shot Mask-Guided Inpainting**: At inference time, a scarred image $y$ and binary missing-pixel mask $M$ guide ODE integration from noise $x_0 \sim \mathcal{N}(0, I)$ to $x_1$, enforcing known pixels along the trajectory and applying Restora-Flow **correction steps ($C$)** to harmonize boundaries and larger gaps.
- **2D & 2.5D Temporal Support**:
  - **2D (`stack_depth=1`)**: `in_channels=out_channels=1`.
  - **2.5D (`stack_depth=3` or `5`)**: `in_channels=out_channels=stack_depth`, stacking neighboring frames from temporal microscopy sequences (`centered`: e.g. `[t-1, t, t+1]`, or `causal`: `[t-2, t-1, t]` for live scan prediction). At inference time, temporal neighbors remain clean (or optionally scarred via `--neighbor-mode scarred`) while the center/target frame is inpainted.
- **Probabilistic Uncertainty Quantification**: Runs $K$ stochastic ODE draws per scarred image (default `K=10` in config, `K=16` used in strict test evaluations). The pixelwise **mean** is the reconstruction and the pixelwise **std** is the uncertainty map (`sample_draws/` stores up to 4 sample draws per image for diversity plots).

---

## 2. Environment, Paths & Working Rules (CRITICAL)

### Exact Paths
- `MIC_ROOT`: `/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026`
- `PIPELINE_DIR`: `/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/restora_flow_1_2`
- `IMAGES_DIR`: `/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/Images` (590 clean images total)
- `RESTORA_MEDICAL_DIR`: `/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/Restora-Flow/medical` (**read-only upstream dependency — do NOT modify files inside `Restora-Flow/`**)
- `STARTER_KIT_DIR`: `/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/2026_ML_for_Microscopy/1. Data Analysis & Reconstruction/1.2_Fill the Gaps: Probabilistic Microscopy Inpainting and Scan Prediction/starter_kit` (contains `scar.py`, `evaluate.py`, `PROBLEM.md`, `scar_notebook.ipynb`)

### Conda Environment
- Environment name: **`hackathon`** (Python 3.11, PyTorch + dependencies from both repos preinstalled).
- Activation:
  ```bash
  module load any/python/3.8.3-conda
  conda activate hackathon
  ```

### Execution & Hardware Rules
1. **Login Node Constraint**: Assistant sessions run on a **login node**. Only execute lightweight commands (`git`, `python3 -m py_compile`, `bash -n`, quick CSV/JSON inspection). **NEVER** run GPU workloads or heavy PyTorch training/evaluation on the login node — provide copy-pasteable CLI commands for the user to run on their compute node.
2. **Compute Hardware & CLI vs `.sbatch` Rule**:
   - The user runs interactive sessions on an **NVIDIA B200 (178.39 GB VRAM)**.
   - Slurm GPU partition (`--partition=gpu`, account `revvity`) also includes Tesla V100 nodes (`16 GB` on `falcon3`, `32 GB` on other V100 nodes).
   - **Always provide direct interactive CLI commands** for testing and B200 runs. Reserve `train_restora_flow.sbatch` strictly for full-length Slurm batch submissions.
3. **Git Workflow**:
   - Remote: `https://github.com/Dimonitr/restora_flow_1_2.git`
   - Keep **`main`** as the stable working state; perform development on **`dev`** or feature branches off `dev`, then fast-forward/merge into `dev` and `main` once verified.
   - `.gitignore` excludes `runs/`, `out/`, `splits.json`, `*.pt`, `*.pth`, `*.ckpt`, `*.npy`, `*.npz`, `*.tif`, `*.tiff`.
   - Remote pushes require user credentials in their terminal:
     ```bash
     git push origin main dev
     ```

---

## 3. Dataset & Strict Whole-Date Splitting

### Dataset Composition (590 Clean Images)
Located in `MIC_2026/Images/` across 4 subtypes:
| Subtype | Total | Train | Val | Test |
| :--- | ---: | ---: | ---: | ---: |
| `png_300x200_c1` | 391 | 313 | 35 | 43 |
| `tiff_300x200_c1` | 126 | 100 | 13 | 13 |
| `tiff_256x256_c3` | 46 | 36 | 5 | 5 |
| `tiff_256x256_c1` | 27 | 21 | 3 | 3 |
| **Total** | **590** | **470** | **56** | **64** |

### Strict Whole-Date Split (`strict_date_split: true`, `seed=42`, 80/10/10)
Designed to match the collaborator's zero-leakage protocol so no acquisition date appears across multiple splits:
- **Train dates (12)**: `2020-06-05`, `2020-06-10`, `2020-06-11`, `2020-06-16`, `2020-06-17`, `2022-01-25`, `2022-02-18`, `2022-04-12`, `2022-04-13`, `2022-04-14`, `2022-04-20`, `2022-04-22`
- **Val dates (3)**: `2020-06-09`, `2022-03-11`, `2022-04-25`
- **Test dates (3)**: `2020-06-04`, `2022-04-19`, `2022-04-26`
- Non-dated `.gwy.tiff` sequences are split in contiguous chronological blocks.

> **IMPORTANT — Shared `splits.json` Rule**: Reuse `/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/restora_flow_1_2/splits.json` across all experiments so 2D, 2.5D, and collaborator baselines are evaluated on identical held-out acquisition dates. Do **NOT** pass `--overwrite-splits` unless intentionally regenerating splits.

### Collaborator Comparison Protocol
The collaborator's diffusion baseline uses:
1. Whole-date acquisition splits (matched by `splits.json`).
2. Combined scarring: `scar.py --mode random --k 1-3` (1–3 scar methods combined per image).
3. `K = 16` stochastic noise samples per scarred image, averaging predictions and computing std uncertainty maps.

---

## 4. Repository & Code Architecture

### File Map (`restora_flow_1_2/`)

| File | Key Symbols & Responsibilities |
| :--- | :--- |
| `config.py` | `TrainConfig`, `DEFAULT_TEST_RECIPES` (`afm_scan`, `undersampled_2x`, `torn`, `detector_dust`, `pixel_dropouts`, `aborted_scan`), `add_repo_paths()`, `select_vram_tier()`, `select_vram_speed_defaults()`, `resolve_gpu_batch_config()`, `resolve_speed_config()`. |
| `data_utils.py` | `discover_images()`, `create_or_load_splits()`, `group_into_sequences()`, `build_neighbor_lookup()`, `MicroscopyCleanDataset`, `GPUMicroscopyLoader` (caches preloaded/augmented dataset tensors in GPU VRAM with vectorized GPU flip/crop/rotation augmentations). |
| `model.py` | `ScaledTimeUNet` (wraps `generative_model.unet.create_model`, maps `t in [0,1] -> [0,1000]`, patches upstream `AttentionBlock` AMP checkpoint bug, optionally applies AMP-safe `torch.utils.checkpoint(..., use_reentrant=False)`), `build_model_from_config()`, `EMA` (decay `0.999` with warmup), `compute_ot_cfm_loss()` (mini-batch OT pairing + stratified `t_repeats`), `RestoraFlowSampler` (mask-guided ODE integration + correction steps `C`, `bf16` UNet forward with `fp32` ODE state, batched multi-image `K`-sample inference up to `max_infer_batch`). |
| `train.py` | CLI training loop supporting 2D & 2.5D (`--stack-depth`, `--stack-mode`), auto VRAM tiering, `--compile`, `--grad-checkpoint`, periodic FM validation + inpainting validation, `val_samples/` PNG grids, `metrics_history.csv`, and saving `best_val_psnr.pt`, `best_val_loss.pt`, `latest.pt`, `final.pt`. |
| `evaluate_and_visualize.py` | Generates scarred test sets via `starter_kit/scar.py` (`--scar-mode each|random`), runs batched Restora-Flow inference (`--neighbor-mode clean|scarred`, `--num-samples`, `--ode-steps`, `--correction-steps`, `--max-infer-batch`, `--compile`), invokes official `starter_kit/evaluate.py`, writes `evaluation.csv`, `evaluation_by_recipe.csv`, `evaluation_summary.txt`, `reconstructions/`, `uncertainties/`, `sample_draws/`, and plots in `visualizations/`. |
| `train_restora_flow.sbatch` | Full-length Slurm batch wrapper supporting modes `all`, `train`, and `eval` (`--partition=gpu`, `--gres=gpu:tesla:1`, `--mem=48G`, `-t 24:00:00`, `-A revvity`). |
| `README.md` | Quickstart usage, VRAM table, and CLI examples. |

### Auto VRAM Tiers (`config.py`)
Calibrated to ~18.25 GB VRAM at `batch_size=16, grad_checkpoint=False`:

| GPU VRAM | `grad_checkpoint=False`: `(bs, accum, sample_bs, t_rep, max_infer_bs)` | `grad_checkpoint=True`: `(bs, accum, sample_bs, t_rep, max_infer_bs)` |
| :--- | :--- | :--- |
| `< 18 GB` (V100 16 GB) | `(8, 2, 8, 1, 16)` | `(16, 1, 8, 1, 16)` |
| `18–28 GB` (24 GB) | `(16, 1, 10, 1, 32)` | `(24, 1, 10, 1, 32)` |
| `28–44 GB` (V100 32 GB / A100 40 GB) | `(24, 1, 16, 1, 64)` | `(38, 1, 16, 2, 64)` |
| `44–100 GB` (A100 80 GB) | `(32, 1, 16, 1, 128)` | `(48, 1, 16, 2, 128)` |
| `>= 100 GB` (B200 178 GB) | `(64, 1, 16, 2, 256)` (~108 GB VRAM) | `(64, 1, 16, 4, 256)` (~70 GB VRAM) |

### Key CLI Flags
- **`train.py`**:
  `--stack-depth {1,3,5}`, `--stack-mode {centered,causal}`, `--splits`, `--overwrite-splits`, `--out-dir`, `--epochs`, `--batch-size auto|N`, `--grad-accum`, `--t-repeats auto|N`, `--sample-batch-size auto|N`, `--max-infer-batch auto|N`, `--grad-checkpoint`, `--gpu-cache / --no-gpu-cache`, `--channels-last / --no-channels-last`, `--compile`, `--ode-steps`, `--correction-steps`, `--resume <ckpt>`, `--smoke-test`.
- **`evaluate_and_visualize.py`**:
  `--checkpoint <ckpt>`, `--splits`, `--out-dir`, `--scar-mode {each,random}`, `--recipes`, `--scar-k 1-3`, `--min-coverage 0.05`, `--max-coverage 0.50`, `--scar-pool`, `--neighbor-mode {clean,scarred}`, `--variants`, `--scar-seed 2026`, `--num-samples`, `--ode-steps 64`, `--correction-steps`, `--max-infer-batch auto|N`, `--compile`, `--amp / --no-amp`, `--use-raw-weights`, `--skip-inference`.

---

## 5. Completed Runs & Full Benchmark Results

### Training Runs Under `runs/`

| Run Directory | Architecture / Split | Epochs / Time | Best Val FM Loss | Best Val Inpaint (`ep`) | Checkpoints Saved | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `runs/restora_flow_v1` | 2D (`stack_depth=1`), **old chunk split** (`test=68`) | 1200 / ~23.4 s/ep | 0.02464 | `33.02 dB`, SSIM `0.945`, unc_r `0.613` | `best_val_psnr.pt`, `best_val_loss.pt`, `latest.pt`, `final.pt` | Historical baseline only; non-strict split not comparable to strict runs. Has `eval_test` (`C=1, K=10`, `n=408`: `34.06 dB`); `eval_c4_k16` is incomplete (no CSV). |
| `runs/restora_flow_2d_strict` | 2D (`stack_depth=1`), **strict `splits.json`** (`470/56/64`) | 1200 / `38.3 min` | `0.02586` (ep 980) | `30.62 dB`, SSIM `0.9399`, Pearson `0.9550`, NRMSE `0.0399`, grad_r `0.7773`, unc_r `0.5865`, cov90 `0.5580` (`ep 600`) | All 4 saved | Trained on B200 (`bs=64, t_rep=2, compile=True`). |
| `runs/restora_flow_25d_s3` | 2.5D (`stack_depth=3, centered`), **identical strict `splits.json`** | 1200 / `~61 min` | `0.02610` (ep 1020) | **`33.32 dB`**, SSIM `0.9555`, Pearson `0.9850`, NRMSE `0.0244`, grad_r `0.8950`, unc_r `0.5905`, cov90 `0.5619` (`ep 1000`) | All 4 saved | Trained on B200 (`bs=64, t_rep=2, compile=True`). +2.70 dB val PSNR over 2D strict. |
| `smoke_test`, `smoke_test_ckpt`, `smoke_test_b200` | 2-epoch sanity runs | 2 epochs | — | — | All 4 saved | Temporary verification runs; safe to remove if disk cleanup is needed. |

### Test Evaluation Results (`best_val_psnr.pt`, Strict Whole-Date `splits.json`, `test=64`)

Evaluated on held-out dates (`2020-06-04`, `2022-04-19`, `2022-04-26`) with `ode_steps=64`, `correction_steps=4`, `num_samples=16`. Metrics below are over **missing pixels** (plus `spectrum_error` over whole image):

#### A. Per-Recipe Benchmark (`--scar-mode each`, `n = 384 = 64 × 6` recipes)

| Recipe (`missing_frac`) | Model / Mode | PSNR ↑ | SSIM ↑ | Pearson ↑ | NRMSE ↓ | Grad Pearson ↑ | Dist Dist ↓ | Spec Err ↓ | Unc $r$ ↑ | Cov 90 (~0.90) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`aborted_scan`** (`0.2895`) | 2D Strict | 32.51 | 0.7825 | 0.8259 | 0.0407 | 0.7014 | 0.0233 | 0.0703 | 0.6260 | 0.2754 |
| | **2.5D s3 (clean nbr)** | **40.30** | **0.9518** | **0.9493** | **0.0213** | **0.8225** | **0.0069** | **0.0560** | **0.6482** | **0.5841** |
| | 2.5D s3 (scarred nbr) | 34.47 | 0.8573 | 0.8494 | 0.0418 | 0.7373 | 0.0237 | 0.0640 | 0.5785 | 0.3542 |
| **`afm_scan`** (`0.1651`) | **2D Strict** | **39.92** | **0.9942** | 0.9917 | **0.0111** | 0.9059 | **0.0010** | **0.0384** | **0.6952** | 0.7525 |
| | 2.5D s3 (clean nbr) | 39.58 | 0.9939 | **0.9919** | **0.0111** | **0.9234** | 0.0011 | 0.0401 | 0.6821 | **0.8029** |
| | 2.5D s3 (scarred nbr) | 39.23 | 0.9936 | 0.9903 | 0.0119 | 0.9192 | 0.0012 | 0.0433 | 0.6838 | 0.8000 |
| **`detector_dust`** (`0.1645`) | **2D Strict** | **39.20** | **0.9826** | **0.9921** | **0.0117** | **0.8646** | **0.0014** | **0.0379** | 0.6996 | 0.7658 |
| | 2.5D s3 (clean nbr) | 38.58 | 0.9804 | 0.9906 | 0.0128 | 0.8528 | 0.0017 | 0.0395 | **0.7006** | **0.7955** |
| | 2.5D s3 (scarred nbr) | 38.34 | 0.9792 | 0.9901 | 0.0132 | 0.8423 | 0.0017 | 0.0397 | 0.6942 | 0.7891 |
| **`pixel_dropouts`** (`0.0862`) | **2D Strict** | **40.69** | **0.9967** | **0.9946** | **0.0098** | **0.9563** | **0.0010** | **0.0184** | **0.7341** | 0.7733 |
| | 2.5D s3 (clean nbr) | 39.93 | 0.9961 | 0.9936 | 0.0108 | 0.9534 | 0.0011 | 0.0198 | 0.7088 | **0.8152** |
| | 2.5D s3 (scarred nbr) | 39.75 | 0.9959 | 0.9932 | 0.0111 | 0.9520 | 0.0011 | 0.0202 | 0.7122 | 0.8131 |
| **`torn`** (`0.1542`) | 2D Strict | 30.54 | 0.8781 | 0.8670 | 0.0422 | 0.5738 | 0.0171 | 0.0794 | 0.6617 | 0.5859 |
| | **2.5D s3 (clean nbr)** | **35.15** | **0.9465** | **0.9579** | **0.0227** | **0.7436** | **0.0064** | **0.0617** | **0.6775** | **0.6846** |
| | 2.5D s3 (scarred nbr) | 33.79 | 0.9354 | 0.9472 | 0.0278 | 0.6955 | 0.0088 | 0.0659 | 0.6751 | 0.6602 |
| **`undersampled_2x`** (`0.5000`) | 2D Strict | 36.64 | 0.9894 | 0.9855 | 0.0174 | 0.7545 | 0.0013 | 0.1943 | 0.5676 | 0.6405 |
| | **2.5D s3 (clean nbr)** | **37.68** | **0.9898** | **0.9894** | **0.0142** | **0.8784** | **0.0012** | **0.1606** | **0.6430** | 0.6519 |
| | 2.5D s3 (scarred nbr) | 36.24 | 0.9881 | 0.9836 | 0.0183 | 0.7593 | **0.0012** | 0.1859 | 0.5726 | **0.6803** |
| **OVERALL MEAN** (`0.2266`) | 2D Strict | 36.58 | 0.9372 | 0.9428 | 0.0221 | 0.7927 | 0.0075 | 0.0731 | 0.6640 | 0.6322 |
| | **2.5D s3 (clean nbr)** | **38.54** | **0.9764** | **0.9788** | **0.0155** | **0.8623** | **0.0031** | **0.0630** | **0.6767** | **0.7224** |
| | 2.5D s3 (scarred nbr) | 36.97 | 0.9583 | 0.9590 | 0.0207 | 0.8176 | 0.0063 | 0.0699 | 0.6528 | 0.6828 |

#### B. Combined Scars Benchmark (`--scar-mode random --scar-k 1-3 --variants 3`, `n = 192`, mean missing `0.2474`)

| Model | PSNR ↑ | SSIM ↑ | Pearson ↑ | NRMSE ↓ | Grad Pearson ↑ | Dist Dist ↓ | Spec Err ↓ | Unc $r$ ↑ | Cov 90 (~0.90) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2D Strict (`eval_random_k1_3`) | 37.92 | 0.9723 | 0.9768 | 0.0167 | 0.8377 | 0.0035 | 0.0698 | 0.6684 | 0.6975 |
| **2.5D s3 clean nbr (`eval_random_k1_3`)** | **38.83** | **0.9861** | **0.9889** | **0.0132** | **0.8847** | **0.0017** | **0.0697** | **0.6801** | **0.7556** |

*Historical non-strict reference:* `restora_flow_v1/eval_test` (`n=408`, old chunk split, `C=1, K=10`): overall PSNR `34.06`, SSIM `0.9349`, Pearson `0.9354`, NRMSE `0.0322`, grad_r `0.7051`, cov90 `0.6111`.

### Scientific Takeaways
1. **Huge 2.5D gains on large/structured gaps**: `aborted_scan` jumps **+7.79 dB** (`32.51 -> 40.30 dB`, SSIM `0.7825 -> 0.9518`, Pearson `0.8259 -> 0.9493`), `torn` jumps **+4.60 dB** (`30.54 -> 35.15 dB`), and `undersampled_2x` gains **+1.04 dB** with gradient correlation jumping `0.7545 -> 0.8784`.
2. **Robust under scarred neighbors**: Even when temporal neighbors are also scarred (`--neighbor-mode scarred`), 2.5D `stack_depth=3` still beats 2D overall (`36.97 vs 36.58 dB`, SSIM `0.9583 vs 0.9372`, `cov90` `0.6828 vs 0.6322`), retaining large advantages on `torn` (+3.24 dB) and `aborted_scan` (+1.96 dB).
3. **2D slightly sharper on tiny local masks**: On single-frame high-frequency/sparse scars (`pixel_dropouts`, `afm_scan`, `detector_dust`), 2D edges 2.5D by `0.34–0.76 dB` in PSNR, while 2.5D still maintains better `coverage_90` calibration (`0.80–0.82` vs `0.75–0.77`).

---

## 6. Known Bugs Fixed, Quirks & Pitfalls

1. **Upstream `AttentionBlock` AMP Backward Crash (FIXED)**:
   - Upstream `Restora-Flow/medical/generative_model/modules.py` hardcodes `checkpoint(..., True)` inside `AttentionBlock.forward`, which fails to preserve PyTorch autocast context and causes `RuntimeError: Input type (c10::BFloat16) and bias type (float) should be the same`.
   - **Fix**: `ScaledTimeUNet.__init__` in `model.py` unwraps `AttentionBlock` and wraps `ResBlock` / `AttentionBlock` with AMP-safe `torch.utils.checkpoint(..., use_reentrant=False)` when `--grad-checkpoint` is enabled. Never edit `Restora-Flow/` directly.
2. **B200 `t_repeats` VRAM Calibration (FIXED)**:
   - On the 178.39 GB B200, `batch_size=64, t_repeats=4` (`256` forward batch) **OOMs without `--grad-checkpoint`** (hit 175.25 GiB allocated).
   - Calibrated auto tiers in `config.py`: `t_repeats=2` (~108 GB VRAM) without grad checkpointing, `t_repeats=4` (~70 GB VRAM) with `--grad-checkpoint` (which also lets two runs share one B200).
3. **`metrics_history.csv` in `restora_flow_25d_s3`**:
   - Contains **1204 rows** (4 rows from an aborted initial run at the top followed by epochs 1–1200 of the completed run). Parse by keeping the last occurrence per epoch or taking the trailing 1200 rows.
4. **Under-dispersed Uncertainty (`coverage_90 < 0.90`)**:
   - Raw ensemble std across `K=16` ODE draws under-covers 90% intervals (`0.58–0.82` on 2.5D, and `0.275` on 2D `aborted_scan`). Needs post-hoc uncertainty calibration or stochastic ODE noise / correction tuning.
5. **Unpushed `main` Branch**:
   - `origin/main` is behind local `main` (and `CLAUDE.md` commits). Always remind the user to run `git push origin main dev` after commits.

---

## 7. Copy-Pasteable B200 CLI Commands

All commands run from:
```bash
cd /gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/restora_flow_1_2
conda activate hackathon
```

### Train 2.5D `stack_depth=5` (`centered`) & `stack_depth=3` (`causal`)
Reuse shared strict `splits.json` (do **NOT** pass `--overwrite-splits`):
```bash
# 5-frame centered temporal window (t-2, t-1, t, t+1, t+2)
python -u train.py \
    --stack-depth 5 \
    --stack-mode centered \
    --compile \
    --out-dir runs/restora_flow_25d_s5 \
    --splits splits.json

# 3-frame causal window (t-2, t-1, t) for live scan prediction
python -u train.py \
    --stack-depth 3 \
    --stack-mode causal \
    --compile \
    --out-dir runs/restora_flow_25d_s3_causal \
    --splits splits.json
```
> **Concurrent B200 Tip**: Add `--grad-checkpoint` to drop VRAM from ~108 GB to ~70 GB per job so two trainings can run concurrently on the 178 GB B200.

### Standard Full Test Evaluation Commands
```bash
# Per-recipe evaluation (6 recipes x 64 test images = 384 images)
python -u evaluate_and_visualize.py \
    --checkpoint runs/<RUN_NAME>/checkpoints/best_val_psnr.pt \
    --splits splits.json \
    --out-dir runs/<RUN_NAME>/eval_each \
    --scar-mode each \
    --neighbor-mode clean \
    --num-samples 16 \
    --max-infer-batch 256 \
    --ode-steps 64 \
    --correction-steps 4 \
    --compile

# Combined random 1-3 scars evaluation (matches collaborator protocol)
python -u evaluate_and_visualize.py \
    --checkpoint runs/<RUN_NAME>/checkpoints/best_val_psnr.pt \
    --splits splits.json \
    --out-dir runs/<RUN_NAME>/eval_random_k1_3 \
    --scar-mode random \
    --scar-k 1-3 \
    --variants 3 \
    --neighbor-mode clean \
    --num-samples 16 \
    --max-infer-batch 256 \
    --ode-steps 64 \
    --correction-steps 4 \
    --compile
```

---

## 8. Prioritized Next Steps / Open Research Ideas

1. **Post-Hoc Uncertainty Calibration (`coverage_90 -> 0.90`)**:
   - Fit a scalar (or per-recipe / missing-fraction-conditioned) std multiplier $\alpha$ on validation (`val`) residuals $|y - \hat{\mu}| / \hat{\sigma}$ so empirical 90% Gaussian interval coverage hits `0.90` without hurting PSNR/SSIM.
2. **2.5D Architecture & Scan-Prediction Ablations**:
   - Train & evaluate **`stack_depth=5` (`centered`)** (`runs/restora_flow_25d_s5`) to test whether wider temporal context improves `torn` and `undersampled_2x` further without hurting `pixel_dropouts`/`detector_dust`.
   - Train & evaluate **`stack_depth=3` (`causal`)** (`runs/restora_flow_25d_s3_causal`) specifically for online/causal scan prediction (`aborted_scan` when future frames are unavailable).
3. **Zero-Retraining Inference Sweeps**:
   - Sweep `--correction-steps` (`C = 1, 2, 4, 8`), `--ode-steps` (`32, 64, 128`), and `--num-samples` (`K = 16, 32`) on `restora_flow_25d_s3` to chart accuracy/uncertainty vs runtime.
   - Compare `best_val_loss.pt` and `final.pt` against `best_val_psnr.pt` (`best_val_loss.pt` peaked near ep 980–1020 vs `best_val_psnr.pt` at ep 600 for 2D strict).
4. **Adaptive 2D + 2.5D Ensembling**:
   - Combine 2D Restora-Flow (stronger on sparse single-frame masks: `pixel_dropouts`, `afm_scan`, `detector_dust`) with 2.5D Restora-Flow (dominant on structured/large gaps: `aborted_scan`, `torn`, `undersampled_2x`) — e.g. via uncertainty-weighted pixelwise blending or a lightweight validation-calibrated selector.
5. **Collaborator Benchmark Comparison**:
   - Compare `restora_flow_2d_strict/eval_random_k1_3` and `restora_flow_25d_s3/eval_random_k1_3` directly against the collaborator's diffusion baseline on the shared strict whole-date splits.
