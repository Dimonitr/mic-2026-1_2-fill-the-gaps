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

### Mask-conditional causal pipeline (v2, branch `feature/conditional-cfm`)
| File | Key Symbols & Responsibilities |
| :--- | :--- |
| `cond_data.py` | `sample_training_mask()` (mixture of `scar.random_specs`, named `RECIPES`, sparse line-undersampling patterns; coverage 0.02–0.92), `MaskStream` + `GPUMaskBuffer` (CPU scar.py workers -> GPU ring buffer), `causal_context_index()` (t-1..t-n, `None` at sequence start — never duplicates the target), `CondTrainLoader` (native frames on GPU, random native crops, flips only by default, measured-pixel normalisation, context degradation: drop / clean / scarred-zero-holes / blurred+noisy fill), `pad_to_multiple()`, `build_condition()`. |
| `cond_model.py` | `build_cond_model()` (UNet with `3 + 2*n_ctx` inputs `[x_t, y*keep, keep, ctx.., meas..]`, 1 output), `init_from_unconditional()` (warm start: x_t and output copy the prior's target channel, conditioning inputs zero-initialised, so step 0 == prior exactly; verified), `compute_cond_cfm_loss()` (independent coupling, no minibatch OT; weight 1 on missing, `known_weight` on measured px), `sample_conditional()` (Euler/Heun, optional MC dropout), `load_cond_model()`. |
| `cond_infer.py` | `CtxSlot`, `InferItem`, `run_items()` (native-resolution batched K-sample inference, shape buckets, reflect padding to multiples of 32, per-trajectory context for recursive mode), `to_native_layout()`. |
| `train_cond.py` | Step-based training (default 20k steps, crop 192, auto batch size by VRAM), EMA, val FM loss + val inpainting (5 recipes, scarred-context) -> `best_val_psnr.pt`, `best_val_loss.pt`, `latest.pt`, `final.pt`, `metrics_history.csv`. |
| `evaluate_cond.py` | Scar test/val split with `scar.py`, inference with `--context-mode none|scarred|recursive|oracle`, float32 `reconstructions/` (K-mean), `samples/` (one draw), `uncertainties/` (K-std), official `evaluate.py` on mean and on sample, `summary_by_recipe[_sample].csv`, `summary_by_subtype[_sample].csv`. Default recipes = all 10 `scar.RECIPES`. |
| `calibrate.py` | Scalar std multiplier α fitted on a **val** eval dir (mean per-image cov90 = 0.90), applied to a test eval dir -> `uncertainties_cal/`, `evaluation_cal.csv`, `calibration.json`. Works for v1 and v2 eval dirs. |
| `baselines.py` | CPU baselines on an eval dir's scarred set: `biharmonic`, `prev_scarred` (causal, as-acquired previous frame + linear fit), `prev_clean` (oracle previous frame). |

Recursive mode = realistic deployment: frame t is conditioned on the model's own reconstructions of t-1..t-n; trajectory k uses trajectory k of the previous frames (particle-style), so upstream uncertainty propagates. `oracle` (clean previous frames) is an upper bound only. Clean *future* frames are never used in v2.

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

### 6b. Issues found in the 2026-12-16 review (OPEN — see Section 8 for the fixes)
Diagnostics were run on existing `eval_each` outputs (CPU only). The scripts are not in the repo.
1. **Self-leak at sequence boundaries (2.5D, `--neighbor-mode clean`)**: `build_stack_indices` clamps indices, so for the first or last frame of a sequence, and for every frame of a length-1 sequence, a "neighbour" channel *is the target frame itself*. In clean mode it is loaded from the **clean GT**. This affects **11/64 test images** under `centered s3`. These are hard images: 2D scores 34.1 dB on them vs 37.1 dB on the rest. The 2.5D-vs-2D gap is +1.8 dB on non-leaked frames and +2.7 dB on leaked ones (per-recipe `eval_each`), so the leak inflates the headline numbers moderately. Even so, the 2.5D clean-neighbour numbers in Section 5 are not leak-free, and the protocol must be fixed.
2. **Mask resize discards measured pixels**: `resize_scarred_and_mask` (`dmg_f > 0.25`) marks many known rows as missing when 200×300 images are upsampled to 256 rows. Model-grid missing fraction vs native: `undersampled_2x` 0.50 → **0.75**, `afm_scan` 0.17 → 0.24, `pixel_dropouts` 0.09 → 0.13. On 300×200 images the model is effectively solving a harder problem than the real one.
3. **Resize round-trip ceiling**: the clean GT taken to 256² and back scores only ~46–47 dB on missing pixels (52 dB on `aborted_scan`). This caps the small-mask recipes, where the model is at ~40 dB. It is also anisotropic (×1.28 vertically, ×0.85 horizontally).
4. **The samples share a common bias (root cause of under-coverage)**: the K=16 mean beats a single posterior sample by only **~0.5 dB** (2D: 36.58 vs 36.06). For a calibrated posterior the gap would be ~3 dB. So the sample spread covers only about a third of the RMS error. Required scalar std multiplier for mean cov90 = 0.90: **α≈2.4 (2D), α≈1.9 (2.5D)**. A single α leaves per-recipe miscalibration: at α=2 on 2.5D, `aborted_scan` is 0.85 and the small-mask recipes are 0.95. uint8 rounding of reconstructions costs only ~0.03 coverage.
5. **Temporal redundancy is very high**: a learning-free "copy neighbour average + linear intensity fit" baseline scores `aborted_scan` 37.2 dB and `torn` 34.2 dB. That beats 2D Restora-Flow (32.5 / 30.5) and explains most of the 2.5D gain on large gaps. Always report this baseline.
6. **Range clipping**: about 1.1% of `aborted_scan` GT missing pixels lie outside the known-pixel [lo, hi] range used for normalisation, and the sampler clamps to [-1, 1]. Minor.
7. **Evaluation coverage gaps**: `undersampled_4x`, `structured_lines`, `stem_mixed` and `everything` are never evaluated. There is no per-subtype (SPM vs STEM) breakdown and no classical baseline (e.g. `skimage.restoration.inpaint_biharmonic`).
8. **Mean vs sample realism trade-off**: a single posterior sample has a better `spectrum_error` (0.063 vs 0.073) and `distribution_distance` than the mean, but loses ~0.5 dB PSNR. The challenge scores "physical plausibility", so report both.
9. **Exporter marker pixels break min/max normalisation (found 2026-12-16)**: every 16-bit image is pre-stretched so that exactly one pixel is 0 and one is 65535; in the dated PNGs the 65535 pixel is a marker at (0,0), while real content tops out near 40k (p99.9). Full-image min/max at inference compressed content vs. training crops (which rarely contain the corner) -> large PNG errors, especially with context. v2 now uses robust quantile normalisation over measured pixels (`--norm-quantiles 0.005,0.995`, default; stored as `norm_q` in the checkpoint config). On the min/max-trained step-12000 v2 model, switching inference alone to quantiles raised PNG aborted_scan from 17.4/23.3 to 25.1/28.0 dB (with context).
10. **V100 nodes cannot run the `hackathon` env**: Slurm job 4450132 (falcon4, Tesla V100) failed with `CUDA error: no kernel image is available for execution on the device` — the installed PyTorch build has no sm_70 kernels. Use the B200 (or rebuild the env) for any GPU work; `train_restora_flow.sbatch` on V100 partitions will fail.
11. RGB `tiff_256x256_c3` images have identical R=G=B channels (verified on all 41 train+test), so grayscale processing is lossless.
12. **Row 0 of the `.gwy` TIFF exports is an artefact** (found 2026-12-16): on the test TIFFs |row0 - row1| averages 18.8 % of the data range vs ~1 % between interior rows (90 % of frames); column 0 is also off (7.4 %). PNGs have a normal first row but carry the 65535 marker at (0,0). Any mask that drops row 0 pays a large, unrecoverable penalty. `scar.py` `undersampled_2x` (drop rows 0,2,4,...) always drops it while `undersampled_4x` (keep rows 0,4,8,...) always keeps it, which explains why 4x scores higher than 2x. The gap sweep now draws the regular-row offset uniformly over the interval.
13. **Three dedicated models (user decision 2026-12-16)**: 2D single-frame (`n_ctx=0`, `runs/cond_2d`), 2.5D clean past frames t-1, t-2 as the upper bound and the teammate's diffusion setting (v3 fine-tuned with `--p-ctx-clean 0.95`, `runs/cond_clean_c2`), and 2.5D recursive as the deployment demo (v3, `runs/cond_causal_c2_v3`). The teammate's 2.5D uses past frames only, 3 frames total.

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

### v2 mask-conditional causal model (B200, interactive)
```bash
# smoke test (~1-2 min)
python -u train_cond.py --smoke-test --init-from runs/restora_flow_2d_strict/checkpoints/best_val_loss.pt \
    --out-dir runs/cond_smoke

# full training (20k steps, warm start from the 2D prior; ~1 h expected)
python -u train_cond.py --init-from runs/restora_flow_2d_strict/checkpoints/best_val_loss.pt \
    --n-ctx 2 --compile --out-dir runs/cond_causal_c2

# test evaluation in all context modes (same deterministic scarred set: --scar-seed 2026)
for MODE in none scarred recursive oracle; do
  python -u evaluate_cond.py --checkpoint runs/cond_causal_c2/checkpoints/best_val_psnr.pt \
      --context-mode $MODE --num-samples 16 --ode-steps 32 --max-infer-batch 512 \
      --out-dir runs/cond_causal_c2/eval_test_$MODE
done

# combined random 1-3 scars (collaborator protocol), recursive
python -u evaluate_cond.py --checkpoint runs/cond_causal_c2/checkpoints/best_val_psnr.pt \
    --context-mode recursive --scar-mode random --scar-k 1-3 --variants 3 --recipes "" \
    --num-samples 16 --max-infer-batch 512 --out-dir runs/cond_causal_c2/eval_random_k1_3_recursive

# calibration: val outputs -> alpha -> applied to test
python -u evaluate_cond.py --checkpoint runs/cond_causal_c2/checkpoints/best_val_psnr.pt --split val \
    --context-mode recursive --variants 3 --num-samples 16 --max-infer-batch 512 \
    --out-dir runs/cond_causal_c2/eval_val_recursive
python -u calibrate.py --val-dir runs/cond_causal_c2/eval_val_recursive --test-dir runs/cond_causal_c2/eval_test_recursive

# learning-free baselines (CPU; run on a compute node)
python -u baselines.py --eval-dir runs/cond_causal_c2/eval_test_recursive --workers 16
```

## 8. Implementation Plan (revised 2026-12-16 after the code review; see Section 6b)

### Status (2026-12-16)
- **Implemented, not yet run on GPU** (branch `feature/conditional-cfm`): P0.1 leak fix in `evaluate_and_visualize.py` (boundary duplicate -> fully unknown channel); P0.3/P0.4 via `evaluate_cond.py` (all 10 recipes, subtype breakdown, sample-vs-mean, float32 outputs) and `baselines.py`; P1.1 `calibrate.py`; P2 + P3 merged into the v2 mask-conditional causal model at native resolution (`train_cond.py`, flips-only aug by default, `--rot90` to ablate), including recursive (deployment-realistic) inference. MC-dropout flag available for P1.3.
- CPU checks passed: warm start reproduces the prior exactly, gradients reach the conditioning channels, measured pixels are exact after inference, end-to-end recursive eval + calibration + baselines run on a 3-frame subset.
- Decision (user, 2026-12-16): 2.5D must be causal/recursive (t-1..t-n, using our own reconstructions); clean future frames are unrealistic. Mask-conditional training is the main line.

### v2/v3 results so far (2026-12-16)
- Runs: `runs/cond_causal_c2` (stopped, flawed context pathway), `runs/cond_causal_c2_v2` (tri-state context fix, min/max norm, 20k steps), `runs/cond_causal_c2_v3` (+ robust quantile norm, 20k steps; final val PSNR 33.21 vs v2 32.11; val aborted_scan 27.1 vs 23.8).
- **v2 test, recursive context, robust norm at inference** (`runs/cond_causal_c2_v2/eval_test_recursive_robust`, K=16, 32 Euler steps, 10 recipes, n=640): overall PSNR 36.50, SSIM 0.947, cov90 **0.851**, unc_r 0.670. On the 6 original recipes: PSNR 36.77 (v1 2D 36.58), cov90 **0.853 vs 0.632**; torn 33.28 (v1 2D 30.54); aborted_scan 30.85 (v1 2D 32.51 — main remaining weakness). The mean beats a single sample by ~2 dB (v1: 0.5 dB), i.e. samples are now much more diverse, consistent with the better calibration. v1 2.5D numbers are not leak-free (pre-fix), so compare against v1 2D.
- **v3 test** (`runs/cond_causal_c2_v3/eval_test_{none,scarred,recursive,oracle}`, `best_val_psnr.pt` = step 14000, K=16, 32 Euler steps, n=640). PSNR overall / mean of the 6 original recipes: none 36.08/36.25, scarred 35.54/35.76, **recursive 36.28/36.40**, oracle 37.39/37.48. Baselines: biharmonic 35.02/35.38, prev_scarred 33.23/32.80, prev_clean 32.50/32.85. v1 2D (6 recipes) 36.58; v2 recursive 36.50/36.77.
- **Calibration solved without post-hoc scaling**: recursive cov90 0.888 overall (0.84–0.93 per recipe; v1 2D 0.63); val-fitted alpha = 1.014 -> test cov90 0.892. unc_r 0.677. Remaining low-coverage cells: undersampled_4x in `none` mode 0.69, subtypes tiff_256x256_c3 0.80 and tiff_300x200_c1 0.83.
- Model beats biharmonic by 1–3 dB on every recipe **except the large one-sided cut**: aborted_scan (recursive 28.65, none 29.77, scarred 25.12 vs biharmonic 31.74) and everything (29.6 vs 30.5). Diagnosis: confined to `png_300x200_c1` (model none 29.4 vs biharmonic 32.6; on `.gwy` TIFFs the model wins 34.5 vs 33.7). The PNG fill is too bright deep inside the cut (bias +2.7% of range vs +0.8%; RMSE >20 px from the edge 5.4% vs 3.5%; within 5 px the model is better, 1.1% vs 1.3%). The PNGs darken toward the bottom; the model regresses to average brightness far from measured pixels instead of continuing the gradient, and co-located junk context (scarred mode) makes it worse.
- Mean vs single sample: the mean is 2.3 dB better in PSNR; the sample has better spectrum_error on 8/10 recipes (not on aborted_scan/everything) but worse gradient_Pearson everywhere.

### P0 — Correctness and evaluation protocol (inference/eval only, no retraining)
1. **Fix the boundary self-leak**: when a clamped neighbour index equals the target, mark that channel fully unknown (`keep=0`) at inference, and apply the same rule in training ("neighbour dropout"). Do *not* duplicate the target. Re-run 2.5D evals and replace the Section 5 2.5D numbers.
2. **Make scarred / causal neighbours the primary 2.5D protocol.** Clean centred neighbours use the clean future frame `t+1`; report that setting only as an upper bound.
3. **Broaden evaluation**: add `undersampled_4x`, `structured_lines`, `stem_mixed` and `everything`; break results down per subtype (SPM 300×200 vs 256² / STEM); add learning-free baselines (copy-neighbour + linear fit, `skimage` biharmonic); report a single posterior sample alongside the mean for the realism metrics.
4. Optionally save float32 reconstructions (`evaluate.py` accepts `.npy` and float `.tif`) to remove uint8 rounding from both error and coverage.

### P1 — Uncertainty calibration (fit on `val`, never `test`)
1. **Baseline**: a scalar std multiplier α, chosen so the mean per-image `coverage_90` on scarred `val` images equals 0.90 (expected α ≈ 1.9–2.4). This fixes average coverage only. `uncertainty_vs_error_Pearson` does not change under scaling or offset.
2. **Feature-conditioned calibration**: σ_cal = f(sample std, distance to nearest known pixel, gap/run width, missing fraction, local known-pixel gradient energy), fitted with a Gaussian NLL or quantile loss on `val` scars (many variants per image). Then apply split-conformal on a held-out part of `val` so coverage is guaranteed. This one targets both coverage per recipe and `unc_r`.
3. **Fix the source (sample diversity)**: add epistemic spread through MC dropout (the model already has `dropout=0.1`), checkpoint/seed ensembles, and stochastic (SDE/noise-injected) sampling. Measure the "mean-vs-sample PSNR gap" diagnostic (target ≈ 3 dB) alongside cov90.

### P2 — Native-resolution model (retrain)
- Remove the 256² resize: run the fully convolutional UNet at native size with reflect-padding to a multiple of 32 (e.g. 200×300 → 224×320). Train on random crops or padded tiles. This removes the known-pixel loss (P0 issue 2), the anisotropic stretch and the ~47 dB round-trip ceiling. Quick test first: run the existing checkpoints padded at native size with no retraining.
- Ablate `rot90` augmentation (flips only): SPM scan lines are direction-specific, and rot90 mixes row and column statistics.
- Allow a slightly wider output clamp (±1.2) or robust percentile normalisation for out-of-range gaps.

### P3 — Mask-conditional flow matching (largest expected accuracy gain)
- The test mask families are known (`scar.py`). Train a conditional CFM: input = [x_t, y·keep, keep (+ neighbour frames and their masks)], with masks generated on the fly via `scar.random_specs` / `make_mask` as the starter kit recommends. Initialise from the unconditional checkpoint with zero-initialised extra input channels.
- Compare against zero-shot Restora-Flow at equal NFE. It should also need far fewer ODE steps and handle scarred or causal neighbours natively.

### P4 — Challenge deliverables not yet addressed
1. **Fewest-lines / skipping-pattern study**: rate-distortion curves (PSNR, SSIM, cov90 vs fraction of measured lines) for `regular_rows` (2×/4×/8×), `random_rows` (10–90%), `fibonacci`, `geometric` and `pixel_runs`.
2. **Next-frame adaptive line selection**: train `stack_depth=3, causal`. Given frames t-2 and t-1 (plus optional pilot rows of t), draw K samples of frame t, compute per-row predictive variance, measure the top-variance rows under a line budget, and inpaint the rest. Compare against regular/random skipping at the same budget. This is the "predict which lines can be skipped" requirement.
3. **STEM lattice plausibility**: per-subtype `spectrum_error`, and optional FFT-domain or periodicity priors for STEM.

### P5 — Lower priority / deferred
- 2D + 2.5D ensembling (may be subsumed by P2/P3).
- `stack_depth=5` centred (only after the P0 leak fix; temporal redundancy is already high).
- ODE-step and correction-step sweeps; checkpoint choice (`best_val_psnr` uses only 8 val images × 4 samples, so selection is noisy).
- Comparison with the collaborator diffusion baseline on the shared splits (needs the P0 leak fix first).
