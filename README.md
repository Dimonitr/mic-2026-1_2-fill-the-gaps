# Fill the Gaps: flow matching vs diffusion for probabilistic SICM inpainting

Submission for **MIC 2026 Challenge 1.2: Fill the Gaps (Probabilistic Microscopy Inpainting and Scan Prediction)**.

We fill missing scan lines, holes, cuts and dust in scanning ion-conductance microscopy (SICM) images. Each model draws 16 posterior samples per image; the mean is the reconstruction and the calibrated std is a per-pixel uncertainty map. We then use that uncertainty to decide which lines of the next frame to scan.

Two generative model families are compared on one split, with one damaged test set and one scoring pipeline:
- **Mask-conditional flow matching** (this repo's root): 31 M parameters, native resolution, 32 Euler steps per sample.
- **Conditional diffusion** (`diffusion/`): a Palette-style DDPM, 63 M parameters, 50 DDIM steps per sample.

Each family has a single-frame (**2D**) version and a version that also sees the two previous frames of the time series (**2.5D**). The baselines are column-wise linear interpolation and the partial-convolution U-Net of Ayar et al. (2025).

## Results

Test set: 201 damaged images, i.e. 67 frames from held-out imaging days × 3 random combinations of 1–3 `scar.py` damage types, covering up to 60 %. Metrics are from the starter kit's `evaluate.py`, on the missing pixels.

| Model | PSNR | SSIM | gradient r | uncertainty–error r | 90 % coverage |
|---|---:|---:|---:|---:|---:|
| Interpolation | 40.96 | 0.976 | 0.754 | – | – |
| PConv (Ayar et al.) | 39.71 | 0.964 | 0.707 | – | – |
| Diffusion 2D | 43.17 | 0.972 | 0.799 | 0.614 | 0.869 |
| Diffusion 2.5D | **44.00** | 0.985 | **0.815** | 0.599 | 0.867 |
| Flow matching 2D | 42.63 | 0.981 | 0.780 | 0.528 | 0.959 |
| Flow matching 2.5D | 43.30 | **0.987** | 0.796 | 0.524 | 0.957 |
| Flow matching 2.5D, own reconstructions as history | 43.05 | 0.985 | 0.788 | 0.522 | 0.958 |

- **Both generative families beat interpolation by 2–3 dB** and give usable uncertainty maps. PConv is below interpolation.
- **Diffusion is more accurate on most damage types** (by 0.5–1.5 dB). Its uncertainty ranks errors better and is the better guide for choosing which lines to scan.
- **Flow matching is more robust.**
  - It wins on large cuts: +6.8 dB in 2D, +2.7 dB in 2.5D.
  - It degrades gracefully up to 87.5 % missing, where diffusion collapses. Diffusion was trained only up to 60 % missing.
  - It needs 32 rather than 50 network calls per sample.
- **Two previous frames add about 0.7–0.8 dB** to both families. Using the model's own reconstructions as history instead of clean frames costs only about 0.25 dB, with no drift over 8 frames.

Full results, figures and discussion: **[`report/report.md`](report/report.md)**. The tables are in `report/unified/`.

![Large cuts](report/unified/figU2_cut_examples.png)

## Reproducing

See **[`REPRODUCE.md`](REPRODUCE.md)**.
- **Setup:** data, environment and the external UNet.
- **Route A:** evaluate the released checkpoints (about 1 h on one GPU).
- **Route B:** retrain everything (about 3 h on one B200).

The checkpoints and the exact damaged test sets are attached to the GitHub release.

## Repository layout

| Path | What |
|---|---|
| `config.py`, `data_utils.py` | Paths (overridable by environment variables) and image and split handling |
| `model.py`, `train.py` | Unconditional flow-matching prior, used as the warm start |
| `cond_data.py`, `cond_model.py`, `cond_infer.py`, `train_cond.py` | Mask-conditional flow matching: training masks and context, model, sampler, training |
| `integration/make_unified_split.py` | Builds the shared split from `diffusion/data/splits.json` |
| `integration/fillgaps_adapter.py` | Runs the flow models inside the `diffusion/` pipeline |
| `integration/unified_summary.py` | Report tables and figures |
| `diffusion/` | Diffusion model, PConv baseline and the shared evaluation pipeline: `predict.py`, `calibrate.py`, `gap_sweep.py`, `scan_planning.py`, `rolling_eval.py`, `visualize.py`. See `diffusion/README.md` |
| `weights/calibration/` | Fitted std multipliers, one per model |
| `report/` | Final report and figures |
| `splits_unified.json` | The shared split in the format of the root scripts; `make_unified_split.py` rewrites it for your paths |

The flow-matching UNet comes from [Restora-Flow](https://github.com/imigraz/Restora-Flow) (`medical/generative_model`, commit `00e04a9`). It is not modified.
