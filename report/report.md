# Fill the Gaps: flow matching vs diffusion for probabilistic SICM inpainting

MIC 2026 Challenge 1.2, *Fill the Gaps: Probabilistic Microscopy Inpainting and Scan Prediction*. Final results, 2026-12-18.

Contributors: Ekaterina Sedykh (University of Bern), diffusion model, PConv baseline and the shared evaluation pipeline; this repository's authors, flow matching and the unified experiments.

**The question.** Which acquisition artefacts can probabilistic inpainting repair, and how much of a scan can be missing before it fails? Does the model know when it fails? Can its uncertainty tell us which lines to scan next?

**What we compare.** Two generative model families, each in a single-frame (2D) version and a version that also sees the two previous frames of the time series (2.5D). Both are trained, calibrated and scored by one pipeline on one split. Linear interpolation and a partial-convolution U-Net are the baselines.

## Methods

**Flow matching (ours; repo root).** A mask-conditional flow-matching model [Lipman et al. 2023] with ~31 M parameters. Its UNet comes from Restora-Flow [Hadzic et al. 2026], which derives from guided-diffusion [Dhariwal & Nichol 2021] via med-ddpm [Dorjsembe et al. 2024].
- **Input:** `[x_t, y·keep, keep, ctx₁, code₁, ctx₂, code₂]`, where `y` is the measured image and `keep` is 1 on measured pixels. The code is 1 for a measured context pixel, 0.5 for a pixel filled by the model, and 0 when no frame is available.
- **Training masks:** drawn on the fly from `scar.py` damage types plus line-undersampling patterns, covering 2–92 % of the image.
- **Resolution:** native, reflect-padded to a multiple of 32.
- **Normalisation:** the 0.5–99.5 % quantiles of the measured pixels.
- **Warm start:** an unconditional flow-matching prior with minibatch-OT pairing (`train.py`) [Tong et al. 2024].
- **Variants:** Flow-2D has no context. Flow-2.5D-rec is trained on a mix of no, clean and damaged-then-filled history, so it can run recursively on its own reconstructions. Flow-2.5D is Flow-2.5D-rec fine-tuned on clean history.
- **Inference:** K = 16 samples with 32 Euler steps. The reconstruction is the sample mean; the uncertainty is the sample std times one multiplier fitted on the calibration split.

**Diffusion (`diffusion/`).** A Palette-style [Saharia et al. 2022] conditional DDPM [Ho et al. 2020]: 63 M parameters, 1000 training steps, 50 DDIM sampling steps [Song et al. 2021]. It uses the same normalisation and the same calibration procedure. The 2.5D version takes the two previous frames, found by the time stamp in the file name.

**Baselines.**
- **Interpolation:** linear, down each column.
- **PConv:** the partial-convolution [Liu et al. 2018] U-Net of Ayar et al. (2025), re-implemented in `diffusion/pconv_baseline.py`.

**Data.** 590 SICM images [Ayar et al., Zenodo 2025; CC BY-SA 4.0].

**Shared pipeline.** `diffusion/predict.py`, `calibrate.py`, `gap_sweep.py`, `scan_planning.py` and `rolling_eval.py`, with the starter kit's `scar.py` and `evaluate.py`. The flow models run in it through `integration/fillgaps_adapter.py`; the condition it builds matches our own inference code to within 2e-7.

## Results

**Setup.** Commands: [`REPRODUCE.md`](../REPRODUCE.md). Tables and figures: `report/unified/`, made by `integration/unified_summary.py`.

- **Split.** `diffusion/data/splits.json`, by whole imaging day or block of 20 numbered frames: train 457, calib 66, test 67. No day appears in two splits.
  - All models read the split only from this json, through `integration/make_unified_split.py`.
  - Every number below comes from models trained from scratch on this split. An earlier copy of the split folders had gone stale and put test frames into training; no checkpoint from that copy is used.
- **Models.** All are trained on 1–3 combined `scar.py` damage types.

  | Model | What it is | Training |
  |---|---|---|
  | Diff-2D | Palette-style DDPM, single frame | 30k steps; masks cover at most 60 % |
  | Diff-2.5D | same, with clean previous frames t-1 and t-2 | 30k steps; masks cover at most 60 % |
  | Flow-2D | our mask-conditional flow matching | 12k steps |
  | Flow-2.5D | our model with clean history | 6k-step fine-tune of Flow-2.5D-rec |
  | Flow-2.5D-rec | our model with mixed history | 14k steps |
  | PConv | partial-convolution U-Net (Ayar et al. 2025), one reconstruction, no uncertainty | 30k steps, batch 16 |

- **Inference.**
  - K = 16 samples per image.
  - Diffusion: 50 DDIM steps.
  - Flow: 32 Euler steps, run through `integration/fillgaps_adapter.py`.
  - Each model gets one std multiplier, fitted on the calib split (132 damaged images). Diff ×2.17 / ×2.04; Flow ×1.57 / ×1.72 (clean) / ×1.64 (rec).
- **Test set.** 201 damaged images: `scar.py --mode random --k 1-3 --max-coverage 0.6 --variants 3 --seed 2`.
- **Scoring.** The starter-kit `evaluate.py`, on the missing pixels.
- **Context in `predict.py`.** 2.5D models get clean previous frames. 132 of 201 test images have both previous frames, 12 have one, and 57 have none. The numbered `.gwy` frames carry no timestamp, so they never get context.

**Table U1. Test set (201 images), mean over images.**

| Model | PSNR | median | worse than Interp | SSIM | Pearson | grad r | spectrum err | unc–err r | cov90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Interpolation | 40.96 | 41.51 | – | 0.976 | 0.975 | 0.754 | 0.071 | – | – |
| Diff-2D | 43.17 | 43.26 | 7.5 % | 0.972 | 0.970 | 0.799 | 0.072 | **0.614** | 0.869 |
| Diff-2.5D | **44.00** | 43.32 | **3.5 %** | 0.985 | 0.991 | **0.815** | **0.067** | 0.599 | 0.867 |
| Flow-2D | 42.63 | 42.64 | 25.9 % | 0.981 | 0.983 | 0.780 | 0.077 | 0.528 | 0.959 |
| Flow-2.5D | 43.30 | **43.48** | 21.9 % | **0.987** | **0.993** | 0.796 | 0.073 | 0.524 | 0.957 |
| Flow-2.5D-rec | 43.05 | 42.98 | 23.4 % | 0.985 | 0.992 | 0.788 | 0.075 | 0.522 | 0.958 |
| PConv (partial-conv U-Net, authors' baseline) | 39.71 | 40.97 | 73.1 % | 0.964 | 0.977 | 0.707 | 0.083 | – | – |

**PConv baseline.** This is the partial-convolution U-Net of Ayar et al. (2025), re-implemented in `diffusion/pconv_baseline.py` and trained on the unified train split (30k steps, batch 16).
- It gives one reconstruction and no uncertainty map.
- It is 1.25 ± 0.22 dB *below* interpolation on average, and below it on 73 % of the images.
- Flow-2D beats it by 2.92 ± 0.14 dB (97.5 % of the images); Diff-2D by 3.46 ± 0.29 dB.
- It beats interpolation only on large holes and cuts. In the gap sweep, holes at 50–87.5 % missing give PConv 36.1–33.3 dB, against interpolation 29.4–22.4 and Diff-2D 28.1–26.4. Flow-2.5D stays ahead at 42.6–38.4.
- Its final training loss (0.05) matches an earlier independent run, so the low score is not a training failure.

Paired per-image PSNR differences (± 1 SE, n = 201; the three damage variants of a frame share the clean image, so these SEs are somewhat optimistic):
- **Flow vs Diffusion.**
  - 2D: −0.54 ± 0.21 dB; flow wins 18 % of the images.
  - 2.5D clean: −0.70 ± 0.13 dB; flow wins 12 %.
- **2.5D vs 2D.**
  - Flow: +0.66 ± 0.16 dB; 2.5D wins 80 %.
  - Diffusion: +0.83 ± 0.24 dB; 2.5D wins 67 %.
- **Recursive vs clean history (flow):** −0.25 ± 0.05 dB.

![Flow − diffusion per damage type](unified/figU1_damage_diff.png)

*Figure U1. Per-image PSNR difference, flow minus diffusion, grouped by damage type. An image counts in every group whose damage type its combination contains.*

**What the comparison shows.**

1. **Diffusion is more accurate on most damage types; flow matching is more robust.**
   - Diffusion leads by 0.5–1.5 dB on fine and small damage: pixel runs, random columns, geometric and Fibonacci spacing. The gap is largest at ≤ 10 % missing (48.5 vs 46.4–46.8 dB).
   - Flow matching wins on large cuts: +6.8 dB in 2D and +2.7 dB in 2.5D (Figure U2).
   - Flow is never far behind anywhere. Its worst image is −4.8 dB below interpolation (Flow-2.5D); Diff-2D's worst is −15 dB.
   - Flow matching has higher SSIM and Pearson than diffusion in both 2D and 2.5D.
   - Above 45 % missing, the two 2.5D models are equal (42.8 dB).
2. **Single-frame diffusion has rare but large failures.** Diff-2D is below interpolation on 7.5 % of the images, every time on a large cut, by up to 15 dB. This is why its SSIM (0.972) is below interpolation's (0.976). The failures are visible in its std map (Figure U2). Previous frames fix most of them; the remaining cuts go to Diff-2.5D 36.8 dB vs Flow-2.5D 39.5 dB.
3. **Flow is often slightly below interpolation on easy images, diffusion rarely.** Flow is below interpolation on 22–26 % of the images (44 for Flow-2.5D, 52 for Flow-2D); diffusion on 3.5–7.5 %.
   - These images are lightly damaged: median 15–17 % missing, against 25 % for the whole test set.
   - Their damage is mostly thin lines and columns (Fibonacci spacing, random or regular columns, lines). Interpolation is already strong there (median 42.7 dB), and flow loses by small margins.
   - Ruled out: numerical precision. Re-running Flow-2.5D in fp32 with 64 Euler steps (instead of bf16 and 32) did not help: −0.14 ± 0.01 dB overall, and 46.5 vs 46.8 dB at ≤ 10 % missing.
   - So the gap comes from the model, not the sampler. One untested explanation: the flow models were trained on masks covering 2–92 % of the image, while diffusion was trained on at most 60 %, the same range as the test set. Diffusion therefore spent its whole training budget on the test-like range.
4. **Calibration.**
   - With a single multiplier fitted on calib, flow over-covers on test (cov90 0.96) and diffusion under-covers (0.87).
   - Raw flow samples are closer to calibrated: calib cov90 before scaling 0.79 vs 0.64 for diffusion.
   - Diffusion's std ranks errors better: unc–err r 0.60–0.61 vs 0.52.
5. **History.** Both families gain about 0.7–0.8 dB from two clean previous frames. Using the flow model's own reconstructions instead of clean frames costs only 0.25 dB.

![Large-cut examples](unified/figU2_cut_examples.png)

*Figure U2. The three test images where Flow-2D beats Diff-2D by the largest margin. All are large cuts. Single-frame diffusion invents structure in the cut but flags it with a large std. Flow matching continues the image smoothly, and 2.5D context closes most of the remaining gap.*

**How much can be missing? (`gap_sweep.py`, 16 test frames per cell, PSNR in dB)**

| Family | Missing | Interp | Diff-2D | Diff-2.5D | Flow-2D | Flow-2.5D |
|---|---:|---:|---:|---:|---:|---:|
| holes | 25 % | 33.8 | 36.9 | 43.3 | 42.1 | **43.4** |
| holes | 50 % | 29.4 | 28.1 | 41.4 | 40.5 | **42.6** |
| holes | 75 % | 24.9 | 29.9 | 34.2 | 36.2 | **40.5** |
| holes | 87.5 % | 22.4 | 26.4 | 23.4 | 30.2 | **38.4** |
| dust | 10 % | 43.2 | 48.2 | **48.4** | 45.9 | 46.5 |
| dust | 87.5 % | 30.0 | 42.1 | 29.4 | 42.2 | **42.8** |
| pixel runs | 10 % | 47.1 | 49.4 | **49.6** | 47.3 | 47.7 |
| pixel runs | 87.5 % | 38.1 | 41.0 | **46.6** | 45.6 | 45.7 |
| random rows | 50 % | 43.1 | 44.3 | **44.5** | 43.9 | 44.0 |
| random rows | 87.5 % | 38.9 | 38.5 | 27.1 | 39.8 | **41.2** |
| regular rows | 10 % | 47.3 | 49.1 | **49.2** | 47.8 | 48.0 |
| regular rows | 87.5 % | 41.7 | 41.6 | 32.3 | 42.4 | **42.7** |

Full table: `unified/sweep_psnr.csv`; figures `unified/figU_sweep_u_gap_sweep*.png`.

- **Diffusion leads at low and medium damage** by about 0.5–2 dB.
- **Flow matching degrades gracefully to 87.5 % missing**, and wins on holes from 50 % up (+1.2 to +12 dB).
- **Diff-2.5D collapses at 87.5 % missing**, below interpolation for dust and random rows. Diff-2D collapses on holes from 25 % up.
  - Both diffusion models were trained on masks covering at most 60 %; the flow models saw up to 92 %.
  - This is part of the difference. It is a training-range effect rather than a property of the model families.
- **Coverage over the sweep:** flow 0.94–0.96 in every family; diffusion 0.80–0.96.

**Which lines to scan? (`scan_planning.py`, 16 frames, PSNR in dB)**

| Strategy | Budget (rows scanned) | Diff-2D | Diff-2.5D | Flow-2D | Flow-2.5D |
|---|---:|---:|---:|---:|---:|
| regular | 50 % | 46.8 | 47.1 | 46.1 | 45.9 |
| random | 50 % | 43.8 | 43.8 | 43.3 | 43.4 |
| adaptive (highest std rows) | 50 % | 48.1 | 48.8 | 46.4 | 48.1 |
| forecast (from t-1, t-2 only) | 50 % | – | 48.8 | – | 46.4 |
| adaptive | 25 % | 45.1 | **45.6** | 44.4 | 45.4 |

- **Uncertainty-guided line choice works for both families:** adaptive beats regular, which beats random, at almost every budget. The exception is Flow-2D at 33 %, where regular is 0.3 dB ahead.
- **Diffusion's std gives the better line ranking.** This is consistent with its higher unc–err r.
- **Diffusion's coverage is erratic for regular skipping** (0.65–0.73 at a 33 % budget). Flow stays at 0.95–0.96.

**Running a time series with own reconstructions as history (`rolling_eval.py`; 4 chains × 8 frames, PSNR in dB)**

| History | holes 30 % | random rows 50 % | regular rows 50 % |
|---|---:|---:|---:|
| Interpolation | 32.3 | 44.4 | 45.3 |
| Diff-2D | 34.6 | 45.8 | 46.8 |
| Diff-2.5D, clean history | 43.0 | **45.9** | **47.1** |
| Diff-2.5D, recursive | 42.9 | 45.9 | 47.0 |
| Flow-2.5D, clean history | **43.8** | 45.3 | 46.3 |
| Flow-2.5D, recursive | 43.8 | 45.3 | 46.3 |
| Flow-2.5D-rec, recursive | 43.5 | 45.2 | 46.4 |

- **Recursive history costs both families ≤ 0.1 dB** over 8 frames, with no drift.
- **Holes:** flow is ahead (+0.8 dB) and diffusion 2D fails (34.6 dB).
- **Row damage:** diffusion is ahead by 0.6–0.8 dB.
- **Caveat:** the masks are independent per frame, so a gap rarely sits where the previous frame's gap was.

**Bottom line for the challenge question.** Both probabilistic families beat interpolation by 2–3 dB on average and produce usable uncertainty maps.
- **Diffusion:** sharper at small and medium damage, and its std is the better guide for choosing scan lines.
- **Flow matching:** about 1.5× fewer network calls per sample (32 vs 50), never fails badly, and extends to 87.5 % missing. Its calibrated intervals are conservative.
- **Large one-sided cuts** remain the hardest case for single-frame models. Clean or self-reconstructed history fixes most of the error.

## References

Full list with BibTeX: [`../README.md`](../README.md#references), [`../CITATIONS.bib`](../CITATIONS.bib).
