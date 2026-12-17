# Fill the Gaps — current state (2026-12-17)

> **New (2026-12-17): §0 is a head-to-head comparison of flow matching and diffusion.** Both families are trained on the same split and evaluated by the same pipeline.
> Sections 1–7 below are unchanged from 2026-12-16. They use our earlier split and the v3 models; their numbers are not comparable with §0.

## 0. Unified comparison: flow matching vs diffusion (same split, same masks, same scorer)

**Setup.** Runbook: `integration/UNIFIED_EXPERIMENTS.md`. Tables and figures: `report/unified/`, made by `integration/unified_summary.py`.

- **Split.** The diffusion repo's `data/splits.json`, by whole day: train 457, calib 66, test 67.
  - Its copied `data/{train,calib,test}` folders were stale: 54 of the 67 test frames were also in `data/train`.
  - All five models were therefore retrained from scratch on folders rebuilt from the json, `data_clean/`.
- **Models.** All are trained on 1–3 combined `scar.py` damage types.

  | Model | What it is | Training |
  |---|---|---|
  | Diff-2D | Palette-style DDPM, single frame | 30k steps; masks cover at most 60 % |
  | Diff-2.5D | same, with clean previous frames t-1 and t-2 | 30k steps; masks cover at most 60 % |
  | Flow-2D | our mask-conditional flow matching | 12k steps |
  | Flow-2.5D | our model with clean history | 6k-step fine-tune of Flow-2.5D-rec |
  | Flow-2.5D-rec | our model with mixed history | 14k steps |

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

**PConv baseline.** This is the partial-convolution U-Net of Ayar et al. (2025), re-implemented in `pconv_baseline.py` and retrained on `data_clean/train` with the old run's settings (30k steps, batch 16).
- It gives one reconstruction and no uncertainty map.
- It is 1.25 ± 0.22 dB *below* interpolation on average, and below it on 73 % of the images.
- Flow-2D beats it by 2.92 ± 0.14 dB (97.5 % of the images); Diff-2D by 3.46 ± 0.29 dB.
- It beats interpolation only on large holes and cuts. In the gap sweep, holes at 50–87.5 % missing give PConv 36.1–33.3 dB, against interpolation 29.4–22.4 and Diff-2D 28.1–26.4. Flow-2.5D stays ahead at 42.6–38.4.
- Its training loss ended at the same level as the teammate's earlier run (0.05), so the low score is not a training failure.

Paired per-image PSNR differences (± 1 SE, n = 201):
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

---

*Report of 2026-12-16 (our split, v3 models):*

MIC 2026 Challenge 1.2. Team `restora_flow_1_2`, branch `feature/conditional-cfm`, model `runs/cond_causal_c2_v3` (`best_val_psnr.pt`, step 14000).

**The question.** Which acquisition artifacts can be fixed reliably by probabilistic inpainting, and which cannot? Put another way: how badly can an acquisition go wrong and still be recovered, and does the model *know* when it cannot recover?

## TL;DR

- **Fine-grained or periodic loss is recoverable even at high missing fractions.**
  - Skipping 3 of every 4 scan lines (`undersampled_4x`, **75 % missing**) still gives **38.4 dB / SSIM 0.98**.
  - Pixel dropouts, AFM line glitches, detector dust and structured lines (9–26 % missing) give **39–40.5 dB / SSIM ≥ 0.98**.
- **Large contiguous blocks are not reliably recoverable from one frame.**
  - An aborted scan (the bottom ~29 % of the frame missing in one block) drops to **28.7 dB / SSIM 0.73**.
  - The `everything` combination (62 % missing) drops to **29.6 dB**.
  - On these two recipes even a classical biharmonic fill beats the model on the PNG series.
- **The uncertainty is calibrated without post-hoc scaling.**
  - 90 % intervals cover **88.8 %** of missing pixels (v1 zero-shot model: 63 %).
  - The hardest recipes have the highest uncertainty-vs-error correlation (r ≈ 0.73).
  - So when the model fails, it does so *visibly*.
- **History helps most where single frames fail.**
  - Using the model's own previous reconstructions (realistic, causal) adds +1.7 dB on `torn`.
  - Clean previous frames would lift `aborted_scan` from 28.7 to **34.9 dB**.
  - Acquisition advice: if a scan aborts, the next frame should *not* fail in the same place.
- **With clean auxiliary frames (the teammate's 2.5D setting), the old v1 2.5D is still better on large gaps.** §2b compares the two on the same images.
  - v1 2.5D (centred, sees t+1): aborted scan 41.0 dB.
  - v3 with clean t-1, t-2: 35.8 dB.
  - v3 wins on small gaps and on calibration.
  - A clean-context v3 variant is needed for a fair comparison with the teammate.
- **Still pending:** the controlled "% missing vs accuracy" sweep (`gap_sweep.py`). It needs a B200 run (commands in §7), after which figure 6 and the recoverability table will be added.

## 1. Approach

| | v1 (previous) | **v3 (current)** |
|---|---|---|
| Model | unconditional OT-CFM prior, zero-shot mask guidance (Restora-Flow) | **mask-conditional flow matching**: the UNet sees `[x_t, y·keep, keep, ctx₁, code₁, ctx₂, code₂]` |
| Training masks | none (clean images only) | sampled on the fly from `scar.py` recipes + random specs + line-undersampling patterns (2–92 % missing) |
| Resolution | resized to 256², which loses measured pixels and caps PSNR at ~47 dB | **native resolution**, reflect-padded to a multiple of 32 |
| Temporal context | centred `[t-1, t, t+1]` with clean neighbours (unrealistic, and it leaked the target at sequence ends) | **causal, recursive**: frame t is conditioned on the model's *own* reconstructions of t-1, t-2. Trajectory k reuses trajectory k of earlier frames, so uncertainty propagates |
| Normalisation | per-image min/max (broken by exporter marker pixels at 0/65535) | robust 0.5–99.5 % quantiles of the measured pixels |
| Uncertainty | std of K=16 ODE draws | same, K=16 (32 Euler steps) |

Context code per pixel: 1 = measured in that frame, 0.5 = filled by our model, 0 = unavailable. During training the context is randomly dropped, clean, or scarred with masks co-located with the target's. This teaches the model not to trust filled-in history blindly.

Evaluation follows the official `evaluate.compute_metrics` on missing pixels. The test set is 64 frames from held-out acquisition dates × 10 `scar.py` recipes = 640 cases (seed 2026). Context modes:

| Mode | What the model sees from frames t-1, t-2 |
|---|---|
| `none` | nothing (single frame) |
| `scarred` | the raw, damaged previous acquisitions |
| **`recursive`** | **our own reconstructions of the previous frames (the deployment setting)** |
| `oracle` | the clean previous frames (upper bound only) |

## 2. Accuracy per artifact type

![PSNR by recipe](figures/fig1_recipe_psnr.png)

Test PSNR (dB) on missing pixels, mean over 64 frames. "Missing" = mean fraction of the image removed.

| Recipe | Missing | Biharmonic | v1 2D | Single frame | Scarred history | **Recursive** | Clean history (bound) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pixel dropouts | 9 % | 38.4 | 40.7 | 40.5 | 40.5 | **40.5** | 40.5 |
| AFM scan glitches | 17 % | 38.5 | 39.9 | 39.7 | 39.8 | **39.8** | 39.8 |
| detector dust | 16 % | 36.9 | 39.2 | 39.3 | 39.4 | **39.4** | 39.5 |
| structured lines | 26 % | 37.5 | – | 39.6 | 39.7 | **39.6** | 39.7 |
| undersampled 2× | 50 % | 36.5 | 36.6 | 36.9 | 36.9 | **36.9** | 36.9 |
| undersampled 4× | 75 % | 36.0 | – | 38.2 | 38.3 | **38.4** | 38.5 |
| STEM mixed | 21 % | 33.9 | – | 35.9 | 36.7 | **36.8** | 37.0 |
| torn | 15 % | 30.2 | 30.5 | 31.3 | 32.8 | **33.1** | 33.3 |
| aborted scan | 29 % | **31.7** | 32.5 | 29.8 | 25.1 | 28.6 | 34.9 |
| everything | 62 % | **30.5** | – | 29.6 | 26.1 | 29.6 | 33.9 |
| **overall** | 32 % | 35.0 | – | 36.1 | 35.5 | **36.3** | 37.4 |

Learning-free temporal baselines (copy the previous frame + a linear intensity fit) score 33.2 dB with the scarred previous frame and 32.5 dB with the clean one. The model beats them on every recipe.

Full metric set for the recursive mode:

| Recipe | PSNR | SSIM | Pearson | Gradient r | Spectrum err | Unc–err r | Coverage 90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pixel dropouts | 40.50 | 0.996 | 0.995 | 0.954 | 0.017 | 0.70 | 0.88 |
| AFM scan | 39.82 | 0.994 | 0.991 | 0.902 | 0.042 | 0.67 | 0.89 |
| detector dust | 39.44 | 0.982 | 0.993 | 0.863 | 0.033 | 0.68 | 0.91 |
| structured lines | 39.62 | 0.988 | 0.992 | 0.913 | 0.051 | 0.71 | 0.91 |
| undersampled 2× | 36.92 | 0.990 | 0.986 | 0.744 | 0.219 | 0.52 | 0.89 |
| undersampled 4× | 38.43 | 0.980 | 0.991 | 0.866 | 0.189 | 0.69 | 0.89 |
| STEM mixed | 36.78 | 0.966 | 0.985 | 0.842 | 0.059 | 0.68 | 0.90 |
| torn | 33.05 | 0.914 | 0.928 | 0.648 | 0.066 | 0.66 | 0.93 |
| aborted scan | 28.65 | 0.733 | 0.692 | 0.675 | 0.129 | 0.73 | 0.84 |
| everything | 29.61 | 0.882 | 0.840 | 0.724 | 0.206 | 0.73 | 0.85 |
| **overall** | **36.28** | **0.943** | **0.939** | **0.813** | **0.101** | **0.68** | **0.89** |

**What this says about recoverability:**

1. **Gap geometry matters more than the missing fraction.**
   - 75 % missing in thin, regularly spaced lines (38.4 dB) is far easier than 29 % missing in one block (28.6 dB).
   - What limits recovery is the **distance from a missing pixel to the nearest measured pixel**, not the pixel count. Every missing pixel in `undersampled_4x` is at most 2 rows from a measured row.
   - `undersampled_4x` (keep every 4th row) scores *above* `undersampled_2x` (drop every 2nd row), even though both are regular patterns in `scar.py`. We do not yet understand why. The sweep in §5 controls the fraction exactly per family and should settle it.
2. **Small holes are essentially solved.**
   - Dust, dropouts, line glitches and STEM artefacts are all ≥ 36.8 dB with SSIM ≥ 0.97.
   - The model improves on biharmonic by 1–3 dB, mostly in texture (gradient r).
3. **Medium holes (torn) benefit from history.** +1.7 dB recursive vs single frame. The previous frame shows what was under the tear.
4. **Large one-sided blocks are the failure mode.**
   - Far from the edge the model regresses toward an average brightness. It does not continue the global intensity gradient that the PNG series has (bias +2.7 % of range vs +0.8 % for biharmonic).
   - Damaged history at the *same location* (scarred mode) makes it worse (25.1 dB).
   - Clean history fixes it (34.9 dB). So a block loss is recoverable only if the information exists in another frame.

By data subtype (recursive):

| Subtype | n | PSNR | SSIM | Coverage 90 | Unc–err r |
|---|---:|---:|---:|---:|---:|
| PNG 300×200 (SPM, dated series) | 430 | 37.6 | 0.939 | 0.92 | 0.71 |
| TIFF 300×200 | 130 | 34.4 | 0.953 | 0.83 | 0.62 |
| TIFF 256×256 grey | 30 | 33.5 | 0.950 | 0.91 | 0.62 |
| TIFF 256×256 RGB (= grey) | 50 | 31.5 | 0.938 | 0.80 | 0.60 |

The TIFF series are under-represented in training (157 of 470 frames), and their uncertainty is slightly over-confident (coverage 0.80–0.83).

## 2b. 2.5D with clean auxiliary frames (the teammate's diffusion setting)

In this setting the neighbouring frames are **undamaged and not inpainted**, i.e. as if they had been acquired perfectly. It is an upper bound rather than a deployment scenario, but it is the setting of the teammate's 2.5D diffusion model. We have two models evaluated this way:

| | v1 Restora-Flow 2.5D (`runs/restora_flow_25d_s3`) | v3 conditional FM, `oracle` mode (`runs/cond_causal_c2_v3/eval_test_oracle`) |
|---|---|---|
| Auxiliary frames | clean **t-1 and t+1** (centred, so it uses a *future* frame) | clean **t-1 and t-2** (causal) |
| Trained with | always clean neighbours (unconditional prior over 3-frame stacks) | mixed history: 35 % clean, 50 % damaged + filled, 15 % none |
| Inference | zero-shot mask guidance, 256² resize, 64 ODE steps + 4 corrections, K=16 | native resolution, 32 Euler steps, K=16 |
| Recipes evaluated | the 6 original ones | all 10 |

Both use the same scarred test images, with identical scar seeds per image, so the comparison is paired. v1 2.5D clamps neighbour indices at sequence ends, so on the first and last frame of every sequence one "neighbour" *was the clean target itself*. That affects 11 of 64 test frames. The table below therefore uses the **53 leak-free frames**. On all 64 frames the overall numbers are v1 2.5D 38.54 and v3 clean history 37.48 dB.

![Clean neighbouring frames](figures/fig8_clean_context.png)

PSNR (dB) on missing pixels, 53 leak-free test frames (coverage-90 in brackets):

| Recipe | Biharmonic | Copy clean t-1 + linear fit | v1 2D | **v1 2.5D clean t±1** | v3 recursive | **v3 clean t-1, t-2** |
|---|---:|---:|---:|---:|---:|---:|
| pixel dropouts | 39.1 | 32.4 | 41.0 (0.78) | 40.1 (0.82) | 40.9 (0.90) | **41.0** (0.91) |
| AFM scan | 39.1 | 32.5 | 40.2 (0.76) | 39.9 (0.81) | **40.4** (0.90) | 40.4 (0.91) |
| detector dust | 37.3 | 32.5 | 39.5 (0.78) | 38.8 (0.81) | 39.8 (0.93) | **39.9** (0.93) |
| undersampled 2× | 37.4 | 32.4 | 37.4 (0.64) | **38.1** (0.64) | 37.9 (0.90) | 37.9 (0.89) |
| torn | 30.7 | 33.1 | 31.2 (0.60) | **35.6** (0.70) | 33.6 (0.94) | 34.0 (0.93) |
| aborted scan | 32.4 | 36.6 | 33.2 (0.27) | **41.0** (0.58) | 28.9 (0.83) | 35.8 (0.76) |
| **overall** | 36.0 | 33.2 | 37.1 (0.64) | **38.9** (0.73) | 36.9 (0.90) | 38.2 (0.89) |

v3 with clean history t-1, t-2 on all 10 recipes (64 frames; frames at the start of a sequence have fewer than 2 previous frames):

| Recipe | PSNR | SSIM | Gradient r | Spectrum err | Unc–err r | Coverage 90 | PSNR, frames with 2 previous |
|---|---:|---:|---:|---:|---:|---:|---:|
| pixel dropouts | 40.53 | 0.996 | 0.953 | 0.017 | 0.70 | 0.89 | 41.08 |
| AFM scan | 39.77 | 0.994 | 0.901 | 0.043 | 0.67 | 0.90 | 40.31 |
| detector dust | 39.46 | 0.982 | 0.864 | 0.033 | 0.69 | 0.92 | 40.01 |
| structured lines | 39.66 | 0.988 | 0.914 | 0.051 | 0.72 | 0.91 | 40.18 |
| undersampled 2× | 36.93 | 0.990 | 0.747 | 0.221 | 0.54 | 0.88 | 38.13 |
| undersampled 4× | 38.52 | 0.979 | 0.867 | 0.191 | 0.69 | 0.86 | 39.13 |
| STEM mixed | 36.97 | 0.968 | 0.841 | 0.059 | 0.69 | 0.91 | 37.29 |
| torn | 33.33 | 0.919 | 0.662 | 0.065 | 0.67 | 0.92 | 33.84 |
| aborted scan | 34.87 | 0.839 | 0.746 | 0.065 | 0.64 | 0.76 | 35.70 |
| everything | 33.87 | 0.914 | 0.747 | 0.189 | 0.68 | 0.80 | 34.89 |
| **overall** | **37.39** | **0.957** | **0.824** | **0.093** | **0.67** | **0.88** | |

**Reading:**

- **Small and medium-density gaps.** Clean history adds almost nothing: dropouts, AFM glitches and dust gain ≤ 0.1 dB over recursive history. A single frame already contains the information. Here v3 beats v1 2.5D by 0.5–1.1 dB, with much better calibration (coverage 0.91–0.93 vs 0.81–0.82).
- **Large gaps.** Here the clean auxiliary frames matter, and **v1 2.5D is clearly better** (aborted scan 41.0 vs 35.8 dB; torn 35.6 vs 34.0 dB). This setting is where our current model is weakest. There are three likely reasons:
  1. **Future frame.** v1 2.5D sees t+1, so it *interpolates* between two clean frames, whereas v3 extrapolates from the past only. A causal model cannot do that in deployment, but the teammate's setting may allow it.
  2. **Under-trusted history.** v3 was trained to be sceptical of its context: half the time the history was damaged or filled in. It therefore under-uses perfect history. Simply copying the clean previous frame with a linear intensity fit beats it on the aborted scan (36.6 vs 35.8 dB). The gallery below shows the same thing: with 68 % missing (`everything`) and clean previous frames available, the model still blurs the cell body instead of copying it from t-1.
  3. **Smaller error bars.** v1 2.5D's coverage on the aborted scan is still only 0.58, so its error bars are too small even where its accuracy is high.
- **Fair comparison with the teammate.** This needs a v3 variant trained *only* with clean auxiliary frames, matching their neighbour layout (t-1, t+1 or t-1, t-2). See §6.

Same PNG frame as figure 2 in §3, now with clean previous frames instead of our own reconstructions:

![Gallery with clean history](figures/fig9_gallery_png_clean_history.png)

## 3. Generations and uncertainty maps

Each row is one recipe applied to the same held-out frame. The columns are:

- the ground truth;
- the observed input (pink = missing);
- the posterior mean of K=16 draws (the submitted reconstruction);
- one single posterior draw;
- the predicted std;
- the actual absolute error of the mean.

The std and error maps share a colour scale, so where the uncertainty is informative they should look alike.

**PNG series frame** (the hardest subtype for large cuts):

![Gallery PNG](figures/fig2_gallery_png.png)

**`.gwy` TIFF series frame:**

![Gallery TIFF](figures/fig3_gallery_tiff.png)

Observations:

- For thin gaps the std map concentrates on cell edges and steep topography, exactly where the error is.
- For the aborted scan the PNG frame shows a hallucinated bright structure inside the cut. The std map lights up the whole block, so a user would know not to trust it.
- On the TIFF frame the same recipe is recovered at 44.5 dB because the missing region is mostly flat background. Recoverability depends on *what* falls into the gap as well as how large the gap is.
- A single draw is sharper and more realistic than the mean (see the table below) but is ~2.3 dB worse in PSNR. We submit the mean as the reconstruction, the std as the uncertainty, and keep draws for realism checks.

| Recipe | PSNR mean | PSNR one draw | Gradient r mean | Gradient r draw | Spectrum err mean | Spectrum err draw |
|---|---:|---:|---:|---:|---:|---:|
| pixel dropouts | 40.5 | 38.3 | 0.95 | 0.93 | 0.017 | **0.014** |
| AFM scan | 39.8 | 37.8 | 0.90 | 0.87 | 0.042 | **0.031** |
| detector dust | 39.4 | 37.0 | 0.86 | 0.79 | 0.033 | **0.022** |
| structured lines | 39.6 | 37.5 | 0.91 | 0.87 | 0.051 | **0.033** |
| undersampled 2× | 36.9 | 35.6 | 0.74 | 0.73 | 0.219 | **0.122** |
| undersampled 4× | 38.4 | 36.2 | 0.87 | 0.80 | 0.189 | **0.069** |
| STEM mixed | 36.8 | 34.2 | 0.84 | 0.77 | 0.059 | **0.035** |
| torn | 33.1 | 30.3 | 0.65 | 0.50 | 0.066 | **0.042** |
| aborted scan | 28.6 | 26.6 | 0.68 | 0.55 | **0.129** | 0.182 |
| everything | 29.6 | 25.9 | 0.72 | 0.57 | **0.206** | 0.300 |

The mean is blurrier in frequency space (higher spectrum error) on 8 of 10 recipes. The exception is large blocks, where individual draws hallucinate structure.

## 4. Is the uncertainty trustworthy?

![Calibration](figures/fig4_calibration.png)

| Recipe | v1 2D (zero-shot) | v3 single frame | **v3 recursive** |
|---|---:|---:|---:|
| pixel dropouts | 0.77 | 0.89 | 0.88 |
| AFM scan | 0.75 | 0.90 | 0.89 |
| detector dust | 0.77 | 0.91 | 0.91 |
| structured lines | – | 0.91 | 0.91 |
| undersampled 2× | 0.64 | 0.85 | 0.89 |
| undersampled 4× | – | 0.69 | 0.89 |
| STEM mixed | – | 0.91 | 0.90 |
| torn | 0.59 | 0.89 | 0.93 |
| aborted scan | 0.28 | 0.88 | 0.84 |
| everything | – | 0.86 | 0.85 |
| **overall** | 0.63 | 0.87 | **0.89** |

Coverage-90 is the fraction of missing pixels whose true value lies inside mean ± 1.645·std; the target is 0.90.

- **Scaling.** A scalar std multiplier fitted on the validation split is α = 1.014, which gives test coverage 0.892. The raw std is already calibrated on average.
- **Why it calibrates.** In v1 the K draws shared a common bias (the mean was only 0.5 dB better than a draw), and α ≈ 2.4 was needed. Mask-conditional training gives genuinely diverse posterior draws (mean 2.3 dB better than a draw).
- **Error ranking.** Uncertainty and error correlate pixel-wise at r = 0.68 overall, and highest (0.73) on the failure-mode recipes.
- **Remaining gaps.** The weak spots are the large cuts (0.84) and the TIFF subtypes (0.80–0.83).

## 5. How much can be missing? (sweep pending)

`gap_sweep.py` mirrors the teammate's diffusion study so the two can be compared directly.

- **Damage families:** five, each tuned to an exact missing fraction: regular rows, random rows, pixel runs, holes and dust.
- **Fractions:** 10 / 25 / 50 / 75 / 87.5 % missing.
- **Data:** 16 held-out frames.
- **Methods:** single frame, recursive history, and biharmonic.

`make_report.py` will then produce:

- `figures/fig6_gap_sweep.png`: PSNR, SSIM, uncertainty–error r and coverage-90 vs % missing per family.
- `figures/fig7_sweep_examples_*.png`: visual examples at increasing damage.
- `tables/recoverability.csv`: for each family, the **largest missing fraction that is still "accurate"**. "Accurate" is defined here as PSNR ≥ 35 dB and SSIM ≥ 0.95 on missing pixels, with calibrated uncertainty (coverage-90 ≥ 0.85).

The recipe results above give a preliminary answer to the recoverability question:

| Artifact family | Preliminary verdict |
|---|---|
| Regular line skipping | recoverable to at least 75 % missing (38.4 dB) |
| Random pixel / short-run dropouts | recoverable; ≥ 40 dB at 9 %, needs the sweep for the upper limit |
| Small holes / dust | recoverable to at least 16 % (39.4 dB) |
| Tears (medium blobs) | borderline: 33 dB single-frame, recoverable with history |
| Large one-sided blocks (aborted scan) | **not reliably recoverable from one frame** (28.6 dB); recoverable only with undamaged history (34.9 dB); always flagged by high std |

## 6. Limitations and next steps

Known limitations:

- **Large-cut bias.** The model does not extrapolate global intensity trends deep into big blocks. The planned fix is to give the model the target's own push-pull fill as an extra input channel.
- **Checkpoint selection is noisy.** `best_val_psnr` is chosen on 16 val frames.
- **Unequal TIFF calibration.** Calibration is weaker on the TIFF subtypes.
- **Comparison with diffusion.** Done; see §0.
- **Clean history is under-used.** v3 does not fully exploit clean auxiliary frames on large gaps (§2b).

Candidate next steps, to agree on before starting:

1. Run the gap sweep (required for §5).
2. For the comparison with the teammate's 2.5D diffusion: fine-tune or train a v3 variant that always sees clean auxiliary frames (`p_ctx_clean=1`), with the same neighbour layout as the teammate (t-1, t+1 or t-1, t-2). About 1 h on the B200.
3. Scan planning: use the per-row predictive variance from the previous frames to choose which lines to measure. This covers the challenge's "which lines can be skipped" question.
4. Large-cut fix (v4).
5. Ablations (`--n-ctx 0`, `--rot90`).
6. Collaborator comparison on the shared splits.

## 7. Reproduce

```bash
cd restora_flow_1_2 && conda activate hackathon
# test evaluation, all context modes
for MODE in none scarred recursive oracle; do
  python -u evaluate_cond.py --checkpoint runs/cond_causal_c2_v3/checkpoints/best_val_psnr.pt \
      --context-mode $MODE --num-samples 16 --ode-steps 32 --max-infer-batch 512 \
      --out-dir runs/cond_causal_c2_v3/eval_test_$MODE
done
# gap sweep (B200) + biharmonic reference (CPU)
python -u gap_sweep.py --checkpoint runs/cond_causal_c2_v3/checkpoints/best_val_psnr.pt \
    --methods single,recursive --out runs/cond_causal_c2_v3/gap_sweep --workers 8
python -u gap_sweep.py --checkpoint runs/cond_causal_c2_v3/checkpoints/best_val_psnr.pt \
    --methods biharmonic --out runs/cond_causal_c2_v3/gap_sweep_biharmonic --workers 24
# figures and tables for this report
python make_report.py --sweep runs/cond_causal_c2_v3/gap_sweep \
    --sweep-baseline runs/cond_causal_c2_v3/gap_sweep_biharmonic
```
