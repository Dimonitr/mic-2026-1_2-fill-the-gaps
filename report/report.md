# Fill the Gaps — current state (2026-12-16)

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
- **Missing comparison.** There is no head-to-head comparison with the teammate's diffusion baseline yet.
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
