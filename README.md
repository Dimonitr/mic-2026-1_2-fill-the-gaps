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
| `CITATIONS.bib` | BibTeX for every work, code base and dataset listed under References |

`splits_unified.json` (the split with absolute paths, read by the root scripts) and `local_paths.py` (optional machine-specific paths) are created locally and are not tracked; see `REPRODUCE.md`.

## Contributors

- **Diffusion model, PConv baseline and the shared evaluation pipeline (`diffusion/`):** Ekaterina Sedykh, University of Bern.
- **Mask-conditional flow matching, integration of the two pipelines, unified experiments:** this repository's authors.

## Data

The 590 SICM images come from Ayar et al., *SICM images dataset*, Zenodo, 2025, [record 24306933](https://zenodo.org/records/24306933), licensed CC BY-SA 4.0. They are not included in this repository. The damaged test sets attached to the release are derived from them and are shared under the same licence. The damage generator (`scar.py`) and the scorer (`evaluate.py`) are from the challenge starter kit (Challenge 1.2, Zahra Ayar Dulabi, EPFL).

## References

BibTeX for all entries: [`CITATIONS.bib`](CITATIONS.bib).

**Data and task**
- Z. Ayar, M. Penedo, J. Shi, B. Drake, G. Fantner. *SICM images dataset.* Zenodo, 2025. https://zenodo.org/records/24306933
- Z. Ayar, M. Penedo, B. Drake, J. Shi, S. M. Leitao, I. Krawczuk, H. Miljkovic, A. Radenovic, J. Ban, V. Cevher, G. E. Fantner. *Deep-learning-assisted SICM for enhanced real-time imaging of nanoscale biological dynamics.* bioRxiv 2025, doi:10.1101/2025.07.08.663539; published in Small Methods, doi:10.1002/smtd.202501080. The PConv baseline follows this paper.

**Flow matching**
- A. Hadzic, F. Thaler, L. Bogensperger, S. J. Joham, M. Urschler. *Restora-Flow: Mask-Guided Image Restoration with Flow Matching.* WACV 2026. Code: https://github.com/imigraz/Restora-Flow (`medical/generative_model`, commit `00e04a9`). We use its UNet definition unmodified.
- Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le. *Flow Matching for Generative Modeling.* ICLR 2023.
- A. Tong, K. Fatras, N. Malkin, G. Huguet, Y. Zhang, J. Rector-Brooks, G. Wolf, Y. Bengio. *Improving and generalizing flow-based generative models with minibatch optimal transport.* TMLR 2024. Minibatch OT pairing for the warm-start prior.

**Diffusion**
- J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
- J. Song, C. Meng, S. Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021. DDIM sampling.
- C. Saharia, W. Chan, H. Chang, C. Lee, J. Ho, T. Salimans, D. Fleet, M. Norouzi. *Palette: Image-to-Image Diffusion Models.* SIGGRAPH 2022. Our diffusion model re-implements its conditioning scheme; no Palette code is used.

**Networks and baselines**
- P. Dhariwal, A. Nichol. *Diffusion Models Beat GANs on Image Synthesis.* NeurIPS 2021. Code: https://github.com/openai/guided-diffusion. The Restora-Flow UNet derives from it, via med-ddpm.
- Z. Dorjsembe, H.-K. Pao, S. Odonchimed, F. Xiao. *Conditional Diffusion Models for Semantic 3D Brain MRI Synthesis.* IEEE JBHI 2024. Code: https://github.com/mobaidoctor/med-ddpm.
- O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
- G. Liu, F. A. Reda, K. J. Shih, T.-C. Wang, A. Tao, B. Catanzaro. *Image Inpainting for Irregular Holes Using Partial Convolutions.* ECCV 2018. The layers of the PConv baseline.

**Software:** PyTorch (Paszke et al., NeurIPS 2019), POT: Python Optimal Transport (Flamary et al., JMLR 2021), NumPy (Harris et al., Nature 2020), SciPy (Virtanen et al., Nature Methods 2020), scikit-image (van der Walt et al., PeerJ 2014).
