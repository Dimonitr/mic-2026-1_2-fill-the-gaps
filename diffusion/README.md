# Diffusion inpainting for "Fill the Gaps" (Microscopy Hackathon 3, challenge 1.2)

**Author:** Ekaterina Sedykh, University of Bern. For references, see [`../README.md`](../README.md#references) and [`../CITATIONS.bib`](../CITATIONS.bib).

> **Part of the combined submission repo.** For the final results, the shared split and the exact commands, see [`../README.md`](../README.md) and [`../REPRODUCE.md`](../REPRODUCE.md).
> - The final runs use `data_clean/{train,calib,test}`, built from `data/splits.json` by `../integration/make_unified_split.py`, instead of the `prepare_splits.py` copies described below. `prepare_splits.py` now refuses to write into non-empty folders.
> - Flow-matching models plug into these scripts through `../integration/fillgaps_adapter.py`.

This code fills missing scan lines and pixels in microscopy images (made for the SICM images of
the challenge) with a **diffusion model**, and says **how sure it is** about every filled pixel.
It plugs straight into the organisers' starter kit: masks come from `scar.py`, and the outputs are
in the exact format `evaluate.py` scores.

It is a small, self-contained PyTorch re-implementation of the idea behind
[Palette](https://github.com/Janspiry/Palette-Image-to-Image-Diffusion-Models) (image-to-image
diffusion), cut down to what this challenge needs: grayscale, any image size, masks from the
starter kit, and uncertainty maps.

---

## The idea in plain words

**The data.** SICM (scanning ion-conductance microscopy) measures the height of a soft sample, such
as a living cell, by moving a tiny glass pipette over it line by line. Each image is a height map.
Scanning is slow, so skipping lines (or losing them to glitches) leaves gaps. The task is to fill
those gaps believably, without changing the pixels that were actually measured.

**The model.** A diffusion model learns to turn random noise into a realistic image, step by step.
Here it is *conditioned* on the measured pixels and the mask: at every step it sees what the
microscope measured and only invents the missing part. After every step the measured pixels are put
back exactly, so the result always agrees with the measurement.

**The uncertainty.** Because the model starts from random noise, running it several times gives
several different, plausible fillings. Where they all agree, the model is confident; where they
disagree, it is not. So for every image we take, say, 16 samples and report:

- the **mean** of the samples, as the reconstruction (`recon/`);
- the **standard deviation** (std) of the samples, as the uncertainty map (`std/`).

`evaluate.py` checks the std map with **coverage_90**: the share of missing pixels where the true
value lies within ±1.645 × std. A perfect std map gives 0.90. Raw sample spread is rarely perfect,
so `calibrate.py` finds one multiplier for the std on images held out for this (a simple form of
*conformal calibration*), which brings coverage close to 0.90.

---

## What's in this folder

| File | What it does |
|---|---|
| `prepare_splits.py` | splits the clean images into `train/`, `calib/` and `test/` folders, keeping whole imaging days together so test images are never trained on |
| `train.py` | trains the model; draws a new random mask for every training example |
| `predict.py` | fills the gaps: several samples per image -> `recon/` (mean) and `std/` |
| `calibrate.py` | finds the std multiplier on the calibration set and applies it |
| `baseline_interp.py` | a simple non-ML baseline (linear interpolation down each column) to compare against |
| `pconv_baseline.py` | the challenge authors' kind of model, a partial-convolution U-Net (re-implemented; no uncertainty): train + predict in the same output format |
| `sample_count_study.py` | checks how many samples per image are enough (K = 4, 8, 16, 32): PSNR, coverage and uncertainty quality vs K, with a plot |
| `visualize.py` | picture panels (truth, scarred, mean, sample, error, std) per image, for one model or 2D vs 2.5D side by side, plus CSVs per image, per damage type and per damage level |
| `gap_sweep.py` | "more and more gaps": metrics vs % missing for 5 damage types (regular/random line skipping, pixel runs, holes, dust), models vs interpolation, slide-ready chart |
| `scan_planning.py` | which lines to scan in the next frame: uncertainty-guided (adaptive, forecast from previous frames) vs regular vs random rows at the same scan budget |
| `rolling_eval.py` | 2.5D with damaged previous frames: rolling/recursive reconstruction along time series (context = clean, own reconstructions, interpolated, or none) |
| `fillgaps/adapters.py`, `adapters/` | plug in another model (e.g. flow matching, 2D or 2.5D) so it uses the same splits, masks, outputs and scoring |
| `suggest_lines.py` | uses the std maps to suggest which lines to scan in the next frame |
| `make_synthetic.py` | fake SICM-like images (or time series with `--series`), only for testing the code |
| `smoke_test.sh` | runs the whole pipeline on fake images in about a minute on a CPU |
| `colab_fill_the_gaps.ipynb` | the whole workflow as a Colab notebook (free GPU) |
| `slurm_train.sh` | example job script for a GPU cluster |
| `fillgaps/` | the model (`model.py`), diffusion (`diffusion.py`) and data/mask code (`data.py`) |

---

## 1. Install

You need Python 3.9+ and the starter kit (from the challenge GitHub, folder
`1. Data Analysis & Reconstruction/1.2_Fill the Gaps.../starter_kit`).

```bash
pip install -r requirements.txt          # on Colab: skip, only run  pip install tifffile scikit-image
```

For an NVIDIA GPU on your own machine, install PyTorch first with the command from
[pytorch.org](https://pytorch.org/get-started/locally/).

## 2. Check it works (1-2 minutes, CPU is fine)

```bash
bash smoke_test.sh /path/to/starter_kit
```

It makes 30 fake images, trains a tiny model for 60 steps, scars test images with `scar.py`,
predicts, calibrates, runs `evaluate.py` and ends with `SMOKE TEST PASSED`. The scores it prints
are meaningless (the model has barely trained); it only proves every step runs.

## 3. Full run on the real data

Below, `KIT` is the starter-kit folder. Run everything from this folder.

**a. Get the images.** Download `Images.zip` from Zenodo record
[24306933](https://zenodo.org/records/24306933) and unzip it, e.g. to `Images/`. Look at a few
images first (the starter kit notebook does this).

**b. Split by imaging day.**
```bash
python prepare_splits.py --images Images/ --out data/ --calib-frac 0.1 --test-frac 0.1
```
Many images are frames of a time series taken minutes apart, which look almost the same. So the
split keeps whole groups together: one group per day for files named by date
(`2020-06-10_14-17-25__0155...`), and blocks of 20 consecutive numbers for numbered files
(`012.gwy.tiff`, `012.gwy (2).tiff`). `data/splits.json` lists which groups went where. To choose
the test days yourself: `--test-groups 2020-06-16,2020-06-17`.

About the challenge data (`Images.zip`, 590 images): 391 PNG and 126 TIFF are 300 x 200 16-bit
height maps, 27 TIFF are 256 x 256 16-bit, and 46 TIFF are 256 x 256 8-bit RGB where all three
colour channels are the same grey image. All of them work as they are: colour files are read as
grey, and the results are written back with the same channel layout so `evaluate.py` accepts them.
`Thumbs.db` and the notebook in the zip are ignored.

**c. Train.** On a GPU:
```bash
python train.py --data data/train --val-data data/calib --out runs/sicm --starter-kit $KIT \
                --size 192 --steps 60000 --batch 8 --amp
```
- `--size 192` trains on random 192 x 192 crops. The images are only 200 px tall, so the default
  256 would have to pad them. Prediction always runs on the full image.
- It saves `runs/sicm/last.pt` every 2000 steps and picture previews in `runs/sicm/previews/`.
  Open the previews: after a few thousand steps the "diffusion sample" column should look like
  the ground truth.
- Stopped or disconnected? Add `--resume runs/sicm/last.pt` to continue.
- Out of GPU memory? Use `--batch 4`, or a smaller model with `--base 32`.
- Masks: by default it trains on missing scan lines (`random_rows`, `regular_rows`,
  `sparse_rows` = keep only every 2nd-4th line, and `pixel_runs`). Any `scar.py` damage type also
  works, e.g. `--mask-pool random_rows,regular_rows,lines,blobs,lakes`, and `--mask-pool all --k 1-3`
  uses every damage type (holes, dust, cuts, Fibonacci spacing...), like the starter notebook's
  random mode. Train on the damage types you will test on.
- How long: training time depends a lot on the GPU, so check the `it/s` in the log and set
  `--steps` to fit your time. Even 10-20k steps gives a usable model; more is better.

**d. Make the scarred calibration and test sets** with the organisers' tool, with different seeds:
```bash
POOL=random_rows,regular_rows,pixel_runs
python $KIT/scar.py data/calib scarred_calib --mode random --variants 2 --pool $POOL --seed 1
python $KIT/scar.py data/test  scarred_test  --mode random --variants 3 --pool $POOL --seed 2
```
For one fixed pattern per set instead, use e.g. `-m "regular_rows:interval=4;keep_every=True"`
(keep every 4th line, 75 % missing) or `--recipe undersampled_2x`.

**e. Predict, calibrate, evaluate.**
```bash
python predict.py --ckpt runs/sicm/last.pt --manifest scarred_calib/manifest.csv --out pred_calib --amp
python calibrate.py --manifest scarred_calib/manifest.csv --recon pred_calib/recon \
                    --std pred_calib/std --out runs/sicm/calibration.json

python predict.py --ckpt runs/sicm/last.pt --manifest scarred_test/manifest.csv --out pred_test \
                  --calibration runs/sicm/calibration.json --amp
python $KIT/evaluate.py --manifest scarred_test/manifest.csv --recon pred_test/recon \
                        --uncertainty pred_test/std
```
`evaluate.py` prints the mean scores and writes `pred_test/recon/evaluation.csv` (one row per
image, with the damage type and coverage, so you can compare patterns and amounts of damage).

**f. Compare with the simple baseline.**

*What the interpolation is:* plain **linear interpolation along each column**, i.e. across the
scan lines (`numpy.interp`). Each missing pixel gets the straight-line blend of the nearest
measured pixel above and below it in the same column; missing pixels above the first / below the
last measured pixel copy that pixel (constant extension). If a whole column is missing, the same
is done along the row. It is not bilinear, cubic or biharmonic: it is the simplest fill for
missing scan lines, and is used the same way for every damage type (holes and dust too).

```bash
python baseline_interp.py --manifest scarred_test/manifest.csv --out pred_interp
python $KIT/evaluate.py --manifest scarred_test/manifest.csv --recon pred_interp/recon
```
Interpolation often gets a decent PSNR but blurs; the diffusion model should win on gradient
correlation, spectrum error and distribution distance (realistic texture), and ideally on PSNR too.

**g. Which lines to scan next.**
```bash
python suggest_lines.py --std pred_test/std --budget 0.5 --out line_plan
```
It ranks rows by uncertainty and writes a suggested mask for the next frame. You can feed those
masks back through `predict.py --input ... --masks line_plan/next_masks` to see how well a
"smart" skipping pattern does compared with random or regular skipping.

## 3b. 2.5D: use the previous frames of the time series

Most PNG images are time series of the same cells, one frame about every 8 minutes (the time is in
the file name). A 2.5D model gets the **previous 2 frames**, fully measured, as extra input
channels next to the damaged frame, so it can copy what was there a few minutes ago instead of
guessing. Turn it on with `--context 2` when training:

```bash
python train.py --data data/train --val-data data/calib --out runs/sicm25 --starter-kit "$KIT" \
                --context 2 --mask-pool all --k 1-3 --max-coverage 0.6 --size 192 --steps 60000 --batch 8 --amp
```

- Previous frames are found from the time stamps in the file names. A frame counts as "previous"
  only if it is at most `--max-gap-min` minutes (default 60) older.
- Where there is no previous frame (the TIFFs, the first frames of a series), the context
  channels are empty and flagged as missing, and the model works as a plain 2D model. During
  training the context is also hidden on purpose 20 % of the time (`--context-drop`), so it learns both.
- `predict.py` needs no new options: it reads the setting from the checkpoint and looks for the
  previous frames next to each clean source image in the manifest (e.g. in `data/test/`), so
  context never comes from another split. It prints `context 2/2` per image. `--no-context`
  runs the same model in 2D mode; `--context-dir` points it at another folder of earlier frames
  (for example earlier *reconstructions*, which is the realistic case for a live experiment,
  where the previous frames were also only partly scanned).

## 4. Settings for `predict.py`

| Option | Default | Effect |
|---|---|---|
| `--n-samples` | 16 | samples per image. More gives a smoother, more reliable std map (8 is the minimum worth using) |
| `--steps` | 50 | denoising steps per sample. Keep it at 50 or more: in a test with 3 of 4 lines missing, 15 steps pulled the filled heights too low, 50 steps fixed most of that, and 100 gave about the same as 50 |
| `--batch` | 8 | samples run together on the GPU; lower it if you run out of memory |
| `--save-samples` | off | also save every sample (`samples/<name>.npy`), e.g. to show several possible fillings |
| `--limit N` | all | only the first N images, for quick tests |

Time per image is about `n_samples x steps` network passes, so 16 x 50 = 800. If the test set is
large, lower `--n-samples` (e.g. 8) rather than `--steps`, or use `--limit` for a quick look.

**How many samples per image?** `sample_count_study.py` draws 32 samples per image once, then
scores the mean and std built from the first 4, 8, 16 and 32 (recalibrating for each K):
```bash
python sample_count_study.py --ckpt runs/sicm/last.pt --starter-kit "$KIT" \
    --calib-manifest scarred_calib/manifest.csv --test-manifest scarred_test/manifest.csv \
    --ks 4,8,16,32 --n-calib 40 --n-test 60 --out k_study --amp
```
It writes `k_study/summary.csv`, `per_image.csv` and the plot `k_study.png`.

**Pictures and tables.** After `predict.py ... --save-samples`:
```bash
python visualize.py --manifest scarred_test/manifest.csv --starter-kit "$KIT" \
    --pred pred_test --label 2D --pred pred25_test --label 2.5D --out figures --n 30
```
One PNG per image in `figures/panels/` (one row per model): ground truth, scarred input (blue =
missing), mean with PSNR, one sample, |truth - mean| and the std map with r (uncertainty vs error)
and coverage. Error and std maps use the same colour scale for both models. `figures/per_image.csv`,
`per_damage.csv` and `per_level.csv` hold the evaluate.py numbers for every image. Use one
`--pred` for a single model, and `--worst` to draw the images with the lowest PSNR.

## 4a. The authors' baseline: partial-convolution U-Net

The challenge authors (Ayar et al., Small Methods 2025) used a U-Net with partial convolutions
("Partial-CNN"). No code was published, so `pconv_baseline.py` re-implements it from the paper:
partial convolutions (Liu et al. 2018), filters 64 to 512, 20 % dropout, MSE + SSIM loss,
Adam lr 5e-4 with x0.96 decay, batch 16. Kernel sizes, depth and loss weights are not in the
paper and follow Liu et al. It trains on the same split and the same masks as the diffusion
models, and gives one reconstruction with **no uncertainty map**.
```bash
python pconv_baseline.py train --data data/train --val-data data/calib --out runs/pconv \
    --starter-kit "$KIT" --mask-pool all --k 1-3 --max-coverage 0.6 --size 192 --steps 30000
python pconv_baseline.py predict --ckpt runs/pconv/last.pt --manifest scarred_test/manifest.csv \
    --out pred_test_pconv
python "$KIT/evaluate.py" --manifest scarred_test/manifest.csv --recon pred_test_pconv/recon
```
It also works as a third `--pred` in `visualize.py` and a third `--ckpt` in `gap_sweep.py` and
`scan_planning.py` (there only the regular and random strategies, since it has no uncertainty).

## 4b. Experiments for the challenge questions

Both scripts work on the clean held-out frames (`data/test`), make their own masks, use the
`calibration.json` next to each checkpoint, write a `results.csv` as they go and **resume** if
restarted with the same `--out`.

**More and more gaps** (fewest scanned lines + effect of the skipping pattern and amount):
```bash
python gap_sweep.py --images data/test --starter-kit "$KIT" \
    --ckpt runs/sicm/last.pt --label 2D --ckpt runs/sicm25/last.pt --label 2.5D \
    --n-frames 16 --fracs 0.1,0.25,0.5,0.75,0.875 --out gap_sweep
```
`gap_sweep.png`: rows PSNR, SSIM, uncertainty vs error, coverage; columns regular rows, random
rows, pixel runs, holes, dust; x = % missing. `gap_sweep_lines.png`: PSNR vs % of lines skipped.

**Which lines to scan next** (regular / random / adaptive / forecast at 50 %, 33 %, 25 % of rows):
```bash
python scan_planning.py --images data/test --starter-kit "$KIT" \
    --ckpt runs/sicm/last.pt --label 2D --ckpt runs/sicm25/last.pt --label 2.5D \
    --budgets 0.5,0.33,0.25 --n-frames 16 --out scan_planning
```
`scan_planning.png` (PSNR and coverage vs budget per strategy), `examples/` (rows chosen by each
strategy, with the uncertainty profile). `forecast` needs a 2.5D model: it predicts the next frame
from the previous two alone and scans where that prediction is unsure.

## 4c. Damaged previous frames: rolling 2.5D evaluation

```bash
python rolling_eval.py --images data/test --starter-kit "$KIT" \
    --ckpt runs/sicm25/last.pt --label 2.5D --ckpt runs/sicm/last.pt --label 2D \
    --damage regular_rows:0.5,random_rows:0.5,holes:0.3 --chain-len 8 --n-chains 4 --out rolling
```
Chains of consecutive frames of a held-out day: 2 clean warm-up frames (`--warmup`), then
`--chain-len` damaged frames. Each 2.5D model is run with its context = `clean` previous frames
(upper bound), `recursive` (its own reconstruction of the previous frames: rolling generation;
`--recursive-input sample` feeds back one sample instead of the mean), `interp` (previous damaged
frames filled by interpolation) and `none` (2D mode). Plots PSNR and coverage against the position
in the chain, so error build-up over time is visible.

## 4d. Other models (e.g. flow matching) on the same footing

An adapter (`fillgaps/adapters.py` explains the interface; `adapters/flow_matching_template.py`
is a starting point) only has to return samples for one batch. Splits, masks, normalisation,
padding, mean/std, calibration, output files and scoring are then the same as for diffusion:
```bash
python predict.py --adapter adapters/my_flow.py:FlowAdapter --adapter-args '{"ckpt": "runs/flow/last.pt"}' \
    --manifest scarred_test/manifest.csv --out pred_test_flow
```
In `gap_sweep.py`, `scan_planning.py` and `rolling_eval.py`: `--ckpt 'adapter:adapters/my_flow.py:FlowAdapter'
--label Flow --adapter-args '{"ckpt": "runs/flow/last.pt"}'` (and `--calibration` for its std scale).

## 5. Running on Google Colab

Open `colab_fill_the_gaps.ipynb` in Colab (upload it, or open it from Google Drive), switch to a
GPU (**Runtime -> Change runtime type -> T4 GPU**) and run the cells from the top. It expects this
folder, the starter kit and `Images.zip` in your Google Drive; the first cell says where. Colab
sessions end after some hours, so the notebook saves checkpoints to Drive and the training cell
resumes from the last one when you run it again.

## 6. Running on a GPU cluster

`slurm_train.sh` is an example job script for SLURM clusters. Edit the paths, the partition and
the environment lines for your cluster, then `sbatch slurm_train.sh`.

## 7. How it works (more detail)

- **Normalisation**: each image is scaled so that the 0.5 and 99.5 percentiles of its *measured*
  pixels map to -1 and 1. Outputs are scaled back to the original units, so `recon/` and `std/`
  are in the same units as the input (e.g. µm of height).
- **Network**: a U-Net (the same kind of network as Palette and guided-diffusion): residual blocks,
  timestep conditioning, self-attention at the coarsest level, about 63 M parameters at
  `--base 64` (16 M at `--base 32`). Input = [noisy image, measured image with zeros in the gaps,
  mask]. Output = the predicted noise.
- **Training** (as in Palette): only the gaps are noised; the measured pixels are given clean; the
  loss is computed on the gaps only. Cosine noise schedule with 1000 steps; AdamW; weights are
  averaged (EMA) for sampling.
- **Sampling**: DDIM with `eta = 1` (stochastic), 50 steps by default. After every step the
  measured pixels are reset to the measurement.
- **Any image size**: the network is convolutional, and `predict.py` pads images to a multiple of
  8, so images do not have to be 256 x 256. Training uses random crops (`--size`, 256 by default).
- **Calibration**: `calibrate.py` searches for the multiplier `c` that makes the average per-image
  coverage_90 on the calibration set equal 0.90 (the same way `evaluate.py` averages it). Pixels in
  an image are not independent, so the guarantee is approximate: always check on the test set.

## 8. Ideas to go further

- Train on more damage types (`--mask-pool ... lines,blobs,lakes`) for a more general model.
- Report results by damage type and by coverage from `evaluation.csv` (the challenge asks how the
  skipping pattern and amount affect the reconstruction).
- Compare uncertainty with a cheaper method (e.g. an ensemble of U-Nets) to see what diffusion adds.
- For time series (cells moving between frames), give the previous frame as an extra input channel
  (`in_ch=4` in `fillgaps/model.py`) and use `suggest_lines.py` to choose the next frame's lines.

## 9. Troubleshooting

- **`evaluate.py` says "no reconstruction found"**: run `predict.py` with the same manifest; file
  names must match the scarred images.
- **Loss is NaN**: lower `--lr` (e.g. `5e-5`) or drop `--amp`.
- **Previews look like noise after many steps**: check that the training images look right
  (not all black or saturated) and that the loss is going down in `runs/.../log.csv`.
- **coverage_90 far from 0.90 on the test set**: make the calibration set bigger, and scar it with
  the same damage types as the test set.
- **Slow on Colab**: copy the data from Drive to `/content/` first (the notebook does), and use
  `--amp`.
