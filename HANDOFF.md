# Handoff: conditional flow-matching inpainting (MIC 2026 Challenge 1.2)

For: the teammate who is integrating these models with the diffusion results, and their coding agent. Read this before running anything. Read `CLAUDE.md` for the deeper history (sections 6b and 8). This file is the operational summary.

> **Update (Dec 17 evening): use [`integration/UNIFIED_EXPERIMENTS.md`](integration/UNIFIED_EXPERIMENTS.md).** It contains the ready split (`splits_unified.json`, from your `data/splits.json`), an adapter that runs our models inside your `predict.py` / sweeps (`integration/fillgaps_adapter.py`), and the full command list. It also explains why `data/{train,calib,test}` must not be used: those folders are stale copies that do not match `splits.json`, and 54 of the 67 test frames sit in `data/train`.

**Goal of the handoff.**
- Retrain our three flow-matching models on **your** data splits.
- Run them through **your** evaluation and visualisation pipeline, so that flow matching and diffusion are compared on identical test frames and masks.
- Deadline: Thu 2026-12-17, 23:59 EST.

---

## 1. What this repo contains

There are three models to compare. They are all the same mask-conditional flow-matching UNet (~31 M parameters, native resolution) and differ only in which past frames they see:

| Name in the report | Context | Run dir (ours) | How it is trained | Use it as |
|---|---|---|---|---|
| **2D** | none | `runs/cond_2d` | `train_cond.py --n-ctx 0`, warm start from the unconditional 2D prior | single-frame baseline |
| **2.5D recursive** ("v3") | the model's **own reconstructions** of t-1, t-2 | `runs/cond_causal_c2_v3` | `train_cond.py --n-ctx 2`, mixed history (15 % none, 35 % clean, 50 % damaged + filled) | realistic deployment demo |
| **2.5D clean** | **clean** t-1, t-2 | `runs/cond_clean_c2` | v3 fine-tuned 8k steps with clean history only | upper bound; same setting as your 2.5D diffusion (past frames only, 3 frames total) |

**Model input.** Each model takes `[x_t, y·keep, keep, ctx_1, code_1, …, ctx_n, code_n]` and predicts the velocity of the missing pixels.
- `keep` = 1 on measured pixels.
- `code` = 1 measured, 0.5 filled by an earlier reconstruction, 0 unavailable.

**Uncertainty.** We draw K = 16 posterior samples (32 Euler ODE steps). The reconstruction is their mean and the uncertainty map is their std (`ddof=1`). Measured pixels are returned exactly.

**Normalisation.** It is done **inside** the inference code: robust 0.5–99.5 % quantiles over the measured pixels, stored as `norm_q` in each checkpoint's config. Pass raw native intensities. Do not min/max-normalise yourself (see pitfall 3).

### Files

| File | Purpose |
|---|---|
| `config.py` | **Hard-coded paths**: `MIC_ROOT`, `IMAGES_DIR`, `RESTORA_MEDICAL_DIR`, `STARTER_KIT_DIR`, `DEFAULT_SPLITS_PATH`. Edit `MIC_ROOT` on a new machine. |
| `data_utils.py` | Image discovery, split loading (`create_or_load_splits`), sequence grouping from file names (`group_into_sequences`). |
| `train.py` | Trains the **unconditional 2D prior** (v1 Restora-Flow). Needed only as the warm start for `train_cond.py`. |
| `cond_data.py`, `cond_model.py`, `cond_infer.py` | Conditional model: training batches and masks, model/loss/sampler, and native-resolution batched inference (`run_items`, the integration API, §4). |
| `train_cond.py` | Trains the conditional models (2D, recursive, clean fine-tune). |
| `evaluate_cond.py` | Our test protocol: scar with `scar.py`, run inference in a context mode, score with the official `evaluate.py`. |
| `gap_sweep.py` | Missing-fraction sweep: 5 families (regular rows, random rows, pixel runs, holes, dust) × 5 fractions (10, 25, 50, 75, 87.5 %). Same design as your `gap_sweep.py`. |
| `calibrate.py`, `baselines.py` | Std multiplier fitted on val; biharmonic and copy-previous-frame baselines. |
| `make_report.py`, `report/` | Our figures, tables, `report.md` and `report.pdf`. Paths are hard-coded to our run dirs. |
| `evaluate_and_visualize.py`, `model.py` | Old v1 zero-shot Restora-Flow pipeline. Historical; not needed for integration. |

**External dependencies.** These are read-only; never edit them.
- `MIC_2026/Restora-Flow/medical`: the UNet definition.
- The starter kit (`scar.py`, `evaluate.py`): imported via `config.add_repo_paths()`.

**Environment.**
- Use the conda env `hackathon` (Python 3.11, PyTorch):
  ```bash
  module load any/python/3.8.3-conda; conda activate hackathon
  ```
- All GPU work was done on an **NVIDIA B200** (178 GB).
- The cluster's V100 nodes **cannot** run this env (no sm_70 kernels).

---

## 2. Critical pitfalls (read before retraining)

1. **Your `splits.json` must contain `"strict_date_split": true`.**
   - `train.py` and `train_cond.py` call `data_utils.create_or_load_splits()`. It returns an existing file *only* if that flag is true.
   - Otherwise it **silently regenerates our split and overwrites your file**.
   - Required minimal format (absolute paths are safest):
     ```json
     {
       "strict_date_split": true,
       "splits": {
         "train": ["/abs/path/Images/2020-06-05_....png", "..."],
         "val":   ["..."],
         "test":  ["..."]
       }
     }
     ```
   - `evaluate_cond.py`, `gap_sweep.py` and `baselines.py` read `["splits"][split]` directly.
   - Pass `--splits <your file>` to **every** script. Never pass `--overwrite-splits`.
   - After training, check that `runs/<run>/splits.json` (a copy is saved) matches yours.

2. **Retrain the warm-start prior on your split.**
   - Our conditional models were warm-started from `runs/restora_flow_2d_strict/checkpoints/best_val_loss.pt`, an unconditional prior trained on *our* train split.
   - If your test frames were in our train split, reusing that prior (or any of our checkpoints) leaks test data.
   - Retrain everything from step A in §3. **Do not reuse our `.pt` files** for your final numbers.

3. **Exporter marker pixels.**
   - Every 16-bit image is pre-stretched so that exactly one pixel is 0 and one is 65535.
   - In the dated PNGs the 65535 pixel is a marker at (0, 0), while real content tops out near 40k.
   - Full-image min/max normalisation compresses the content and broke our earlier models.
   - The model's internal quantile normalisation handles this. Feed raw values.

4. **Row 0 of the `.gwy` TIFF exports is an artefact.**
   - On the test TIFFs, |row0 − row1| averages 18.8 % of the data range, against ~1 % between interior rows (90 % of frames). Column 0 is also off (7.4 %).
   - No method can predict this row, so any mask that always drops row 0 is penalised.
   - `scar.py` `undersampled_2x` (drops rows 0, 2, 4, …) always drops it. `undersampled_4x` (keeps rows 0, 4, 8, …) always keeps it. That is why 4× scores *higher* than 2×.
   - In a regular-rows sweep, draw the row offset uniformly over the whole interval (our `gap_sweep.make_family_mask` does). Otherwise low missing fractions look worse than high ones.
   - Check whether your diffusion sweep has the same bias.

5. **Sequences come from file names.**
   - `data_utils.group_into_sequences()` orders frames by the timestamp or index in the file name. A gap of more than 24 h starts a new sequence.
   - Context frames are always the previous frames **within the same split**. The first frames of each sequence have no (or one) past frame, and the model handles that.
   - If your split cuts sequences differently, the history available per frame differs from ours. That is expected; just be consistent between diffusion and flow matching.

6. **Login node** (if you are on our cluster): there is a 6 GB memory cap, and exit code 137 means OOM. Run training, evaluation and sweeps on a GPU node.

7. **`make_report.py`** has hard-coded run paths (`runs/cond_2d`, `runs/cond_clean_c2`, `runs/cond_causal_c2_v3`) and reads `splits.json` from the repo root. If you use it, keep the same `--out-dir` names, or edit the constants at the top. You will probably use your own visualisation pipeline instead.

---

## 3. Retraining on your splits (B200 commands)

Run everything from the repo root with `conda activate hackathon`. Times are wall-clock on one B200. Batch size is chosen automatically (192 crops of 192² for the conditional model, ~88 GB). Two conditional trainings at once do not fit comfortably; run them one after another, or pass `--batch-size 96` to each.

Replace `$SPLITS` with your file:
```bash
SPLITS=/abs/path/to/your_splits.json
```

**A. Unconditional 2D prior** (warm start only). About 40 min with 1200 epochs (default).
```bash
python -u train.py --stack-depth 1 --compile --splits $SPLITS --out-dir runs/prior_2d
```

**B. Smoke tests**, about 2 min each. Run these before the long jobs.
```bash
python -u train_cond.py --smoke-test --n-ctx 2 --init-from runs/prior_2d/checkpoints/best_val_loss.pt --splits $SPLITS --out-dir runs/smoke_c2
python -u train_cond.py --smoke-test --n-ctx 0 --init-from runs/prior_2d/checkpoints/best_val_loss.pt --splits $SPLITS --out-dir runs/smoke_2d
```

**C. 2.5D recursive model** (v3 recipe). About 75 min, 20k steps.
```bash
python -u train_cond.py --n-ctx 2 --init-from runs/prior_2d/checkpoints/best_val_loss.pt --compile --splits $SPLITS --out-dir runs/cond_causal_c2_v3
```

**D. 2.5D clean model**: fine-tune C with clean history only. About 30 min, 8k steps. Needs C.
```bash
python -u train_cond.py --n-ctx 2 --finetune-from runs/cond_causal_c2_v3/checkpoints/best_val_psnr.pt \
    --p-ctx-drop 0.05 --p-ctx-clean 0.95 --p-ctx-fill 0 --val-context clean \
    --steps 8000 --warmup-steps 200 --lr 5e-5 --compile --splits $SPLITS --out-dir runs/cond_clean_c2
```

**E. 2D model**. About 70 min, 20k steps. Independent of C and D.
```bash
python -u train_cond.py --n-ctx 0 --init-from runs/prior_2d/checkpoints/best_val_loss.pt --compile --splits $SPLITS --out-dir runs/cond_2d
```

**Checkpoint to use:** `checkpoints/best_val_psnr.pt`. It is chosen by validation inpainting PSNR on 16 val frames × 5 recipes (K=4). Validation uses damaged history for C, clean history for D (`--val-context clean`) and no history for E.

On our split the best steps were:

| Run | Best step | Val PSNR | Val aborted scan | Val 90 % coverage |
|---|---:|---:|---:|---:|
| C | 14000 | 33.6 | 29.5 | 0.81 |
| D | 5000 | 35.2 | 35.2 | 0.78 |
| E | 11000 | 33.2 | 30.1 | 0.83 |

**Total time:** about 4 h of B200 time if run sequentially (A → C → D, plus E), plus evaluation.

---

## 4. Integrating into your pipeline (Python API)

The cleanest way to compare on *your* masks is to call our inference directly on your scarred frames. `run_items` handles normalisation, padding to a multiple of 32, batching (`max_batch` = images × K per forward) and per-trajectory context.

```python
import sys
sys.path.insert(0, "/abs/path/restora_flow_1_2")
from config import add_repo_paths; add_repo_paths()          # makes scar.py / evaluate.py / Restora-Flow importable
import numpy as np, torch
from cond_model import load_cond_model                         # loads EMA weights, eval mode
from cond_infer import InferItem, CtxSlot, run_items
from cond_data import load_gray                                # (H, W) float32, native intensities; RGB -> grey

dev = torch.device("cuda")
model, cfg, _ = load_cond_model("runs/cond_clean_c2/checkpoints/best_val_psnr.pt", dev)
n_ctx = int(cfg.get("n_ctx", 2))
kw = dict(ode_steps=32, max_batch=512, use_amp=True,
          est_code=0.5 if cfg.get("ctx_meas_encoding") == "tri" else 0.0,
          norm_q=cfg.get("norm_q"))
K = 16

gt = load_gray(path_t)                     # only for scoring
miss = your_mask                           # (H, W) bool, True = MISSING
y = np.where(miss, 0.0, gt).astype(np.float32)   # values at missing pixels are ignored

# --- 2D model (n_ctx = 0): no context
item = InferItem(key="frame_t", y=y, miss=miss, ctx=[])

# --- 2.5D clean: clean past frames, order [t-1, t-2], same (H, W) as the target (else ignored)
p1, p2 = load_gray(path_tm1), load_gray(path_tm2)
item = InferItem("frame_t", y, miss, [CtxSlot(p1, np.ones(p1.shape, bool), filled=False),
                                     CtxSlot(p2, np.ones(p2.shape, bool), filled=False)])
# a missing past frame (sequence start): put None in its slot

# --- 2.5D recursive: past frames = our own K samples of t-1, t-2 (trajectory k uses sample k)
# item = InferItem("frame_t", y, miss, [CtxSlot(samples_tm1, ~miss_tm1, filled=True),   # (K, H, W)
#                                      CtxSlot(samples_tm2, ~miss_tm2, filled=True)])
# Process frames in sequence order and keep each frame's samples for the next two frames.

out = run_items(model, [item], n_ctx, K, dev, seed=0, **kw)   # {key: (K, H, W) float32, native units}
s = out["frame_t"]
mean, std = s.mean(0), s.std(0, ddof=1)       # reconstruction and uncertainty map
std[~miss] = 0.0                               # measured pixels are exact
```

- **Batching:** pass many `InferItem`s in one call. They are grouped by shape and chunked so that `images × K ≤ max_batch`. 512 fits easily on a B200.
- **Recursive mode:** see `gap_sweep.py` (`if "recursive" in mods:`) and `evaluate_cond.py` for complete loops over sequence positions.
- **Scoring:** `evaluate.compute_metrics(gt, mean, miss, std)` from the starter kit (missing pixels only; `data_range` = GT max − min of the whole image). We report:
  - PSNR, SSIM, Pearson, gradient_Pearson, spectrum_error;
  - uncertainty_vs_error_Pearson;
  - coverage_90 (|err| ≤ 1.645·std).

### Alternatively: our CLI protocols on your split

```bash
# 10 scar.py recipes x test frames; context-mode none | recursive | oracle (= clean) | scarred
python -u evaluate_cond.py --checkpoint runs/cond_clean_c2/checkpoints/best_val_psnr.pt --context-mode oracle \
    --splits $SPLITS --num-samples 16 --ode-steps 32 --max-infer-batch 512 --out-dir runs/cond_clean_c2/eval_test_oracle
python -u evaluate_cond.py --checkpoint runs/cond_2d/checkpoints/best_val_psnr.pt --context-mode none \
    --splits $SPLITS --num-samples 16 --ode-steps 32 --max-infer-batch 512 --out-dir runs/cond_2d/eval_test_none
python -u evaluate_cond.py --checkpoint runs/cond_causal_c2_v3/checkpoints/best_val_psnr.pt --context-mode recursive \
    --splits $SPLITS --num-samples 16 --ode-steps 32 --max-infer-batch 512 --out-dir runs/cond_causal_c2_v3/eval_test_recursive

# missing-fraction sweep (method: single = 2D model, oracle = clean model, recursive = v3)
python -u gap_sweep.py --checkpoint runs/cond_2d/checkpoints/best_val_psnr.pt --methods single --splits $SPLITS --out runs/cond_2d/gap_sweep --workers 8
python -u gap_sweep.py --checkpoint runs/cond_clean_c2/checkpoints/best_val_psnr.pt --methods oracle --splits $SPLITS --out runs/cond_clean_c2/gap_sweep --workers 8
python -u gap_sweep.py --checkpoint runs/cond_causal_c2_v3/checkpoints/best_val_psnr.pt --methods recursive --splits $SPLITS --out runs/cond_causal_c2_v3/gap_sweep --workers 8
python -u gap_sweep.py --checkpoint runs/cond_causal_c2_v3/checkpoints/best_val_psnr.pt --methods biharmonic --splits $SPLITS --out runs/gap_sweep_biharmonic --workers 24   # CPU
```

**`evaluate_cond.py` outputs** (per `--out-dir`):
- `test_scarred/` with `manifest.csv` and `masks/*_mask.png` (generated with `scar.py`, `--scar-seed 2026`).
- `reconstructions/<frame>__<recipe>.tif`: float32 posterior mean.
- `samples/`: one draw.
- `uncertainties/`: float32 std.
- `sample_draws/*.npy`: 4 draws for the first images.
- `evaluation.csv`: per image, mean as reconstruction.
- `evaluation_sample.csv`: per image, one draw as reconstruction.
- `summary_by_recipe[_sample].csv`, `summary_by_subtype[_sample].csv`.

**`gap_sweep.py` outputs:**
- `results.csv`: one row per (method, family, target_frac, image) with all metrics. Resumable: rerunning skips finished blocks.
- `examples/*.npz`: gt, miss, mean, std, sample for 4 frames.

Each model's sweep must use its own `--out` directory.

---

## 5. Results so far (on OUR split; for sanity-checking your rerun)

Test set: 64 frames from 3 held-out acquisition dates × 10 `scar.py` recipes = 640 cases. PSNR in dB on missing pixels. The 2D and 2.5D-clean rows below come from v3 run in the matching context mode; the dedicated `cond_2d` / `cond_clean_c2` models had finished training but not test evaluation at handoff.

| Recipe (missing) | Biharmonic | 2D (v3, no context) | 2.5D recursive | 2.5D clean (v3) |
|---|---:|---:|---:|---:|
| pixel dropouts (9 %) | 38.4 | 40.5 | 40.5 | 40.5 |
| AFM scan (17 %) | 38.5 | 39.7 | 39.8 | 39.8 |
| detector dust (16 %) | 36.9 | 39.3 | 39.4 | 39.5 |
| undersampled 4× (75 %) | 36.0 | 38.2 | 38.4 | 38.5 |
| torn (15 %) | 30.2 | 31.3 | 33.1 | 33.3 |
| aborted scan (29 %) | 31.7 | 29.8 | 28.6 | 34.9 |
| everything (62 %) | 30.5 | 29.6 | 29.6 | 33.9 |
| **overall** | 35.0 | 36.1 | 36.3 | 37.4 |

**Calibration:** 90 % coverage is 0.89 overall for recursive mode with no post-hoc scaling (val-fitted α = 1.01).

**Main findings** (see `report/report.md`):
- **Thin and periodic gaps are recoverable at high missing fractions.** Regular rows, pixel runs and dust stay at ≥ 35 dB and SSIM ≥ 0.95 up to roughly 75–88 % missing.
- **Holes are the limit.** Everything falls below 35 dB at about 10 % missing in large holes.
- **A large one-sided cut** (aborted scan) is recoverable only with clean history. When the history is damaged in the same place, the recursive model can pass its error forward.
- **Uncertainty flags the failures:** uncertainty-vs-error r ≈ 0.73 on the hardest recipes.

---

## 6. Status at handoff

**Done:**
- All code (branch `feature/conditional-cfm`; `dev` is identical).
- On our split:
  - v3 test evaluation in all context modes, calibration and baselines;
  - v3 recursive sweep and biharmonic sweep (complete);
  - `cond_2d` and `cond_clean_c2` trained.
- The report (`report/report.md`, `report/report.pdf`). Its 2D and clean columns still come from v3 context modes ("(v3)" labels).

**Not done:**
- Test evaluation and sweeps of `cond_2d` and `cond_clean_c2` on our split (the commands are in §4). The first `cond_clean_c2` test-evaluation attempt stopped after scarring.
- Scan planning (choosing which lines to measure from the predicted per-row variance).
- A fix for the large-cut brightness bias.
- The `--rot90` ablation.

**Git:**
- Local `main` lags behind `dev`. Merge into `main` only after verified results.
- Push with `git push origin main dev feature/conditional-cfm`.
