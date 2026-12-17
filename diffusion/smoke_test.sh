#!/usr/bin/env bash
# End-to-end check on a tiny synthetic set (runs on a CPU in a few minutes).
# Usage:  bash smoke_test.sh /path/to/starter_kit
# It proves the pipeline works; the numbers mean nothing (tiny model, few steps, fake images).
set -euo pipefail
KIT="${1:?give the path to the starter_kit folder}"
W=smoke_run
rm -rf "$W"; mkdir -p "$W"

python make_synthetic.py --out "$W/images" --n 30 --size 64
python prepare_splits.py --images "$W/images" --out "$W/data" --calib-frac 0.2 --test-frac 0.2

python train.py --data "$W/data/train" --out "$W/run" --starter-kit "$KIT" \
    --size 64 --batch 4 --steps 60 --base 32 --mults 1,2,2 --attn-levels 2 \
    --workers 0 --log-every 20 --ckpt-every 60 --preview-every 60

POOL=random_rows,regular_rows,pixel_runs
python "$KIT/scar.py" "$W/data/calib" "$W/scarred_calib" --mode random --variants 1 --pool $POOL --seed 1
python "$KIT/scar.py" "$W/data/test"  "$W/scarred_test"  --mode random --variants 2 --pool $POOL --seed 2

python predict.py --ckpt "$W/run/last.pt" --manifest "$W/scarred_calib/manifest.csv" --out "$W/pred_calib" \
    --n-samples 4 --batch 4 --steps 10
python calibrate.py --manifest "$W/scarred_calib/manifest.csv" --recon "$W/pred_calib/recon" \
    --std "$W/pred_calib/std" --out "$W/run/calibration.json"

python predict.py --ckpt "$W/run/last.pt" --manifest "$W/scarred_test/manifest.csv" --out "$W/pred_test" \
    --n-samples 4 --batch 4 --steps 10 --calibration "$W/run/calibration.json"

python "$KIT/evaluate.py" --manifest "$W/scarred_test/manifest.csv" --recon "$W/pred_test/recon" \
    --uncertainty "$W/pred_test/std"
python suggest_lines.py --std "$W/pred_test/std" --budget 0.5 --out "$W/line_plan"

# --- 2.5D: time series, the previous 2 frames as context
python make_synthetic.py --out "$W/series" --n 40 --size 64 --series 8
python prepare_splits.py --images "$W/series" --out "$W/data25" --calib-frac 0.2 --test-frac 0.2
python train.py --data "$W/data25/train" --out "$W/run25" --starter-kit "$KIT" --context 2 \
    --size 64 --batch 4 --steps 40 --base 32 --mults 1,2,2 --attn-levels 2 \
    --workers 0 --log-every 20 --ckpt-every 40 --preview-every 40
python "$KIT/scar.py" "$W/data25/test" "$W/scarred25" --mode random --variants 1 --pool $POOL --seed 3
python predict.py --ckpt "$W/run25/last.pt" --manifest "$W/scarred25/manifest.csv" --out "$W/pred25" \
    --n-samples 2 --batch 2 --steps 5
python "$KIT/evaluate.py" --manifest "$W/scarred25/manifest.csv" --recon "$W/pred25/recon" \
    --uncertainty "$W/pred25/std" | tail -4
echo "SMOKE TEST PASSED"
