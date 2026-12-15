#!/bin/bash

#SBATCH -J restora_flow_1_2

#SBATCH --output=out/%x.%j.out
#SBATCH --error=out/%x.%j.err

#SBATCH -t 24:00:00
#SBATCH --mem=48G

#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=4
#SBATCH -A revvity

set -euo pipefail

MODE="${1:-all}"
if [ "$#" -ge 1 ]; then
    shift
fi

PIPELINE_DIR="/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/restora_flow_1_2"
cd "$PIPELINE_DIR"
mkdir -p out

set +u
module load any/python/3.8.3-conda
conda activate hackathon
set -u

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1

echo "=== Host: $(hostname) | JobID: ${SLURM_JOB_ID:-local} | Mode: ${MODE} ==="
nvidia-smi || true

select_best_ckpt() {
    local run_dir="$1"
    for cand in \
        "$run_dir/checkpoints/best_val_psnr.pt" \
        "$run_dir/checkpoints/best_val_loss.pt" \
        "$run_dir/checkpoints/final.pt" \
        "$run_dir/checkpoints/latest.pt"; do
        if [ -f "$cand" ]; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

case "$MODE" in
    smoke)
        RUN_DIR="${PIPELINE_DIR}/runs/smoke_test"
        SPLITS="${RUN_DIR}/splits.json"
        echo "=== Running 2-epoch smoke test ==="
        python -u train.py \
            --smoke-test \
            --out-dir "$RUN_DIR" \
            --splits "$SPLITS" \
            "$@"
        CKPT="$(select_best_ckpt "$RUN_DIR")"
        echo "=== Running smoke-test evaluation & visualization using: $CKPT ==="
        python -u evaluate_and_visualize.py \
            --checkpoint "$CKPT" \
            --splits "$SPLITS" \
            --out-dir "${RUN_DIR}/eval_smoke" \
            --recipes "afm_scan,torn" \
            --max-test-images 4 \
            --num-samples 4 \
            --sample-batch-size 4 \
            --ode-steps 16
        ;;
    train)
        RUN_DIR="${PIPELINE_DIR}/runs/restora_flow_v1"
        echo "=== Training Restora-Flow (train + online validation) ==="
        python -u train.py \
            --out-dir "$RUN_DIR" \
            --splits "${PIPELINE_DIR}/splits.json" \
            "$@"
        ;;
    all)
        RUN_DIR="${PIPELINE_DIR}/runs/restora_flow_v1"
        SPLITS="${PIPELINE_DIR}/splits.json"
        echo "=== Training Restora-Flow ==="
        python -u train.py \
            --out-dir "$RUN_DIR" \
            --splits "$SPLITS" \
            "$@"
        CKPT="$(select_best_ckpt "$RUN_DIR")"
        echo "=== Evaluating & Visualizing checkpoint: $CKPT ==="
        python -u evaluate_and_visualize.py \
            --checkpoint "$CKPT" \
            --splits "$SPLITS" \
            --out-dir "${RUN_DIR}/eval_test" \
            --num-samples 10 \
            --sample-batch-size 10 \
            --ode-steps 64 \
            --correction-steps 1
        ;;
    eval)
        if [ "$#" -lt 1 ]; then
            echo "Usage: sbatch $0 eval <checkpoint_path> [extra evaluate_and_visualize.py args...]"
            exit 1
        fi
        CKPT="$1"
        shift
        CKPT_DIR="$(dirname "$CKPT")"
        RUN_DIR="$(dirname "$CKPT_DIR")"
        SPLITS="${RUN_DIR}/splits.json"
        if [ ! -f "$SPLITS" ]; then
            SPLITS="${PIPELINE_DIR}/splits.json"
        fi
        echo "=== Evaluating & Visualizing checkpoint: $CKPT ==="
        python -u evaluate_and_visualize.py \
            --checkpoint "$CKPT" \
            --splits "$SPLITS" \
            --out-dir "${RUN_DIR}/eval_test" \
            "$@"
        ;;
    *)
        echo "Unknown mode '$MODE'. Expected one of: all | smoke | train | eval"
        exit 1
        ;;
esac

echo "=== Done ==="
