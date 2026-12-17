#!/bin/bash
#SBATCH --job-name=fillgaps
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=fillgaps_%j.log
# Example SLURM job. Edit the paths below, and the partition/account lines your cluster needs
# (e.g. #SBATCH --partition=gpu). Submit with:  sbatch slurm_train.sh
set -euo pipefail
cd "$HOME/fillgaps-diffusion"            # this folder
KIT="$HOME/starter_kit"                  # the challenge starter kit
# module load cuda python                # if your cluster uses modules
# source .venv/bin/activate              # or: conda activate hackathon

RESUME=""
[ -f runs/sicm/last.pt ] && RESUME="--resume runs/sicm/last.pt"   # continue if the job is re-submitted
python train.py --data data/train --val-data data/calib --out runs/sicm --starter-kit "$KIT" \
    --steps 60000 --batch 8 --amp --workers 4 $RESUME
