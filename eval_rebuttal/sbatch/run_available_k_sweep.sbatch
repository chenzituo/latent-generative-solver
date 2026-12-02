#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=24:00:00
#SBATCH --ntasks-per-node=12
#SBATCH --gpus=1
#SBATCH --mem=256000M
#SBATCH --partition=gpu-h100
#SBATCH --mail-user=<USER_EMAIL>
#SBATCH --mail-type=NONE

set -euo pipefail

module load anaconda3
cd <PROJECT_ROOT>
conda activate pdearena

export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
CUDA_VISIBLE_DEVICES=0 python -m eval_rebuttal.dense_rollout \
    --model A3S_k00=models/sit_Small_vae_Large_k00_checkpoint_10.pth \
    --model A3S_k03=models/sit_Small_vae_Large_k03_checkpoint_10.pth \
    --model A3S_k05=models/sit_Small_vae_Large_k05_checkpoint_10.pth \
    --model A3S_k07=models/sit_Small_vae_Large_k07_checkpoint_10.pth \
    --vae-checkpoint vae_models/sdvae16_Large_checkpoint_20.pth \
    --systems all \
    --through 20 \
    --ratio 0.1 \
    --batch-size 4 \
    --num-workers 4 \
    --nfe 20 \
    --output eval_rebuttal/results/a3s_k_sweep_dense.json
