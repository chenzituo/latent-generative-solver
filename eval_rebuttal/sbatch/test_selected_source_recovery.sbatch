#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=12:00:00
#SBATCH --ntasks-per-node=12
#SBATCH --gpus=1
#SBATCH --mem=256000M
#SBATCH --partition=gpu-h100
#SBATCH --job-name=test_lgs_src
#SBATCH --output=eval_rebuttal/logs/test_lgs_source_%j.out

set -euo pipefail

module load anaconda3
cd <PROJECT_ROOT>
conda activate pdearena

export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0

selection=eval_rebuttal/results/lgs_pooled_source_selection.json
selected_checkpoint=$(jq -r '.selected_checkpoint' "$selection")
test -f "$selected_checkpoint"

CUDA_VISIBLE_DEVICES=0 python -m eval_rebuttal.dense_rollout \
    --model "LGS=${selected_checkpoint}" \
    --vae-checkpoint vae_models/sdvae16_Large_checkpoint_20.pth \
    --systems all --split test --through 10 \
    --report-leads 1,5,10 --metrics l2re \
    --ratio 1 --batch-size 64 --num-workers 1 --nfe 20 \
    --latent-state-transition release-manifold --seed 3 \
    --output eval_rebuttal/results/lgs_pooled_source_selected_test10_all.json

CUDA_VISIBLE_DEVICES=0 python -m eval_rebuttal.dense_rollout \
    --model "LGS=${selected_checkpoint}" \
    --vae-checkpoint vae_models/sdvae16_Large_checkpoint_20.pth \
    --systems FNO-v3,FNO-v4,PA-NS,PA-SWE,PB-SWE,W-AM,W-GS,W-SWE,W-RB,W-SF,W-TR \
    --split test --through 20 --report-leads 20 --metrics l2re \
    --ratio 1 --batch-size 64 --num-workers 1 --nfe 20 \
    --latent-state-transition release-manifold --seed 3 \
    --output eval_rebuttal/results/lgs_pooled_source_selected_test20_11systems.json
