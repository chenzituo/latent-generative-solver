#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=02:00:00
#SBATCH --ntasks-per-node=12
#SBATCH --gpus=1
#SBATCH --mem=256000M
#SBATCH --partition=gpu-h100
#SBATCH --mail-user=<USER_EMAIL>
#SBATCH --mail-type=NONE

set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "Pass eval_rebuttal.profile_pipeline arguments to sbatch." >&2
    echo "Example: sbatch $0 --model LGS=models/lgs.pth --vae-checkpoint vae_models/sdvae16_Large_checkpoint_20.pth --output eval_rebuttal/results/profile_lgs.json" >&2
    exit 2
fi

module load anaconda3
cd <PROJECT_ROOT>
conda activate pdearena

export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
CUDA_VISIBLE_DEVICES=0 python -m eval_rebuttal.profile_pipeline "$@"
