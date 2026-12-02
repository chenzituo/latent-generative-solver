#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=08:00:00
#SBATCH --ntasks-per-node=12
#SBATCH --gpus=4
#SBATCH --mem=256000M
#SBATCH --partition=gpu-h100
#SBATCH --job-name=lgs_pooled
#SBATCH --output=eval_rebuttal/logs/lgs_pooled_%j.out
#SBATCH --mail-user=<USER_EMAIL>
#SBATCH --mail-type=NONE

set -euo pipefail

module load anaconda3
cd <PROJECT_ROOT>
conda activate pdearena

export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export TORCHINDUCTOR_CACHE_DIR="/tmp/lgs_pooled_${SLURM_JOB_ID}"

python -m torch.distributed.run \
    --standalone \
    --nproc_per_node=4 \
    -m eval_rebuttal.train_pooled_lgs \
    "$@"
