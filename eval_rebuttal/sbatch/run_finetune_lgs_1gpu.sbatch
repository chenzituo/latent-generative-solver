#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=08:00:00
#SBATCH --ntasks-per-node=4
#SBATCH --gpus=1
#SBATCH --mem=64000M
#SBATCH --partition=gpu-h100
#SBATCH --job-name=lgs_tune_1g
#SBATCH --output=eval_rebuttal/logs/lgs_tune_1g_%j.out
#SBATCH --mail-type=NONE

set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "Pass eval_rebuttal.finetune_lgs arguments." >&2
    exit 2
fi

module load anaconda3
cd <PROJECT_ROOT>
conda activate pdearena

export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export TORCHINDUCTOR_CACHE_DIR="/tmp/lgs_tune_1g_${SLURM_JOB_ID}"

python -m torch.distributed.run \
    --standalone \
    --nproc_per_node=1 \
    -m eval_rebuttal.finetune_lgs \
    "$@"
