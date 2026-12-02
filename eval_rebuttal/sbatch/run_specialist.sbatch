#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=12:00:00
#SBATCH --ntasks-per-node=12
#SBATCH --gpus=4
#SBATCH --mem=256000M
#SBATCH --partition=gpu-h100
#SBATCH --job-name=pa_ns_specialist
#SBATCH --output=eval_rebuttal/logs/pa_ns_specialist_%j.out
#SBATCH --mail-user=<USER_EMAIL>
#SBATCH --mail-type=NONE

set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "Pass eval_rebuttal.train_specialist arguments." >&2
    exit 2
fi

module load anaconda3
cd <PROJECT_ROOT>
conda activate pdearena

export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export TORCHINDUCTOR_CACHE_DIR="/tmp/specialist_${SLURM_JOB_ID}"

python -m torch.distributed.run \
    --standalone \
    --nproc_per_node=4 \
    -m eval_rebuttal.train_specialist \
    "$@"
