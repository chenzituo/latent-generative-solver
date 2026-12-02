#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4000M
#SBATCH --partition=short
#SBATCH --mail-user=<USER_EMAIL>
#SBATCH --mail-type=NONE

set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "Pass eval_rebuttal.merge_rollout_shards arguments to sbatch." >&2
    exit 2
fi

module load anaconda3
cd <PROJECT_ROOT>
conda activate pdearena

export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
python -m eval_rebuttal.merge_rollout_shards "$@"
