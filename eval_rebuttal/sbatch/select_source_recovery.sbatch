#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8000M
#SBATCH --partition=short
#SBATCH --job-name=select_lgs_src
#SBATCH --output=eval_rebuttal/logs/select_lgs_source_%j.out

set -euo pipefail

module load anaconda3
cd <PROJECT_ROOT>
conda activate pdearena

args=()
for update in 050000 100000 150000 200000; do
    args+=(
        --candidate
        "source-s3-u${update}=eval_rebuttal/results/source_val_release_seed3_update${update}_all_ratio010.json=models/lgs_pooled_source_seed3_update${update}.pth"
    )
done

python -m eval_rebuttal.select_pooled_lgs \
    "${args[@]}" \
    --output eval_rebuttal/results/lgs_pooled_source_selection.json
