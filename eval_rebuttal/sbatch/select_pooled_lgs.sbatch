#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8000M
#SBATCH --partition=short
#SBATCH --job-name=select_lgs_pool
#SBATCH --output=eval_rebuttal/logs/select_lgs_pool_%j.out

set -euo pipefail

module load anaconda3
cd <PROJECT_ROOT>
conda activate pdearena

args=()
for seed in 0 1; do
    for update in 025000 050000 075000 100000; do
        args+=(
            --candidate
            "s${seed}-u${update}=eval_rebuttal/results/pooled_val_seed${seed}_update${update}_all_ratio010.json=models/lgs_pooled_paper_seed${seed}_update${update}.pth"
        )
    done
done

python -m eval_rebuttal.select_pooled_lgs \
    "${args[@]}" \
    --output eval_rebuttal/results/lgs_pooled_paper_selection.json
