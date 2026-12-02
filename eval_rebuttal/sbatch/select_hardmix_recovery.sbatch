#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8000M
#SBATCH --partition=short
#SBATCH --job-name=select_hardmix
#SBATCH --output=eval_rebuttal/logs/select_hardmix_%j.out

set -euo pipefail

module load anaconda3
cd <PROJECT_ROOT>
conda activate pdearena

python -m eval_rebuttal.select_pooled_lgs \
    --candidate 'source-s3-200k=eval_rebuttal/results/source_val_release_seed3_update200000_all_ratio010.json=models/lgs_pooled_source_seed3_update200000.pth' \
    --candidate 'hardmix-s3-50k=eval_rebuttal/results/hardmix_val_seed3_epoch025_all_ratio010.json=models/lgs_pooled_source_seed3_hardmix2_epoch025.pth' \
    --candidate 'hardmix-s3-100k=eval_rebuttal/results/hardmix_val_seed3_epoch050_all_ratio010.json=models/lgs_pooled_source_seed3_hardmix2_epoch050.pth' \
    --output eval_rebuttal/results/lgs_hardmix_selection.json
