#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=12:00:00
#SBATCH --ntasks-per-node=12
#SBATCH --gpus=4
#SBATCH --mem=256000M
#SBATCH --partition=gpu-h100
#SBATCH --job-name=e5b_uniform
#SBATCH --output=eval_rebuttal/logs/e5b_uniform_%j.out
#SBATCH --mail-user=<USER_EMAIL>
#SBATCH --mail-type=NONE

set -euo pipefail

module load anaconda3
cd <PROJECT_ROOT>
conda activate pdearena

export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export TORCHINDUCTOR_CACHE_DIR="/tmp/e5b_inductor_${SLURM_JOB_ID}"

# Four ranks preserve the submitted global batch of 64 with 16 samples/rank.
# The update count, data sampler, optimizer, and LR are therefore unchanged.
python -m torch.distributed.run \
    --standalone \
    --nproc_per_node=4 \
    -m eval_rebuttal.train_matched_history \
    --data-root <DATA_ROOT> \
    --output-dir models \
    --run-name sit_Small_vae_Large_E5B_uniform \
    --epochs 100 \
    --steps-per-epoch 2000 \
    --batch-size 16 \
    --num-workers 3 \
    --save-every 2 \
    --archive-every 10 \
    --seed 0 \
    --auto-resume
