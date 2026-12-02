#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=<SLURM_ACCOUNT>   # Required
#SBATCH --time=24:00:00                  # Required, maximum job duration
#SBATCH --ntasks-per-node=12            # Request CPU cores
#SBATCH --gpus=1                        # GPU request
#SBATCH --mem=256000M                     # Request CPU memory
#SBATCH --partition=gpu-h100
#SBATCH --mail-user=<USER_EMAIL>
#SBATCH --mail-type=NONE

# Usage: sbatch shells/run_lgs_a3s.sh 0.0    (A3S, k=0)
#        sbatch shells/run_lgs_a3s.sh 0.3
#        sbatch shells/run_lgs_a3s.sh 0.5
#        sbatch shells/run_lgs_a3s.sh 0.7

K_MAX=${1:-0.0}
MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))

# Load modules
module load anaconda3

# Run program
cd <PROJECT_ROOT>
conda activate pdearena
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --master_port=$MASTER_PORT --nproc_per_node=1 LGS_A3S.py --k_max $K_MAX
