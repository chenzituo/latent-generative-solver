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

# Load modules
module load anaconda3

# Run program
cd <PROJECT_ROOT>
conda activate pdearena
export MASTER_PORT=$((29500 + RANDOM % 1000))
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --nproc_per_node=1 --master_port=$MASTER_PORT LGS_c8.py
