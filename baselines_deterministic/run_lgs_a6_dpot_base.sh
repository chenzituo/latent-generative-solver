#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --time=2-00:00:00
#SBATCH --ntasks-per-node=12
#SBATCH --mem=256G
#SBATCH --gres=gpu:h200:1
#SBATCH --mail-user=<USER_EMAIL>
#SBATCH --mail-type=NONE
#SBATCH --job-name=dpot_base

# Load modules
module load miniforge
module load cuda

# Run program
cd <PROJECT_ROOT>
conda activate pdearena
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --nproc_per_node=1 LGS_A6_DPOT.py
