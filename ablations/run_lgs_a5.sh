#!/bin/bash
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH --time=24:00:00                  # Required, maximum job duration
#SBATCH --ntasks-per-node=12            # Request CPU cores  
#SBATCH --mem=128G                 # Request CPU memory
#SBATCH --gres=gpu:h200:1
#SBATCH --mail-user=<USER_EMAIL>
#SBATCH --mail-type=NONE

# Load modules
module load miniforge
module load cuda

# Run program
cd <PROJECT_ROOT>
conda activate pdearena
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --nproc_per_node=1 pygpt_native_LGS_A5.py
