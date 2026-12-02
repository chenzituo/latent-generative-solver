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
python latent_db/pygpt_dataset_transform.py --d_latent 32 --vae_name Large --data_path <DATA_ROOT>/ --subcat train
