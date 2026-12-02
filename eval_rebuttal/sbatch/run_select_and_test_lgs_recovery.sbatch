#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=06:00:00
#SBATCH --ntasks-per-node=12
#SBATCH --gpus=1
#SBATCH --mem=256000M
#SBATCH --partition=gpu-h100
#SBATCH --job-name=select_test_lgs
#SBATCH --output=eval_rebuttal/logs/select_test_lgs_%j.out

set -euo pipefail

module load anaconda3
cd <PROJECT_ROOT>
conda activate pdearena

python -m eval_rebuttal.select_lgs_recovery \
  --candidate pooled=eval_rebuttal/results/pa_ns_validation_baselines_s0.json=models/sit_Small_vae_Large_checkpoint_20.pth=LGS \
  --candidate specialist-s0=eval_rebuttal/results/pa_ns_validation_baselines_s0.json=models/lgs_pa_ns_specialist_seed0_final.pth=LGS-PA-NS-specialist \
  --candidate specialist-s1=eval_rebuttal/results/pa_ns_validation_specialist_s1.json=models/lgs_pa_ns_specialist_seed1_final.pth=LGS-PA-NS-specialist \
  --candidate pooled-lr2p5e6-mid=eval_rebuttal/results/val_lgs_recovery_pooled_lr2p5e6_epoch005.json=models/lgs_recovery_pooled_lr2p5e6_epoch005.pth \
  --candidate pooled-lr2p5e6-final=eval_rebuttal/results/val_lgs_recovery_pooled_lr2p5e6.json=models/lgs_recovery_pooled_lr2p5e6_latest.pth \
  --candidate pooled-lr1e5-mid=eval_rebuttal/results/val_lgs_recovery_pooled_lr1e5_epoch005.json=models/lgs_recovery_pooled_lr1e5_epoch005.pth \
  --candidate pooled-lr1e5-final=eval_rebuttal/results/val_lgs_recovery_pooled_lr1e5.json=models/lgs_recovery_pooled_lr1e5_latest.pth \
  --candidate specialist-lr5e6-mid=eval_rebuttal/results/val_lgs_recovery_specialist_lr5e6_epoch005.json=models/lgs_recovery_specialist_lr5e6_epoch005.pth \
  --candidate specialist-lr5e6-final=eval_rebuttal/results/val_lgs_recovery_specialist_lr5e6.json=models/lgs_recovery_specialist_lr5e6_latest.pth \
  --candidate specialist-s0-lr2p5e6-mid=eval_rebuttal/results/val_lgs_recovery_specialist_s0_lr2p5e6_epoch005.json=models/lgs_recovery_specialist_s0_lr2p5e6_epoch005.pth \
  --candidate specialist-s0-lr2p5e6-final=eval_rebuttal/results/val_lgs_recovery_specialist_s0_lr2p5e6.json=models/lgs_recovery_specialist_s0_lr2p5e6_latest.pth \
  --candidate specialist-s0-lr5e6-mid=eval_rebuttal/results/val_lgs_recovery_specialist_s0_lr5e6_epoch005.json=models/lgs_recovery_specialist_s0_lr5e6_epoch005.pth \
  --candidate specialist-s0-lr5e6-final=eval_rebuttal/results/val_lgs_recovery_specialist_s0_lr5e6.json=models/lgs_recovery_specialist_s0_lr5e6_latest.pth \
  --candidate specialist-s0-lr1e5-mid=eval_rebuttal/results/val_lgs_recovery_specialist_s0_lr1e5_epoch005.json=models/lgs_recovery_specialist_s0_lr1e5_epoch005.pth \
  --candidate specialist-s0-lr1e5-final=eval_rebuttal/results/val_lgs_recovery_specialist_s0_lr1e5.json=models/lgs_recovery_specialist_s0_lr1e5_latest.pth \
  --candidate paperopt-pooled-lr2p5e5-mid=eval_rebuttal/results/val_lgs_recovery_paperopt_pooled_lr2p5e5_epoch010.json=models/lgs_recovery_paperopt_pooled_lr2p5e5_epoch010.pth \
  --candidate paperopt-pooled-lr2p5e5-final=eval_rebuttal/results/val_lgs_recovery_paperopt_pooled_lr2p5e5.json=models/lgs_recovery_paperopt_pooled_lr2p5e5_latest.pth \
  --candidate paperopt-s0-lr2p5e5-mid=eval_rebuttal/results/val_lgs_recovery_paperopt_s0_lr2p5e5_epoch005.json=models/lgs_recovery_paperopt_s0_lr2p5e5_epoch005.pth \
  --candidate paperopt-s0-lr2p5e5-final=eval_rebuttal/results/val_lgs_recovery_paperopt_s0_lr2p5e5.json=models/lgs_recovery_paperopt_s0_lr2p5e5_latest.pth \
  --candidate paperopt-s1-lr2p5e5-mid=eval_rebuttal/results/val_lgs_recovery_paperopt_s1_lr2p5e5_epoch005.json=models/lgs_recovery_paperopt_s1_lr2p5e5_epoch005.pth \
  --candidate paperopt-s1-lr2p5e5-final=eval_rebuttal/results/val_lgs_recovery_paperopt_s1_lr2p5e5.json=models/lgs_recovery_paperopt_s1_lr2p5e5_latest.pth \
  --candidate paperopt-s0-lr5e6-mid=eval_rebuttal/results/val_lgs_recovery_paperopt_s0_lr5e6_epoch005.json=models/lgs_recovery_paperopt_s0_lr5e6_epoch005.pth \
  --candidate paperopt-s0-lr5e6-final=eval_rebuttal/results/val_lgs_recovery_paperopt_s0_lr5e6.json=models/lgs_recovery_paperopt_s0_lr5e6_latest.pth \
  --candidate stage2-s0-lr5e6-mid=eval_rebuttal/results/val_lgs_recovery_stage2_s0_lr5e6_epoch005.json=models/lgs_recovery_stage2_s0_lr5e6_epoch005.pth \
  --candidate stage2-s0-lr5e6-final=eval_rebuttal/results/val_lgs_recovery_stage2_s0_lr5e6.json=models/lgs_recovery_stage2_s0_lr5e6_latest.pth \
  --candidate stage2-s0-lr2p5e5-mid=eval_rebuttal/results/val_lgs_recovery_stage2_s0_lr2p5e5_epoch005.json=models/lgs_recovery_stage2_s0_lr2p5e5_epoch005.pth \
  --candidate stage2-s0-lr2p5e5-final=eval_rebuttal/results/val_lgs_recovery_stage2_s0_lr2p5e5.json=models/lgs_recovery_stage2_s0_lr2p5e5_latest.pth \
  --candidate stage3-s0-lr5e6-mid=eval_rebuttal/results/val_lgs_recovery_stage3_s0_lr5e6_epoch005.json=models/lgs_recovery_stage3_s0_lr5e6_epoch005.pth \
  --candidate stage3-s0-lr5e6-final=eval_rebuttal/results/val_lgs_recovery_stage3_s0_lr5e6.json=models/lgs_recovery_stage3_s0_lr5e6_latest.pth \
  --candidate stage3-s0-lr2p5e5-mid=eval_rebuttal/results/val_lgs_recovery_stage3_s0_lr2p5e5_epoch005.json=models/lgs_recovery_stage3_s0_lr2p5e5_epoch005.pth \
  --candidate stage3-s0-lr2p5e5-final=eval_rebuttal/results/val_lgs_recovery_stage3_s0_lr2p5e5.json=models/lgs_recovery_stage3_s0_lr2p5e5_latest.pth \
  --candidate pooled-lr5e6-20k=eval_rebuttal/results/val_lgs_recovery_pooled_lr5e6_40k_epoch010.json=models/lgs_recovery_pooled_lr5e6_40k_epoch010.pth \
  --candidate pooled-lr5e6-40k=eval_rebuttal/results/val_lgs_recovery_pooled_lr5e6_40k.json=models/lgs_recovery_pooled_lr5e6_40k_latest.pth \
  --output eval_rebuttal/results/lgs_recovery_selection.json

selected_checkpoint=$(jq -r '.selected_checkpoint' \
  eval_rebuttal/results/lgs_recovery_selection.json)

CUDA_VISIBLE_DEVICES=0 python -m eval_rebuttal.dense_rollout \
  --model "LGS-PA-NS-specialist=${selected_checkpoint}" \
  --vae-checkpoint vae_models/sdvae16_Large_checkpoint_20.pth \
  --systems PA-NS --split test --through 40 \
  --report-leads 1,5,10,20,40 --metrics l2re \
  --ratio 1 --batch-size 64 --num-workers 1 --nfe 20 --seed 0 \
  --output eval_rebuttal/results/lgs_recovery_selected_test40.json
