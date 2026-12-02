# Post-submission training and evaluation

This package holds the evaluation harness and the training code that produced
the released PFlowFT checkpoint (`pflowft` on the Hub). It is importable as
`eval_rebuttal` from the repository root (`export PYTHONPATH=$PWD`).

## Modules

| Purpose | Modules |
|---|---|
| Checkpoint construction / strict loading | `modeling.py` |
| Autoregressive rollout state machines | `rollout.py`, `history_methods.py` |
| Dense multi-step evaluation (L2RE, log-spectral distance, lag-1 autocorrelation) | `dense_rollout.py`, `metrics.py`, `systems.py` |
| Ledger merging and population audits | `merge_ledgers.py`, `merge_rollout_shards.py`, `audit_e5b.py`, `audit_long_horizon.py` |
| Pooled LGS training from scratch | `train_pooled_lgs.py`, `pooled_lgs.py` |
| Pooled continuation / fine-tuning | `finetune_lgs.py` |
| Validation-only checkpoint selection | `select_pooled_lgs.py`, `select_lgs_recovery.py` |
| PA-NS specialist training | `train_specialist.py`, `specialist.py` |
| Matched-budget history ablation | `train_matched_history.py`, `pyramid_comparison.py`, `pyramid_audit.py` |
| Kolmogorov 256² adaptation | `kolmogorov.py`, `finetune_kolmogorov.py`, `eval_kolmogorov.py` |
| Latency / FLOP / memory profiling | `profile_pipeline.py` |
| Reconstruction and qualitative panels | `reconstruction_eval.py`, `shared_latent_analysis.py`, `qualitative.py`, `plot_curves.py` |
| Physical-time conversion for all 16 systems | `physical_time.py`, `physical_time.json`, `physical_time_audit.md` |

SLURM templates are in `sbatch/`; replace `<PROJECT_ROOT>`, `<SLURM_ACCOUNT>`
and `<USER_EMAIL>` and adjust partition/module lines for your cluster.

## Evaluate a checkpoint

```bash
python -m eval_rebuttal.dense_rollout \
  --model LGS=<MODEL_ROOT>/lgs.pth \
  --vae-checkpoint <VAE_ROOT>/phyvae.pth \
  --data-root <DATA_ROOT> \
  --systems all --split test --through 10 --report-leads 1,5,10 \
  --metrics l2re --ratio 0.1 --batch-size 64 --nfe 1 \
  --latent-state-transition release-manifold \
  --output results/lgs_test.json
```

`modeling.build_model` / `build_vae` accept the original training checkpoints
and plain state dicts. For the Hub safetensors use `lgs_hub.py` at the
repository root.

Metrics are computed per batch after denormalization, weighted by sample count
within each system, then averaged uniformly over systems. Each summary reports
its expected and observed system count; 20-step results cover the 11 systems
with at least 20 future frames.

## Reproduce the released PFlowFT checkpoint

The released model was trained from scratch with the original LGS recipe and
the frozen PhyVAE, then refined by a sequence of 10k-update pooled
continuation phases, each selected on the validation split only:

1. `train_pooled_lgs.py`, seed 3, 200k updates (`--protocol source-recovery`).
2. `finetune_lgs.py --pooled` continuations (hard-family reweighting,
   self-conditioned two-step rollout loss, clean-endpoint training, relative
   flow loss), ending with seeds 29, 31 and 32.

The complete protocol of the final phase is stored in
`pflowft/config.json` (`training_protocol`) on the Hub. Its command was:

```bash
torchrun --standalone --nproc_per_node=4 -m eval_rebuttal.finetune_lgs \
  --init-checkpoint <MODEL_ROOT>/lgs_tune_clean75_continue_s31_epoch010.pth \
  --run-name lgs_tune_clean75_continue_s32 --pooled \
  --vae-checkpoint <VAE_ROOT>/sdvae16_Large_checkpoint_20.pth --data-root <DATA_ROOT> \
  --updates 10000 --steps-per-epoch 1000 --batch-size 16 \
  --learning-rate 1e-5 --beta2 0.95 --warmup-fraction 0.05 --weight-decay 1e-4 \
  --noise-power 8 --time-power 8 --clean-endpoint-prob 0.75 \
  --pyramid-loss-weights 0.1,0.25,0.5,16 --loss-normalization relative \
  --latest-frame-duplication-prob 0.25 \
  --self-conditioned-steps 2 --self-conditioned-weight 1.0 \
  --family-multiplier FNO-v3=2 --family-multiplier FNO-v4=6 --family-multiplier FNO-v5=4 \
  --family-multiplier PA-NS=2 --family-multiplier PA-NSC=3 --family-multiplier PA-SWE=5 \
  --family-multiplier W-AM=4 --family-multiplier W-RB=2 \
  --seed 32
```

## Tests

```bash
python -m unittest discover -s eval_rebuttal/tests -t . -v
```
