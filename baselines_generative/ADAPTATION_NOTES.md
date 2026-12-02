# Generative-baseline adaptations

Both generative baselines were originally designed for other settings; they are
adapted here to the same autoregressive protocol as LGS (four-frame history,
next-frame prediction, same c3p128 corpus, AdamW with
`lr = 1e-4 / 256 * batch_size * devices`, betas (0.90, 0.995), weight decay
1e-4, cosine schedule with 10% warmup).

## DiffusionPDE (`diffusionpde_adapted/`)

Upstream: Huang et al., *DiffusionPDE: Generative PDE-Solving Under Partial
Observation* (NeurIPS 2024), designed for inverse/reconstruction problems.

- **Conditioning:** the four previous frames are concatenated as UNet
  conditioning (12 conditioning + 3 noisy target channels).
- **Framework:** EDM training and Heun's second-order sampler, 50 steps.
- **Backbone:** EDM UNet, `model_channels=192`, `channel_mult=(1, 2, 2, 2)`,
  `num_blocks=5`, attention at 16×16.
- **Batching:** gradient accumulation over 3 steps (effective batch 192).

## FunDiff (`fundiff_adapted/`)

Upstream: Wang et al., *FunDiff: Diffusion Models over Function Spaces for
Physics-Informed Generative Modeling*, which operates in function space.

- **Stage 1 (`fae.py`, `launch_fae.sh`):** Function AutoEncoder trained on the
  corpus frames (128 latent tokens; perceiver encoder depth 2, depth 4, 8 heads).
- **Stage 2 (`train.py`, `launch.sh`):** frames are encoded by the frozen FAE;
  the four-frame history is fused by projection; a rectified flow
  (transformer, depth 12, 8 heads) is trained in FAE latent space and sampled
  with a 100-step Euler ODE.

Results are reported in the paper's generative-baseline table.
