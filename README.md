# Latent Generative Solvers (LGS)

Code and pretrained checkpoints for
**Latent Generative Solvers for Generalizable Long-Term Physics Simulation**
(Zituo Chen, Sili Deng; [arXiv:2602.11229](https://arxiv.org/abs/2602.11229)).

LGS couples a **Physics VAE (PhyVAE)**, which compresses states from twelve PDE
families into a shared latent physical manifold, with a **Pyramidal
Flow-Forcing Transformer (PFlowFT)**, which predicts the next latent state by
input-noised flow matching. It is pretrained on a 16-system, 2.5M-trajectory
corpus at 128² resolution (FNO Navier–Stokes, PDEArena, PDEBench, The Well).

- Checkpoints: <https://huggingface.co/Zituo/latent-generative-solver>
- License: MIT (code and weights)

## Install

```bash
git clone https://github.com/chenzituo/latent-generative-solver.git
cd latent-generative-solver
pip install -r requirements.txt   # build flash-attn against your torch/CUDA
export PYTHONPATH=$PWD
```

A CUDA GPU is required (the attention layers use flash-attn).

## Pretrained checkpoints

| Hub folder | Model | Params | Notes |
|---|---|---|---|
| `phyvae/` | PhyVAE-Large, c16p16 latent | 249M | Stage I codec, frozen for every PFlowFT checkpoint |
| `pflowft/` | PFlowFT-Small | 138M | **Recommended.** Latest checkpoint; 1 Euler step per transition |
| `pflowft_submission/` | PFlowFT-Small | 138M | Checkpoint of the originally submitted paper version; 20 Euler steps |

### Results

Relative L2 error (L2RE, %, lower is better) on the **test split** of all 16
systems, measured with `eval_rebuttal/dense_rollout.py` for this release: 10%
seeded test subset (seed 0, first 32 batches of 8 per system; 3,294 windows,
2,816 at step 20), release-manifold transition (each prediction is decoded and
re-encoded before re-entering the four-frame history), bf16. Means are
sample-weighted within each system, then averaged uniformly over systems; the
20-step column covers the 11 systems with at least 20 future frames.

| Checkpoint | Euler NFE / step | 1-step | 5-step | 10-step | 20-step |
|---|---|---|---|---|---|
| `pflowft` (latest) | 1 | **7.97** | **16.90** | **24.63** | **41.07** |
| `pflowft_submission` | 20 | 11.30 | 25.69 | 36.83 | 57.75 |

These numbers come from the current evaluation harness and are not a
reproduction of the paper's tables. `pflowft` was selected on the validation
split (1/5/10-step L2RE 6.67/13.96/21.29% over 7,510 validation windows); the
test split was evaluated once, after selection.

## Quick start

```python
import torch
from lgs_hub import load_lgs, rollout

vae, model, cfg = load_lgs("pflowft", device="cuda")      # downloads from the Hub
# four context frames, oldest first, each (B, 3, 128, 128) in the normalized c3p128 layout
frames = tuple(context[:, i].cuda() for i in range(4))
fields = rollout(vae, model, frames, steps=10, nfe=cfg["recommended_inference"]["nfe"])
print(fields.shape)   # (B, 10, 3, 128, 128)
```

Or from the command line:

```bash
python examples/inference.py --demo --steps 5                       # plumbing check
python examples/inference.py --input context.pt --steps 10 --output rollout.pt
```

Inputs must follow the corpus layout produced by `pygpt_dataset.py` and the
readers in `preprocess/` (three channels, 128×128, per-system normalization,
zero-padding for systems with fewer channels).

## Repository layout

```
pygpt_network.py        PhyVAE (PFFT_VAE), PFlowFT (LGS), ablations and baselines
pygpt_dataset.py        corpus datasets and weighted sampler
pygpt_utils*.py         per-collection readers used by the datasets
lgs_hub.py              load released checkpoints, roll out
examples/               inference example
preprocess/             dataset download notes, readers, corpus builder, channel map
latent_db/              pre-encoded latent database used for Stage II training
stage1_phyvae/          PhyVAE training (c16 default; c8/c32 channel ablations) and corpus encoding
stage2_pflowft/         PFlowFT training (paper recipe; c8/c32 variants; continuation)
ablations/              A1 (no pyramids), A2S (no physics context), A3S (k=0), A4S (no generative solver), cumulative chain
baselines_deterministic/  U-AFNO, CNextU-Net, DPOT
baselines_generative/   DiffusionPDE and FunDiff adapted to the autoregressive protocol
eval/                   minimal rollout evaluator (1/5/10/20-step L2RE, VRMSE)
eval_rebuttal/          evaluation harness and the training code of the released PFlowFT checkpoint
```

## Reproduce training

Scripts use the placeholders `<DATA_ROOT>`, `<MODEL_ROOT>`, `<VAE_ROOT>`,
`<PROJECT_ROOT>`, `<SLURM_ACCOUNT>` and `<USER_EMAIL>`; substitute them first,
e.g. `grep -rl '<DATA_ROOT>' . | xargs sed -i 's|<DATA_ROOT>|/path/to/corpus|g'`.

1. **Corpus.** Download the four collections (`preprocess/DOWNLOAD.md`) and run
   `python preprocess/build_corpus.py --data_root <DATA_ROOT> --subcat train`.
2. **Stage I — PhyVAE.** `torchrun --nproc_per_node=<N> stage1_phyvae/train.py`
   (`train_c8.py` / `train_c32.py` for the channel ablations).
3. **Encode the corpus.** `sbatch stage1_phyvae/encode_corpus_c8.sh` (or `_c32`;
   the c16 default uses the same driver).
4. **Stage II — PFlowFT.** `torchrun --nproc_per_node=<N> stage2_pflowft/train.py`.
   The released `pflowft` checkpoint was produced by the pooled training and
   continuation pipeline in `eval_rebuttal/` (see `eval_rebuttal/README.md`).
5. **Ablations and baselines.** Launchers in `ablations/`,
   `baselines_deterministic/` and `baselines_generative/`.
6. **Evaluate.** `python -m eval_rebuttal.dense_rollout ...` (see
   `eval_rebuttal/README.md`) or `python eval/rollout_l2re.py`.

Model sizes and optimizer settings are defined inline in each training script
(`pt_name` / `vae_name` blocks). Paper runs used H100/H200 GPUs with DDP and
bf16 autocast.

## Citation

```bibtex
@article{chen2026latent,
  title   = {Latent Generative Solvers for Generalizable Long-Term Physics Simulation},
  author  = {Chen, Zituo and Deng, Sili},
  journal = {arXiv preprint arXiv:2602.11229},
  year    = {2026}
}
```
