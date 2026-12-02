"""
W2 Rollout Evaluation: LGS, U-AFNO, CNextUNet, DPOT at 1/5/10/20 steps.
Per-system multi-step rollout → saves rollout_results_w2.npy

Usage:
    CUDA_VISIBLE_DEVICES=0 python rollout_eval_w2.py
"""

from collections import OrderedDict
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.nn.functional as F
import numpy as np
import os

from pygpt_network import LGS, LGS_A6_AFNO, LGS_A6_CNextUNet, LGS_A6_DPOT
from pygpt_network import PFFT_VAE, L2RELoss, VRMSELoss
from pygpt_dataset import CompileTestDatasetLead, set_data_path

set_data_path("<DATA_ROOT>/")

# ── Config ──────────────────────────────────────────────────────
device = 'cuda:0'
datatype = torch.float
batch_size = 8

vae_name = 'Large'
d_vae = 16
vae_dim = 192
vae_res = 3
pt_name = 'Small'

eval_steps = [1, 5, 10, 20]

system_map = OrderedDict([
    (0,  ('FNO-v3',  50)),
    (1,  ('FNO-v4',  50)),
    (2,  ('FNO-v5',  50)),
    (3,  ('PA-NS',   56)),
    (4,  ('PA-NSC',  14)),
    (5,  ('PA-SWE',  88)),
    (6,  ('PB-CNSL', 21)),
    (60, ('PB-CNSH', 21)),
    (7,  ('PB-SWE', 101)),
    (8,  ('W-AM',   101)),
    (9,  ('W-GS',   100)),
    (10, ('W-SWE', 1008)),
    (11, ('W-RB',   200)),
    (12, ('W-SF',   200)),
    (13, ('W-TR',   101)),
    (14, ('W-VE',    20)),
])

saving_path_prefix = 'models/'
vae_path = f'vae_models/sdvae16_{vae_name}_checkpoint_20.pth'

# ── Helpers ─────────────────────────────────────────────────────
def load_state_dict_clean(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model_state_dict']
    new_sd = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace('module._orig_mod.', '').replace('module.', '')
        new_sd[name] = v
    return new_sd


def gen_gen(bs, scale=[0., 0., 0., 0.]):
    k3 = scale[0] * torch.ones(bs, 1, dtype=datatype)
    t3 = torch.zeros(bs, 1, dtype=datatype)
    k2 = scale[1] * torch.ones(bs, 1, dtype=datatype)
    t2 = torch.zeros(bs, 1, dtype=datatype)
    k1 = scale[2] * torch.ones(bs, 1, dtype=datatype)
    t1 = torch.zeros(bs, 1, dtype=datatype)
    k0 = scale[3] * torch.ones(bs, 1, dtype=datatype)
    t0 = torch.zeros(bs, 1, dtype=datatype)
    return k3, k2, k1, k0, t3, t2, t1, t0


# ── Build & load models ────────────────────────────────────────
print('Loading models...')

# VAE
num_heads = int(vae_dim // 64)
VAE = PFFT_VAE(base_ch=vae_dim, num_heads=num_heads, num_res=vae_res, d_latent=d_vae)
VAE.load_state_dict(load_state_dict_clean(vae_path))
VAE.to(device).eval()
print('  VAE loaded')

# LGS
embed_dim = 768
PGPT = LGS(embed_dim=embed_dim, num_heads=12, layers=12, ff_hidden_dim=2048, d_vae=d_vae, dropout=0.05)
PGPT.load_state_dict(load_state_dict_clean(f'{saving_path_prefix}sit_{pt_name}_vae_{vae_name}_checkpoint_20.pth'))
PGPT.to(device).eval()
print('  LGS loaded')

# U-AFNO
PGPT_AFNO = LGS_A6_AFNO(layers=16, embed_dim=1024, in_channels=3, out_channels=3,
                          n_blocks=8, modes=64, mlp_ratio=4.0, act='gelu')
PGPT_AFNO.load_state_dict(load_state_dict_clean(f'{saving_path_prefix}baseline_{pt_name}_AFNO_checkpoint_10.pth'), strict=False)
PGPT_AFNO.to(device).eval()
print('  U-AFNO loaded')

# CNextUNet
PGPT_CNEXT = LGS_A6_CNextUNet(in_channels=3, out_channels=3, base_channels=192)
PGPT_CNEXT.load_state_dict(load_state_dict_clean(f'{saving_path_prefix}baseline_{pt_name}_CNextUNet_checkpoint_8.pth'), strict=False)
PGPT_CNEXT.to(device).eval()
print('  CNextUNet loaded')

# DPOT
PGPT_DPOT = LGS_A6_DPOT(layers=16, embed_dim=1024, in_channels=3, out_channels=3,
                          img_size=128, patch_size=8, n_blocks=4, out_layer_dim=64,
                          mlp_ratio=4.0, modes=64, normalize=False, act='gelu', time_agg='exp_mlp')
PGPT_DPOT.load_state_dict(load_state_dict_clean(f'{saving_path_prefix}baseline_{pt_name}_DPOT_checkpoint_7.pth'), strict=False)
PGPT_DPOT.to(device).eval()
print('  DPOT loaded')

l2_criterion = L2RELoss()

# ── Rollout functions ───────────────────────────────────────────
@torch.no_grad()
def rollout_lgs_step(z04_prev, z03_prev, z02_prev, z01_prev, x_pred, b):
    """One autoregressive step for LGS (latent space + flow matching).
    Takes cached latents from previous step + new pixel prediction to encode.
    Returns updated latent cache + decoded pixel prediction.
    """
    kk = 0.0
    k3, k2, k1, k0, t3, t2, t1, t0 = gen_gen(b, scale=[kk, kk, kk, kk])
    k3, k2, k1, k0 = k3.to(device), k2.to(device), k1.to(device), k0.to(device)
    t3, t2, t1, t0 = t3.to(device), t2.to(device), t1.to(device), t0.to(device)

    # Only encode the new predicted frame; shift cached latents
    z00, _ = VAE.encode(x_pred)
    z00 = z00.detach()

    # Shift: z04←z03, z03←z02, z02←z01, z01←z00(new)
    z04, z03, z02, z01 = z03_prev, z02_prev, z01_prev, z00

    z4 = F.avg_pool2d(z04, 8)
    z3_, z3 = F.avg_pool2d(z03, 8), F.avg_pool2d(z03, 4)
    z2_, z2 = F.avg_pool2d(z02, 4), F.avg_pool2d(z02, 2)
    z1_, z1 = F.avg_pool2d(z01, 2), z01
    z0_ = z00

    k3_ = ((1 - t3) * k3).unsqueeze(-1).unsqueeze(-1)
    k2_ = ((1 - t2) * k2).unsqueeze(-1).unsqueeze(-1)
    k1_ = ((1 - t1) * k1).unsqueeze(-1).unsqueeze(-1)
    k0_ = ((1 - t0) * k0).unsqueeze(-1).unsqueeze(-1)

    n3 = torch.randn_like(z4)
    z3i = z4 + t3.unsqueeze(-1).unsqueeze(-1) * (z3_ - z4) - k3_ * (z4 - n3)
    n2 = torch.randn_like(z3)
    z2i = z3 + t2.unsqueeze(-1).unsqueeze(-1) * (z2_ - z3) - k2_ * (z3 - n2)
    n1 = torch.randn_like(z2)
    z1i = z2 + t1.unsqueeze(-1).unsqueeze(-1) * (z1_ - z2) - k1_ * (z2 - n1)
    n0 = torch.randn_like(z1)
    z0i = z1 + t0.unsqueeze(-1).unsqueeze(-1) * (z0_ - z1) - k0_ * (z1 - n0)

    N = 20
    for _ in range(N):
        p3, p2, p1, p0 = PGPT.lgs_pred(z3i, z2i, z1i, z0i, t3, t2, t1, t0)
        z3i += (p3 - z3i) / (1 - t3[0]) / N
        z2i += (p2 - z2i) / (1 - t2[0]) / N
        z1i += (p1 - z1i) / (1 - t1[0]) / N
        z0i += (p0 - z0i) / (1 - t0[0]) / N
        t3 += 1 / N
        t2 += 1 / N
        t1 += 1 / N
        t0 += 1 / N

    x0e = VAE.decode(z0i.detach())
    return z04, z03, z02, z01, x0e.detach()


@torch.no_grad()
def rollout_baseline_step(model, data4, data3, data2, data1):
    """One autoregressive step for pixel-space baselines (AFNO/CNextUNet/DPOT)."""
    p0 = model.lgs_pred(data4, data3, data2, data1)
    return data3, data2, data1, p0.detach()


# ── Main evaluation loop ───────────────────────────────────────
model_dict = OrderedDict([
    ('LGS',      None),      # handled specially (latent space)
    ('U-AFNO',   PGPT_AFNO),
    ('CNextUNet', PGPT_CNEXT),
    ('DPOT',     PGPT_DPOT),
])

# results[sys_name][model_name][step] = l2re
results = {}

for toggle, (sys_name, sys_time) in system_map.items():
    max_lead = sys_time - 4 - 1
    avail_steps = [s for s in eval_steps if s - 1 <= max_lead]
    max_step = max(avail_steps)
    leads = [s - 1 for s in avail_steps if s > 1]
    if len(leads) == 0:
        leads = [0]

    print(f'\n=== {sys_name} (toggle={toggle}, time={sys_time}, eval up to {max_step}-step) ===', flush=True)

    try:
        combined, _, ds_size = CompileTestDatasetLead(
            ratio=0.1, subcat='test', toggle=toggle, lead=leads, include_static=False)
    except Exception as e:
        print(f'  Skipping: {e}')
        continue

    dataloader = DataLoader(combined, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # accumulators: model -> step -> list of (l2re, batch_size)
    accum = {m: {s: [] for s in avail_steps} for m in model_dict}

    max_batches = 32
    n_batches = min(len(dataloader), max_batches)
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= max_batches:
            break
        print(f'  batch {batch_idx+1}/{n_batches}', flush=True)
        n_leads = len(leads)
        data4 = batch[0].to(datatype).to(device)
        data3 = batch[1].to(datatype).to(device)
        data2 = batch[2].to(datatype).to(device)
        data1 = batch[3].to(datatype).to(device)
        data0 = batch[4].to(datatype).to(device)
        lead_frames = [batch[5 + i].to(datatype).to(device) for i in range(n_leads)]

        # GT map: step -> tensor
        gt = {1: data0}
        lead_idx = 0
        for s in avail_steps:
            if s > 1:
                gt[s] = lead_frames[lead_idx]
                lead_idx += 1

        b = data4.shape[0]

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            # LGS rollout — move baselines to CPU to free GRAM
            for m in [PGPT_AFNO, PGPT_CNEXT, PGPT_DPOT]:
                m.cpu()
            torch.cuda.empty_cache()

            z04, _ = VAE.encode(data4)
            z03, _ = VAE.encode(data3)
            z02, _ = VAE.encode(data2)
            z01, _ = VAE.encode(data1)
            z04, z03, z02, z01 = z04.detach(), z03.detach(), z02.detach(), z01.detach()
            x_pred = data1.clone()

            for step_i in range(max_step):
                z04, z03, z02, z01, x_pred = rollout_lgs_step(z04, z03, z02, z01, x_pred, b)
                cur = step_i + 1
                if cur in avail_steps:
                    err = l2_criterion(x_pred, gt[cur]).item()
                    accum['LGS'][cur].append((err, b))

            # Free LGS latents
            del z04, z03, z02, z01, x_pred
            PGPT.cpu()
            VAE.cpu()
            torch.cuda.empty_cache()

            # Baseline rollouts — load one at a time
            for mname, model in model_dict.items():
                if model is None:
                    continue
                model.to(device)
                d4, d3, d2, d1 = data4.clone(), data3.clone(), data2.clone(), data1.clone()
                for step_i in range(max_step):
                    d4, d3, d2, d1 = rollout_baseline_step(model, d4, d3, d2, d1)
                    cur = step_i + 1
                    if cur in avail_steps:
                        err = l2_criterion(d1, gt[cur]).item()
                        accum[mname][cur].append((err, b))
                model.cpu()
                torch.cuda.empty_cache()

            # Restore LGS+VAE to GPU for next batch
            VAE.to(device)
            PGPT.to(device)

    # Weighted average across batches
    results[sys_name] = {}
    for mname in model_dict:
        results[sys_name][mname] = {}
        for s in avail_steps:
            vals = accum[mname][s]
            if vals:
                total_err = sum(e * n for e, n in vals)
                total_n = sum(n for _, n in vals)
                results[sys_name][mname][s] = total_err / total_n

    # Print
    for mname in model_dict:
        scores_str = ', '.join(
            f'{s}-step: {results[sys_name][mname].get(s, float("nan"))*100:.2f}%'
            for s in avail_steps
        )
        print(f'  {mname}: {scores_str}')

# ── Save ────────────────────────────────────────────────────────
np.save('rollout_results_w2.npy', results, allow_pickle=True)
print('\nSaved to rollout_results_w2.npy')

# Print summary table
print(f'\n{"System":<12} | {"Model":<12} | {"1-step":>8} | {"5-step":>8} | {"10-step":>8} | {"20-step":>8}')
print('-' * 78)
for sys_name in [v[0] for v in system_map.values()]:
    if sys_name not in results:
        continue
    for mname in model_dict:
        scores = results[sys_name].get(mname, {})
        vals = []
        for s in eval_steps:
            if s in scores:
                vals.append(f'{scores[s]*100:8.2f}')
            else:
                vals.append(f'{"N/A":>8}')
        print(f'{sys_name:<12} | {mname:<12} | {" | ".join(vals)}')
    print('-' * 78)
