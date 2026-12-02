"""Pre-train the FunDiff Function AutoEncoder (FAE) on reconstruction loss.

Usage:
    CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --nproc_per_node=1 FunDiff_FAE.py

The trained checkpoint is loaded by LGS_A6_FunDiff.py for latent diffusion.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.nn.functional as F
import numpy as np
import os
import glob
import torch.optim as optim
import torch.distributed as dist
from torch.nn.utils import clip_grad_norm_ as clip_grad
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from pygpt_network import FunDiff_FAE, L2RELoss, VRMSELoss
from pygpt_dataset import CompileDataset, DistributedWeightedSampler, set_data_path
from transformers import get_cosine_schedule_with_warmup
from collections import OrderedDict

import torch._dynamo as td
td.config.suppress_errors = True
td.config.optimize_ddp = False
td.config.cache_size_limit = 256

if __name__ == "__main__":

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    # Cluster B
    saving_path_prefix = '<MODEL_ROOT>/'
    data_path = "<DATA_ROOT>/"

    set_data_path(data_path)

    ##############################
    emb_dim = 512
    batch_size, batch_sum = 64, 2000
    num_queries = 1024          # random coords per image during training
    devices_count = 1

    encoder_kwargs = dict(
        in_channels=3, emb_dim=emb_dim, patch_size=8, img_size=128,
        num_latents=128, perceiver_depth=2, depth=4, num_heads=8, mlp_ratio=2)
    decoder_kwargs = dict(
        emb_dim=emb_dim, dec_emb_dim=emb_dim, out_channels=3,
        depth=2, num_heads=8, mlp_ratio=2, fourier_scale=10.0,
        num_mlp_layers=1, periodic=True)

    ratio = .1
    combined, sample_weights, ds_size = CompileDataset(ratio=ratio, subcat='train')
    if dist.get_rank() == 0:
        print('FAE dataset_size = ', ds_size)
        print('Total batch expected in one epoch = ', int(sum(ds_size) / batch_size))

    sampler = DistributedWeightedSampler(
        combined, weights=sample_weights, replacement=True,
        num_samples=batch_sum * batch_size)
    dataloader = DataLoader(
        combined, batch_size=batch_size, sampler=sampler,
        num_workers=0, pin_memory=True)

    model = FunDiff_FAE(
        encoder_kwargs=encoder_kwargs,
        decoder_kwargs=decoder_kwargs,
        img_size=128,
    ).to(local_rank)

    lr = 1e-4 / 256 * batch_size * devices_count
    optimizer = optim.AdamW(model.parameters(), lr=lr, betas=(0.90, 0.995),
                            eps=1e-6, weight_decay=1e-4)

    start_epoch = 0
    num_epochs = 50             # FAE converges faster than full model
    total_steps = len(dataloader) * num_epochs
    warmup_steps = int(0.1 * total_steps)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    # Resume from checkpoint
    checkpoint_candidates = sorted(glob.glob(f"{saving_path_prefix}fundiff_fae_checkpoint_*.pth"))
    checkpoint_path = checkpoint_candidates[-1] if checkpoint_candidates else None
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location=f'cuda:{local_rank}', weights_only=False)
        state_dict = OrderedDict()
        for k, v in ckpt['model_state_dict'].items():
            name = k.replace("module._orig_mod.", "").replace("module.", "")
            state_dict[name] = v
        model.load_state_dict(state_dict, strict=False)
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        for pg in optimizer.param_groups:
            pg['lr'] = lr
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        losses = np.zeros((num_epochs,))
        losses[:len(ckpt['loss'])] = ckpt['loss']
        start_epoch = ckpt['epoch'] + 1
        print(f"Rank {dist.get_rank()} loaded FAE checkpoint at epoch {start_epoch}")
    else:
        losses = np.zeros((num_epochs,))
        print(f"Rank {dist.get_rank()} starting FAE training from scratch.")

    model = torch.compile(model, backend="inductor")
    model = DDP(model, device_ids=[local_rank], gradient_as_bucket_view=True,
                bucket_cap_mb=128, find_unused_parameters=False)

    param_size = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if dist.get_rank() == 0:
        print(f'FAE Param_size = {param_size}, Lr = {lr:.6f}')

    l2_criterion = L2RELoss()
    vrmse_criterion = VRMSELoss()
    datatype = torch.float

    for epoch in range(start_epoch, num_epochs):
        sampler.set_epoch(epoch)
        if dist.get_rank() == 0:
            progress_bar = tqdm(dataloader, desc=f"FAE Epoch {epoch+1}/{num_epochs}", leave=False)
        else:
            progress_bar = dataloader

        running_loss = 0.

        for _, (data4, data3, data2, data1, data0, marker, k3, k2, k1, k0,
                t3, t2, t1, t0) in enumerate(progress_bar):
            # Train on all 5 frames (stack along batch dim for efficiency)
            frames = torch.cat([data4, data3, data2, data1, data0], dim=0)
            frames = frames.to(datatype).cuda()

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                loss = model(frames, num_queries=num_queries)
                running_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            clip_grad(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            if dist.get_rank() == 0:
                progress_bar.set_postfix(loss=loss.item())

        if dist.get_rank() == 0:
            losses[epoch] = running_loss / len(dataloader)
            print(f"FAE Epoch [{epoch+1}/{num_epochs}], Recon: {losses[epoch]:.6f}")
            if (epoch + 1) % 2 == 0:
                np.save(f'loss/loss_fundiff_fae_{(epoch+1)//10}.npy', losses)
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'epoch': epoch,
                    'loss': losses,
                }, f'{saving_path_prefix}fundiff_fae_checkpoint_{(epoch+1)//10}.pth')
