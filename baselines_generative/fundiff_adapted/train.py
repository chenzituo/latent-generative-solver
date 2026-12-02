import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, ConcatDataset, DistributedSampler
from torch.autograd import grad
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import time
import os
import glob
import torch.optim as optim
import torch.distributed as dist
from torch.nn.utils import clip_grad_norm_ as clip_grad
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from pygpt_network import LGS_A6_FunDiff, L2RELoss, VRMSELoss
from pygpt_dataset import CompileDataset, CompileTestDataset, DistributedWeightedSampler, set_data_path
from transformers import get_cosine_schedule_with_warmup
from collections import OrderedDict


# our full dataset loader will be based on this script, so this should be well optimized.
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
    pt_name = 'Small'
    # FunDiff: FAE (frozen, ~30M) + DiT (~90M) ≈ 120M total
    emb_dim = 512
    batch_size, batch_sum = 64, 2000
    devices_count = 1

    # FAE config (must match pre-trained FAE checkpoint)
    fae_kwargs = dict(
        encoder_kwargs=dict(
            in_channels=3, emb_dim=emb_dim, patch_size=8, img_size=128,
            num_latents=128, perceiver_depth=2, depth=4, num_heads=8, mlp_ratio=2),
        decoder_kwargs=dict(
            emb_dim=emb_dim, dec_emb_dim=emb_dim, out_channels=3,
            depth=2, num_heads=8, mlp_ratio=2, fourier_scale=10.0,
            num_mlp_layers=1, periodic=True),
        img_size=128,
    )
    # DiT config
    dit_kwargs = dict(
        emb_dim=emb_dim, depth=12, num_heads=8, mlp_ratio=2, num_latents=128)

    ratio = .1
    combined, sample_weights, ds_size = CompileDataset(ratio=ratio, subcat='train')
    if dist.get_rank() == 0:
        print(f'{pt_name} dataset_size = ', ds_size)
        print('Total batch expected in one epoch = ', int(sum(ds_size)/(batch_size)))

    sampler = DistributedWeightedSampler(combined, weights=sample_weights, replacement=True, num_samples=batch_sum*batch_size)
    dataloader = DataLoader(combined, batch_size = batch_size, sampler=sampler, num_workers=0, pin_memory=True)

    scaler = torch.amp.GradScaler('cuda')

    PGPT = LGS_A6_FunDiff(
        fae_kwargs=fae_kwargs, dit_kwargs=dit_kwargs, emb_dim=emb_dim,
    ).to(local_rank)

    # Load pre-trained FAE and freeze it
    fae_ckpt_candidates = sorted(glob.glob(f"{saving_path_prefix}fundiff_fae_checkpoint_*.pth"))
    fae_ckpt_path = fae_ckpt_candidates[-1] if fae_ckpt_candidates else None
    if fae_ckpt_path is not None:
        fae_ckpt = torch.load(fae_ckpt_path, map_location=f'cuda:{local_rank}', weights_only=False)
        fae_state = OrderedDict()
        for k, v in fae_ckpt['model_state_dict'].items():
            name = k.replace("module._orig_mod.", "").replace("module.", "")
            fae_state[name] = v
        PGPT.fae.load_state_dict(fae_state)
        if dist.get_rank() == 0:
            print(f"Loaded pre-trained FAE from '{fae_ckpt_path}'")
    else:
        if dist.get_rank() == 0:
            print("WARNING: No pre-trained FAE found! Train FAE first with FunDiff_FAE.py")

    PGPT.fae.eval()
    for p in PGPT.fae.parameters():
        p.requires_grad = False

    # Only optimise DiT + cond_fuse (not FAE)
    trainable_params = [p for p in PGPT.parameters() if p.requires_grad]
    lr = 1e-4 / 256 * batch_size * devices_count
    optimizer = optim.AdamW(trainable_params, lr=lr, betas=(0.90, 0.995), eps=1e-6, weight_decay=1e-4)

    # Loading
    start_epoch = 0
    num_epochs = 100
    total_steps = len(dataloader) * num_epochs
    warmup_steps = int(0.1 * total_steps)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    checkpoint_candidates = sorted(glob.glob(f"{saving_path_prefix}baseline_{pt_name}_FunDiff_checkpoint_*.pth"))
    checkpoint_path = checkpoint_candidates[-1] if checkpoint_candidates else None
    if checkpoint_path is not None:
        map_location = f'cuda:{local_rank}'
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        # Load model (DiT + cond_fuse only — FAE already loaded above)
        new_state_dict = OrderedDict()
        state_dict = checkpoint['model_state_dict']
        for k, v in state_dict.items():
            if k.startswith("module._orig_mod."):
                name = k[len("module._orig_mod."):]
            elif k.startswith("module."):
                name = k[len("module."):]
            else:
                name = k
            new_state_dict[name] = v
        PGPT.load_state_dict(new_state_dict, strict=False)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        losses = np.zeros((num_epochs, 3))
        losses[:len(checkpoint['loss'])] = checkpoint['loss']
        start_epoch = checkpoint['epoch'] + 1
        print(f"Rank {dist.get_rank()} loaded checkpoint '{checkpoint_path}' at epoch {start_epoch}")
    else:
        losses = np.zeros((num_epochs, 3))
        print(f"Rank {dist.get_rank()} starting training from scratch.")

    PGPT = torch.compile(PGPT, backend="inductor")
    PGPT = DDP(PGPT, device_ids=[local_rank], gradient_as_bucket_view=True, bucket_cap_mb=128, find_unused_parameters=False)

    param_size = sum(p.numel() for p in PGPT.parameters() if p.requires_grad)
    total_size = sum(p.numel() for p in PGPT.parameters())
    if dist.get_rank() == 0:
        print(f'Trainable = {param_size}, Total = {total_size}, Lr = {lr:.4f}')

    datatype = torch.float
    for epoch in range(start_epoch,num_epochs):
        sampler.set_epoch(epoch) # every epoch sample differently
        if dist.get_rank() == 0:
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}", leave=False)
        else:
            progress_bar = dataloader

        running_loss = 0.
        running_loss_l2 = 0.
        running_loss_vrmse = 0.

        for _, (data4, data3, data2, data1, data0, marker, k3, k2, k1, k0, t3, t2, t1, t0) in enumerate(progress_bar):
            b,c,h,w = data4.shape
            data4, data3, data2, data1, data0 = \
                data4.to(datatype).cuda(), data3.to(datatype).cuda(), \
                data2.to(datatype).cuda(), data1.to(datatype).cuda(), data0.to(datatype).cuda()
            k3, k2, k1, k0 = k3.to(datatype).cuda(), k2.to(datatype).cuda(), k1.to(datatype).cuda(), k0.to(datatype).cuda()
            t3, t2, t1, t0 = t3.to(datatype).cuda(), t2.to(datatype).cuda(), t1.to(datatype).cuda(), t0.to(datatype).cuda()

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                loss, loss_l2, loss_vrmse = PGPT(data4, data3, data2, data1, data0, \
                    k3, k2, k1, k0, t3, t2, t1, t0)
                running_loss += loss.item()
                running_loss_l2 += loss_l2.item()
                running_loss_vrmse += loss_vrmse.item()

            optimizer.zero_grad()
            loss.backward()
            clip_grad(PGPT.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            if dist.get_rank() == 0:
                progress_bar.set_postfix(loss=loss.item(), l2=loss_l2.item(), vrmse=loss_vrmse.item())


        if dist.get_rank() == 0:
            losses[epoch] = np.stack([running_loss/len(dataloader), running_loss_l2/len(dataloader), running_loss_vrmse/len(dataloader)], axis=0)
            print(f"Epoch [{epoch + 1}/{num_epochs}], SiT: {running_loss/len(dataloader):.6f}, L2: {running_loss_l2/len(dataloader):.6f}, VRMSE: {running_loss_vrmse/len(dataloader):.6f}")
            if (epoch+1)%2 == 0:
                np.save(f'loss/loss_sit_{pt_name}_FunDiff_{(epoch+1)//10}.npy', losses)
                torch.save({
                            'model_state_dict': PGPT.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict(),
                            'scaler_state_dict': scaler.state_dict(),
                            'epoch': epoch,
                            'loss': losses
                        }, f'{saving_path_prefix}baseline_{pt_name}_FunDiff_checkpoint_{(epoch+1)//10}.pth')
