import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, ConcatDataset, DistributedSampler
from torch.autograd import grad
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import time
import os
import torch.optim as optim
import torch.distributed as dist
from torch.nn.utils import clip_grad_norm_ as clip_grad
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from pygpt_network import LGS
from latent_db.pygpt_dataset import CompileDataset, CompileTestDataset, DistributedWeightedSampler, set_data_path
from transformers import get_cosine_schedule_with_warmup
from collections import OrderedDict


# A3S / k-sweep: Full LGS architecture with k clamped to an upper bound.
# k_max=0.0 => A3S (no uncertainty); k_max=1.0 => full LGS default.
import torch._dynamo as td
td.config.suppress_errors = True
td.config.optimize_ddp = False
td.config.cache_size_limit = 256

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--k_max', type=float, default=0.0, help='Upper bound for k (0.0, 0.3, 0.5, 0.7)')
    args, _ = parser.parse_known_args()
    k_max = args.k_max

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    # Cluster B
    saving_path_prefix = '<MODEL_ROOT>/'
    vae_prefix = '<VAE_ROOT>/'
    data_path = "<DATA_ROOT>/"

    set_data_path(data_path)

    ##############################
    vae_name = 'Large' #
    d_vae = 16
    vae_dim = 192
    vae_res = 3

    ##############################
    pt_name = 'Small' # 143M + 190M
    # 3000 * 192 epochs on all devices
    batch_size, batch_sum = 64, 2000 # 22G
    devices_count = 1


    ratio = 1.
    combined, sample_weights, ds_size = CompileDataset(ratio=ratio, subcat='train')
    if dist.get_rank() == 0:
        print(f'{pt_name} dataset_size = ', ds_size)
        print('Total batch expected in one epoch = ', int(sum(ds_size)/(batch_size)))

    sampler = DistributedWeightedSampler(combined, weights=sample_weights, replacement=True, num_samples=batch_sum*batch_size)
    dataloader = DataLoader(combined, batch_size = batch_size, sampler=sampler, num_workers=0, pin_memory=True)

    scaler = torch.amp.GradScaler('cuda')

    if pt_name == 'TTiny':
        embed_dim = 256
        PGPT = LGS(embed_dim=embed_dim, num_heads=4, layers=4, ff_hidden_dim=683, d_vae=d_vae, dropout=0.05).to(local_rank)
        lr = 1e-4 / 256 * batch_size * devices_count
    elif pt_name == 'Tiny':
        embed_dim = 512
        PGPT = LGS(embed_dim=embed_dim, num_heads=8, layers=8, ff_hidden_dim=1366, d_vae=d_vae, dropout=0.05).to(local_rank)
        lr = 1e-4 / 256 * batch_size * devices_count
    elif pt_name == 'Small':
        embed_dim = 768
        PGPT =LGS(embed_dim=embed_dim, num_heads=12, layers=12, ff_hidden_dim=2048, d_vae=d_vae, dropout=0.05).to(local_rank)
        lr = 1e-4 / 256 * batch_size * devices_count
    elif pt_name == 'Medium':
        embed_dim = 1024
        PGPT = LGS(embed_dim=embed_dim, num_heads=16, layers=16, ff_hidden_dim=2732, d_vae=d_vae, dropout=0.05).to(local_rank)
        lr = 1e-4 / 256 * batch_size * devices_count
    elif pt_name == 'Large':
        embed_dim = 1536
        PGPT = LGS(embed_dim=embed_dim, num_heads=24, layers=24, ff_hidden_dim=4096, d_vae=d_vae, dropout=0.05).to(local_rank)
        lr = 1e-4 / 256 * batch_size * devices_count
    elif pt_name == 'XL':
        embed_dim = 2048
        PGPT = LGS(embed_dim=embed_dim, num_heads=32, layers=32, ff_hidden_dim=5460, d_vae=d_vae, dropout=0.05).to(local_rank)
        lr = 1e-4 / 256 * batch_size * devices_count

    optimizer = optim.AdamW(PGPT.parameters(), lr = lr , betas= (0.90,0.995), eps=1e-6, weight_decay=1e-4)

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
    k_tag = f"k{k_max:.1f}".replace('.', '')  # e.g. k00, k03, k05, k07
    if dist.get_rank() == 0:
        print(f'k_max = {k_max} (tag: {k_tag})')
    checkpoint_path = f"{saving_path_prefix}sit_{pt_name}_vae_{vae_name}_{k_tag}_checkpoint_0.pth"
    if os.path.exists(checkpoint_path):
        map_location = f'cuda:{local_rank}'
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        # Load model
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
        print(f"Rank {dist.get_rank()} train from scratch")

    PGPT = torch.compile(PGPT, backend="inductor")
    PGPT = DDP(PGPT, device_ids=[local_rank], gradient_as_bucket_view=True, bucket_cap_mb=128, find_unused_parameters=False)

    param_size = sum(p.numel() for p in PGPT.parameters() if p.requires_grad)
    if dist.get_rank() == 0:
        print('Param_size = ', param_size, 'Lr = {:.4f}'.format(lr))

    datatype = torch.float
    for epoch in range(start_epoch,num_epochs):
        sampler.set_epoch(epoch) # every epoch sample differently
        if dist.get_rank() == 0:
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}", leave=False)
        else:
            progress_bar = dataloader

        running_loss = 0.

        for _, (data4, data3, data2, data1, data0, marker, k3, k2, k1, k0, t3, t2, t1, t0) in enumerate(progress_bar):
            b,c,h,w = data4.shape
            data4, data3, data2, data1, data0 = \
                data4.to(datatype).cuda(), data3.to(datatype).cuda(), \
                data2.to(datatype).cuda(), data1.to(datatype).cuda(), data0.to(datatype).cuda()
            # Clamp k to upper bound for k-sweep
            k3 = k3.to(datatype).cuda().clamp_(max=k_max)
            k2 = k2.to(datatype).cuda().clamp_(max=k_max)
            k1 = k1.to(datatype).cuda().clamp_(max=k_max)
            k0 = k0.to(datatype).cuda().clamp_(max=k_max)
            t3, t2, t1, t0 = t3.to(datatype).cuda(), t2.to(datatype).cuda(), t1.to(datatype).cuda(), t0.to(datatype).cuda()

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                loss = PGPT(data4, data3, data2, data1, data0, \
                    k3, k2, k1, k0, t3, t2, t1, t0)
                running_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            clip_grad(PGPT.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            if dist.get_rank() == 0:
                progress_bar.set_postfix(loss=loss.item())


        if dist.get_rank() == 0:
            losses[epoch] = np.stack([running_loss/len(dataloader), 0.0, 0.0], axis=0)
            print(f"Epoch [{epoch + 1}/{num_epochs}], SiT: {running_loss/len(dataloader):.6f}")
            if (epoch+1)%2 == 0:
                np.save(f'loss/loss_sit_{pt_name}_vae_{vae_name}_{k_tag}_{(epoch+1)//10}.npy', losses)
                torch.save({
                            'model_state_dict': PGPT.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict(),
                            'scaler_state_dict': scaler.state_dict(),
                            'epoch': epoch,
                            'loss': losses
                        }, f'{saving_path_prefix}sit_{pt_name}_vae_{vae_name}_{k_tag}_checkpoint_{(epoch+1)//10}.pth')

