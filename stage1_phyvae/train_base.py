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
from pygpt_network import PFFT_VAE
from pygpt_dataset import CompileDataset, CompileTestDataset, CompileRawDataset, DistributedWeightedSampler
from transformers import get_cosine_schedule_with_warmup, get_constant_schedule_with_warmup

# our full dataset loader will be based on this script, so this should be well optimized.
import torch._dynamo as td
td.config.suppress_errors = True
td.config.optimize_ddp = False
td.config.cache_size_limit = 256

if __name__ == "__main__":
    
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    # saving_path_prefix = 'vae_models/'
    saving_path_prefix = '<VAE_ROOT>/'
    

    # keep the budget: 128 batch_size, 500*200 steps, cosine annealing, warm up

    # pt_name = 'Small' # 16M
    # batch_size, batch_sum = 256, 100 # 35G
    # devices_count = 1

    pt_name = 'Base' # 90M
    batch_size, batch_sum = 256, 500 # 26G
    devices_count = 1

    # pt_name = 'Large' # 260M
    # batch_size, batch_sum = 128, 100 # 43G - run on 2 devices, try to be on the NREL
    # devices_count = 2

    # pt_name = 'XL' # 800M?
    # batch_size, batch_sum = 2, 800


    ratio = 1.
    combined, sample_weights, ds_size = CompileRawDataset(ratio=ratio, subcat='train')
    # combined, sample_weights, ds_size = CompileRawDataset(ratio=ratio, toggle=16, subcat='train')
    if dist.get_rank() == 0:
        print(f'{pt_name} dataset_size = ', ds_size)
        print('Total batch expected in one epoch = ', int(sum(ds_size)/(batch_size)))
    
    sampler = DistributedWeightedSampler(combined, weights=sample_weights, replacement=True, num_samples=batch_sum*batch_size)
    dataloader = DataLoader(combined, batch_size = batch_size, sampler=sampler, num_workers=3, pin_memory=True, prefetch_factor=1)

    # maskes = 3*np.ones(30)
    # maskes[27], maskes[28], maskes[21], maskes[22] = 1, 1, 1, 1
    # maskes[5], maskes[6], maskes[23], maskes[24] = 2, 2, 2, 2
    # maskes = maskes.astype(np.int32)

    scaler = torch.amp.GradScaler('cuda')

    if pt_name == 'Small':
        # Small
        embed_dim = 64
        VAE = PFFT_VAE(base_ch=embed_dim, num_heads=int(embed_dim//64), num_res=1, d_latent=16).to(local_rank)
        lr = 1e-4 * devices_count * batch_size / 256

    elif pt_name == 'Base':
        # Base
        embed_dim = 128
        VAE = PFFT_VAE(base_ch=embed_dim, num_heads=int(embed_dim//64), num_res=2, d_latent=16).to(local_rank)
        lr = 4.2e-5 * devices_count * batch_size / 256
    
    elif pt_name == 'Large':
        # Large
        embed_dim = 192
        VAE = PFFT_VAE(base_ch=embed_dim, num_heads=int(embed_dim//64), num_res=3, d_latent=16).to(local_rank)
        lr = 2.5e-5 * devices_count * batch_size / 256
    
    elif pt_name == 'XL':
        # Large
        embed_dim = 256
        VAE = PFFT_VAE(base_ch=embed_dim, num_heads=int(embed_dim//64), num_res=4, d_latent=16).to(local_rank)
        lr = 1e-4 * devices_count * batch_size / 256
    
    
    VAE = torch.compile(VAE, backend="inductor")
    VAE = DDP(VAE, device_ids=[local_rank], gradient_as_bucket_view=True, bucket_cap_mb=128, find_unused_parameters=False)
    param_size = sum(p.numel() for p in VAE.parameters() if p.requires_grad)
    
    
    # criterion = nn.MSELoss()
    # criterion_l1 = nn.L1Loss()
    optimizer = optim.AdamW(VAE.parameters(), lr = lr , betas= (0.9,0.995), eps=1e-6, weight_decay=1e-4)


    # Loading
    start_epoch = 0
    # num_epochs = 100
    num_epochs = 200
    total_steps = len(dataloader) * num_epochs
    
    if dist.get_rank() == 0:
        print('Param_size = ', param_size, 'Lr = {:.4f}'.format(lr))

    warmup_steps = int(0.1 * total_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    # warmup_steps = int(0.1 * total_steps)
    # scheduler = get_constant_schedule_with_warmup(
    #     optimizer,
    #     num_warmup_steps=warmup_steps
    # )

    checkpoint_path = f"{saving_path_prefix}sdvae16_{pt_name}_checkpoint_18.pth"
    if os.path.exists(checkpoint_path):
        map_location = f'cuda:{local_rank}'
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        # Load model
        VAE.load_state_dict(checkpoint['model_state_dict'])
        # ablate the optimizer and scheduler inheritence
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        losses = np.zeros((num_epochs, 2))
        losses[:len(checkpoint['loss'])] = checkpoint['loss']
        start_epoch = checkpoint['epoch'] + 1
        print(f"Rank {dist.get_rank()} loaded checkpoint '{checkpoint_path}' at epoch {start_epoch}")
    else:
        losses = np.zeros((num_epochs, 2))
        print(f"Rank {dist.get_rank()} starting training from scratch.")

    for epoch in range(start_epoch,num_epochs):
        sampler.set_epoch(epoch) # every epoch sample differently
        if dist.get_rank() == 0:
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}", leave=False)
        else:
            progress_bar = dataloader

        running_loss = 0.
        running_loss_vae = 0.
        datatype = torch.float
        for _, (data) in enumerate(progress_bar):
            b,c,h,w = data.shape
            data = data.to(datatype).cuda()

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                # loss_vae, loss_kl = VAE(data4, data3, data2, data1, data0)
                loss_vae, loss_kl = VAE(data)
            
            loss = loss_vae + 1e-3*loss_kl
            # new loss_vae contains ssim loss.
            running_loss += loss.item()
            running_loss_vae += loss_vae.item()

            optimizer.zero_grad()
            loss.backward()
            clip_grad(VAE.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()


            if dist.get_rank() == 0:
                progress_bar.set_postfix(loss=loss.item(), mse=loss_vae.item())


        if dist.get_rank() == 0:
            losses[epoch] = np.stack([running_loss/len(dataloader), running_loss_vae/len(dataloader)], axis=0)
            print(f"Epoch [{epoch + 1}/{num_epochs}], MSE: {running_loss_vae/len(dataloader):.6f}")
            if (epoch+1)%2 == 0:
                np.save(f'loss/vae_loss_{pt_name}_{(epoch+1)//10}.npy', losses)
                torch.save({
                            'model_state_dict': VAE.state_dict(), 
                            'optimizer_state_dict': optimizer.state_dict(),  
                            'scheduler_state_dict': scheduler.state_dict(),
                            'scaler_state_dict': scaler.state_dict(),
                            'epoch': epoch,
                            'loss': losses
                        }, f'{saving_path_prefix}sdvae16_{pt_name}_checkpoint_{(epoch+1)//10}.pth') # save every 10 epochs
      
