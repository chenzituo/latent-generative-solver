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
from pygpt_network import LGS_A6_DPOT, L2RELoss, VRMSELoss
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
    # Cluster A
    # saving_path_prefix = 'models/'
    # data_path = "<DATA_ROOT>/"
    # Cluster B
    # saving_path_prefix = '<MODEL_ROOT>/'
    # data_path = "<DATA_ROOT>/"
    # Cluster C
    saving_path_prefix = '<MODEL_ROOT>/'
    data_path = "<DATA_ROOT>/"

    set_data_path(data_path)

    ##############################
    # vae_name = 'Small' # 
    # d_vae = 16
    # vae_dim = 64
    # vae_res = 1

    # vae_name = 'Base' # 
    # d_vae = 16
    # vae_dim = 128
    # vae_res = 2

    vae_name = 'Large' #
    d_vae = 16
    vae_dim = 192
    vae_res = 3

    # vae_name = 'XL' #
    # d_vae = 16
    # vae_dim = 256
    # vae_res = 4

    ##############################
    # pt_name = 'TTiny' # 6.6M + 190M
    # # 3000 * 192 epochs on all devices
    # batch_size, batch_sum = 32, 100 # 35G (end-to-end)
    # devices_count = 1

    # pt_name = 'Tiny' # 45M + 190M
    # # 1500 * 384 epochs on all devices
    # batch_size, batch_sum = 384, 750 # 19G
    # devices_count = 1

    # pt_name = 'Small' # 143M + 190M
    # # 3000 * 192 epochs on all devices
    # batch_size, batch_sum = 64, 2000 # 22G
    # devices_count = 1

    pt_name = 'Base' # 396M + 190M
    batch_size, batch_sum = 192, 2000 # ~120G (H200)
    devices_count = 1

    # pt_name = 'Medium' # 330M + 190M
    # # 3000 * 192 epochs on all devices
    # batch_size, batch_sum = 8, 750 # 
    # devices_count = 1

    # pt_name = 'Large' # 1.1B + 190M
    # # 3000 * 192 epochs on all devices
    # batch_size, batch_sum = 32, 9000 # 30G
    # devices_count = 1


    # pt_name = 'XL' # 2.5B + 190M
    # # 3000 * 192 epochs on all devices
    # batch_size, batch_sum = 8, 18000 # 
    # devices_count = 1 


    ratio = .1
    combined, sample_weights, ds_size = CompileDataset(ratio=ratio, subcat='train')
    # combined, sample_weights, ds_size = CompileTestDataset(ratio=ratio, toggle=10, subcat='train')
    if dist.get_rank() == 0:
        print(f'{pt_name} dataset_size = ', ds_size)
        print('Total batch expected in one epoch = ', int(sum(ds_size)/(batch_size)))
    
    sampler = DistributedWeightedSampler(combined, weights=sample_weights, replacement=True, num_samples=batch_sum*batch_size)
    dataloader = DataLoader(combined, batch_size = batch_size, sampler=sampler, num_workers=0, pin_memory=True)

    # maskes = 3*np.ones(30)
    # maskes[27], maskes[28], maskes[21], maskes[22] = 1, 1, 1, 1
    # maskes[5], maskes[6], maskes[23], maskes[24] = 2, 2, 2, 2
    # maskes = maskes.astype(np.int32)

    scaler = torch.amp.GradScaler('cuda')

    
    if pt_name == 'TTiny':
        embed_dim = 512
        PGPT = LGS_A6_DPOT(layers=4, embed_dim=embed_dim, in_channels=3, out_channels=3, img_size=128, patch_size=8, n_blocks=4, out_layer_dim=16, mlp_ratio=1.0, modes=32, normalize=False, act='gelu', time_agg='exp_mlp').to(local_rank)
        lr = 1e-4 / 256 * batch_size * devices_count
    elif pt_name == 'Tiny':
        embed_dim = 1024
        PGPT = LGS_A6_DPOT(layers=8, embed_dim=embed_dim, in_channels=3, out_channels=3, img_size=128, patch_size=8, n_blocks=4, out_layer_dim=32, mlp_ratio=1.0, modes=32, normalize=False, act='gelu', time_agg='exp_mlp').to(local_rank)
        lr = 1e-4 / 256 * batch_size * devices_count
    elif pt_name == 'Small':
        embed_dim = 1024
        PGPT = LGS_A6_DPOT(layers=16, embed_dim=embed_dim, in_channels=3, out_channels=3, img_size=128, patch_size=8, n_blocks=4, out_layer_dim=64, mlp_ratio=4.0, modes=64, normalize=False, act='gelu', time_agg='exp_mlp').to(local_rank)
        lr = 1e-4 / 256 * batch_size * devices_count
    elif pt_name == 'Base':
        embed_dim = 1280
        PGPT = LGS_A6_DPOT(layers=26, embed_dim=embed_dim, in_channels=3, out_channels=3, img_size=128, patch_size=8, n_blocks=4, out_layer_dim=64, mlp_ratio=4.0, modes=64, normalize=False, act='gelu', time_agg='exp_mlp').to(local_rank)
        lr = 1e-4 / 256 * batch_size * devices_count
    elif pt_name == 'Medium':
        embed_dim = 3072
        PGPT = LGS_A6_DPOT(layers=20, embed_dim=embed_dim, in_channels=3, out_channels=3, img_size=128, patch_size=8, n_blocks=4, out_layer_dim=64, mlp_ratio=1.0, modes=32, normalize=False, act='gelu', time_agg='exp_mlp').to(local_rank)
        lr = 1e-4 / 256 * batch_size * devices_count
    elif pt_name == 'Large':
        embed_dim = 3584
        PGPT = LGS_A6_DPOT(layers=24, embed_dim=embed_dim, in_channels=3, out_channels=3, img_size=128, patch_size=8, n_blocks=4, out_layer_dim=96, mlp_ratio=1.0, modes=32, normalize=False, act='gelu', time_agg='exp_mlp').to(local_rank)
        lr = 1e-4 / 256 * batch_size * devices_count
    elif pt_name == 'XL':
        embed_dim = 4096
        PGPT = LGS_A6_DPOT(layers=32, embed_dim=embed_dim, in_channels=3, out_channels=3, img_size=128, patch_size=8, n_blocks=4, out_layer_dim=128, mlp_ratio=1.0, modes=32, normalize=False, act='gelu', time_agg='exp_mlp').to(local_rank)
        lr = 1e-4 / 256 * batch_size * devices_count
    # PGPT = torch.compile(PGPT, backend="inductor")
    # PGPT = DDP(PGPT, device_ids=[local_rank], gradient_as_bucket_view=True, bucket_cap_mb=128, find_unused_parameters=False)
    
    
    criterion = nn.MSELoss()
    benchmark_criterion = L2RELoss()
    well_criterion = VRMSELoss()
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
    checkpoint_path = f"{saving_path_prefix}baseline_{pt_name}_DPOT_checkpoint_0.pth"
    if os.path.exists(checkpoint_path):
        map_location = f'cuda:{local_rank}'
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        # Load model
        new_state_dict = OrderedDict()
        state_dict = checkpoint['model_state_dict']
        for k, v in state_dict.items():
            # name = k[7:] if k.startswith("module.") else k  # Remove `module.`
            if k.startswith("module._orig_mod."):
                name = k[len("module._orig_mod."):]
            elif k.startswith("module."):
                name = k[len("module."):]
            else:
                name = k
            new_state_dict[name] = v
        PGPT.load_state_dict(new_state_dict, strict=False)
        # PGPT.load_state_dict(checkpoint['model_state_dict'])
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
        # running_loss_vae = 0.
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
                np.save(f'loss/loss_sit_{pt_name}_DPOT_{(epoch+1)//10}.npy', losses)
                torch.save({
                            'model_state_dict': PGPT.state_dict(), 
                            'optimizer_state_dict': optimizer.state_dict(),  
                            'scheduler_state_dict': scheduler.state_dict(),
                            'scaler_state_dict': scaler.state_dict(),
                            'epoch': epoch,
                            'loss': losses
                        }, f'{saving_path_prefix}baseline_{pt_name}_DPOT_checkpoint_{(epoch+1)//10}.pth') # save every 10 epochs
      
