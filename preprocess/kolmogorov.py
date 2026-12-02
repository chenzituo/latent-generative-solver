"""
kolmogorov.py — c3p128 readers for the LGS corpus.

Merged from legacy/{kolmogorov}.py.
Each `read_X(...)` produces tensors mapped to the c3p128 channel layout used in
the paper; companion `static_X` / `video_X` / `raw_X` Dataset classes wrap the
reader for training and evaluation.
"""
import torch
import torch.nn as nn
import numpy as np
import h5py
import os
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import random
from pygpt_utils import rand_gen

# ======================================================================
# System: kolmogorov  (from legacy/pygpt_utils_kolmogorov.py)
# ======================================================================

# ------------------Original Code------------------ #
# Cond dataset
def read_kolmogorov(ratio = 1., subcat='train'):
    folder_path = f'./kolmogorov/nu_0p0045_2500_8f_uv_128.pt'
    source = torch.load(folder_path, weights_only=False) # 2500, 2, 8, 128, 128
    source = source.permute(0, 2, 1, 3, 4) # 2500, 8, 2, 128, 128
    v = torch.zeros(source.shape[0], 1)
    if subcat == 'train':
        count_st = 0
        count_en = 2000
    elif subcat == 'test':
        count_st = 2000
        count_en = 2500
    return source[count_st:count_en,...], v[count_st:count_en,...]

# static: 
class static_kolmogorov(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 2, 128, 128)
        # self.data = data # many*101 * 1 * 128 * 128
        self.mask = 2
        rand = torch.zeros(data.shape[0], 1, 128, 128).to(torch.float16)
        data = torch.cat([data, rand], dim=1) 
        self.data = data

    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 29
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

# video: 20/50 timesteps
class video_kolmogorov(Dataset):
    def __init__(self, data_unflattened, labels, time=8):
        data = data_unflattened.reshape(-1, 2, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.mask = 2
        rand = torch.zeros(data.shape[0], 1, 128, 128).to(torch.float16)
        data = torch.cat([data, rand], dim=1) 

        self.data = data

        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%time+4 < time)]
        # print(self.__len__())
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 30
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_kolmogorov(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 2, 128, 128)
        # self.data = data # many*101 * 1 * 128 * 128
        self.mask = 2
        rand = torch.zeros(data.shape[0], 1, 128, 128).to(torch.float16)
        data = torch.cat([data, rand], dim=1) 
        self.data = data

    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        return self.data[idx,...]

# end of file