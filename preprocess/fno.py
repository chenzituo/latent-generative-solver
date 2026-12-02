"""
fno.py — c3p128 readers for the LGS corpus.

Merged from legacy/{fnov}.py.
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

# file_path = '<DATA_ROOT>/'
file_path = '<DATA_ROOT>/'

# ======================================================================
# System: fnov  (from legacy/pygpt_utils_fnov.py)
# ======================================================================

# ------------------Original Code------------------ #
# Cond dataset
def read_fnov(mode='3', ratio = 1., subcat='train'):
    folder_path = f'{file_path}fnov/v{mode}'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    if ratio==1. or mode=='5':
        ratio= 1.
    elif mode=='4':
        ratio = 0.05
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r', swmr=True) as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/v'].shape[0]
            selected_indices = np.random.choice(length, size=int(length*ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            source = torch.from_numpy(h5_file[f'{subcat}/u'][selected_indices,...]) * 0.5 # scale for gradient
            v = torch.from_numpy(h5_file[f'{subcat}/v'][selected_indices])
    return source, v

# static: 
class static_fnov(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 1, 128, 128)
        # self.data = data # many*101 * 1 * 128 * 128
        self.mask = 1
        rand = torch.zeros(data.shape[0], 2, 128, 128).to(torch.float16)
        data = torch.cat([data, rand], dim=1)
        self.data = data

    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 27
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

# video
class video_fnov(Dataset):
    def __init__(self, data_unflattened, labels, time=20):
        data = data_unflattened.reshape(-1, 1, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.mask = 1
        rand = torch.zeros(data.shape[0], 2, 128, 128).to(torch.float16)
        data = torch.cat([data, rand], dim=1) 

        self.data = data

        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%time+4 < time)]
        # print(self.__len__())
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 28
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_fnov(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 1, 128, 128)
        # self.data = data # many*101 * 1 * 128 * 128
        self.mask = 1
        rand = torch.zeros(data.shape[0], 2, 128, 128).to(torch.float16)
        data = torch.cat([data, rand], dim=1)
        self.data = data

    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        return self.data[idx,...]
# end of file