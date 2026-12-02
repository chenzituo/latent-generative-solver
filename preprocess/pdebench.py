"""
pdebench.py — c3p128 readers for the LGS corpus.

Merged from legacy/{pdebench_cns,pdebench_swe,pdebench_dr}.py.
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
# System: pdebench_cns  (from legacy/pygpt_utils_pdebench_cns.py)
# ======================================================================

# Cond dataset
def read_pdebench_cns(ratio=1., subcat='train'):
    folder_path = f'{file_path}pdebench/CNS'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    if ratio!=1.:
        ratio = 0.05
    storage_shape, indicator_shape = (7*10000, 21, 3, 128, 128), (7*10000,2)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)

    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/density'].shape[0]
            selected_indices = np.random.choice(length, size=int(length*ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            density = torch.from_numpy(h5_file[f'{subcat}/density'][selected_indices,...])*0.5
            vx, vy = torch.from_numpy(h5_file[f'{subcat}/Vx'][selected_indices,...])*0.5, torch.from_numpy(h5_file[f'{subcat}/Vy'][selected_indices,...])*0.5
            # density, vx, vy = density[:length,...], vx[:length,...], vy[:length,...]
            # 8000, 21, 128,128
            M, eta = torch.from_numpy(h5_file[f'{subcat}/M'][selected_indices]), torch.from_numpy(h5_file[f'{subcat}/Eta'][selected_indices])
            # M, eta = M[:length,...], eta[:length,...]
            # 8000
            storage[count:count+len(density),...] = torch.stack([density,vx,vy], dim=2)
            indicator[count:count+len(density),...] = torch.stack([M, eta], dim=1)

            count += len(density)
    return storage[:count,...], indicator[:count,...]

# static: 
class static_pdebench_cns(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*81 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.

    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 25
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0
# video: 200 timesteps
class video_pdebench_cns(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.

        self.interval = 1
        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%21+self.interval*4 < 21)]
        # print(self.__len__())
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 26
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0
class raw_pdebench_cns(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*81 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.

    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        return self.data[idx,...]
# end of file
# ======================================================================
# System: pdebench_swe  (from legacy/pygpt_utils_pdebench_swe.py)
# ======================================================================

# Cond dataset
def read_pdebench_swe(ratio = 0.1, subcat='train'):
    folder_path = f'{file_path}pdebench/SWE'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]

    if subcat=='train':
        num=800
    else:
        num=100
    stopping = int(num*ratio)
    selected_indices = np.random.choice(num, size=stopping, replace=False)
    selected_indices = np.sort(selected_indices)
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            height = torch.from_numpy(h5_file[f'{subcat}/height'][selected_indices,...]) -1 
            # print(height.shape)

    return height

# static: 
class static_pdebench_swe(Dataset):
    def __init__(self, data_unflattened):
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
        marker = 21
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

# video: 200 timesteps
class video_pdebench_swe(Dataset):
    def __init__(self, data_unflattened):
        data = data_unflattened.reshape(-1, 1, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.mask = 1
        rand = torch.zeros(data.shape[0], 2, 128, 128).to(torch.float16)
        data = torch.cat([data, rand], dim=1)
        self.data = data

        self.interval = 1
        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%101+self.interval*4 < 101)]
        # print(self.__len__())
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 22
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_pdebench_swe(Dataset):
    def __init__(self, data_unflattened):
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
# ======================================================================
# System: pdebench_dr  (from legacy/pygpt_utils_pdebench_dr.py)
# ======================================================================

# Cond dataset
def read_pdebench_dr(ratio=0.1, subcat='train'):
    folder_path = f'{file_path}pdebench/DR'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]

    if subcat=='train':
        num=800
    else:
        num=100
    stopping = int(num*ratio)
    selected_indices = np.random.choice(num, size=stopping, replace=False)
    selected_indices = np.sort(selected_indices)
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            source = torch.from_numpy(h5_file[f'{subcat}/height'][selected_indices,...])*10

    return source
# static: 
class static_pdebench_dr(Dataset):
    def __init__(self, data_unflattened):
        data = data_unflattened.reshape(-1, 2, 128, 128)
        # self.data = data # many*81 * 3 * 128 * 128
        self.mask = 2
        rand = torch.zeros(data.shape[0], 1, 128, 128).to(torch.float16)
        data = torch.cat([data, rand], dim=1) 

        self.data = data
        # self.valid_idx = [idx for idx in range(self.__len__()) if (idx>30)]
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 23
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

# video: 200 timesteps
class video_pdebench_dr(Dataset):
    def __init__(self, data_unflattened):
        data = data_unflattened.reshape(-1, 2, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128

        self.mask = 2
        rand = torch.zeros(data.shape[0], 1, 128, 128).to(torch.float16)
        data = torch.cat([data, rand], dim=1) 

        self.data = data

        self.interval = 1
        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%101+self.interval*4 < 101)]
        # print(self.__len__())
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 24
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_pdebench_dr(Dataset):
    def __init__(self, data_unflattened):
        data = data_unflattened.reshape(-1, 2, 128, 128)
        # self.data = data # many*81 * 3 * 128 * 128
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