"""
pdearena.py — c3p128 readers for the LGS corpus.

Merged from legacy/{pdearena_ns,pdearena_swe}.py.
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
# System: pdearena_ns  (from legacy/pygpt_utils_pdearena_ns.py)
# ======================================================================

# Cond dataset
def read_pdearena_smoke(ratio=0.1, subcat='train'): 
    folder_path = f'{file_path}pdearena/NS-Cond-half'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'NavierStokes2D_{subcat}_')]

    # store data at storage; store labels at indicator
    storage_shape, indicator_shape = (100*32, 56, 3, 128, 128), (100*32, 1)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)
    # stopping = int(72*ratio)
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        try:
            with h5py.File(h5_path, 'r') as h5_file:
                print(f'Keys{i}:', file_key)
                dataset = {}
                # keys = ['buo_y','dt','dx','dy','t','u','vx','vy','x','y']
                keys = ['u','vx','vy','buo_y']
                length = h5_file[f'{subcat}/u'].shape[0]
                selected_indices = np.random.choice(length, size=int(ratio*length), replace=False)
                selected_indices = np.sort(selected_indices)
                for j,k in enumerate(keys):
                    dataset[k] = torch.from_numpy(h5_file[f'{subcat}/{k}'][selected_indices,...]).to(torch.float16)
                # data = dataset[:]
                # 32 * 56 * 128 * 128
                data_temp = torch.stack((dataset['u'], dataset['vx'], dataset['vy']), dim=2) # 32 * 56 * 3 * 128 * 128
                label_temp = dataset['buo_y'].unsqueeze(-1) # 32 * 1
            
            storage[count:count+int(ratio*length),...], indicator[count:count+int(ratio*length),...] = data_temp, label_temp
            count += int(ratio*length)

        except OSError as e:
            print(f'Error opening file: {e}')
        
    return storage[:count,...], indicator[:count,...] # many*32 * 56 * 3 * 128 * 128, many*32 * 1
    # selected_indices = np.random.choice(count, size=int(count*ratio), replace=False)
    # return storage[selected_indices,...], indicator[selected_indices,...] # many*32 * 56 * 3 * 128 * 128, many*32 * 1 

# static: 
class static_pdearena_smoke(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.
        
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        
        marker = 1
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

# video: 56 timesteps for 2D-NS dataset (every 1 step still).
class video_pdearena_smoke(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.

        self.interval = 1
        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%56+self.interval*4 < 56)]
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):

        marker = 2
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_pdearena_smoke(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.
        
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        
        return self.data[idx,...]



# Uncond dataset
def read_pdearena_smoke_uncond(ratio=0.1, subcat='train'): 
    folder_path = f'{file_path}pdearena/NS-Uncond-half'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'NavierStokes2D_{subcat}_')]
    if subcat=='train':
        parse = 100
    elif subcat=='test':
        parse = 25

    # store data at storage; store labels at indicator
    storage_shape, indicator_shape = (60*parse, 14, 3, 128, 128), (60*parse, 1)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)
    # stopping = int(48*ratio)
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        try:
            with h5py.File(h5_path, 'r') as h5_file:
                print(f'Keys{i}:', file_key)
                dataset = {}
                # keys = ['buo_y','dt','dx','dy','t','u','vx','vy','x','y']
                keys = ['u','vx','vy','buo_y']
                length = h5_file[f'{subcat}/u'].shape[0]
                selected_indices = np.random.choice(length, size=int(ratio*length), replace=False)
                selected_indices = np.sort(selected_indices)
                for j,k in enumerate(keys):
                    dataset[k] = torch.from_numpy(h5_file[f'{subcat}/{k}'][selected_indices,...]).to(torch.float16)
                # data = dataset[:]
                # 100 * 14 * 128 * 128
                data_temp = torch.stack((dataset['u'], dataset['vx'], dataset['vy']), dim=2) # 100 * 14 * 3 * 128 * 128
                label_temp = dataset['buo_y'].unsqueeze(-1) # 100 * 1
            
            storage[count:count+int(ratio*length),...], indicator[count:count+int(ratio*length),...] = data_temp, label_temp
            count += int(ratio*length)

        except OSError as e:
            print(f'Error opening file: {e}')
        
        # if (i+1)== stopping:
        #     break
    return storage[:count,...], indicator[:count,...] # many*100 * 14 * 3 * 128 * 128, many*100 * 1
    # selected_indices = np.random.choice(count, size=int(count*ratio), replace=False)
    # return storage[selected_indices,...], indicator[selected_indices,...] # many*100 * 14 * 3 * 128 * 128, many*100 * 1

# static: 
class static_pdearena_smoke_uncond(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.

    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 3
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

# video: 14 timesteps for 2D-NS dataset (every 4 step: in 56 set).
class video_pdearena_smoke_uncond(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*14 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.

        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%14+4 < 14)]
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 4
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_pdearena_smoke_uncond(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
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
# System: pdearena_swe  (from legacy/pygpt_utils_pdearena_swe.py)
# ======================================================================

# Cond dataset
def read_pdearena_swe(ratio=0.1, subcat='train'):
    folder_path = f'{file_path}pdearena/SWE-half'
    if ratio!=1.:
        ratio = 0.05
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    storage_shape = (60*100, 88, 3, 128, 128)
    count = 0
    storage = torch.empty(storage_shape, dtype=torch.float16)
    # stopping = int(56*ratio)
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/puv'].shape[0]
            selected_indices = np.random.choice(length, size=int(length*ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            puv = torch.from_numpy(h5_file[f'{subcat}/puv'][selected_indices,...])
            storage[count:count+len(puv),...] = puv
            count += len(puv)
        # if (i+1) == stopping:
        #     break
    return storage[:count,...]
    # selected_indices = np.random.choice(count, size=int(count*ratio), replace=False)
    # return storage[selected_indices,...]

# static: 
class static_pdearena_swe(Dataset):
    def __init__(self, data_unflattened):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        self.data = data
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 19
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

# video: 200 timesteps
class video_pdearena_swe(Dataset):
    def __init__(self, data_unflattened):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.data = data
        self.interval = 1
        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%88+self.interval*4 < 88)]
        # print(self.__len__())
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 20
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_pdearena_swe(Dataset):
    def __init__(self, data_unflattened):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        self.data = data
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        return self.data[idx,...]
# end of file