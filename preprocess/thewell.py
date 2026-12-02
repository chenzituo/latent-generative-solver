"""
thewell.py — c3p128 readers for the LGS corpus.

Merged from legacy/{well_grayscott,well_activematter,well_planetswe,well_rayleighbenard,well_shearflow,well_turrad,well_viscoelastic}.py.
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
# System: well_grayscott  (from legacy/pygpt_utils_well_grayscott.py)
# ======================================================================

# Cond dataset
def read_well_grayscott(ratio=0.1, subcat='train'): # here stop indicat the sample we are going to take from 6 *160 out of 160.
    folder_path = f'{file_path}well/gray_scott'

    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]

    storage_shape, indicator_shape = (10*160, 100, 2, 128, 128), (10*160, 2)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)
    # stopping = int(ratio*160)

    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            if subcat == 'train':
                selected_indices = np.random.choice(160, size=int(160*ratio), replace=False)
            else:
                selected_indices = np.random.choice(20, size=int(20*ratio), replace=False)
                
            selected_indices = np.sort(selected_indices)
            f, k = torch.from_numpy(h5_file[f'{subcat}/F'][selected_indices,...]), torch.from_numpy(h5_file[f'{subcat}/k'][selected_indices,...])
            A, B = torch.from_numpy(h5_file[f'{subcat}/A'][selected_indices,...]), torch.from_numpy(h5_file[f'{subcat}/B'][selected_indices,...])

            storage[count:count+len(A),...] = torch.stack((A,B), dim=2)
            indicator[count:count+len(f),...] = torch.stack((f,k), dim=1)

            count += len(A)

    return storage[:count,...], indicator[:count,...] # 960, 100, 2, 128, 128; 960, 2

# static: 
class static_well_grayscott(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 2, 128, 128)
        # rand = torch.rand(data.shape[0]) * 2 - 1
        # rand = rand.view(-1, 1, 1, 1).expand(-1, 1, 128, 128).to(torch.float16)
        self.mask = 2
        rand = torch.zeros(data.shape[0], 1, 128, 128).to(torch.float16)
        data = torch.cat([data, rand], dim=1) 
        # self.data = data # many*100 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.

    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 5
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

# video: 56 timesteps for 2D-NS dataset (every 1 step still).
class video_well_grayscott(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 2, 128, 128)
        # rand = torch.rand(data.shape[0]) * 2 - 1
        # rand = rand.view(-1, 1, 1, 1).expand(-1, 1, 128, 128).to(torch.float16)
        self.mask = 2
        rand = torch.zeros(data.shape[0], 1, 128, 128).to(torch.float16)
        data = torch.cat([data, rand], dim=1) 
        # self.data = data # many*56 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.

        self.interval = 1
        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%100+self.interval*4 < 100)]
        # print(self.__len__())
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 6
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_well_grayscott(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 2, 128, 128)
        # rand = torch.rand(data.shape[0]) * 2 - 1
        # rand = rand.view(-1, 1, 1, 1).expand(-1, 1, 128, 128).to(torch.float16)
        self.mask = 2
        rand = torch.zeros(data.shape[0], 1, 128, 128).to(torch.float16)
        data = torch.cat([data, rand], dim=1) 
        # self.data = data # many*100 * 3 * 128 * 128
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
# System: well_activematter  (from legacy/pygpt_utils_well_activematter.py)
# ======================================================================

# Cond dataset

def read_well_activematter(ratio=0.1, subcat='train'): # we stop here/ but dont stop reading because this dataset is too small
    folder_path = f'{file_path}well/active_matter'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]

    storage_shape, indicator_shape = (50*5, 81, 3, 128, 128), (50*5, 3)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)

    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)

            L, alpha, zeta = torch.from_numpy(h5_file[f'{subcat}/L'][:]), torch.from_numpy(h5_file[f'{subcat}/alpha'][:]), torch.from_numpy(h5_file[f'{subcat}/zeta'][:])
            conc, vel = torch.from_numpy(h5_file[f'{subcat}/concentration'][:]), torch.from_numpy(h5_file[f'{subcat}/velocity'][:])

            storage[count:count+len(conc),...] = torch.cat([conc.unsqueeze(-1),vel], dim=4).permute(0,1,4,2,3)
            indicator[count:count+len(L),...] = torch.stack((L, alpha, zeta), dim=1)

            count += len(conc)
    
    return storage[:count,...], indicator[:count,...]
    # selected_indices = np.random.choice(count, size=int(count*ratio), replace=False)
    # return storage[selected_indices,...], indicator[selected_indices,...] # 175, 81, 3, 128, 128; 175, 3

# static: 
class static_well_activematter(Dataset):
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
        marker = 7
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

# video: 81 timesteps
class video_well_activematter(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.

        self.interval = 1
        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%81+self.interval*4 < 81)]
        # print(self.__len__())
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 8
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_well_activematter(Dataset):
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
# System: well_planetswe  (from legacy/pygpt_utils_well_planetswe.py)
# ======================================================================

# Cond dataset
def read_well_planetswe(ratio=0.1, subcat='train'): # dataset length is 96
    # test use full.
    folder_path = f'{file_path}well/planetswe'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]

    storage_shape = (50*5, 1008, 3, 128, 128)
    count = 0
    storage = torch.empty(storage_shape, dtype=torch.float16)
    # stopping = int(96*ratio)

    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)

            height, vel = torch.from_numpy(h5_file[f'{subcat}/height'][:])/500, torch.from_numpy(h5_file[f'{subcat}/velocity'][:])/50
            # scale to -1,1

            storage[count:count+len(height),...] = torch.cat([height.unsqueeze(-1), vel], dim=4).permute(0,1,4,2,3)

            count += len(height)

        # if (i+1)== stopping:
        #     break
    
    # return storage
    selected_indices = np.random.choice(count, size=int(count*ratio), replace=False)
    return storage[selected_indices,...] # 96, 1008, 3, 128, 128;

# static: 
class static_well_planetswe(Dataset):
    def __init__(self, data_unflattened):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*81 * 3 * 128 * 128
        self.data = data
        # self.labels = labels # now it is buo_y value, later can change.


    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 9
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0
        
# video: 81 timesteps
class video_well_planetswe(Dataset):
    def __init__(self, data_unflattened):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.data = data
        # self.labels = labels # now it is buo_y value, later can change.

        self.interval = 1
        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%1008+self.interval*4 < 1008)]
        # print(self.__len__())
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 10
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_well_planetswe(Dataset):
    def __init__(self, data_unflattened):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*81 * 3 * 128 * 128
        self.data = data
        # self.labels = labels # now it is buo_y value, later can change.


    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        return self.data[idx,...]
# end of file
# ======================================================================
# System: well_rayleighbenard  (from legacy/pygpt_utils_well_rayleighbenard.py)
# ======================================================================

# Cond dataset
def read_well_rayleighbenard(ratio=0.1, subcat='train'):
    folder_path = f'{file_path}well/rayleigh_benard'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]

    storage_shape, indicator_shape = (50*50, 200, 3, 128, 128), (50*50, 2)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)
    # stopping = int(35*ratio)

    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/buoyancy'].shape[0]
            # print(length)
            selected_indices = np.random.choice(length, size=min(int(length*ratio)+1,length), replace=False)
            selected_indices = np.sort(selected_indices)

            pr, ray = torch.from_numpy(h5_file[f'{subcat}/Prandtl'][selected_indices,...]), torch.from_numpy(h5_file[f'{subcat}/Rayleigh'][selected_indices,...])
            buo, vel = torch.from_numpy(h5_file[f'{subcat}/buoyancy'][selected_indices,...]), torch.from_numpy(h5_file[f'{subcat}/velocity'][selected_indices,...])

            storage[count:count+len(buo),...] = torch.cat([buo.unsqueeze(-1),vel], dim=4).permute(0,1,4,2,3)
            indicator[count:count+len(buo),...] = torch.stack((pr,ray), dim=1)

            count += len(buo)
        # if (i+1) == stopping:
        #     break
    return storage[:count,...], indicator[:count,...]
    # selected_indices = np.random.choice(count, size=int(count*ratio), replace=False)
    # return storage[selected_indices,...], indicator[selected_indices,...] # 1400, 200, 3, 128, 128; 1200, 2

# static: 
class static_well_rayleighbenard(Dataset):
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
        marker = 11
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

# video: 200 timesteps
class video_well_rayleighbenard(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.

        self.interval = 1
        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%200+self.interval*4 < 200)]
        # print(self.__len__())
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 12
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_well_rayleighbenard(Dataset):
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
# System: well_shearflow  (from legacy/pygpt_utils_well_shearflow.py)
# ======================================================================

# Cond dataset
def read_well_shearflow(ratio=0.1, subcat='train'):
    folder_path = f'{file_path}well/shear_flow'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]

    storage_shape, indicator_shape = (40*40, 200, 3, 128, 128), (40*40, 2)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)
    # stopping = int(ratio*28)

    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/tracer'].shape[0]
            selected_indices = np.random.choice(length, size=min(int(length*ratio)+1,length), replace=False)
            selected_indices = np.sort(selected_indices)

            re, sc = torch.from_numpy(h5_file[f'{subcat}/Reynolds'][selected_indices,...]), torch.from_numpy(h5_file[f'{subcat}/Schmidt'][selected_indices,...])
            tracer, vel = torch.from_numpy(h5_file[f'{subcat}/tracer'][selected_indices,...]), torch.from_numpy(h5_file[f'{subcat}/velocity'][selected_indices,...])

            storage[count:count+len(tracer),...] = torch.cat([tracer.unsqueeze(-1),vel], dim=4).permute(0,1,4,2,3)
            indicator[count:count+len(tracer),...] = torch.stack((re,sc), dim=1)

            count += len(tracer)
        # if (i+1) == stopping:
        #     break
    return storage[:count,...], indicator[:count,...]
    # selected_indices = np.random.choice(count, size=int(count*ratio), replace=False)
    # return storage[selected_indices,...], indicator[selected_indices,...] # 1400, 200, 3, 128, 128; 1200, 2

# static: 
class static_well_shearflow(Dataset):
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
        marker = 13
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

# video: 200 timesteps
class video_well_shearflow(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.

        self.interval = 1
        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%200+self.interval*4 < 200)]
        # print(self.__len__())
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        
        marker = 14
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_well_shearflow(Dataset):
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
# System: well_turrad  (from legacy/pygpt_utils_well_turrad.py)
# ======================================================================

# Cond dataset
def read_well_turrad(ratio=0.1, subcat='train'):
    folder_path = f'{file_path}well/tur_rad_2D'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]

    storage_shape, indicator_shape = (10*10, 101, 3, 128, 128), (10*10, 1)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)

    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)

            tcool = torch.from_numpy(h5_file[f'{subcat}/tcool'][:])
            rho, vel = torch.from_numpy(h5_file[f'{subcat}/density'][:])/100-1, torch.from_numpy(h5_file[f'{subcat}/velocity'][:])

            storage[count:count+len(rho),...] = torch.cat([rho.unsqueeze(-1),vel], dim=4).permute(0,1,4,2,3)
            indicator[count:count+len(rho),...] = tcool.unsqueeze(-1)

            count += len(rho)
    return storage[:count,...], indicator[:count,...]
    # selected_indices = np.random.choice(count, size=int(count*ratio), replace=False)
    # return storage[selected_indices,...], indicator[selected_indices,...] # 1400, 101, 3, 128, 128; 101, 1

# static: 
class static_well_turrad(Dataset):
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
        marker = 15
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0
# video: 200 timesteps
class video_well_turrad(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128
        self.data = data
        self.labels = labels # now it is buo_y value, later can change.

        self.interval = 1
        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%101+self.interval*4 < 101)]
        # print(self.__len__())
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 16
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_well_turrad(Dataset):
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
# System: well_viscoelastic  (from legacy/pygpt_utils_well_viscoelastic.py)
# ======================================================================

# Cond dataset
def read_well_viscoelastic(ratio=0.1, subcat='train'):
    folder_path = f'{file_path}well/viscoelastic'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]

    storage_shape, indicator_shape = (400, 20, 3, 128, 128), (400, 1)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)

    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)

            time = torch.from_numpy(h5_file[f'{subcat}/time'][:])
            czz, vel = torch.from_numpy(h5_file[f'{subcat}/c_zz'][:]), torch.from_numpy(h5_file[f'{subcat}/velocity'][:])
            # vel[:,:,:,:,1] = vel[:,:,:,:,1] * 10
            
            storage[count:count+len(czz),...] = torch.cat([czz.unsqueeze(-1),vel], dim=4).permute(0,1,4,2,3)
           
            indicator[count:count+len(czz),...] = time.unsqueeze(-1)

            count += len(czz)
    return storage[:count,...], indicator[:count,...]  
    # selected_indices = np.random.choice(count, size=int(count*ratio), replace=False)
    # return storage[selected_indices,...], indicator[selected_indices,...] # 400, 20, 3, 128, 128; 400, 1

# static: 
class static_well_viscoelastic(Dataset):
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
        marker = 17
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

# video: 200 timesteps
class video_well_viscoelastic(Dataset):
    def __init__(self, data_unflattened, labels):
        data = data_unflattened.reshape(-1, 3, 128, 128)
        # self.data = data # many*56 * 3 * 128 * 128

        self.data = data
        self.labels = labels # now it is buo_y value, later can change.

        self.interval = 1
        self.valid_idx = [idx for idx in range(self.__len__()) if (idx%20+self.interval*4 < 20)]
        # print(self.__len__())
    def __len__(self):
        # cases + frames + channels + height + width
        shapes = self.data.shape
        return shapes[0]
    def __getitem__(self, idx):
        marker = 18
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], marker, k3, k2, k1, k0, t3, t2, t1, t0

class raw_well_viscoelastic(Dataset):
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