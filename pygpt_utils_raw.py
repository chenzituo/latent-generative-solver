"""
Consolidated raw-data utilities: read functions + dataset factories for all datasets.
"""
import os
import random
import numpy as np
import h5py
import torch
from pygpt_utils import get_data_path, StaticDataset, VideoDataset, VideoStrideDataset, RawDataset


# ═══════════════════════════════════════════════════════════════════
#  FNOV  (channels=1, spatial=128, marker 27/28)
# ═══════════════════════════════════════════════════════════════════
# Cond dataset
def read_fnov(mode='3', ratio = 1., subcat='train'):
    folder_path = f'{get_data_path()}fnov/v{mode}'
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

# channels=1, zero-padded to 3, marker 27/28
def static_fnov(data, labels):
    return StaticDataset(data, labels=labels, channels=1, marker=27)

def video_fnov(data, labels, time=20):
    return VideoDataset(data, labels=labels, channels=1, marker=28, time=time)

def raw_fnov(data, labels):
    return RawDataset(data, labels=labels, channels=1)


# ═══════════════════════════════════════════════════════════════════
#  PDEArena NS  (Cond + Uncond)  (channels=3, marker 1/2/3/4)
# ═══════════════════════════════════════════════════════════════════
# Cond dataset
def read_pdearena_smoke(ratio=0.1, subcat='train'):
    folder_path = f'{get_data_path()}pdearena/NS-Cond-half'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'NavierStokes2D_{subcat}_')]

    # store data at storage; store labels at indicator
    storage_shape, indicator_shape = (100*32, 56, 3, 128, 128), (100*32, 1)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        try:
            with h5py.File(h5_path, 'r') as h5_file:
                print(f'Keys{i}:', file_key)
                dataset = {}
                keys = ['u','vx','vy','buo_y']
                length = h5_file[f'{subcat}/u'].shape[0]
                selected_indices = np.random.choice(length, size=int(ratio*length), replace=False)
                selected_indices = np.sort(selected_indices)
                for j,k in enumerate(keys):
                    dataset[k] = torch.from_numpy(h5_file[f'{subcat}/{k}'][selected_indices,...]).to(torch.float16)
                # 32 * 56 * 128 * 128
                data_temp = torch.stack((dataset['u'], dataset['vx'], dataset['vy']), dim=2) # 32 * 56 * 3 * 128 * 128
                label_temp = dataset['buo_y'].unsqueeze(-1) # 32 * 1

            storage[count:count+int(ratio*length),...], indicator[count:count+int(ratio*length),...] = data_temp, label_temp
            count += int(ratio*length)

        except OSError as e:
            print(f'Error opening file: {e}')

    return storage[:count,...], indicator[:count,...] # many*32 * 56 * 3 * 128 * 128, many*32 * 1

# Uncond dataset
def _pdearena_uncond_trajectories_per_file(subcat):
    if subcat == 'train':
        return 100
    if subcat in ('valid', 'test'):
        return 25
    raise ValueError(f'unknown PDEArena split: {subcat}')


def read_pdearena_smoke_uncond(ratio=0.1, subcat='train'):
    folder_path = f'{get_data_path()}pdearena/NS-Uncond-half'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'NavierStokes2D_{subcat}_')]
    parse = _pdearena_uncond_trajectories_per_file(subcat)

    # store data at storage; store labels at indicator
    storage_shape, indicator_shape = (60*parse, 14, 3, 128, 128), (60*parse, 1)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        try:
            with h5py.File(h5_path, 'r') as h5_file:
                print(f'Keys{i}:', file_key)
                dataset = {}
                keys = ['u','vx','vy','buo_y']
                length = h5_file[f'{subcat}/u'].shape[0]
                selected_indices = np.random.choice(length, size=int(ratio*length), replace=False)
                selected_indices = np.sort(selected_indices)
                for j,k in enumerate(keys):
                    dataset[k] = torch.from_numpy(h5_file[f'{subcat}/{k}'][selected_indices,...]).to(torch.float16)
                # 100 * 14 * 128 * 128
                data_temp = torch.stack((dataset['u'], dataset['vx'], dataset['vy']), dim=2) # 100 * 14 * 3 * 128 * 128
                label_temp = dataset['buo_y'].unsqueeze(-1) # 100 * 1

            storage[count:count+int(ratio*length),...], indicator[count:count+int(ratio*length),...] = data_temp, label_temp
            count += int(ratio*length)

        except OSError as e:
            print(f'Error opening file: {e}')

    return storage[:count,...], indicator[:count,...] # many*100 * 14 * 3 * 128 * 128, many*100 * 1

# channels=3, no padding
# Cond: marker 1/2, time=56
def static_pdearena_smoke(data, labels):
    return StaticDataset(data, labels=labels, channels=3, marker=1)

def video_pdearena_smoke(data, labels):
    return VideoDataset(data, labels=labels, channels=3, marker=2, time=56)

def raw_pdearena_smoke(data, labels):
    return RawDataset(data, labels=labels, channels=3)

# Uncond: marker 3/4, time=14
def static_pdearena_smoke_uncond(data, labels):
    return StaticDataset(data, labels=labels, channels=3, marker=3)

def video_pdearena_smoke_uncond(data, labels):
    return VideoDataset(data, labels=labels, channels=3, marker=4, time=14)

def raw_pdearena_smoke_uncond(data, labels):
    return RawDataset(data, labels=labels, channels=3)


# ═══════════════════════════════════════════════════════════════════
#  PDEArena SWE  (channels=3, marker 19/20, time=88)
# ═══════════════════════════════════════════════════════════════════
# Cond dataset
def read_pdearena_swe(ratio=0.1, subcat='train'):
    folder_path = f'{get_data_path()}pdearena/SWE-half'
    if ratio!=1.:
        ratio = 0.05
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    storage_shape = (60*100, 88, 3, 128, 128)
    count = 0
    storage = torch.empty(storage_shape, dtype=torch.float16)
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
    return storage[:count,...]

# channels=3, no padding, marker 19/20, time=88
def static_pdearena_swe(data):
    return StaticDataset(data, channels=3, marker=19)

def video_pdearena_swe(data):
    return VideoDataset(data, channels=3, marker=20, time=88)

def raw_pdearena_swe(data):
    return RawDataset(data, channels=3)


# ═══════════════════════════════════════════════════════════════════
#  PDEBench CNS  (channels=3, marker 25/26, time=21)
#  includes _high and _low variants
# ═══════════════════════════════════════════════════════════════════
# Cond dataset
def read_pdebench_cns(ratio=1., subcat='train'):
    folder_path = f'{get_data_path()}pdebench/CNS'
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
            # 8000, 21, 128,128
            M, eta = torch.from_numpy(h5_file[f'{subcat}/M'][selected_indices]), torch.from_numpy(h5_file[f'{subcat}/Eta'][selected_indices])
            # 8000
            storage[count:count+len(density),...] = torch.stack([density,vx,vy], dim=2)
            indicator[count:count+len(density),...] = torch.stack([M, eta], dim=1)

            count += len(density)
    return storage[:count,...], indicator[:count,...]


def read_pdebench_cns_high(ratio=1., subcat='train'):
    """Read only high-Mach (M~1.0) samples from PDEBench CNS."""
    storage, indicator = read_pdebench_cns(ratio=ratio, subcat=subcat)
    mask = (indicator[:, 0] - 1.0).abs() < 0.1
    return storage[mask], indicator[mask]


def read_pdebench_cns_low(ratio=1., subcat='train'):
    """Read only low-Mach (M~0.1) samples from PDEBench CNS."""
    storage, indicator = read_pdebench_cns(ratio=ratio, subcat=subcat)
    mask = (indicator[:, 0] - 0.1).abs() < 0.05
    return storage[mask], indicator[mask]


# channels=3, no padding, marker 25/26, time=21
def static_pdebench_cns(data, labels):
    return StaticDataset(data, labels=labels, channels=3, marker=25)

def video_pdebench_cns(data, labels):
    return VideoDataset(data, labels=labels, channels=3, marker=26, time=21)

def raw_pdebench_cns(data, labels):
    return RawDataset(data, labels=labels, channels=3)


# ═══════════════════════════════════════════════════════════════════
#  PDEBench SWE  (channels=1, marker 21/22, time=101)
# ═══════════════════════════════════════════════════════════════════
# Cond dataset
def read_pdebench_swe(ratio = 0.1, subcat='train'):
    folder_path = f'{get_data_path()}pdebench/SWE'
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

    return height

# channels=1, zero-padded to 3, marker 21/22, time=101
def static_pdebench_swe(data):
    return StaticDataset(data, channels=1, marker=21)

def video_pdebench_swe(data):
    return VideoDataset(data, channels=1, marker=22, time=101)

def raw_pdebench_swe(data):
    return RawDataset(data, channels=1)


# ═══════════════════════════════════════════════════════════════════
#  PDEBench DR  (channels=2, marker 23/24, time=101)
# ═══════════════════════════════════════════════════════════════════
# Cond dataset
def read_pdebench_dr(ratio=0.1, subcat='train'):
    folder_path = f'{get_data_path()}pdebench/DR'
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

# channels=2, zero-padded to 3, marker 23/24, time=101
def static_pdebench_dr(data):
    return StaticDataset(data, channels=2, marker=23)

def video_pdebench_dr(data):
    return VideoDataset(data, channels=2, marker=24, time=101)

def raw_pdebench_dr(data):
    return RawDataset(data, channels=2)


# ═══════════════════════════════════════════════════════════════════
#  Well Gray-Scott  (channels=2, marker 5/6, time=100)
# ═══════════════════════════════════════════════════════════════════
# Cond dataset
def read_well_grayscott(ratio=0.1, subcat='train'): # here stop indicat the sample we are going to take from 6 *160 out of 160.
    folder_path = f'{get_data_path()}well/gray_scott'

    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]

    storage_shape, indicator_shape = (10*160, 100, 2, 128, 128), (10*160, 2)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)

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

# channels=2, zero-padded to 3, marker 5/6, time=100
def static_well_grayscott(data, labels):
    return StaticDataset(data, labels=labels, channels=2, marker=5)

def video_well_grayscott(data, labels):
    return VideoDataset(data, labels=labels, channels=2, marker=6, time=100)

def raw_well_grayscott(data, labels):
    return RawDataset(data, labels=labels, channels=2)


# ═══════════════════════════════════════════════════════════════════
#  Well Active Matter  (channels=3, marker 7/8, time=81)
# ═══════════════════════════════════════════════════════════════════
# Cond dataset
def read_well_activematter(ratio=0.1, subcat='train'): # we stop here/ but dont stop reading because this dataset is too small
    folder_path = f'{get_data_path()}well/active_matter'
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

# channels=3, no padding, marker 7/8, time=81
def static_well_activematter(data, labels):
    return StaticDataset(data, labels=labels, channels=3, marker=7)

def video_well_activematter(data, labels):
    return VideoDataset(data, labels=labels, channels=3, marker=8, time=81)

def raw_well_activematter(data, labels):
    return RawDataset(data, labels=labels, channels=3)


# ═══════════════════════════════════════════════════════════════════
#  Well Planet SWE  (channels=3, marker 9/10, time=1008)
# ═══════════════════════════════════════════════════════════════════
# Cond dataset
def read_well_planetswe(ratio=0.1, subcat='train'): # dataset length is 96
    # test use full.
    folder_path = f'{get_data_path()}well/planetswe'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]

    storage_shape = (50*5, 1008, 3, 128, 128)
    count = 0
    storage = torch.empty(storage_shape, dtype=torch.float16)

    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)

            height, vel = torch.from_numpy(h5_file[f'{subcat}/height'][:])/500, torch.from_numpy(h5_file[f'{subcat}/velocity'][:])/50
            # scale to -1,1

            storage[count:count+len(height),...] = torch.cat([height.unsqueeze(-1), vel], dim=4).permute(0,1,4,2,3)

            count += len(height)

    selected_indices = np.random.choice(count, size=int(count*ratio), replace=False)
    return storage[selected_indices,...] # 96, 1008, 3, 128, 128;

# channels=3, no padding, marker 9/10, time=1008
def static_well_planetswe(data):
    return StaticDataset(data, channels=3, marker=9)

def video_well_planetswe(data):
    return VideoDataset(data, channels=3, marker=10, time=1008)

def raw_well_planetswe(data):
    return RawDataset(data, channels=3)


# ═══════════════════════════════════════════════════════════════════
#  Well Rayleigh-Benard  (channels=3, marker 11/12, time=200)
# ═══════════════════════════════════════════════════════════════════
# Cond dataset
def read_well_rayleighbenard(ratio=0.1, subcat='train'):
    folder_path = f'{get_data_path()}well/rayleigh_benard'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]

    storage_shape, indicator_shape = (50*50, 200, 3, 128, 128), (50*50, 2)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)

    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/buoyancy'].shape[0]
            selected_indices = np.random.choice(length, size=min(int(length*ratio)+1,length), replace=False)
            selected_indices = np.sort(selected_indices)

            pr, ray = torch.from_numpy(h5_file[f'{subcat}/Prandtl'][selected_indices,...]), torch.from_numpy(h5_file[f'{subcat}/Rayleigh'][selected_indices,...])
            buo, vel = torch.from_numpy(h5_file[f'{subcat}/buoyancy'][selected_indices,...]), torch.from_numpy(h5_file[f'{subcat}/velocity'][selected_indices,...])

            storage[count:count+len(buo),...] = torch.cat([buo.unsqueeze(-1),vel], dim=4).permute(0,1,4,2,3)
            indicator[count:count+len(buo),...] = torch.stack((pr,ray), dim=1)

            count += len(buo)
    return storage[:count,...], indicator[:count,...]

# channels=3, no padding, marker 11/12, time=200
def static_well_rayleighbenard(data, labels):
    return StaticDataset(data, labels=labels, channels=3, marker=11)

def video_well_rayleighbenard(data, labels):
    return VideoDataset(data, labels=labels, channels=3, marker=12, time=200)

def raw_well_rayleighbenard(data, labels):
    return RawDataset(data, labels=labels, channels=3)


# ═══════════════════════════════════════════════════════════════════
#  Well Shear Flow  (channels=3, marker 13/14, time=200)
# ═══════════════════════════════════════════════════════════════════
# Cond dataset
def read_well_shearflow(ratio=0.1, subcat='train'):
    folder_path = f'{get_data_path()}well/shear_flow'
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]

    storage_shape, indicator_shape = (40*40, 200, 3, 128, 128), (40*40, 2)
    count = 0
    storage, indicator = torch.empty(storage_shape, dtype=torch.float16), torch.empty(indicator_shape, dtype=torch.float16)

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
    return storage[:count,...], indicator[:count,...]

# channels=3, no padding, marker 13/14, time=200
def static_well_shearflow(data, labels):
    return StaticDataset(data, labels=labels, channels=3, marker=13)

def video_well_shearflow(data, labels):
    return VideoDataset(data, labels=labels, channels=3, marker=14, time=200)

def raw_well_shearflow(data, labels):
    return RawDataset(data, labels=labels, channels=3)


# ═══════════════════════════════════════════════════════════════════
#  Well Turbulent Radiative  (channels=3, marker 15/16, time=101)
# ═══════════════════════════════════════════════════════════════════
# Cond dataset
def read_well_turrad(ratio=0.1, subcat='train'):
    folder_path = f'{get_data_path()}well/tur_rad_2D'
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

# channels=3, no padding, marker 15/16, time=101
def static_well_turrad(data, labels):
    return StaticDataset(data, labels=labels, channels=3, marker=15)

def video_well_turrad(data, labels):
    return VideoDataset(data, labels=labels, channels=3, marker=16, time=101)

def raw_well_turrad(data, labels):
    return RawDataset(data, labels=labels, channels=3)


# ═══════════════════════════════════════════════════════════════════
#  Well Viscoelastic  (channels=3, marker 17/18, time=20)
# ═══════════════════════════════════════════════════════════════════
# Cond dataset
def read_well_viscoelastic(ratio=0.1, subcat='train'):
    folder_path = f'{get_data_path()}well/viscoelastic'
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

            storage[count:count+len(czz),...] = torch.cat([czz.unsqueeze(-1),vel], dim=4).permute(0,1,4,2,3)

            indicator[count:count+len(czz),...] = time.unsqueeze(-1)

            count += len(czz)
    return storage[:count,...], indicator[:count,...]

# channels=3, no padding, marker 17/18, time=20
def static_well_viscoelastic(data, labels):
    return StaticDataset(data, labels=labels, channels=3, marker=17)

def video_well_viscoelastic(data, labels):
    return VideoDataset(data, labels=labels, channels=3, marker=18, time=20)

def raw_well_viscoelastic(data, labels):
    return RawDataset(data, labels=labels, channels=3)


# ═══════════════════════════════════════════════════════════════════
#  Kolmogorov  (channels=3, 256x256, marker 12/13, time=320)
#  includes _resolve_folder helper
# ═══════════════════════════════════════════════════════════════════
def _resolve_folder(folder_path):
    if os.path.isabs(folder_path):
        return folder_path
    base = get_data_path()
    candidate = os.path.join(base, folder_path)
    if os.path.isdir(candidate):
        return candidate
    # Fallback for legacy location
    fallback = os.path.join(base, "kolmogorov_datagen", "kolmogorov")
    if os.path.isdir(fallback):
        return fallback
    return candidate


def read_kolmogorov(ratio=1.0, subcat="train", folder="datagen/kolmogorov"):
    folder_path = _resolve_folder(folder)
    files = [f for f in os.listdir(folder_path) if f.endswith(".h5")]
    files.sort()
    if len(files) == 0:
        raise FileNotFoundError(f"No .h5 files found in {folder_path}")

    if ratio < 1.0:
        count = max(1, int(len(files) * ratio))
        files = sorted(random.sample(files, count))

    storage = []
    for i, name in enumerate(files):
        h5_path = os.path.join(folder_path, name)
        with h5py.File(h5_path, "r") as h5_file:
            print(f"Keys{i}:", name)
            data = torch.from_numpy(h5_file["data"][...])
            storage.append(data)

    storage = torch.stack(storage, dim=0)  # [N, 320, 3, 256, 256]
    return storage


# channels=3, no padding, 256x256 spatial, marker 12/13, time=320
def static_kolmogorov(data):
    return StaticDataset(data, channels=3, marker=12, spatial=256)

def video_kolmogorov(data):
    return VideoDataset(data, channels=3, marker=13, time=320, spatial=256)

def video_kolmogorov_stride(data, time=320, stride=5):
    return VideoStrideDataset(data, channels=3, marker=13, time=time, stride=stride, spatial=256)

def raw_kolmogorov(data):
    return RawDataset(data, channels=3, spatial=256)
