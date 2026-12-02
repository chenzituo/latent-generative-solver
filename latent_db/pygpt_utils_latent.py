"""
Consolidated latent-data utilities: read functions + dataset factories for all datasets.
"""
import os
import numpy as np
import h5py
import torch
try:
    from .pygpt_utils import LatentStaticDataset, LatentVideoDataset, LatentRawDataset
    from . import latent_io
except ImportError:
    from pygpt_utils import LatentStaticDataset, LatentVideoDataset, LatentRawDataset
    import latent_io

# file_path is controlled via latent_io.set_latent_path()

# ═══════════════════════════════════════════════════════════════════
#  FNOV  (marker 27/28)
# ═══════════════════════════════════════════════════════════════════

def read_fnov(mode='3', ratio=1.0, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_fnov{latent_io.latent_suffix}/v{mode}"
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    if ratio == 1.0 or mode == '5':
        ratio = 1.0
    elif mode == '4':
        ratio = 0.05
    storage_list = []
    indicator_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r', swmr=True) as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(length * ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
            if f'{subcat}/v' in h5_file:
                indicator_list.append(torch.from_numpy(h5_file[f'{subcat}/v'][selected_indices, ...]).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    indicator = torch.cat(indicator_list, dim=0) if indicator_list else None
    return storage, indicator

def static_fnov(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=27)

def video_fnov(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=28, time=time, interval=interval)

def raw_fnov(data, labels):
    return LatentRawDataset(data, labels=labels)

# ═══════════════════════════════════════════════════════════════════
#  PDEArena NS  (Cond marker 1/2, Uncond marker 3/4)
# ═══════════════════════════════════════════════════════════════════

def read_pdearena_smoke(ratio=0.1, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_pdearena{latent_io.latent_suffix}/NS-Cond-half"
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'NavierStokes2D_{subcat}_')]
    storage_list = []
    indicator_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(ratio * length), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
            if f'{subcat}/buo_y' in h5_file:
                indicator_list.append(torch.from_numpy(h5_file[f'{subcat}/buo_y'][selected_indices, ...]).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    indicator = torch.cat(indicator_list, dim=0) if indicator_list else None
    return storage, indicator

def read_pdearena_smoke_uncond(ratio=0.1, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_pdearena{latent_io.latent_suffix}/NS-Uncond-half"
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'NavierStokes2D_{subcat}_')]
    storage_list = []
    indicator_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(ratio * length), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
            if f'{subcat}/buo_y' in h5_file:
                indicator_list.append(torch.from_numpy(h5_file[f'{subcat}/buo_y'][selected_indices, ...]).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    indicator = torch.cat(indicator_list, dim=0) if indicator_list else None
    return storage, indicator

def static_pdearena_smoke(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=1)

def video_pdearena_smoke(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=2, time=time, interval=interval)

def raw_pdearena_smoke(data, labels):
    return LatentRawDataset(data, labels=labels)

def static_pdearena_smoke_uncond(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=3)

def video_pdearena_smoke_uncond(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=4, time=time, interval=interval)

def raw_pdearena_smoke_uncond(data, labels):
    return LatentRawDataset(data, labels=labels)

# ═══════════════════════════════════════════════════════════════════
#  PDEArena SWE  (marker 19/20)
# ═══════════════════════════════════════════════════════════════════

def read_pdearena_swe(ratio=0.1, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_pdearena{latent_io.latent_suffix}/SWE-half"
    if ratio != 1.0:
        ratio = 0.05
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    storage_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(length * ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    return storage

def static_pdearena_swe(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=19)

def video_pdearena_swe(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=20, time=time, interval=interval)

def raw_pdearena_swe(data, labels):
    return LatentRawDataset(data, labels=labels)

# ═══════════════════════════════════════════════════════════════════
#  PDEBench CNS  (marker 25/26)
# ═══════════════════════════════════════════════════════════════════

def read_pdebench_cns(ratio=0.1, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_pdebench{latent_io.latent_suffix}/CNS"
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    storage_list = []
    indicator_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(length * ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
            keys = ['M', 'Eta']
            if all(f'{subcat}/{k}' in h5_file for k in keys):
                labels = [torch.from_numpy(h5_file[f'{subcat}/{k}'][selected_indices, ...]) for k in keys]
                indicator_list.append(torch.stack(labels, dim=1).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    indicator = torch.cat(indicator_list, dim=0) if indicator_list else None
    return storage, indicator

def static_pdebench_cns(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=25)

def video_pdebench_cns(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=26, time=time, interval=interval)

def raw_pdebench_cns(data, labels):
    return LatentRawDataset(data, labels=labels)

# ═══════════════════════════════════════════════════════════════════
#  PDEBench SWE  (marker 21/22)
# ═══════════════════════════════════════════════════════════════════

def read_pdebench_swe(ratio=0.1, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_pdebench{latent_io.latent_suffix}/SWE"
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    storage_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(length * ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    return storage

def static_pdebench_swe(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=21)

def video_pdebench_swe(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=22, time=time, interval=interval)

def raw_pdebench_swe(data, labels):
    return LatentRawDataset(data, labels=labels)

# ═══════════════════════════════════════════════════════════════════
#  PDEBench DR  (marker 23/24)
# ═══════════════════════════════════════════════════════════════════

def read_pdebench_dr(ratio=0.1, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_pdebench{latent_io.latent_suffix}/DR"
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    storage_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(length * ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    return storage

def static_pdebench_dr(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=23)

def video_pdebench_dr(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=24, time=time, interval=interval)

def raw_pdebench_dr(data, labels):
    return LatentRawDataset(data, labels=labels)

# ═══════════════════════════════════════════════════════════════════
#  Well Gray-Scott  (marker 5/6)
# ═══════════════════════════════════════════════════════════════════

def read_well_grayscott(ratio=0.1, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_well{latent_io.latent_suffix}/gray_scott"
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    storage_list = []
    indicator_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(length * ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
            keys = ['F', 'k']
            if all(f'{subcat}/{k}' in h5_file for k in keys):
                labels = [torch.from_numpy(h5_file[f'{subcat}/{k}'][selected_indices, ...]) for k in keys]
                indicator_list.append(torch.stack(labels, dim=1).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    indicator = torch.cat(indicator_list, dim=0) if indicator_list else None
    return storage, indicator

def static_well_grayscott(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=5)

def video_well_grayscott(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=6, time=time, interval=interval)

def raw_well_grayscott(data, labels):
    return LatentRawDataset(data, labels=labels)

# ═══════════════════════════════════════════════════════════════════
#  Well Active Matter  (marker 7/8)
# ═══════════════════════════════════════════════════════════════════

def read_well_activematter(ratio=0.1, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_well{latent_io.latent_suffix}/active_matter"
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    storage_list = []
    indicator_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(length * ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
            keys = ['L', 'alpha', 'zeta']
            if all(f'{subcat}/{k}' in h5_file for k in keys):
                labels = [torch.from_numpy(h5_file[f'{subcat}/{k}'][selected_indices, ...]) for k in keys]
                indicator_list.append(torch.stack(labels, dim=1).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    indicator = torch.cat(indicator_list, dim=0) if indicator_list else None
    return storage, indicator

def static_well_activematter(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=7)

def video_well_activematter(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=8, time=time, interval=interval)

def raw_well_activematter(data, labels):
    return LatentRawDataset(data, labels=labels)

# ═══════════════════════════════════════════════════════════════════
#  Well Planet SWE  (marker 9/10)
# ═══════════════════════════════════════════════════════════════════

def read_well_planetswe(ratio=0.1, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_well{latent_io.latent_suffix}/planetswe"
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    storage_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(length * ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    return storage

def static_well_planetswe(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=9)

def video_well_planetswe(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=10, time=time, interval=interval)

def raw_well_planetswe(data, labels):
    return LatentRawDataset(data, labels=labels)

# ═══════════════════════════════════════════════════════════════════
#  Well Rayleigh-Benard  (marker 11/12)
# ═══════════════════════════════════════════════════════════════════

def read_well_rayleighbenard(ratio=0.1, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_well{latent_io.latent_suffix}/rayleigh_benard"
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    storage_list = []
    indicator_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(length * ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
            keys = ['Prandtl', 'Rayleigh']
            if all(f'{subcat}/{k}' in h5_file for k in keys):
                labels = [torch.from_numpy(h5_file[f'{subcat}/{k}'][selected_indices, ...]) for k in keys]
                indicator_list.append(torch.stack(labels, dim=1).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    indicator = torch.cat(indicator_list, dim=0) if indicator_list else None
    return storage, indicator

def static_well_rayleighbenard(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=11)

def video_well_rayleighbenard(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=12, time=time, interval=interval)

def raw_well_rayleighbenard(data, labels):
    return LatentRawDataset(data, labels=labels)

# ═══════════════════════════════════════════════════════════════════
#  Well Shear Flow  (marker 13/14)
# ═══════════════════════════════════════════════════════════════════

def read_well_shearflow(ratio=0.1, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_well{latent_io.latent_suffix}/shear_flow"
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    storage_list = []
    indicator_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(length * ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
            keys = ['Reynolds', 'Schmidt']
            if all(f'{subcat}/{k}' in h5_file for k in keys):
                labels = [torch.from_numpy(h5_file[f'{subcat}/{k}'][selected_indices, ...]) for k in keys]
                indicator_list.append(torch.stack(labels, dim=1).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    indicator = torch.cat(indicator_list, dim=0) if indicator_list else None
    return storage, indicator

def static_well_shearflow(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=13)

def video_well_shearflow(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=14, time=time, interval=interval)

def raw_well_shearflow(data, labels):
    return LatentRawDataset(data, labels=labels)

# ═══════════════════════════════════════════════════════════════════
#  Well Turbulent Radiative  (marker 15/16)
# ═══════════════════════════════════════════════════════════════════

def read_well_turrad(ratio=0.1, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_well{latent_io.latent_suffix}/tur_rad_2D"
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    storage_list = []
    indicator_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(length * ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
            if f'{subcat}/tcool' in h5_file:
                indicator_list.append(torch.from_numpy(h5_file[f'{subcat}/tcool'][selected_indices, ...]).unsqueeze(-1).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    indicator = torch.cat(indicator_list, dim=0) if indicator_list else None
    return storage, indicator

def static_well_turrad(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=15)

def video_well_turrad(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=16, time=time, interval=interval)

def raw_well_turrad(data, labels):
    return LatentRawDataset(data, labels=labels)

# ═══════════════════════════════════════════════════════════════════
#  Well Viscoelastic  (marker 17/18)
# ═══════════════════════════════════════════════════════════════════

def read_well_viscoelastic(ratio=0.1, subcat='train'):
    folder_path = f"{latent_io.file_path}latent_well{latent_io.latent_suffix}/viscoelastic"
    file_keys = [entry.name for entry in os.scandir(folder_path) if entry.is_file() and entry.name.startswith(f'{subcat}_')]
    storage_list = []
    indicator_list = []
    for i, file_key in enumerate(file_keys):
        h5_path = folder_path + '/' + file_key
        with h5py.File(h5_path, 'r') as h5_file:
            print(f'Keys{i}:', file_key)
            length = h5_file[f'{subcat}/latent'].shape[0]
            selected_indices = np.random.choice(length, size=int(length * ratio), replace=False)
            selected_indices = np.sort(selected_indices)
            storage_list.append(torch.from_numpy(h5_file[f'{subcat}/latent'][selected_indices, ...]).to(torch.float16))
            if f'{subcat}/time' in h5_file:
                indicator_list.append(torch.from_numpy(h5_file[f'{subcat}/time'][selected_indices, ...]).unsqueeze(-1).to(torch.float16))
    storage = torch.cat(storage_list, dim=0) if storage_list else torch.empty(0)
    indicator = torch.cat(indicator_list, dim=0) if indicator_list else None
    return storage, indicator

def static_well_viscoelastic(data, labels):
    return LatentStaticDataset(data, labels=labels, marker=17)

def video_well_viscoelastic(data, labels, time=None, interval=1):
    return LatentVideoDataset(data, labels=labels, marker=18, time=time, interval=interval)

def raw_well_viscoelastic(data, labels):
    return LatentRawDataset(data, labels=labels)
