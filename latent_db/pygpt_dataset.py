import math
import os
import torch
from torch.utils.data import DataLoader, ConcatDataset, Sampler, Subset
import torch.distributed as dist

try:
    from .pygpt_utils_latent import (
        read_fnov, static_fnov, video_fnov, raw_fnov,
        read_pdearena_smoke, read_pdearena_smoke_uncond,
        static_pdearena_smoke, static_pdearena_smoke_uncond,
        video_pdearena_smoke, video_pdearena_smoke_uncond,
        raw_pdearena_smoke, raw_pdearena_smoke_uncond,
        read_pdearena_swe, static_pdearena_swe, video_pdearena_swe, raw_pdearena_swe,
        read_pdebench_cns, static_pdebench_cns, video_pdebench_cns, raw_pdebench_cns,
        read_pdebench_swe, static_pdebench_swe, video_pdebench_swe, raw_pdebench_swe,
        read_pdebench_dr, static_pdebench_dr, video_pdebench_dr, raw_pdebench_dr,
        read_well_grayscott, static_well_grayscott, video_well_grayscott, raw_well_grayscott,
        read_well_activematter, static_well_activematter, video_well_activematter, raw_well_activematter,
        read_well_planetswe, static_well_planetswe, video_well_planetswe, raw_well_planetswe,
        read_well_rayleighbenard, static_well_rayleighbenard, video_well_rayleighbenard, raw_well_rayleighbenard,
        read_well_shearflow, static_well_shearflow, video_well_shearflow, raw_well_shearflow,
        read_well_turrad, static_well_turrad, video_well_turrad, raw_well_turrad,
        read_well_viscoelastic, static_well_viscoelastic, video_well_viscoelastic, raw_well_viscoelastic,
    )
    from .latent_io import set_latent_path, set_latent_suffix
except ImportError:  # pragma: no cover
    from pygpt_utils_latent import (
        read_fnov, static_fnov, video_fnov, raw_fnov,
        read_pdearena_smoke, read_pdearena_smoke_uncond,
        static_pdearena_smoke, static_pdearena_smoke_uncond,
        video_pdearena_smoke, video_pdearena_smoke_uncond,
        raw_pdearena_smoke, raw_pdearena_smoke_uncond,
        read_pdearena_swe, static_pdearena_swe, video_pdearena_swe, raw_pdearena_swe,
        read_pdebench_cns, static_pdebench_cns, video_pdebench_cns, raw_pdebench_cns,
        read_pdebench_swe, static_pdebench_swe, video_pdebench_swe, raw_pdebench_swe,
        read_pdebench_dr, static_pdebench_dr, video_pdebench_dr, raw_pdebench_dr,
        read_well_grayscott, static_well_grayscott, video_well_grayscott, raw_well_grayscott,
        read_well_activematter, static_well_activematter, video_well_activematter, raw_well_activematter,
        read_well_planetswe, static_well_planetswe, video_well_planetswe, raw_well_planetswe,
        read_well_rayleighbenard, static_well_rayleighbenard, video_well_rayleighbenard, raw_well_rayleighbenard,
        read_well_shearflow, static_well_shearflow, video_well_shearflow, raw_well_shearflow,
        read_well_turrad, static_well_turrad, video_well_turrad, raw_well_turrad,
        read_well_viscoelastic, static_well_viscoelastic, video_well_viscoelastic, raw_well_viscoelastic,
    )
    from latent_io import set_latent_path, set_latent_suffix

def set_data_path(data_path):
    data_path = data_path if data_path.endswith('/') else data_path + '/'
    set_latent_path(data_path)

class DistributedWeightedSampler(Sampler):
    def __init__(self, dataset, weights, num_replicas=None, rank=None, replacement=True, num_samples=None):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Distributed package is not available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Distributed package is not available")
            rank = dist.get_rank()
        self.dataset = dataset
        self.weights = torch.DoubleTensor(weights)
        self.num_replicas = num_replicas
        self.rank = rank
        self.replacement = replacement
        dataset_size = len(self.dataset)
        if num_samples is None:
            self.num_samples = int(math.ceil(dataset_size * 1.0 / self.num_replicas))
        else:
            self.num_samples = num_samples
        self.total_size = self.num_samples * self.num_replicas
        self.epoch = 0
    def set_epoch(self, epoch):
        self.epoch = epoch
    def __iter__(self):
        torch.manual_seed(self.epoch)
        indices = torch.multinomial(self.weights, self.total_size, self.replacement).tolist()
        indices = indices[self.rank:self.total_size:self.num_replicas]
        return iter(indices)
    def __len__(self):
        return self.num_samples

def CompileDataset(ratio=1.0, subcat='train'):
    storage, indicator = read_fnov(mode='3', ratio=ratio, subcat=subcat)
    video_temp = video_fnov(storage, indicator, time=50)
    video_fnov3 = Subset(video_temp, video_temp.valid_idx)
    storage, indicator = read_fnov(mode='4', ratio=ratio, subcat=subcat)
    video_temp = video_fnov(storage, indicator, time=50)
    video_fnov4 = Subset(video_temp, video_temp.valid_idx)
    storage, indicator = read_fnov(mode='5', ratio=ratio, subcat=subcat)
    video_temp = video_fnov(storage, indicator, time=20)
    video_fnov5 = Subset(video_temp, video_temp.valid_idx)

    storage, indicator = read_pdearena_smoke(ratio=ratio, subcat=subcat)
    video_temp = video_pdearena_smoke(storage, indicator)
    video_smoke_cond = Subset(video_temp, video_temp.valid_idx)
    storage, indicator = read_pdearena_smoke_uncond(ratio=ratio, subcat=subcat)
    video_temp = video_pdearena_smoke_uncond(storage, indicator)
    video_smoke_uncond = Subset(video_temp, video_temp.valid_idx)

    storage = read_pdearena_swe(ratio=ratio, subcat=subcat)
    video_temp = video_pdearena_swe(storage, None)
    video_swe_pdearena = Subset(video_temp, video_temp.valid_idx)

    storage, indicator = read_pdebench_cns(ratio=ratio, subcat=subcat)
    video_temp = video_pdebench_cns(storage, indicator)
    video_cns = Subset(video_temp, video_temp.valid_idx)

    storage = read_pdebench_swe(ratio=ratio, subcat=subcat)
    video_temp = video_pdebench_swe(storage, None)
    video_swe_pdebench = Subset(video_temp, video_temp.valid_idx)

    storage, indicator = read_well_grayscott(ratio=ratio, subcat=subcat)
    video_temp = video_well_grayscott(storage, indicator)
    video_gs = Subset(video_temp, video_temp.valid_idx)

    storage, indicator = read_well_activematter(ratio=ratio, subcat=subcat)
    video_temp = video_well_activematter(storage, indicator)
    video_am = Subset(video_temp, video_temp.valid_idx)

    storage = read_well_planetswe(ratio=ratio, subcat=subcat)
    video_temp = video_well_planetswe(storage, None)
    video_ps = Subset(video_temp, video_temp.valid_idx)

    storage, indicator = read_well_rayleighbenard(ratio=ratio, subcat=subcat)
    video_temp = video_well_rayleighbenard(storage, indicator)
    video_rb = Subset(video_temp, video_temp.valid_idx)

    storage, indicator = read_well_shearflow(ratio=ratio, subcat=subcat)
    video_temp = video_well_shearflow(storage, indicator)
    video_sf = Subset(video_temp, video_temp.valid_idx)

    storage, indicator = read_well_turrad(ratio=ratio, subcat=subcat)
    video_temp = video_well_turrad(storage, indicator)
    video_tr = Subset(video_temp, video_temp.valid_idx)

    storage, indicator = read_well_viscoelastic(ratio=ratio, subcat=subcat)
    video_temp = video_well_viscoelastic(storage, indicator)
    video_ve = Subset(video_temp, video_temp.valid_idx)

    dataset_list = [
        video_fnov3, video_fnov4, video_fnov5,
        video_smoke_cond, video_smoke_uncond,
        video_swe_pdearena, video_cns, video_swe_pdebench,
        video_gs, video_am, video_ps, video_rb,
        video_sf, video_tr, video_ve
    ]

    ds_size = [len(d) for d in dataset_list]
    dataset_indicators = []
    weights_per_dataset = {}
    for i in range(len(dataset_list)):
        dataset_indicators += [i] * ds_size[i]
        weights_per_dataset[i] = 1.0 / ds_size[i]
    sample_weights = [weights_per_dataset[idx] for idx in dataset_indicators]
    combined = ConcatDataset(dataset_list)
    return combined, sample_weights, ds_size

def CompileTestDataset(ratio=1.0, subcat='test', toggle=0):
    if toggle == 0:
        storage, indicator = read_fnov(mode='3', ratio=ratio, subcat=subcat)
        video_temp = video_fnov(storage, indicator, time=50)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 1:
        storage, indicator = read_fnov(mode='4', ratio=ratio, subcat=subcat)
        video_temp = video_fnov(storage, indicator, time=50)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 2:
        storage, indicator = read_fnov(mode='5', ratio=ratio, subcat=subcat)
        video_temp = video_fnov(storage, indicator, time=20)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 3:
        storage, indicator = read_pdearena_smoke(ratio=ratio, subcat=subcat)
        video_temp = video_pdearena_smoke(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 4:
        storage, indicator = read_pdearena_smoke_uncond(ratio=ratio, subcat=subcat)
        video_temp = video_pdearena_smoke_uncond(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 5:
        storage = read_pdearena_swe(ratio=ratio, subcat=subcat)
        video_temp = video_pdearena_swe(storage, None)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 6:
        storage, indicator = read_pdebench_cns(ratio=ratio, subcat=subcat)
        video_temp = video_pdebench_cns(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 7:
        storage = read_pdebench_swe(ratio=ratio, subcat=subcat)
        video_temp = video_pdebench_swe(storage, None)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 8:
        storage = read_pdebench_dr(ratio=ratio, subcat=subcat)
        video_temp = video_pdebench_dr(storage, None)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 9:
        storage, indicator = read_well_grayscott(ratio=ratio, subcat=subcat)
        video_temp = video_well_grayscott(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 10:
        storage, indicator = read_well_activematter(ratio=ratio, subcat=subcat)
        video_temp = video_well_activematter(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 11:
        storage = read_well_planetswe(ratio=ratio, subcat=subcat)
        video_temp = video_well_planetswe(storage, None)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 12:
        storage, indicator = read_well_rayleighbenard(ratio=ratio, subcat=subcat)
        video_temp = video_well_rayleighbenard(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 13:
        storage, indicator = read_well_shearflow(ratio=ratio, subcat=subcat)
        video_temp = video_well_shearflow(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 14:
        storage, indicator = read_well_turrad(ratio=ratio, subcat=subcat)
        video_temp = video_well_turrad(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 15:
        storage, indicator = read_well_viscoelastic(ratio=ratio, subcat=subcat)
        video_temp = video_well_viscoelastic(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)
    dataset_list = [video]
    ds_size = [len(d) for d in dataset_list]
    dataset_indicators = []
    weights_per_dataset = {}
    for i in range(len(dataset_list)):
        dataset_indicators += [i] * ds_size[i]
        weights_per_dataset[i] = 1.0 / ds_size[i]
    sample_weights = [weights_per_dataset[idx] for idx in dataset_indicators]
    combined = dataset_list[0]
    return combined, sample_weights, ds_size
