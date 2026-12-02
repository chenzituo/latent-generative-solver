import math
import os
import torch
from torch.utils.data import DataLoader, ConcatDataset, Sampler, Subset
import torch.distributed as dist
import torch.nn.functional as F

import pygpt_utils as _utils_base

from pygpt_utils_raw import (
    read_fnov, static_fnov, video_fnov, raw_fnov,
    read_pdearena_smoke, read_pdearena_smoke_uncond,
    static_pdearena_smoke, static_pdearena_smoke_uncond,
    video_pdearena_smoke, video_pdearena_smoke_uncond,
    raw_pdearena_smoke, raw_pdearena_smoke_uncond,
    read_pdearena_swe, static_pdearena_swe, video_pdearena_swe, raw_pdearena_swe,
    read_pdebench_cns, read_pdebench_cns_high, read_pdebench_cns_low,
    static_pdebench_cns, video_pdebench_cns, raw_pdebench_cns,
    read_pdebench_swe, static_pdebench_swe, video_pdebench_swe, raw_pdebench_swe,
    read_pdebench_dr, static_pdebench_dr, video_pdebench_dr, raw_pdebench_dr,
    read_well_grayscott, static_well_grayscott, video_well_grayscott, raw_well_grayscott,
    read_well_activematter, static_well_activematter, video_well_activematter, raw_well_activematter,
    read_well_planetswe, static_well_planetswe, video_well_planetswe, raw_well_planetswe,
    read_well_rayleighbenard, static_well_rayleighbenard, video_well_rayleighbenard, raw_well_rayleighbenard,
    read_well_shearflow, static_well_shearflow, video_well_shearflow, raw_well_shearflow,
    read_well_turrad, static_well_turrad, video_well_turrad, raw_well_turrad,
    read_well_viscoelastic, static_well_viscoelastic, video_well_viscoelastic, raw_well_viscoelastic,
    read_kolmogorov, static_kolmogorov, video_kolmogorov, video_kolmogorov_stride, raw_kolmogorov,
)


class VideoLeadWrapper(torch.utils.data.Dataset):
    def __init__(self, base_dataset, leads):
        self.base = base_dataset
        if isinstance(leads, (list, tuple)):
            self.leads = list(leads)
        else:
            self.leads = [int(leads)]
        if not hasattr(self.base, "data"):
            raise AttributeError("Base dataset must expose a .data tensor")

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        data4, data3, data2, data1, data0, marker, k3, k2, k1, k0, t3, t2, t1, t0 = self.base[idx]
        lead_tensors = [self.base.data[idx + 4 + lead, ...] for lead in self.leads]
        return (data4, data3, data2, data1, data0, *lead_tensors, marker, k3, k2, k1, k0, t3, t2, t1, t0)


def _apply_lead_filter(video_temp, time, leads):
    if isinstance(leads, (list, tuple)):
        leads = list(leads)
    else:
        leads = [int(leads)]
    max_lead = max(leads) if len(leads) > 0 else 0
    if max_lead <= 0:
        return Subset(video_temp, video_temp.valid_idx)
    valid_idx = [idx for idx in video_temp.valid_idx if (idx % time + 4 + max_lead < time)]
    wrapped = VideoLeadWrapper(video_temp, leads)
    return Subset(wrapped, valid_idx)


def set_data_path(data_path):
    """Set the data path once in the central pygpt_utils module.
    All utils files read it via get_data_path() -- no per-module overwriting."""
    _utils_base.set_data_path(data_path)


set_data_path(os.environ.get("PYGPT_DATA_PATH"))


# Custom Distributed Weighted Sampler
class DistributedWeightedSampler(Sampler):
    def __init__(self, dataset, weights, num_replicas=None, rank=None, replacement=True, num_samples=None):
        # Setup distributed parameters
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Distributed package is not available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Distributed package is not available")
            rank = dist.get_rank()
        self.dataset = dataset
        # weights should be a torch tensor of type double
        self.weights = torch.DoubleTensor(weights)
        self.num_replicas = num_replicas
        self.rank = rank
        self.replacement = replacement
        
        # Total number of samples in the dataset
        dataset_size = len(self.dataset)
        if num_samples is None:
            # The number of samples for each process is set so that the total is at least dataset_size.
            self.num_samples = int(math.ceil(dataset_size * 1.0 / self.num_replicas))
        else:
            self.num_samples = num_samples
        self.total_size = self.num_samples * self.num_replicas
        self.epoch = 0
    
    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        torch.manual_seed(self.epoch)
        # Generate indices using weighted sampling to obtain total_size samples
        # Using torch.multinomial guarantees sampling with the provided probabilities
        indices = torch.multinomial(self.weights, self.total_size, self.replacement).tolist()
        # Subsample: every process gets indices starting at its rank and then stepping by num_replicas
        indices = indices[self.rank:self.total_size:self.num_replicas]
        return iter(indices)

    def __len__(self):
        return self.num_samples
 
def CompileDataset(ratio = 1., subcat='train'):
    # read all the datasets and get out the combined + sample_weights

    # fnov 3,4,5
    storage, indicator = read_fnov(mode='3', ratio=ratio, subcat=subcat)
    static_fnov3 = static_fnov(storage, indicator)
    video_temp = video_fnov(storage, indicator, time=50)
    video_fnov3 = Subset(video_temp, video_temp.valid_idx)
    storage, indicator = read_fnov(mode='4', ratio=ratio, subcat=subcat)
    static_fnov4 = static_fnov(storage, indicator)
    video_temp = video_fnov(storage, indicator, time=50)
    video_fnov4 = Subset(video_temp,video_temp.valid_idx)
    storage, indicator = read_fnov(mode='5', ratio=ratio, subcat=subcat)
    static_fnov5 = static_fnov(storage, indicator)
    video_temp = video_fnov(storage, indicator, time=20)
    video_fnov5 = Subset(video_temp, video_temp.valid_idx)

    # smoke 
    storage, indicator = read_pdearena_smoke(ratio=ratio, subcat=subcat) # larger
    static_smoke_cond = static_pdearena_smoke(storage, indicator)
    video_temp = video_pdearena_smoke(storage, indicator)
    video_smoke_cond = Subset(video_temp, video_temp.valid_idx)
    storage, indicator = read_pdearena_smoke_uncond(ratio=ratio, subcat=subcat)
    static_smoke_uncond = static_pdearena_smoke_uncond(storage, indicator)
    video_temp = video_pdearena_smoke_uncond(storage, indicator)
    video_smoke_uncond = Subset(video_temp, video_temp.valid_idx)

    # pdearena-swe
    storage = read_pdearena_swe(ratio=ratio, subcat=subcat)
    static_swe_pdearena = static_pdearena_swe(storage)
    video_temp = video_pdearena_swe(storage)
    video_swe_pdearena = Subset(video_temp, video_temp.valid_idx)

    # pdebench-cns
    storage, indicator = read_pdebench_cns(ratio=ratio, subcat=subcat)
    static_cns = static_pdebench_cns(storage, indicator)
    video_temp = video_pdebench_cns(storage, indicator)
    video_cns = Subset(video_temp, video_temp.valid_idx)

    # pdebench-swe
    storage = read_pdebench_swe(ratio=ratio, subcat=subcat)
    static_swe_pdebench = static_pdebench_swe(storage)
    video_temp = video_pdebench_swe(storage)
    video_swe_pdebench = Subset(video_temp, video_temp.valid_idx)

    # pdebench-dr
    # storage = read_pdebench_dr(ratio=ratio, subcat=subcat)
    # static_dr = static_pdebench_dr(storage)
    # video_temp = video_pdebench_dr(storage)
    # video_dr = Subset(video_temp, video_temp.valid_idx)

    # well-grayscott
    storage, indicator = read_well_grayscott(ratio=ratio, subcat=subcat)
    static_gs = static_well_grayscott(storage, indicator)
    video_temp = video_well_grayscott(storage, indicator)
    video_gs = Subset(video_temp, video_temp.valid_idx)

    # well-activematter
    storage, indicator = read_well_activematter(ratio=ratio, subcat=subcat)
    static_am = static_well_activematter(storage, indicator)
    video_temp = video_well_activematter(storage, indicator)
    video_am = Subset(video_temp, video_temp.valid_idx)

    # well-swe
    storage = read_well_planetswe(ratio=ratio, subcat=subcat)
    static_swe_well = static_well_planetswe(storage)
    video_temp = video_well_planetswe(storage)
    video_swe_well = Subset(video_temp, video_temp.valid_idx)

    # well-rayleighbenard
    storage, indicator = read_well_rayleighbenard(ratio=ratio, subcat=subcat)
    static_rb = static_well_rayleighbenard(storage, indicator)
    video_temp = video_well_rayleighbenard(storage, indicator)
    video_rb = Subset(video_temp, video_temp.valid_idx)

    # well-shearflow
    storage, indicator = read_well_shearflow(ratio=ratio, subcat=subcat)
    static_sf = static_well_shearflow(storage, indicator)
    video_temp = video_well_shearflow(storage, indicator)
    video_sf = Subset(video_temp, video_temp.valid_idx)

    # well-turbulent_radiative_layer_2D
    storage, indicator = read_well_turrad(ratio=ratio, subcat=subcat)
    static_tr = static_well_turrad(storage, indicator)
    video_temp = video_well_turrad(storage, indicator)
    video_tr = Subset(video_temp, video_temp.valid_idx)

    # well-viscoelastic
    storage, indicator = read_well_viscoelastic(ratio=ratio, subcat=subcat)
    static_ve = static_well_viscoelastic(storage, indicator)
    video_temp = video_well_viscoelastic(storage, indicator)
    video_ve = Subset(video_temp, video_temp.valid_idx)

    del storage, indicator

    dataset_list = [
        static_fnov3,
        video_fnov3,
        static_fnov4,
        video_fnov4,
        static_fnov5,
        video_fnov5,
        static_smoke_cond,
        video_smoke_cond,
        static_smoke_uncond,
        video_smoke_uncond,
        static_swe_pdearena,
        video_swe_pdearena,
        static_cns,
        video_cns,
        static_swe_pdebench,
        video_swe_pdebench,
        # static_dr,
        # video_dr,
        static_gs,
        video_gs,
        static_am,
        video_am,
        static_swe_well,
        video_swe_well,
        static_rb,
        video_rb,
        static_sf,
        video_sf,
        static_tr,
        video_tr,
        static_ve,
        video_ve
    ]

    ds_size = [len(d) for _,d in enumerate(dataset_list)]
    dataset_indicators = []
    weights_per_dataset = {}
    for i, _ in enumerate(dataset_list):
        dataset_indicators += [i] * ds_size[i]
        weights_per_dataset[i] = 1.0 / ds_size[i]

    # Create the weight for each sample in combined dataset
    sample_weights = [weights_per_dataset[idx] for idx in dataset_indicators]
    combined = ConcatDataset(dataset_list)
    # uniform_weights = [1.0] * len(combined) # for weighting ablation study.

    return combined, sample_weights, ds_size


def CompileTestDataset(ratio = 1., subcat='test', toggle = 0):
    # read all the datasets and get out the combined + sample_weights

    # fnov 3,4,5
    if toggle == 0:
        storage, indicator = read_fnov(mode='3', ratio=ratio, subcat=subcat)
        static = static_fnov(storage, indicator)
        video_temp = video_fnov(storage, indicator, time=50)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 1:
        storage, indicator = read_fnov(mode='4', ratio=ratio, subcat=subcat)
        static = static_fnov(storage, indicator)
        video_temp = video_fnov(storage, indicator, time=50)
        video = Subset(video_temp,video_temp.valid_idx)
    elif toggle == 2:
        storage, indicator = read_fnov(mode='5', ratio=ratio, subcat=subcat)
        static = static_fnov(storage, indicator)
        video_temp = video_fnov(storage, indicator, time=20)
        video = Subset(video_temp, video_temp.valid_idx)

    # smoke 
    elif toggle == 3:
        storage, indicator = read_pdearena_smoke(ratio=ratio, subcat=subcat) # larger
        static = static_pdearena_smoke(storage, indicator)
        video_temp = video_pdearena_smoke(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 4:
        storage, indicator = read_pdearena_smoke_uncond(ratio=ratio, subcat=subcat)
        static = static_pdearena_smoke_uncond(storage, indicator)
        video_temp = video_pdearena_smoke_uncond(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)

    # pdearena-swe
    elif toggle == 5:
        storage = read_pdearena_swe(ratio=ratio, subcat=subcat)
        static = static_pdearena_swe(storage)
        video_temp = video_pdearena_swe(storage)
        video = Subset(video_temp, video_temp.valid_idx)

    # pdebench-cns
    elif toggle == 6:
        storage, indicator = read_pdebench_cns(ratio=ratio, subcat=subcat)
        static = static_pdebench_cns(storage, indicator)
        video_temp = video_pdebench_cns(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 60: # M1
        storage, indicator = read_pdebench_cns_high(ratio=ratio, subcat=subcat)
        static = static_pdebench_cns(storage, indicator)
        video_temp = video_pdebench_cns(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)
    elif toggle == 61: # M0.1
        storage, indicator = read_pdebench_cns_low(ratio=ratio, subcat=subcat)
        static = static_pdebench_cns(storage, indicator)
        video_temp = video_pdebench_cns(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)

    # pdebench-swe
    elif toggle == 7:
        storage = read_pdebench_swe(ratio=ratio, subcat=subcat)
        static = static_pdebench_swe(storage)
        video_temp = video_pdebench_swe(storage)
        video = Subset(video_temp, video_temp.valid_idx)

    # pdebench-dr
    elif toggle == 8:
        storage = read_pdebench_dr(ratio=ratio, subcat=subcat)
        static = static_pdebench_dr(storage)
        video_temp = video_pdebench_dr(storage)
        video = Subset(video_temp, video_temp.valid_idx)

    # well-grayscott
    elif toggle == 9:
        storage, indicator = read_well_grayscott(ratio=ratio, subcat=subcat)
        static = static_well_grayscott(storage, indicator)
        video_temp = video_well_grayscott(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)

    # well-activematter
    elif toggle == 10:
        storage, indicator = read_well_activematter(ratio=ratio, subcat=subcat)
        static = static_well_activematter(storage, indicator)
        video_temp = video_well_activematter(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)

    # well-swe
    elif toggle == 11:
        storage = read_well_planetswe(ratio=ratio, subcat=subcat)
        static = static_well_planetswe(storage)
        video_temp = video_well_planetswe(storage)
        video = Subset(video_temp, video_temp.valid_idx)

    # well-rayleighbenard
    elif toggle == 12:
        storage, indicator = read_well_rayleighbenard(ratio=ratio, subcat=subcat)
        static = static_well_rayleighbenard(storage, indicator)
        video_temp = video_well_rayleighbenard(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)

    # well-shearflow
    elif toggle == 13:
        storage, indicator = read_well_shearflow(ratio=ratio, subcat=subcat)
        static = static_well_shearflow(storage, indicator)
        video_temp = video_well_shearflow(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)

    # well-turbulent_radiative_layer_2D
    elif toggle == 14:
        storage, indicator = read_well_turrad(ratio=ratio, subcat=subcat)
        static = static_well_turrad(storage, indicator)
        video_temp = video_well_turrad(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)

    # well-viscoelastic
    elif toggle == 15:
        storage, indicator = read_well_viscoelastic(ratio=ratio, subcat=subcat)
        static = static_well_viscoelastic(storage, indicator)
        video_temp = video_well_viscoelastic(storage, indicator)
        video = Subset(video_temp, video_temp.valid_idx)
    # kolmogorov
    elif toggle == 17:
        storage = read_kolmogorov(ratio=ratio, subcat=subcat)
        static = static_kolmogorov(storage)
        video_temp = video_kolmogorov_stride(storage, time=320, stride=5)
        video = Subset(video_temp, video_temp.valid_idx)

    del storage
    if 'indicator' in locals():
        del indicator

    dataset_list = [
        static,
        video,
    ]

    ds_size = [len(d) for _,d in enumerate(dataset_list)]
    print(ds_size)
    dataset_indicators = []
    weights_per_dataset = {}
    for i, _ in enumerate(dataset_list):
        dataset_indicators += [i] * ds_size[i]
        weights_per_dataset[i] = 1.0 / ds_size[i]

    # Create the weight for each sample in combined dataset
    sample_weights = [weights_per_dataset[idx] for idx in dataset_indicators]
    combined = ConcatDataset(dataset_list)
    # uniform_weights = [1.0] * len(combined) # for weighting ablation study.

    return combined, sample_weights, ds_size


def CompileTestDatasetLead(ratio=1.0, subcat="test", toggle=0, lead=0, include_static=False):
    # same as CompileTestDataset, but ensures +lead frame exists and returns it as extra output
    leads = lead
    if toggle == 0:
        storage, indicator = read_fnov(mode='3', ratio=ratio, subcat=subcat)
        static = static_fnov(storage, indicator)
        video_temp = video_fnov(storage, indicator, time=50)
        video = _apply_lead_filter(video_temp, time=50, leads=leads)
    elif toggle == 1:
        storage, indicator = read_fnov(mode='4', ratio=ratio, subcat=subcat)
        static = static_fnov(storage, indicator)
        video_temp = video_fnov(storage, indicator, time=50)
        video = _apply_lead_filter(video_temp, time=50, leads=leads)
    elif toggle == 2:
        storage, indicator = read_fnov(mode='5', ratio=ratio, subcat=subcat)
        static = static_fnov(storage, indicator)
        video_temp = video_fnov(storage, indicator, time=20)
        video = _apply_lead_filter(video_temp, time=20, leads=leads)
    elif toggle == 3:
        storage, indicator = read_pdearena_smoke(ratio=ratio, subcat=subcat)
        static = static_pdearena_smoke(storage, indicator)
        video_temp = video_pdearena_smoke(storage, indicator)
        video = _apply_lead_filter(video_temp, time=56, leads=leads)
    elif toggle == 4:
        storage, indicator = read_pdearena_smoke_uncond(ratio=ratio, subcat=subcat)
        static = static_pdearena_smoke_uncond(storage, indicator)
        video_temp = video_pdearena_smoke_uncond(storage, indicator)
        video = _apply_lead_filter(video_temp, time=14, leads=leads)
    elif toggle == 5:
        storage = read_pdearena_swe(ratio=ratio, subcat=subcat)
        static = static_pdearena_swe(storage)
        video_temp = video_pdearena_swe(storage)
        video = _apply_lead_filter(video_temp, time=88, leads=leads)
    elif toggle == 6:
        storage, indicator = read_pdebench_cns(ratio=ratio, subcat=subcat)
        static = static_pdebench_cns(storage, indicator)
        video_temp = video_pdebench_cns(storage, indicator)
        video = _apply_lead_filter(video_temp, time=21, leads=leads)
    elif toggle == 60:
        storage, indicator = read_pdebench_cns_high(ratio=ratio, subcat=subcat)
        static = static_pdebench_cns(storage, indicator)
        video_temp = video_pdebench_cns(storage, indicator)
        video = _apply_lead_filter(video_temp, time=21, leads=leads)
    elif toggle == 61:
        storage, indicator = read_pdebench_cns_low(ratio=ratio, subcat=subcat)
        static = static_pdebench_cns(storage, indicator)
        video_temp = video_pdebench_cns(storage, indicator)
        video = _apply_lead_filter(video_temp, time=21, leads=leads)
    elif toggle == 7:
        storage = read_pdebench_swe(ratio=ratio, subcat=subcat)
        static = static_pdebench_swe(storage)
        video_temp = video_pdebench_swe(storage)
        video = _apply_lead_filter(video_temp, time=101, leads=leads)
    elif toggle == 8:
        storage = read_pdebench_dr(ratio=ratio, subcat=subcat)
        static = static_pdebench_dr(storage)
        video_temp = video_pdebench_dr(storage)
        video = _apply_lead_filter(video_temp, time=101, leads=leads)
    elif toggle == 9:
        storage, indicator = read_well_grayscott(ratio=ratio, subcat=subcat)
        static = static_well_grayscott(storage, indicator)
        video_temp = video_well_grayscott(storage, indicator)
        video = _apply_lead_filter(video_temp, time=100, leads=leads)
    elif toggle == 10:
        storage, indicator = read_well_activematter(ratio=ratio, subcat=subcat)
        static = static_well_activematter(storage, indicator)
        video_temp = video_well_activematter(storage, indicator)
        video = _apply_lead_filter(video_temp, time=81, leads=leads)
    elif toggle == 11:
        storage = read_well_planetswe(ratio=ratio, subcat=subcat)
        static = static_well_planetswe(storage)
        video_temp = video_well_planetswe(storage)
        video = _apply_lead_filter(video_temp, time=1008, leads=leads)
    elif toggle == 12:
        storage, indicator = read_well_rayleighbenard(ratio=ratio, subcat=subcat)
        static = static_well_rayleighbenard(storage, indicator)
        video_temp = video_well_rayleighbenard(storage, indicator)
        video = _apply_lead_filter(video_temp, time=200, leads=leads)
    elif toggle == 13:
        storage, indicator = read_well_shearflow(ratio=ratio, subcat=subcat)
        static = static_well_shearflow(storage, indicator)
        video_temp = video_well_shearflow(storage, indicator)
        video = _apply_lead_filter(video_temp, time=200, leads=leads)
    elif toggle == 14:
        storage, indicator = read_well_turrad(ratio=ratio, subcat=subcat)
        static = static_well_turrad(storage, indicator)
        video_temp = video_well_turrad(storage, indicator)
        video = _apply_lead_filter(video_temp, time=101, leads=leads)
    elif toggle == 15:
        storage, indicator = read_well_viscoelastic(ratio=ratio, subcat=subcat)
        static = static_well_viscoelastic(storage, indicator)
        video_temp = video_well_viscoelastic(storage, indicator)
        video = _apply_lead_filter(video_temp, time=20, leads=leads)

    del storage
    if "indicator" in locals():
        del indicator

    dataset_list = [video] if not include_static else [static, video]
    ds_size = [len(d) for _, d in enumerate(dataset_list)]
    print(ds_size)
    dataset_indicators = []
    weights_per_dataset = {}
    for i, _ in enumerate(dataset_list):
        dataset_indicators += [i] * ds_size[i]
        weights_per_dataset[i] = 1.0 / ds_size[i]

    sample_weights = [weights_per_dataset[idx] for idx in dataset_indicators]
    combined = ConcatDataset(dataset_list)
    return combined, sample_weights, ds_size

def CompileRawDataset(ratio = 1., toggle=-1, subcat='train'):
    # read all the datasets and get out the combined + sample_weights

    # fnov 3,4,5
    if toggle == 0 or toggle == -1:
        storage, indicator = read_fnov(mode='3', ratio=ratio, subcat=subcat)
        raw_fnov3 = raw_fnov(storage, indicator)
        if toggle == 0:
            dataset_list = [raw_fnov3]
    
    if toggle == 1 or toggle == -1:
        storage, indicator = read_fnov(mode='4', ratio=ratio, subcat=subcat)
        raw_fnov4 = raw_fnov(storage, indicator)
        if toggle == 1:
            dataset_list = [raw_fnov4]
    
    if toggle == 2 or toggle == -1:
        storage, indicator = read_fnov(mode='5', ratio=ratio, subcat=subcat)
        raw_fnov5 = raw_fnov(storage, indicator)
        if toggle == 2:
            dataset_list = [raw_fnov5]

    # smoke 
    if toggle == 3 or toggle == -1:
        storage, indicator = read_pdearena_smoke(ratio=ratio, subcat=subcat) # larger
        raw_smoke_cond = raw_pdearena_smoke(storage, indicator)
        if toggle == 3:
            dataset_list = [raw_smoke_cond]
    
    if toggle == 4 or toggle == -1:
        storage, indicator = read_pdearena_smoke_uncond(ratio=ratio, subcat=subcat)
        raw_smoke_uncond = raw_pdearena_smoke_uncond(storage, indicator)
        if toggle == 4:
            dataset_list = [raw_smoke_uncond]


    # pdearena-swe
    if toggle == 5 or toggle == -1:
        storage = read_pdearena_swe(ratio=ratio, subcat=subcat)
        raw_swe_pdearena = raw_pdearena_swe(storage)
        if toggle == 5:
            dataset_list = [raw_swe_pdearena]

    # pdebench-cns
    if toggle == 6 or toggle == -1:
        storage, indicator = read_pdebench_cns(ratio=ratio, subcat=subcat)
        raw_cns = raw_pdebench_cns(storage, indicator)
        if toggle == 6:
            dataset_list = [raw_cns]

    # pdebench-swe
    if toggle == 7 or toggle == -1:
        storage = read_pdebench_swe(ratio=ratio, subcat=subcat)
        raw_swe_pdebench = raw_pdebench_swe(storage)
        if toggle == 7:
            dataset_list = [raw_swe_pdebench]

    # pdebench-dr
    if toggle == 8:# or toggle == -1: # do not include dr in the training
        storage = read_pdebench_dr(ratio=ratio, subcat=subcat)
        raw_dr = raw_pdebench_dr(storage)
        if toggle == 8:
            dataset_list = [raw_dr]

    # well-grayscott
    if toggle == 9 or toggle == -1:
        storage, indicator = read_well_grayscott(ratio=ratio, subcat=subcat)
        raw_gs = raw_well_grayscott(storage, indicator)
        if toggle == 9:
            dataset_list = [raw_gs]

    # well-activematter
    if toggle == 10 or toggle == -1:
        storage, indicator = read_well_activematter(ratio=ratio, subcat=subcat)
        raw_am = raw_well_activematter(storage, indicator)
        if toggle == 10:
            dataset_list = [raw_am]

    # well-swe
    if toggle == 11 or toggle == -1:
        storage = read_well_planetswe(ratio=ratio, subcat=subcat)
        raw_swe_well = raw_well_planetswe(storage)
        if toggle == 11:
            dataset_list = [raw_swe_well]

    # well-rayleighbenard
    if toggle == 12 or toggle == -1:
        storage, indicator = read_well_rayleighbenard(ratio=ratio, subcat=subcat)
        raw_rb = raw_well_rayleighbenard(storage, indicator)
        if toggle == 12:
            dataset_list = [raw_rb]

    # well-shearflow
    if toggle == 13 or toggle == -1:
        storage, indicator = read_well_shearflow(ratio=ratio, subcat=subcat)
        raw_sf = raw_well_shearflow(storage, indicator)
        if toggle == 13:
            dataset_list = [raw_sf]

    # well-turbulent_radiative_layer_2D
    if toggle == 14 or toggle == -1:
        storage, indicator = read_well_turrad(ratio=ratio, subcat=subcat)
        raw_tr = raw_well_turrad(storage, indicator)
        if toggle == 14:
            dataset_list = [raw_tr]

    # well-viscoelastic
    if toggle == 15 or toggle == -1:
        storage, indicator = read_well_viscoelastic(ratio=ratio, subcat=subcat)
        raw_ve = raw_well_viscoelastic(storage, indicator)
        if toggle == 15:
            dataset_list = [raw_ve]


    del storage
    if 'indicator' in locals():
        del indicator

    if toggle == -1:
        dataset_list = [
            raw_fnov3,
            raw_fnov4,
            raw_fnov5,
            raw_smoke_cond,
            raw_smoke_uncond,
            raw_swe_pdearena,
            raw_cns,
            raw_swe_pdebench,
            # raw_dr,
            raw_gs,
            raw_am,
            raw_swe_well,
            raw_rb,
            raw_sf,
            raw_tr,
            raw_ve
        ]

    ds_size = [len(d) for _,d in enumerate(dataset_list)]
    dataset_indicators = []
    weights_per_dataset = {}
    for i, _ in enumerate(dataset_list):
        dataset_indicators += [i] * ds_size[i]
        weights_per_dataset[i] = 1.0 / ds_size[i]

    # Create the weight for each sample in combined dataset
    sample_weights = [weights_per_dataset[idx] for idx in dataset_indicators]
    combined = ConcatDataset(dataset_list)
    # uniform_weights = [1.0] * len(combined) # for weighting ablation study.

    return combined, sample_weights, ds_size

if __name__ == "__main__":

    print(0)
