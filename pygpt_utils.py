import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# ── Centralized data path ────────────────────────────────────────────
_data_path = '<DATA_ROOT>/'


def get_data_path():
    """Return the current global data path."""
    return _data_path


def set_data_path(path):
    """Set the global data path used by all dataset readers."""
    global _data_path
    if path is None:
        return
    if not path.endswith('/'):
        path += '/'
    _data_path = path


# ── Pyramid Flow Matching utilities ──────────────────────────────────

def expand_bilinear(image_low, ratio=2):
    c, h, w = image_low.shape
    image_high = F.interpolate(image_low.unsqueeze(0), size=(h*ratio, w*ratio), mode='bilinear', align_corners=True)
    return image_high.squeeze(0)


def noising(image, level=1e-4):
    c, h, w = image.shape
    image = image + (torch.std(image, dim=(1,2), keepdim=True) * torch.randn(c, h, w) * level)
    return image.to(torch.bfloat16)


brush = torch.tensor([[0., 0.36359506], [0.22219137, 0.58578643], [0.41421355, 0.77780861], [0.63640494, 1.]], dtype=torch.bfloat16)


def rand_gen():
    k3 = torch.rand(1, dtype=torch.bfloat16)
    t3 = torch.rand(1, dtype=torch.bfloat16)
    k2 = torch.rand(1, dtype=torch.bfloat16)
    t2 = torch.rand(1, dtype=torch.bfloat16)
    k1 = torch.rand(1, dtype=torch.bfloat16)
    t1 = torch.rand(1, dtype=torch.bfloat16)
    k0 = torch.rand(1, dtype=torch.bfloat16)
    t0 = torch.rand(1, dtype=torch.bfloat16)
    return k3, k2, k1, k0, t3, t2, t1, t0


# ── Generic Dataset classes ──────────────────────────────────────────

def _prepare_data(data_unflattened, channels, spatial):
    """Reshape and optionally zero-pad data to 3 channels."""
    data = data_unflattened.reshape(-1, channels, spatial, spatial)
    mask = None
    if channels < 3:
        mask = channels
        pad = torch.zeros(data.shape[0], 3 - channels, spatial, spatial).to(torch.float16)
        data = torch.cat([data, pad], dim=1)
    return data, mask


class StaticDataset(Dataset):
    """Single-frame dataset returning the same frame 5 times + marker + noise params."""
    def __init__(self, data_unflattened, labels=None, channels=3, marker=0, spatial=128):
        self.data, mask = _prepare_data(data_unflattened, channels, spatial)
        if mask is not None:
            self.mask = mask
        self.labels = labels
        self.marker = marker

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],\
        self.data[idx,...], self.marker, k3, k2, k1, k0, t3, t2, t1, t0


class VideoDataset(Dataset):
    """Multi-frame dataset returning 5 consecutive frames + marker + noise params."""
    def __init__(self, data_unflattened, labels=None, channels=3, marker=0, time=56, spatial=128):
        self.data, mask = _prepare_data(data_unflattened, channels, spatial)
        if mask is not None:
            self.mask = mask
        self.labels = labels
        self.marker = marker
        self.interval = 1
        self.valid_idx = [idx for idx in range(len(self)) if (idx % time + self.interval * 4 < time)]

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+1,...], self.data[idx+2,...], self.data[idx+3,...],\
        self.data[idx+4,...], self.marker, k3, k2, k1, k0, t3, t2, t1, t0


class VideoStrideDataset(Dataset):
    """Multi-frame dataset with configurable stride between frames."""
    def __init__(self, data_unflattened, channels=3, marker=0, time=320, stride=5, spatial=256):
        self.data, mask = _prepare_data(data_unflattened, channels, spatial)
        if mask is not None:
            self.mask = mask
        self.marker = marker
        self.time = time
        self.stride = stride
        self.valid_idx = [idx for idx in range(len(self)) if (idx % time + stride * 4 < time)]

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        s = self.stride
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return self.data[idx,...], self.data[idx+s,...], self.data[idx+2*s,...], self.data[idx+3*s,...],\
        self.data[idx+4*s,...], self.marker, k3, k2, k1, k0, t3, t2, t1, t0


class RawDataset(Dataset):
    """Single-frame dataset returning raw data without marker or noise params."""
    def __init__(self, data_unflattened, labels=None, channels=3, spatial=128):
        self.data, mask = _prepare_data(data_unflattened, channels, spatial)
        if mask is not None:
            self.mask = mask
        self.labels = labels

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx,...]
