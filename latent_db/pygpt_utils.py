import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# use the noising scheme according to the Pyramid Flow Matching paper

def expand_bilinear(image_low, ratio=2):
    c, h, w = image_low.shape
    image_high = F.interpolate(
        image_low.unsqueeze(0),
        size=(h * ratio, w * ratio),
        mode='bilinear',
        align_corners=True,
    )
    return image_high.squeeze(0)

def noising(image, level=1e-4):
    c, h, w = image.shape
    image = image + (torch.std(image, dim=(1, 2), keepdim=True) * torch.randn(c, h, w) * level)
    return image.to(torch.bfloat16)

brush = torch.tensor(
    [
        [0.0, 0.36359506],
        [0.22219137, 0.58578643],
        [0.41421355, 0.77780861],
        [0.63640494, 1.0],
    ],
    dtype=torch.bfloat16,
)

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


# ── Generic latent-space Dataset classes ─────────────────────────────
# These operate on pre-encoded latent tensors (no channel padding needed).
# Auto-detect 5D (N,T,C,H,W) data and flatten to (N*T,C,H,W).

def _flatten_latent(data_unflattened, time_hint=None):
    """Flatten 5D latent tensor to 4D and return (data, time_len)."""
    if data_unflattened.dim() == 5:
        time_len = data_unflattened.shape[1]
        c, h, w = data_unflattened.shape[-3:]
        data = data_unflattened.reshape(-1, c, h, w)
    else:
        time_len = time_hint if time_hint is not None else 1
        data = data_unflattened
    return data, time_len


class LatentStaticDataset(Dataset):
    """Single-frame dataset for latent-space data."""
    def __init__(self, data_unflattened, labels=None, marker=0):
        self.data, _ = _flatten_latent(data_unflattened)
        self.labels = labels
        self.marker = marker

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return (self.data[idx,...], self.data[idx,...], self.data[idx,...], self.data[idx,...],
                self.data[idx,...], self.marker, k3, k2, k1, k0, t3, t2, t1, t0)


class LatentVideoDataset(Dataset):
    """Multi-frame dataset for latent-space data."""
    def __init__(self, data_unflattened, labels=None, marker=0, time=None, interval=1):
        self.data, time_len = _flatten_latent(data_unflattened, time_hint=time)
        self.labels = labels
        self.marker = marker
        self.interval = interval
        self.valid_idx = [idx for idx in range(len(self)) if (idx % time_len + interval * 4 < time_len)]

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        s = self.interval
        k3, k2, k1, k0, t3, t2, t1, t0 = rand_gen()
        return (self.data[idx,...], self.data[idx+s,...], self.data[idx+2*s,...], self.data[idx+3*s,...],
                self.data[idx+4*s,...], self.marker, k3, k2, k1, k0, t3, t2, t1, t0)


class LatentRawDataset(Dataset):
    """Raw single-frame dataset for latent-space data."""
    def __init__(self, data_unflattened, labels=None):
        self.data, _ = _flatten_latent(data_unflattened)
        self.labels = labels

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx,...]
