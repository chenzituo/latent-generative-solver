"""Matched protocol definitions for the PA-NS specialist experiment."""

from latent_db.pygpt_dataset import (
    CompileTestDataset as LatentCompileTestDataset,
)
from latent_db.pygpt_dataset import (
    DistributedWeightedSampler as LatentWeightedSampler,
)
from latent_db.pygpt_dataset import set_data_path as set_latent_data_path
from pygpt_dataset import CompileTestDataset as PixelCompileTestDataset
from pygpt_dataset import DistributedWeightedSampler as PixelWeightedSampler
from pygpt_dataset import set_data_path as set_pixel_data_path


def specialist_protocol(model_kind, seed):
    if model_kind not in ("lgs", "uafno"):
        raise ValueError("specialist model must be lgs or uafno")
    return {
        "model_kind": model_kind,
        "system": "PA-NS",
        "system_toggle": 3,
        "train_split": "train",
        "test_split": "test",
        "optimizer_updates": 200_000,
        "global_batch_size": 64,
        "optimizer": {
            "name": "AdamW",
            "betas": (0.90, 0.995),
            "eps": 1.0e-6,
            "weight_decay": 1.0e-4,
            "base_lr_at_batch_256": 1.0e-4,
        },
        "scheduler": {
            "name": "cosine",
            "warmup_fraction": 0.1,
        },
        "checkpoint_selection": "final-update",
        "seed": int(seed),
        "uses_vae": model_kind == "lgs",
        "uses_frozen_submitted_vae": model_kind == "lgs",
    }


def load_specialist_dataset(model_kind, data_root, ratio=1.0):
    """Load only PA-NS training data through each submitted pipeline."""
    if model_kind == "lgs":
        set_latent_data_path(data_root)
        loader = LatentCompileTestDataset
    elif model_kind == "uafno":
        set_pixel_data_path(data_root)
        loader = PixelCompileTestDataset
    else:
        raise ValueError("specialist model must be lgs or uafno")
    return loader(ratio=ratio, subcat="train", toggle=3)


def specialist_sampler(model_kind):
    if model_kind == "lgs":
        return LatentWeightedSampler
    if model_kind == "uafno":
        return PixelWeightedSampler
    raise ValueError("specialist model must be lgs or uafno")


def build_specialist_model(model_kind):
    """Instantiate the submitted Small architecture without loading weights."""
    from pygpt_network import LGS, LGS_A6_AFNO

    if model_kind == "lgs":
        return LGS(
            embed_dim=768,
            num_heads=12,
            layers=12,
            ff_hidden_dim=2048,
            d_vae=16,
            dropout=0.05,
        )
    if model_kind == "uafno":
        return LGS_A6_AFNO(
            layers=16,
            embed_dim=1024,
            in_channels=3,
            out_channels=3,
            n_blocks=8,
            modes=64,
            mlp_ratio=4.0,
            act="gelu",
        )
    raise ValueError("specialist model must be lgs or uafno")
