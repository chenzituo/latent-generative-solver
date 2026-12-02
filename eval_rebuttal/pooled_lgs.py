"""Paper-matched protocol and data wiring for pooled LGS training."""

from torch.utils.data import ConcatDataset, Dataset

from latent_db.pygpt_dataset import CompileDataset as LatentCompileDataset
from latent_db.pygpt_dataset import (
    DistributedWeightedSampler as LatentWeightedSampler,
)
from latent_db.pygpt_dataset import set_data_path as set_latent_data_path


POOLED_DATASET_NAMES = (
    "FNO-v3",
    "FNO-v4",
    "FNO-v5",
    "PA-NS",
    "PA-NSC",
    "PA-SWE",
    "PB-CNS",
    "PB-SWE",
    "W-GS",
    "W-AM",
    "W-SWE",
    "W-RB",
    "W-SF",
    "W-TR",
    "W-VE",
)


def reweight_pooled_samples(sample_weights, dataset_sizes, multipliers):
    """Change per-family sampling mass while retaining every family."""
    if len(dataset_sizes) != len(POOLED_DATASET_NAMES):
        raise ValueError("pooled dataset-size vector has unexpected length")
    unknown = sorted(set(multipliers) - set(POOLED_DATASET_NAMES))
    if unknown:
        raise ValueError("unknown pooled families: {}".format(", ".join(unknown)))
    if any(float(value) <= 0 for value in multipliers.values()):
        raise ValueError("pooled family multipliers must be positive")
    if len(sample_weights) != sum(dataset_sizes):
        raise ValueError("sample weights and pooled dataset sizes disagree")

    weighted = []
    offset = 0
    for name, size in zip(POOLED_DATASET_NAMES, dataset_sizes):
        factor = float(multipliers.get(name, 1.0))
        weighted.extend(
            float(value) * factor
            for value in sample_weights[offset : offset + size]
        )
        offset += size
    scale = sum(float(value) for value in sample_weights) / sum(weighted)
    return [value * scale for value in weighted]


def checkpoint_updates(total_updates):
    if total_updates <= 0 or total_updates % 4:
        raise ValueError("total updates must be positive and divisible by four")
    return tuple(total_updates * fraction // 4 for fraction in (1, 2, 3, 4))


def pooled_protocol(args, world_size):
    global_batch_size = args.batch_size * world_size
    if global_batch_size != 64:
        raise ValueError("paper-matched pooled training requires global batch 64")
    variant = getattr(args, "protocol", "paper")
    if variant not in ("paper", "current-paper", "source-recovery"):
        raise ValueError("unknown pooled protocol: {}".format(variant))
    if variant == "paper" and args.updates != 100_000:
        raise ValueError("paper-matched pooled training requires 100k updates")
    if variant == "current-paper" and args.updates != 200_000:
        raise ValueError("current-paper pooled training requires 200k updates")
    if variant == "source-recovery" and args.updates != 200_000:
        raise ValueError("source-recovery pooled training requires 200k updates")
    if args.updates <= 0 or args.updates % args.steps_per_epoch:
        raise ValueError("--updates must be divisible by --steps-per-epoch")
    expected_lr = 1.0e-4 * global_batch_size / 256
    if abs(args.learning_rate - expected_lr) > 1.0e-12:
        raise ValueError(
            "paper-matched learning rate is {:.8g} at global batch 64".format(
                expected_lr
            )
        )
    expected_beta2 = (
        0.95 if variant in ("paper", "current-paper") else 0.995
    )
    if args.beta2 != expected_beta2:
        raise ValueError(
            "{} PFlowFT beta2 is {}".format(variant, expected_beta2)
        )
    if args.warmup_fraction != 0.1:
        raise ValueError("paper-matched warmup fraction is 0.1")
    return {
        "experiment": "pooled-LGS-checkpoint-recovery",
        "protocol_variant": variant,
        "provenance_basis": (
            "manuscript hyperparameter text"
            if variant == "paper"
            else (
                "current paper/main.tex training schedule and optimizer text"
                if variant == "current-paper"
                else "LGS.py optimizer and 100 epochs x 2000 updates"
            )
        ),
        "architecture": "submitted LGS-Small PFlowFT",
        "architecture_changed": False,
        "objective": "submitted input-noised flow-matching loss",
        "training_regime": "pooled",
        "train_split": "train",
        "selection_split": "valid",
        "test_split": "test",
        "test_split_used_for_selection": False,
        "optimizer_updates": int(args.updates),
        "steps_per_epoch": int(args.steps_per_epoch),
        "global_batch_size": global_batch_size,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": float(args.learning_rate),
            "betas": (0.90, float(args.beta2)),
            "eps": 1.0e-6,
            "weight_decay": float(args.weight_decay),
            "base_lr_at_batch_256": 1.0e-4,
        },
        "scheduler": {
            "name": "cosine",
            "warmup_fraction": float(args.warmup_fraction),
        },
        "checkpoint_selection": "validation-only",
        "seed": int(args.seed),
        "uses_frozen_submitted_vae": True,
    }


def load_pooled_dataset(data_root, ratio=1.0):
    """Load the full submitted latent training mixture."""
    set_latent_data_path(data_root)
    return LatentCompileDataset(ratio=ratio, subcat="train")


class FutureLatentSubset(Dataset):
    """Add future latent targets to a submitted video subset."""

    def __init__(self, subset, future_steps=1):
        if future_steps < 1:
            raise ValueError("future_steps must be positive")
        if not hasattr(subset, "dataset") or not hasattr(subset, "indices"):
            raise TypeError("future targets require a torch Subset")
        base = subset.dataset
        if not hasattr(base, "valid_idx") or not hasattr(base, "data"):
            raise TypeError("future targets require a latent video dataset")
        valid_starts = set(int(index) for index in base.valid_idx)
        self.base = base
        self.future_steps = int(future_steps)
        self.indices = [
            int(index)
            for index in subset.indices
            if int(index) + self.future_steps in valid_starts
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        start = self.indices[index]
        sample = self.base[start]
        futures = tuple(
            self.base.data[start + 4 + offset]
            for offset in range(1, self.future_steps + 1)
        )
        return tuple(sample) + futures


def add_future_targets(combined, future_steps=1):
    """Filter the pooled corpus to windows with requested future targets."""
    if not isinstance(combined, ConcatDataset):
        raise TypeError("pooled future targets require a ConcatDataset")
    datasets = [
        FutureLatentSubset(dataset, future_steps=future_steps)
        for dataset in combined.datasets
    ]
    sizes = [len(dataset) for dataset in datasets]
    if any(size == 0 for size in sizes):
        raise ValueError("a pooled family has no future-target windows")
    weights = [
        1.0 / size
        for dataset, size in zip(datasets, sizes)
        for _ in range(len(dataset))
    ]
    return ConcatDataset(datasets), weights, sizes


def load_pooled_rollout_dataset(data_root, ratio=1.0, future_steps=1):
    """Load the pooled mixture with extra supervised rollout targets."""
    combined, _, _ = load_pooled_dataset(data_root, ratio=ratio)
    return add_future_targets(combined, future_steps=future_steps)


def pooled_sampler():
    return LatentWeightedSampler


def build_pooled_model():
    from pygpt_network import LGS

    return LGS(
        embed_dim=768,
        num_heads=12,
        layers=12,
        ff_hidden_dim=2048,
        d_vae=16,
        dropout=0.05,
    )
