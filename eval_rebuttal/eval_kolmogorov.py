#!/usr/bin/env python3
"""Evaluate LGS one-step adaptation on the cited Kolmogorov split."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from eval_rebuttal.kolmogorov import (
    KolmogorovTrajectoryDataset,
    configure_lgs_resolution,
    evaluate_one_step,
)
from eval_rebuttal.modeling import build_model, build_vae


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vae-checkpoint", required=True)
    parser.add_argument("--split", choices=("train", "valid", "test"), default="valid")
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--resolution", type=int, choices=(128, 256), default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--nfe", type=int, default=20)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trajectories = torch.load(
        args.data, map_location="cpu", weights_only=False, mmap=True
    )
    dataset = KolmogorovTrajectoryDataset(
        trajectories,
        split=args.split,
        train_fraction=args.train_fraction,
        resolution=args.resolution,
    )
    if args.max_samples is not None:
        if args.max_samples <= 0:
            raise ValueError("max_samples must be positive")
        dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    vae = build_vae(args.vae_checkpoint, device)
    model = build_model("LGS", args.checkpoint, device)
    configure_lgs_resolution(model, args.resolution)
    metrics = evaluate_one_step(
        model, vae, dataloader, device=device, nfe=args.nfe
    )
    result = {
        "experiment": "kolmogorov-one-step-adaptation",
        "dataset": {
            "source": "Sardar-Skillen Re=222 velocity trajectories",
            "path": str(Path(args.data).resolve()),
            "split": args.split,
            "train_fraction": args.train_fraction,
            "resolution": args.resolution,
            "native_resolution": 128,
            "upsampling": (
                "bilinear-align_corners-false" if args.resolution == 256 else None
            ),
        },
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "vae_checkpoint": str(Path(args.vae_checkpoint).resolve()),
        "seed": args.seed,
        **metrics,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
