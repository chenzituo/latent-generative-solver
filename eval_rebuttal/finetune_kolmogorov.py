#!/usr/bin/env python3
"""Validation-gated LGS adaptation on 10% of the cited Kolmogorov train split."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from eval_rebuttal.finetune_lgs import (
    duplicate_latest_context,
    force_clean_endpoint,
    parse_pyramid_loss_weights,
)
from eval_rebuttal.kolmogorov import (
    KolmogorovTrajectoryDataset,
    configure_lgs_resolution,
)
from eval_rebuttal.modeling import build_model, build_vae
from eval_rebuttal.train_specialist import _atomic_save


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--vae-checkpoint", required=True)
    parser.add_argument("--output-dir", default="models/kolmogorov")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--resolution", type=int, choices=(128, 256), default=256)
    parser.add_argument("--train-fraction", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--warmup-fraction", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--beta2", type=float, default=0.995)
    parser.add_argument("--clean-endpoint-prob", type=float, default=0.75)
    parser.add_argument("--latest-frame-duplication-prob", type=float, default=0.25)
    parser.add_argument(
        "--pyramid-loss-weights",
        type=parse_pyramid_loss_weights,
        default=(1.0, 1.0, 1.0, 1.0),
    )
    parser.add_argument(
        "--loss-normalization", choices=("mse", "relative"), default="relative"
    )
    parser.add_argument("--seed", type=int, default=101)
    return parser.parse_args()


def file_digest(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_checkpoint(path, model, optimizer, scheduler, *, epoch, updates, args, losses):
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "optimizer_updates": int(updates),
        "loss": np.asarray(losses, dtype=np.float32),
        "experiment": "kolmogorov-10pct-finetune",
        "protocol": {
            "dataset": "Sardar-Skillen Re=222 velocity trajectories",
            "official_split": "first 2000 train / next 450 valid / final 50 test",
            "training_trajectories": int(2000 * args.train_fraction),
            "train_fraction": args.train_fraction,
            "resolution": args.resolution,
            "native_resolution": 128,
            "upsampling": (
                "bilinear-align_corners-false" if args.resolution == 256 else None
            ),
            "selection_split": "valid",
            "test_split_used_for_selection": False,
            "frozen_phyvae": True,
            "learning_rate": args.learning_rate,
            "betas": (0.9, args.beta2),
            "weight_decay": args.weight_decay,
            "warmup_fraction": args.warmup_fraction,
            "clean_endpoint_prob": args.clean_endpoint_prob,
            "latest_frame_duplication_prob": args.latest_frame_duplication_prob,
            "pyramid_loss_weights": tuple(args.pyramid_loss_weights),
            "loss_normalization": args.loss_normalization,
            "seed": args.seed,
        },
        "parent_checkpoint": str(Path(args.init_checkpoint).resolve()),
        "parent_sha256": file_digest(args.init_checkpoint),
        "frozen_vae": str(Path(args.vae_checkpoint).resolve()),
    }
    _atomic_save(state, Path(path))


def main():
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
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
        split="train",
        train_fraction=args.train_fraction,
        resolution=args.resolution,
    )
    generator = torch.Generator().manual_seed(args.seed)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    vae = build_vae(args.vae_checkpoint, device)
    for parameter in vae.parameters():
        parameter.requires_grad = False
    model = build_model("LGS", args.init_checkpoint, device)
    configure_lgs_resolution(model, args.resolution)
    model.pyramid_loss_weights = tuple(args.pyramid_loss_weights)
    model.loss_normalization = args.loss_normalization

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, args.beta2),
        eps=1.0e-6,
        weight_decay=args.weight_decay,
    )
    total_updates = args.epochs * len(dataloader)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_updates * args.warmup_fraction),
        num_training_steps=total_updates,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    losses = []
    updates = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        for batch_index, batch in enumerate(dataloader, start=1):
            frames = [value.to(device=device, dtype=torch.float32) for value in batch]
            with torch.no_grad(), torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                latents = [vae.encode(value)[0] for value in frames]
            latents = duplicate_latest_context(
                latents, args.latest_frame_duplication_prob
            )
            batch_size = latents[0].shape[0]
            noise_levels = [
                torch.rand(batch_size, 1, device=device) for _ in range(4)
            ]
            times = [torch.rand(batch_size, 1, device=device) for _ in range(4)]
            noise_levels, times = force_clean_endpoint(
                noise_levels, times, args.clean_endpoint_prob
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                loss = model(*latents, *noise_levels, *times)
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            updates += 1
            value = float(loss.detach())
            losses.append(value)
            epoch_losses.append(value)
            if batch_index == 1 or batch_index % 25 == 0:
                print(
                    "epoch={}/{} batch={}/{} update={} loss={:.6f} lr={:.3e}".format(
                        epoch,
                        args.epochs,
                        batch_index,
                        len(dataloader),
                        updates,
                        np.mean(epoch_losses[-25:]),
                        scheduler.get_last_lr()[0],
                    ),
                    flush=True,
                )
        checkpoint = output_dir / "{}_epoch{:03d}.pth".format(args.run_name, epoch)
        save_checkpoint(
            checkpoint,
            model,
            optimizer,
            scheduler,
            epoch=epoch,
            updates=updates,
            args=args,
            losses=losses,
        )
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "mean_loss": float(np.mean(epoch_losses)),
                    "updates": updates,
                    "checkpoint": str(checkpoint),
                },
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
