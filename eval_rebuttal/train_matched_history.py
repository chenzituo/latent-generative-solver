#!/usr/bin/env python3
"""Train the E5b matched-budget uniform-history comparator.

The submitted and comparator models share the same four-frame window,
parameter count, optimizer, data sampler, and update budget. The sole
intervention is the oldest-to-newest spatial schedule:

    submitted: 2, 4, 8, 16  (340 field tokens)
    comparator: 5, 5, 5, 16 (331 field tokens)
"""

import argparse
from collections import OrderedDict
from pathlib import Path
import os

import numpy as np
import torch
import torch._dynamo as torch_dynamo
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from eval_rebuttal.history_methods import MatchedBudgetHistoryLGS
from latent_db.pygpt_dataset import (
    CompileDataset,
    DistributedWeightedSampler,
    set_data_path,
)

torch_dynamo.config.optimize_ddp = False
torch_dynamo.config.cache_size_limit = 256


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", default="<DATA_ROOT>"
    )
    parser.add_argument("--output-dir", default="models")
    parser.add_argument(
        "--run-name", default="sit_Small_vae_Large_E5B_uniform"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--steps-per-epoch", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument(
        "--save-every",
        type=int,
        default=2,
        help="overwrite an atomic latest checkpoint every N epochs",
    )
    parser.add_argument(
        "--archive-every",
        type=int,
        default=10,
        help="retain a numbered checkpoint every N epochs",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume")
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="resume RUN_NAME_latest.pth when it exists",
    )
    parser.add_argument("--no-compile", action="store_true")
    return parser.parse_args()


def _clean_state_dict(state_dict):
    cleaned = OrderedDict()
    for key, value in state_dict.items():
        key = key.replace("module._orig_mod.", "").replace("module.", "")
        cleaned[key] = value
    return cleaned


def _checkpoint_payload(
    model,
    optimizer,
    scheduler,
    epoch,
    losses,
    args,
):
    return {
        "model_state_dict": _clean_state_dict(model.state_dict()),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "loss": losses,
        "experiment": "E5b-matched-budget-uniform-history",
        "history_resolutions": [5, 5, 5, 16],
        "field_tokens": 331,
        "submitted_field_tokens": 340,
        "training_protocol": {
            "epochs": args.epochs,
            "steps_per_epoch": args.steps_per_epoch,
            "batch_size": args.batch_size,
            "optimizer": "AdamW",
            "betas": [0.90, 0.995],
            "eps": 1.0e-6,
            "weight_decay": 1.0e-4,
            "base_lr_at_batch_256": 1.0e-4,
            "warmup_fraction": 0.1,
            "seed": args.seed,
        },
    }


def _atomic_torch_save(payload, destination):
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def main():
    args = _parse_args()
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    rank = dist.get_rank()

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    set_data_path(args.data_root)

    dataset, sample_weights, sizes = CompileDataset(
        ratio=1.0, subcat="train"
    )
    sampler = DistributedWeightedSampler(
        dataset,
        weights=sample_weights,
        replacement=True,
        num_samples=args.steps_per_epoch * args.batch_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=1 if args.num_workers else None,
    )

    model = MatchedBudgetHistoryLGS(
        embed_dim=768,
        num_heads=12,
        layers=12,
        ff_hidden_dim=2048,
        d_vae=16,
        dropout=0.05,
    ).to(local_rank)
    learning_rate = 1.0e-4 / 256 * args.batch_size * dist.get_world_size()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(0.90, 0.995),
        eps=1.0e-6,
        weight_decay=1.0e-4,
    )
    total_steps = len(loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    losses = np.zeros(args.epochs, dtype=np.float64)
    start_epoch = 0

    if args.resume and args.auto_resume:
        raise ValueError("--resume and --auto-resume are mutually exclusive")
    resume_path = args.resume
    if args.auto_resume:
        candidate = (
            Path(args.output_dir) / "{}_latest.pth".format(args.run_name)
        )
        if candidate.exists():
            resume_path = str(candidate)

    if resume_path:
        checkpoint = torch.load(
            resume_path,
            map_location="cuda:{}".format(local_rank),
            weights_only=False,
        )
        model.load_state_dict(
            _clean_state_dict(checkpoint["model_state_dict"]), strict=True
        )
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        previous = np.asarray(checkpoint["loss"]).reshape(-1)
        losses[: min(len(previous), len(losses))] = previous[
            : len(losses)
        ]
        if rank == 0:
            print(
                "resumed {} at epoch {}".format(
                    resume_path, start_epoch + 1
                ),
                flush=True,
            )

    if not args.no_compile:
        model = torch.compile(model, backend="inductor")
    model = DDP(
        model,
        device_ids=[local_rank],
        gradient_as_bucket_view=True,
        bucket_cap_mb=128,
        find_unused_parameters=False,
    )

    output_dir = Path(args.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(
            "systems={} samples={} batches/epoch={} parameters={} lr={}".format(
                len(sizes),
                sum(sizes),
                len(loader),
                sum(parameter.numel() for parameter in model.parameters()),
                learning_rate,
            ),
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        running_loss = 0.0
        model.train()
        for batch_index, batch in enumerate(loader):
            fields = [
                value.float().to(local_rank, non_blocking=True)
                for value in batch[:5]
            ]
            noise_levels = [
                value.float().to(local_rank, non_blocking=True)
                for value in batch[6:10]
            ]
            times = [
                value.float().to(local_rank, non_blocking=True)
                for value in batch[10:14]
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(*fields, *noise_levels, *times)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
            if rank == 0 and (batch_index + 1) % 100 == 0:
                print(
                    "epoch={}/{} batch={}/{} loss={:.6f}".format(
                        epoch + 1,
                        args.epochs,
                        batch_index + 1,
                        len(loader),
                        running_loss / (batch_index + 1),
                    ),
                    flush=True,
                )

        losses[epoch] = running_loss / len(loader)
        if rank == 0:
            print(
                "epoch={}/{} mean_loss={:.6f}".format(
                    epoch + 1, args.epochs, losses[epoch]
                ),
                flush=True,
            )
            if (
                (epoch + 1) % args.save_every == 0
                or epoch + 1 == args.epochs
            ):
                payload = _checkpoint_payload(
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    losses,
                    args,
                )
                latest_path = output_dir / "{}_latest.pth".format(
                    args.run_name
                )
                _atomic_torch_save(payload, latest_path)
                if (
                    (epoch + 1) % args.archive_every == 0
                    or epoch + 1 == args.epochs
                ):
                    archive_path = (
                        output_dir
                        / "{}_epoch{:03d}.pth".format(
                            args.run_name, epoch + 1
                        )
                    )
                    _atomic_torch_save(payload, archive_path)
                np.save(
                    output_dir
                    / "{}_loss.npy".format(args.run_name),
                    losses,
                )
                print("saved {}".format(latest_path), flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
