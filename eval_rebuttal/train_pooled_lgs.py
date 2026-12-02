#!/usr/bin/env python3
"""Retrain the submitted pooled LGS predictor with paper-matched settings."""

import argparse
from collections import OrderedDict
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import torch._dynamo as torch_dynamo
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from eval_rebuttal.pooled_lgs import (
    build_pooled_model,
    checkpoint_updates,
    load_pooled_dataset,
    pooled_protocol,
    pooled_sampler,
)


torch_dynamo.config.optimize_ddp = False
torch_dynamo.config.cache_size_limit = 256


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", default="<DATA_ROOT>"
    )
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--run-name", default="lgs_pooled_paper_seed0")
    parser.add_argument(
        "--protocol",
        choices=("paper", "current-paper", "source-recovery"),
        default="paper",
        help=(
            "Use the earlier 100k manuscript settings, current 200k paper "
            "settings, or the recipe recorded in LGS.py."
        ),
    )
    parser.add_argument(
        "--vae-checkpoint",
        default="vae_models/sdvae16_Large_checkpoint_20.pth",
    )
    parser.add_argument("--updates", type=int, default=100_000)
    parser.add_argument("--steps-per-epoch", type=int, default=2_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2.5e-5)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--warmup-fraction", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--save-every-updates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ratio", type=float, default=1.0)
    parser.add_argument("--resume")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    return parser.parse_args()


def _clean_state_dict(state_dict):
    cleaned = OrderedDict()
    for key, value in state_dict.items():
        key = key.replace("module._orig_mod.", "").replace("module.", "")
        cleaned[key] = value
    return cleaned


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_save(payload, destination):
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def _payload(
    model,
    optimizer,
    scheduler,
    epoch,
    completed_updates,
    losses,
    protocol,
    dataset_sizes,
    vae_provenance,
    include_training_state=True,
):
    payload = {
        "model_state_dict": _clean_state_dict(model.state_dict()),
        "epoch": int(epoch),
        "optimizer_updates": int(completed_updates),
        "loss": losses,
        "experiment": protocol["experiment"],
        "protocol": protocol,
        "dataset_sizes": list(dataset_sizes),
        "frozen_vae": vae_provenance,
    }
    if include_training_state:
        payload.update(
            {
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            }
        )
    return payload


def main():
    args = _parse_args()
    if args.save_every_updates <= 0:
        raise ValueError("--save-every-updates must be positive")
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    protocol = pooled_protocol(args, world_size)

    vae_path = Path(args.vae_checkpoint)
    if not vae_path.is_file():
        raise FileNotFoundError(str(vae_path))
    vae_provenance = {
        "path": str(vae_path.resolve()),
        "sha256": _sha256(vae_path),
        "used_via_cached_latents": True,
        "parameters_updated": False,
    }

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    combined, sample_weights, dataset_sizes = load_pooled_dataset(
        args.data_root, ratio=args.ratio
    )
    sampler = pooled_sampler()(
        combined,
        weights=sample_weights,
        replacement=True,
        num_samples=args.steps_per_epoch * args.batch_size,
    )
    loader = DataLoader(
        combined,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=1 if args.num_workers else None,
    )

    model = build_pooled_model().to(local_rank)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=protocol["optimizer"]["betas"],
        eps=protocol["optimizer"]["eps"],
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.warmup_fraction * args.updates),
        num_training_steps=args.updates,
    )

    output_dir = Path(args.output_dir)
    latest_path = output_dir / "{}_latest.pth".format(args.run_name)
    final_path = output_dir / "{}_final.pth".format(args.run_name)
    resume_path = args.resume
    if args.resume and args.auto_resume:
        raise ValueError("--resume and --auto-resume are mutually exclusive")
    if args.auto_resume and latest_path.is_file():
        resume_path = str(latest_path)

    epochs = args.updates // args.steps_per_epoch
    losses = np.zeros(epochs, dtype=np.float64)
    start_epoch = 0
    completed_updates = 0
    if resume_path:
        checkpoint = torch.load(
            resume_path,
            map_location="cuda:{}".format(local_rank),
            weights_only=False,
        )
        if checkpoint.get("protocol") != protocol:
            raise ValueError("resume checkpoint protocol mismatch")
        model.load_state_dict(
            _clean_state_dict(checkpoint["model_state_dict"]), strict=True
        )
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        completed_updates = int(checkpoint["optimizer_updates"])
        previous = np.asarray(checkpoint["loss"]).reshape(-1)
        losses[: min(len(previous), len(losses))] = previous[: len(losses)]

    if not args.no_compile:
        model = torch.compile(model, backend="inductor")
    model = DDP(
        model,
        device_ids=[local_rank],
        gradient_as_bucket_view=True,
        bucket_cap_mb=128,
        find_unused_parameters=False,
    )

    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(
            "run={} seed={} systems={} sizes={} updates={} "
            "batches/epoch={} global_batch={} params={} lr={} beta2={}".format(
                args.run_name,
                args.seed,
                len(dataset_sizes),
                dataset_sizes,
                args.updates,
                len(loader),
                protocol["global_batch_size"],
                sum(parameter.numel() for parameter in model.parameters()),
                args.learning_rate,
                args.beta2,
            ),
            flush=True,
        )
        print("protocol={}".format(protocol), flush=True)
        print("frozen_vae={}".format(vae_provenance), flush=True)

    candidates = set(checkpoint_updates(args.updates))
    for epoch in range(start_epoch, epochs):
        sampler.set_epoch(args.seed * epochs + epoch)
        model.train()
        running_loss = 0.0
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
            completed_updates += 1
            running_loss += loss.item()

            if rank == 0 and completed_updates % 100 == 0:
                print(
                    "epoch={}/{} batch={}/{} update={} loss={:.6f} "
                    "lr={:.3e}".format(
                        epoch + 1,
                        epochs,
                        batch_index + 1,
                        len(loader),
                        completed_updates,
                        running_loss / (batch_index + 1),
                        scheduler.get_last_lr()[0],
                    ),
                    flush=True,
                )
            if rank == 0 and completed_updates in candidates:
                candidate_path = output_dir / (
                    "{}_update{:06d}.pth".format(
                        args.run_name, completed_updates
                    )
                )
                _atomic_save(
                    _payload(
                        model,
                        optimizer,
                        scheduler,
                        epoch,
                        completed_updates,
                        losses,
                        protocol,
                        dataset_sizes,
                        vae_provenance,
                        include_training_state=False,
                    ),
                    candidate_path,
                )

        losses[epoch] = running_loss / len(loader)
        if rank == 0:
            print(
                "epoch={}/{} mean_loss={:.6f} updates={}".format(
                    epoch + 1,
                    epochs,
                    losses[epoch],
                    completed_updates,
                ),
                flush=True,
            )
            save_latest = (
                completed_updates % args.save_every_updates == 0
                or completed_updates == args.updates
            )
            if save_latest:
                payload = _payload(
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    completed_updates,
                    losses,
                    protocol,
                    dataset_sizes,
                    vae_provenance,
                )
                _atomic_save(payload, latest_path)
                if completed_updates == args.updates:
                    _atomic_save(payload, final_path)

    if completed_updates != args.updates:
        raise RuntimeError(
            "completed {} updates, expected {}".format(
                completed_updates, args.updates
            )
        )
    dist.barrier()


if __name__ == "__main__":
    main()
