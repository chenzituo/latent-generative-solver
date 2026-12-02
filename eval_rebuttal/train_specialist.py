#!/usr/bin/env python3
"""Train matched PA-NS specialists for LGS or U-AFNO."""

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

from eval_rebuttal.specialist import (
    build_specialist_model,
    load_specialist_dataset,
    specialist_protocol,
    specialist_sampler,
)


torch_dynamo.config.optimize_ddp = False
torch_dynamo.config.cache_size_limit = 256


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-kind", choices=("lgs", "uafno"), required=True)
    parser.add_argument(
        "--data-root", default="<DATA_ROOT>"
    )
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--run-name")
    parser.add_argument(
        "--vae-checkpoint",
        default="vae_models/sdvae16_Large_checkpoint_20.pth",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--steps-per-epoch", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--save-every", type=int, default=2)
    parser.add_argument("--archive-every", type=int, default=10)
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


def _checkpoint_payload(
    model,
    optimizer,
    scheduler,
    epoch,
    optimizer_updates,
    losses,
    args,
    protocol,
    dataset_sizes,
    vae_provenance,
):
    payload = {
        "model_state_dict": _clean_state_dict(model.state_dict()),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "optimizer_updates": int(optimizer_updates),
        "loss": losses,
        "experiment": "PA-NS-specialist",
        "model_kind": args.model_kind,
        "protocol": protocol,
        "dataset_sizes": list(dataset_sizes),
    }
    if vae_provenance is not None:
        payload["frozen_vae"] = vae_provenance
    return payload


def _training_loss(model_kind, output):
    return output if model_kind == "lgs" else output[0]


def main():
    args = _parse_args()
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    protocol = specialist_protocol(args.model_kind, args.seed)
    global_batch_size = args.batch_size * world_size
    optimizer_updates = args.epochs * args.steps_per_epoch
    if global_batch_size != protocol["global_batch_size"]:
        raise ValueError(
            "global batch must be {}; got {}".format(
                protocol["global_batch_size"], global_batch_size
            )
        )
    if optimizer_updates != protocol["optimizer_updates"]:
        raise ValueError(
            "optimizer updates must be {}; got {}".format(
                protocol["optimizer_updates"], optimizer_updates
            )
        )
    if args.model_kind == "lgs" and not Path(args.vae_checkpoint).is_file():
        raise FileNotFoundError(args.vae_checkpoint)
    vae_provenance = None
    if args.model_kind == "lgs":
        vae_path = Path(args.vae_checkpoint)
        vae_provenance = {
            "path": str(vae_path.resolve()),
            "sha256": _sha256(vae_path),
            "used_via_cached_latents": True,
        }

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    combined, sample_weights, dataset_sizes = load_specialist_dataset(
        args.model_kind, args.data_root, ratio=args.ratio
    )
    sampler_class = specialist_sampler(args.model_kind)
    sampler = sampler_class(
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

    model = build_specialist_model(args.model_kind).to(local_rank)
    learning_rate = (
        protocol["optimizer"]["base_lr_at_batch_256"]
        / 256
        * global_batch_size
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=protocol["optimizer"]["betas"],
        eps=protocol["optimizer"]["eps"],
        weight_decay=protocol["optimizer"]["weight_decay"],
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(
            protocol["scheduler"]["warmup_fraction"] * optimizer_updates
        ),
        num_training_steps=optimizer_updates,
    )

    run_name = args.run_name or "{}_pa_ns_specialist_seed{}".format(
        args.model_kind, args.seed
    )
    output_dir = Path(args.output_dir)
    latest_path = output_dir / "{}_latest.pth".format(run_name)
    final_path = output_dir / "{}_final.pth".format(run_name)
    resume_path = args.resume
    if args.resume and args.auto_resume:
        raise ValueError("--resume and --auto-resume are mutually exclusive")
    if args.auto_resume and latest_path.is_file():
        resume_path = str(latest_path)

    losses = np.zeros(args.epochs, dtype=np.float64)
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
            "model={} seed={} data={} batches/epoch={} params={} lr={}".format(
                args.model_kind,
                args.seed,
                dataset_sizes,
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
                output = model(*fields, *noise_levels, *times)
                loss = _training_loss(args.model_kind, output)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            completed_updates += 1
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
                "epoch={}/{} mean_loss={:.6f} updates={}".format(
                    epoch + 1,
                    args.epochs,
                    losses[epoch],
                    completed_updates,
                ),
                flush=True,
            )
            save_latest = (epoch + 1) % args.save_every == 0
            save_archive = (epoch + 1) % args.archive_every == 0
            save_final = completed_updates == protocol["optimizer_updates"]
            if save_latest or save_archive or save_final:
                payload = _checkpoint_payload(
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    completed_updates,
                    losses,
                    args,
                    protocol,
                    dataset_sizes,
                    vae_provenance,
                )
            if save_latest:
                _atomic_save(payload, latest_path)
            if save_archive:
                archive = output_dir / "{}_epoch{:03d}.pth".format(
                    run_name, epoch + 1
                )
                _atomic_save(payload, archive)
            if save_final:
                _atomic_save(payload, final_path)

    dist.barrier()


if __name__ == "__main__":
    main()
