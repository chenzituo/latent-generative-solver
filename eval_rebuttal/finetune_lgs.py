#!/usr/bin/env python3
"""Paper-compatible PA-NS continuation from an existing LGS checkpoint."""

import argparse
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
    specialist_sampler,
)
from eval_rebuttal.pooled_lgs import (
    load_pooled_dataset,
    load_pooled_rollout_dataset,
    pooled_sampler,
    reweight_pooled_samples,
)
from eval_rebuttal.train_specialist import (
    _atomic_save,
    _clean_state_dict,
    _sha256,
)


torch_dynamo.config.optimize_ddp = False
torch_dynamo.config.cache_size_limit = 256


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-checkpoint", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--data-root", default="<DATA_ROOT>"
    )
    parser.add_argument(
        "--vae-checkpoint",
        default="vae_models/sdvae16_Large_checkpoint_20.pth",
    )
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--updates", type=int, default=20_000)
    parser.add_argument("--steps-per-epoch", type=int, default=2_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--beta2", type=float, default=0.995)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument(
        "--resume-optimizer-state",
        action="store_true",
        help="Preserve parent AdamW moments while restarting the LR schedule.",
    )
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ratio", type=float, default=1.0)
    parser.add_argument(
        "--noise-power",
        type=float,
        default=1.0,
        help="Transform sampled noise levels as k**POWER.",
    )
    parser.add_argument(
        "--time-power",
        type=float,
        default=1.0,
        help="Transform sampled flow times as t**POWER.",
    )
    parser.add_argument(
        "--clean-endpoint-prob",
        type=float,
        default=0.0,
        help="Per-sample probability of forcing every k and t value to zero.",
    )
    parser.add_argument(
        "--pyramid-loss-weights",
        type=parse_pyramid_loss_weights,
        default=(1.0, 1.0, 1.0, 1.0),
        metavar="W3,W2,W1,W0",
        help="Positive coarse-to-fine loss weights.",
    )
    parser.add_argument(
        "--loss-normalization",
        choices=("mse", "relative"),
        default="mse",
        help="Normalize each flow-target loss by target energy when relative.",
    )
    parser.add_argument(
        "--latest-frame-duplication-prob",
        type=float,
        default=0.0,
        help=(
            "Per-sample probability of replacing history (a,b,c,d) with "
            "the release-evaluator context (b,c,d,d)."
        ),
    )
    parser.add_argument(
        "--self-conditioned-weight",
        type=float,
        default=0.0,
        help=(
            "Relative weight for each detached rollout-step loss conditioned "
            "on the model's preceding prediction; zero disables rollout."
        ),
    )
    parser.add_argument(
        "--self-conditioned-steps",
        type=int,
        default=2,
        help=(
            "Number of consecutive supervised transitions when rollout "
            "self-conditioning is enabled (2--4)."
        ),
    )
    parser.add_argument(
        "--project-self-conditioned-latent",
        action="store_true",
        help="Decode/re-encode the detached rollout latent with the frozen PhyVAE.",
    )
    parser.add_argument(
        "--pooled",
        action="store_true",
        help="continue on the full pooled latent mixture instead of PA-NS",
    )
    parser.add_argument(
        "--family-multiplier",
        action="append",
        default=[],
        metavar="NAME=FACTOR",
        help="Repeat to reweight a family while retaining the pooled mixture.",
    )
    parser.add_argument("--no-compile", action="store_true")
    return parser.parse_args()


def parse_pyramid_loss_weights(value):
    weights = tuple(float(item) for item in value.split(","))
    if len(weights) != 4 or any(weight <= 0 for weight in weights):
        raise ValueError("pyramid loss requires four positive weights")
    return weights


def parse_family_multipliers(values):
    parsed = {}
    for value in values:
        if "=" not in value:
            raise ValueError("family multiplier must be NAME=FACTOR")
        name, raw_factor = value.split("=", 1)
        if not name or name in parsed:
            raise ValueError("family multiplier names must be nonempty and unique")
        factor = float(raw_factor)
        if factor <= 0:
            raise ValueError("family multipliers must be positive")
        parsed[name] = factor
    return parsed


def restore_adamw_state(
    optimizer,
    state_dict,
    *,
    learning_rate,
    betas,
    eps,
    weight_decay,
):
    """Restore AdamW moments while applying continuation hyperparameters."""
    optimizer.load_state_dict(state_dict)
    for group in optimizer.param_groups:
        group["lr"] = float(learning_rate)
        group["initial_lr"] = float(learning_rate)
        group["betas"] = tuple(float(value) for value in betas)
        group["eps"] = float(eps)
        group["weight_decay"] = float(weight_decay)


def duplicate_latest_context(fields, probability):
    """Mix consecutive and release-evaluator histories within a batch."""
    if len(fields) != 5:
        raise ValueError("LGS training fields must contain four inputs and a target")
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("latest-frame duplication probability must be in [0, 1]")
    if probability == 0.0:
        return fields
    oldest, older, previous, latest, target = fields
    if probability == 1.0:
        return [older, previous, latest, latest, target]
    mask = torch.rand(
        (latest.shape[0], 1, 1, 1),
        device=latest.device,
        dtype=torch.float32,
    ) < probability
    return [
        torch.where(mask, older, oldest),
        torch.where(mask, previous, older),
        torch.where(mask, latest, previous),
        latest,
        target,
    ]


def force_clean_endpoint(noise_levels, times, probability):
    """Mix exact clean endpoint supervision into random flow samples."""
    if len(noise_levels) != 4 or len(times) != 4:
        raise ValueError("clean endpoint mixture requires four k and four t tensors")
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("clean endpoint probability must be in [0, 1]")
    if probability == 0.0:
        return noise_levels, times
    if probability == 1.0:
        return (
            [torch.zeros_like(value) for value in noise_levels],
            [torch.zeros_like(value) for value in times],
        )
    mask = torch.rand(
        (noise_levels[0].shape[0], 1),
        device=noise_levels[0].device,
        dtype=torch.float32,
    ) < probability
    return (
        [torch.where(mask, torch.zeros_like(value), value) for value in noise_levels],
        [torch.where(mask, torch.zeros_like(value), value) for value in times],
    )


@torch.no_grad()
def predict_next_latent(model, fields):
    """One-NFE clean endpoint used to construct a detached rollout state."""
    if len(fields) < 4:
        raise ValueError("prediction requires four latent history frames")
    core = model.module if hasattr(model, "module") else model
    batch_size = fields[0].shape[0]
    times = tuple(
        torch.zeros(
            (batch_size, 1), device=fields[0].device, dtype=fields[0].dtype
        )
        for _ in range(4)
    )
    predictions = core.lgs_pred(
        torch.nn.functional.avg_pool2d(fields[0], 8),
        torch.nn.functional.avg_pool2d(fields[1], 4),
        torch.nn.functional.avg_pool2d(fields[2], 2),
        fields[3],
        *times,
    )
    return predictions[-1].detach()


@torch.no_grad()
def project_latent_to_vae_manifold(vae, latent):
    """Apply the exact frozen decode/re-encode state transition."""
    decoded = vae.decode(latent)
    projected, _ = vae.encode(decoded)
    return projected.detach()


def build_self_conditioned_training_fields(
    model, fields, future_targets, vae=None
):
    """Build consecutive detached rollout examples using the shifted cache."""
    if len(fields) != 5:
        raise ValueError("self-conditioning requires four inputs and a target")
    if not future_targets:
        raise ValueError("self-conditioning requires at least one future target")

    examples = [fields]
    rollout_history = fields[:4]
    for future_target in future_targets:
        prediction = predict_next_latent(model, rollout_history)
        if vae is not None:
            prediction = project_latent_to_vae_manifold(vae, prediction)
        rollout_example = [
            rollout_history[1],
            rollout_history[2],
            rollout_history[3],
            prediction,
            future_target,
        ]
        examples.append(rollout_example)
        rollout_history = rollout_example[:4]

    return [
        torch.cat([example[index] for example in examples], dim=0)
        for index in range(5)
    ]


def continuation_protocol(args, world_size):
    global_batch_size = args.batch_size * world_size
    if global_batch_size != 64:
        raise ValueError(
            "paper-compatible continuation requires global batch 64"
        )
    if args.updates <= 0 or args.updates % args.steps_per_epoch:
        raise ValueError("--updates must be divisible by --steps-per-epoch")
    if not 0.0 <= args.warmup_fraction < 1.0:
        raise ValueError("--warmup-fraction must be in [0, 1)")
    if not 0.0 < args.beta2 < 1.0:
        raise ValueError("--beta2 must be in (0, 1)")
    pooled = getattr(args, "pooled", False)
    family_multipliers = dict(
        sorted(getattr(args, "family_multipliers", {}).items())
    )
    noise_power = float(getattr(args, "noise_power", 1.0))
    time_power = float(getattr(args, "time_power", 1.0))
    clean_endpoint_prob = float(getattr(args, "clean_endpoint_prob", 0.0))
    pyramid_loss_weights = tuple(
        float(value)
        for value in getattr(args, "pyramid_loss_weights", (1.0,) * 4)
    )
    loss_normalization = str(getattr(args, "loss_normalization", "mse"))
    latest_frame_duplication_prob = float(
        getattr(args, "latest_frame_duplication_prob", 0.0)
    )
    self_conditioned_weight = float(
        getattr(args, "self_conditioned_weight", 0.0)
    )
    self_conditioned_steps = int(
        getattr(args, "self_conditioned_steps", 2)
    )
    project_self_conditioned_latent = bool(
        getattr(args, "project_self_conditioned_latent", False)
    )
    resume_optimizer_state = bool(
        getattr(args, "resume_optimizer_state", False)
    )
    if noise_power <= 0 or time_power <= 0:
        raise ValueError("flow-variable powers must be positive")
    if not 0.0 <= clean_endpoint_prob <= 1.0:
        raise ValueError("clean endpoint probability must be in [0, 1]")
    if len(pyramid_loss_weights) != 4 or any(
        value <= 0 for value in pyramid_loss_weights
    ):
        raise ValueError("pyramid loss requires four positive weights")
    if loss_normalization not in ("mse", "relative"):
        raise ValueError("flow loss normalization must be mse or relative")
    if not 0.0 <= latest_frame_duplication_prob <= 1.0:
        raise ValueError("latest-frame duplication probability must be in [0, 1]")
    if not np.isfinite(self_conditioned_weight) or self_conditioned_weight < 0.0:
        raise ValueError("self-conditioned weight must be finite and nonnegative")
    if not 2 <= self_conditioned_steps <= 4:
        raise ValueError("self-conditioned steps must be in [2, 4]")
    if project_self_conditioned_latent and not self_conditioned_weight:
        raise ValueError("self-conditioned projection requires its rollout loss")
    if self_conditioned_weight and not pooled:
        raise ValueError("self-conditioned rollout currently requires pooled data")
    if family_multipliers and not pooled:
        raise ValueError("family multipliers require --pooled")
    return {
        "experiment": (
            "pooled-LGS-checkpoint-continuation"
            if pooled
            else "PA-NS-LGS-checkpoint-recovery"
        ),
        "architecture": "submitted LGS-Small PFlowFT",
        "architecture_changed": False,
        "objective": "submitted input-noised flow-matching loss",
        "training_regime": "pooled" if pooled else "PA-NS-specialist",
        "system": "all" if pooled else "PA-NS",
        "family_sampling_multipliers": family_multipliers,
        "flow_variable_powers": {
            "noise": noise_power,
            "time": time_power,
        },
        "clean_endpoint_probability": clean_endpoint_prob,
        "pyramid_loss_weights": pyramid_loss_weights,
        "loss_normalization": loss_normalization,
        "latest_frame_duplication_prob": latest_frame_duplication_prob,
        "self_conditioned_rollout": {
            "steps": self_conditioned_steps if self_conditioned_weight else 1,
            "weight": self_conditioned_weight,
            "first_prediction_detached": True,
            "frozen_vae_projection": project_self_conditioned_latent,
        },
        "train_split": "train",
        "selection_split": "valid",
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
            "resumed_from_parent": resume_optimizer_state,
        },
        "scheduler": {
            "name": "cosine restart",
            "warmup_fraction": float(args.warmup_fraction),
        },
        "seed": int(args.seed),
    }


def main():
    args = _parse_args()
    args.family_multipliers = parse_family_multipliers(
        args.family_multiplier
    )
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    protocol = continuation_protocol(args, world_size)

    init_path = Path(args.init_checkpoint)
    if not init_path.is_file():
        raise FileNotFoundError(str(init_path))
    vae_path = Path(args.vae_checkpoint)
    if not vae_path.is_file():
        raise FileNotFoundError(str(vae_path))
    parent_sha256 = _sha256(init_path)
    vae_sha256 = _sha256(vae_path)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    if args.pooled:
        if protocol["self_conditioned_rollout"]["weight"]:
            combined, sample_weights, dataset_sizes = (
                load_pooled_rollout_dataset(
                    args.data_root,
                    ratio=args.ratio,
                    future_steps=(
                        protocol["self_conditioned_rollout"]["steps"] - 1
                    ),
                )
            )
        else:
            combined, sample_weights, dataset_sizes = load_pooled_dataset(
                args.data_root, ratio=args.ratio
            )
        sample_weights = reweight_pooled_samples(
            sample_weights,
            dataset_sizes,
            args.family_multipliers,
        )
        sampler_type = pooled_sampler()
    else:
        combined, sample_weights, dataset_sizes = load_specialist_dataset(
            "lgs", args.data_root, ratio=args.ratio
        )
        sampler_type = specialist_sampler("lgs")
    sampler = sampler_type(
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

    model = build_specialist_model("lgs").to(local_rank)
    model.pyramid_loss_weights = protocol["pyramid_loss_weights"]
    model.loss_normalization = protocol["loss_normalization"]
    parent = torch.load(
        init_path,
        map_location="cuda:{}".format(local_rank),
        weights_only=False,
    )
    model.load_state_dict(
        _clean_state_dict(parent["model_state_dict"]), strict=True
    )
    parent_optimizer_state = None
    if protocol["optimizer"]["resumed_from_parent"]:
        if "optimizer_state_dict" not in parent:
            raise ValueError(
                "optimizer-state resume requires a parent optimizer_state_dict"
            )
        parent_optimizer_state = parent["optimizer_state_dict"]
    del parent

    rollout_vae = None
    if protocol["self_conditioned_rollout"]["frozen_vae_projection"]:
        from eval_rebuttal.modeling import build_vae

        rollout_vae = build_vae(
            vae_path, "cuda:{}".format(local_rank), strict=True
        )
        for parameter in rollout_vae.parameters():
            parameter.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=protocol["optimizer"]["betas"],
        eps=protocol["optimizer"]["eps"],
        weight_decay=args.weight_decay,
    )
    if parent_optimizer_state is not None:
        restore_adamw_state(
            optimizer,
            parent_optimizer_state,
            learning_rate=protocol["optimizer"]["learning_rate"],
            betas=protocol["optimizer"]["betas"],
            eps=protocol["optimizer"]["eps"],
            weight_decay=protocol["optimizer"]["weight_decay"],
        )
        del parent_optimizer_state
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.warmup_fraction * args.updates),
        num_training_steps=args.updates,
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
            "run={} parent={} updates={} lr={} data={}".format(
                args.run_name,
                parent_sha256,
                args.updates,
                args.learning_rate,
                dataset_sizes,
            ),
            flush=True,
        )

    epochs = args.updates // args.steps_per_epoch
    losses = np.zeros(epochs, dtype=np.float64)
    completed_updates = 0
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        for batch_index, batch in enumerate(loader):
            fields = [
                value.float().to(local_rank, non_blocking=True)
                for value in batch[:5]
            ]
            fields = duplicate_latest_context(
                fields, protocol["latest_frame_duplication_prob"]
            )
            noise_levels = [
                value.float().to(local_rank, non_blocking=True).pow(
                    protocol["flow_variable_powers"]["noise"]
                )
                for value in batch[6:10]
            ]
            times = [
                value.float().to(local_rank, non_blocking=True).pow(
                    protocol["flow_variable_powers"]["time"]
                )
                for value in batch[10:14]
            ]
            noise_levels, times = force_clean_endpoint(
                noise_levels,
                times,
                protocol["clean_endpoint_probability"],
            )
            optimizer.zero_grad(set_to_none=True)
            self_conditioned_weight = protocol[
                "self_conditioned_rollout"
            ]["weight"]
            sample_weights = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if self_conditioned_weight:
                    rollout_steps = protocol[
                        "self_conditioned_rollout"
                    ]["steps"]
                    original_batch_size = fields[0].shape[0]
                    future_targets = [
                        batch[14 + index].float().to(
                            local_rank, non_blocking=True
                        )
                        for index in range(rollout_steps - 1)
                    ]
                    fields = build_self_conditioned_training_fields(
                        model,
                        fields,
                        future_targets,
                        vae=rollout_vae,
                    )
                    noise_levels = [
                        torch.cat([value] * rollout_steps, dim=0)
                        for value in noise_levels
                    ]
                    times = [
                        torch.cat([value] * rollout_steps, dim=0)
                        for value in times
                    ]
                    sample_weights = torch.cat(
                        [
                            torch.ones(
                                original_batch_size,
                                device=fields[0].device,
                            ),
                            torch.full(
                                (original_batch_size * (rollout_steps - 1),),
                                self_conditioned_weight,
                                device=fields[0].device,
                            ),
                        ]
                    )
                loss = model(
                    *fields,
                    *noise_levels,
                    *times,
                    sample_weights=sample_weights,
                )
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            completed_updates += 1
            running_loss += loss.item()
            if rank == 0 and (batch_index + 1) % 100 == 0:
                print(
                    "epoch={}/{} batch={}/{} loss={:.6f} lr={:.3e}".format(
                        epoch + 1,
                        epochs,
                        batch_index + 1,
                        len(loader),
                        running_loss / (batch_index + 1),
                        scheduler.get_last_lr()[0],
                    ),
                    flush=True,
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
            save_epochs = {max(1, epochs // 2), epochs}
            if epoch + 1 in save_epochs:
                payload = {
                    "model_state_dict": _clean_state_dict(
                        model.state_dict()
                    ),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "epoch": epoch,
                    "optimizer_updates": completed_updates,
                    "loss": losses,
                    "experiment": protocol["experiment"],
                    "protocol": protocol,
                    "dataset_sizes": list(dataset_sizes),
                    "parent_checkpoint": {
                        "path": str(init_path.resolve()),
                        "sha256": parent_sha256,
                    },
                    "frozen_vae": {
                        "path": str(vae_path.resolve()),
                        "sha256": vae_sha256,
                        "used_via_cached_latents": True,
                    },
                }
                epoch_path = output_dir / "{}_epoch{:03d}.pth".format(
                    args.run_name, epoch + 1
                )
                _atomic_save(payload, epoch_path)
                _atomic_save(
                    payload,
                    output_dir / "{}_latest.pth".format(args.run_name),
                )


if __name__ == "__main__":
    main()
