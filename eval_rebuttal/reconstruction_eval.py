#!/usr/bin/env python3
"""E7 per-system PhyVAE reconstruction evaluation."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from eval_rebuttal.dense_rollout import _git_commit, _select_systems
from eval_rebuttal.metrics import log_spectral_distance, relative_l2_error
from eval_rebuttal.modeling import build_vae
from eval_rebuttal.results import ResultLedger
from pygpt_dataset import CompileTestDatasetLead, set_data_path


@torch.no_grad()
def reconstruct(vae, frame):
    latent, _ = vae.encode(frame)
    return vae.decode(latent)


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Measure per-system PhyVAE reconstruction quality"
    )
    parser.add_argument("--vae-checkpoint", required=True)
    parser.add_argument("--model-name", default="PhyVAE-c16")
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--systems", default="all")
    parser.add_argument("--data-root", default="<DATA_ROOT>")
    parser.add_argument("--ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-partial-checkpoint", action="store_true")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but unavailable")
        torch.cuda.manual_seed_all(args.seed)
    set_data_path(args.data_root)
    selected_systems = _select_systems(args.systems)
    strict = not args.allow_partial_checkpoint
    vae = build_vae(
        args.vae_checkpoint,
        args.device,
        d_latent=args.latent_dim,
        strict=strict,
    )
    ledger = ResultLedger(
        "vae-reconstruction",
        metadata={
            "git_commit": _git_commit(),
            "vae_checkpoint": str(Path(args.vae_checkpoint).resolve()),
            "model_name": args.model_name,
            "latent_dim": args.latent_dim,
            "systems": [system.name for system in selected_systems],
            "data_root": str(Path(args.data_root).resolve()),
            "ratio": args.ratio,
            "batch_size": args.batch_size,
            "max_batches": args.max_batches,
            "seed": args.seed,
            "strict_checkpoint": strict,
        },
    )

    for system in selected_systems:
        dataset, _, sizes = CompileTestDatasetLead(
            ratio=args.ratio,
            subcat="test",
            toggle=system.toggle,
            lead=0,
            include_static=False,
        )
        if sum(sizes) == 0:
            raise ValueError(
                "ratio {} selected no samples for {}".format(
                    args.ratio, system.name
                )
            )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.device.startswith("cuda"),
        )
        for batch_index, batch in enumerate(loader):
            if args.max_batches and batch_index >= args.max_batches:
                break
            target = batch[4].float().to(
                args.device, non_blocking=True
            )
            with torch.amp.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=args.device.startswith("cuda"),
            ):
                prediction = reconstruct(vae, target).float()
            n_samples = target.shape[0]
            ledger.add_batch(
                system.name,
                args.model_name,
                0,
                "l2re",
                relative_l2_error(prediction, target).item(),
                n_samples,
            )
            ledger.add_batch(
                system.name,
                args.model_name,
                0,
                "log_spectral_distance",
                log_spectral_distance(
                    prediction[:, : system.n_physical_channels],
                    target[:, : system.n_physical_channels],
                ).item(),
                n_samples,
            )
        print(
            "system={} samples={} batches={}".format(
                system.name,
                sum(sizes),
                min(len(loader), args.max_batches)
                if args.max_batches
                else len(loader),
            ),
            flush=True,
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ledger.save(output)
    expected = {
        0: tuple(system.name for system in selected_systems)
    }
    summary = {
        metric: ledger.summarize(
            metric, expected_systems_by_lead=expected
        )
        for metric in ledger.metric_names
    }
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("wrote {} and {}".format(output, summary_path))


if __name__ == "__main__":
    main()
