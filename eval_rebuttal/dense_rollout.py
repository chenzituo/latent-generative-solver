#!/usr/bin/env python3
"""E1/E2/E3 dense rollout evaluation with raw, denominator-safe results.

Example:
    python -m eval_rebuttal.dense_rollout \
      --model A3S_k00=models/sit_Small_vae_Large_k00_checkpoint_10.pth \
      --vae-checkpoint vae_models/sdvae16_Large_checkpoint_20.pth \
      --systems FNO-v3 --through 20 --output eval_rebuttal/results/a3s.json
"""

import argparse
import json
from pathlib import Path
import random
import subprocess

import numpy as np
import torch
from torch.utils.data import DataLoader

from eval_rebuttal.metrics import (
    historical_batch_relative_l2_error,
    log_spectral_distance,
    relative_l2_error,
    temporal_autocorrelation_error,
)
from eval_rebuttal.history_methods import MatchedBudgetLatentFlowStepper
from eval_rebuttal.modeling import (
    build_model,
    build_vae,
    infer_model_kind,
    parse_model_assignments,
)
from eval_rebuttal.results import ResultLedger
from eval_rebuttal.rollout import (
    FullResolutionLatentFlowStepper,
    LatentDirectStepper,
    LatentFlowStepper,
    PixelStepper,
    ReleaseManifoldLatentFlowStepper,
)
from eval_rebuttal.systems import (
    SYSTEMS,
    dense_leads,
    eligible_systems,
    reported_leads,
)
from pygpt_dataset import CompileTestDatasetLead, set_data_path


METRICS = (
    "l2re",
    "historical_batch_l2re",
    "log_spectral_distance",
    "temporal_autocorrelation_error_lag1",
)


def parse_metric_names(value):
    names = tuple(name.strip() for name in value.split(",") if name.strip())
    unknown = sorted(set(names) - set(METRICS))
    if not names or unknown:
        raise ValueError("unknown metrics: {}".format(", ".join(unknown)))
    return names


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Dense L2RE, spectral, and temporal rollout evaluation"
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model assignment NAME=CHECKPOINT; repeat for multiple models",
    )
    parser.add_argument(
        "--vae-checkpoint",
        help="PhyVAE checkpoint, required for latent-space models",
    )
    parser.add_argument(
        "--systems",
        default="all",
        help="Comma-separated paper system names, or 'all'",
    )
    parser.add_argument("--data-root", default="<DATA_ROOT>")
    parser.add_argument(
        "--split",
        choices=("valid", "test"),
        default="test",
        help="Held-out split to evaluate; use valid for checkpoint selection",
    )
    parser.add_argument("--through", type=int, default=20)
    parser.add_argument(
        "--report-leads",
        default="dense",
        help="'dense' or comma-separated endpoints such as 1,5,10,20,40",
    )
    parser.add_argument(
        "--metrics",
        default=",".join(METRICS),
        help="Comma-separated metric names",
    )
    parser.add_argument("--ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--start-batch",
        type=int,
        default=0,
        help="Skip batches below this zero-based index",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Exclusive batch-index upper bound; zero evaluates to the end",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--nfe", type=int, default=20)
    parser.add_argument(
        "--rollout-relaxation",
        type=float,
        default=1.0,
        help="Blend each LGS endpoint with its current latent; validation-tunable.",
    )
    parser.add_argument(
        "--latent-state-transition",
        choices=("release-manifold", "direct-latent"),
        default="release-manifold",
        help=(
            "LGS autoregressive state transition. 'release-manifold' "
            "reproduces the submitted decode/re-encode evaluator."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--allow-partial-checkpoint",
        action="store_true",
        help="Allow missing/unexpected checkpoint keys; default is strict",
    )
    parser.add_argument(
        "--save-predictions",
        help="Optional directory for per-batch prediction/target tensors",
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _select_systems(value):
    if value == "all":
        return SYSTEMS
    requested = [name.strip() for name in value.split(",") if name.strip()]
    by_name = {system.name: system for system in SYSTEMS}
    unknown = sorted(set(requested) - set(by_name))
    if unknown:
        raise ValueError("unknown systems: {}".format(", ".join(unknown)))
    return tuple(by_name[name] for name in requested)


def _ground_truth(batch, leads, device):
    truth = {1: batch[4].float().to(device, non_blocking=True)}
    extra_leads = [step for step in leads if step > 1]
    for offset, step in enumerate(extra_leads):
        truth[step] = batch[5 + offset].float().to(
            device, non_blocking=True
        )
    return truth


def _initial_pixel_state(batch, device):
    return tuple(
        batch[index].float().to(device, non_blocking=True)
        for index in range(4)
    )


@torch.no_grad()
def _initial_latent_state(vae, pixel_state):
    latents = []
    with torch.amp.autocast(
        "cuda",
        dtype=torch.bfloat16,
        enabled=pixel_state[0].is_cuda,
    ):
        for frame in pixel_state:
            latent, _ = vae.encode(frame)
            latents.append(latent.detach())
    return tuple(latents)


def _make_stepper(
    model,
    kind,
    nfe,
    vae=None,
    latent_state_transition="release-manifold",
    rollout_relaxation=1.0,
):
    if kind == "matched-history-flow":
        return MatchedBudgetLatentFlowStepper(model, nfe=nfe)
    if kind == "a1-flow":
        return FullResolutionLatentFlowStepper(model, nfe=nfe)
    if kind in ("lgs-flow", "a2s-flow"):
        if latent_state_transition == "release-manifold":
            if vae is None:
                raise ValueError("release-manifold rollout requires a VAE")
            return ReleaseManifoldLatentFlowStepper(
                model, vae, nfe=nfe, relaxation=rollout_relaxation
            )
        return LatentFlowStepper(
            model, nfe=nfe, relaxation=rollout_relaxation
        )
    if kind == "a4s-direct":
        return LatentDirectStepper(model)
    return PixelStepper(model)


def evaluate_with_matched_numpy_sampling(assignments, evaluate):
    """Replay the same dataset-sampling RNG stream for every model."""
    initial_state = np.random.get_state()
    for assignment in assignments:
        np.random.set_state(initial_state)
        evaluate(assignment)


def batch_index_is_selected(batch_index, start_batch, max_batches):
    """Return whether an index falls in the requested half-open window."""
    if start_batch < 0:
        raise ValueError("start_batch must be nonnegative")
    if max_batches < 0:
        raise ValueError("max_batches must be nonnegative")
    if max_batches and max_batches < start_batch:
        raise ValueError("max_batches must be at least start_batch")
    return (
        batch_index >= start_batch
        and (not max_batches or batch_index < max_batches)
    )


def _save_batch_predictions(
    directory, model_name, system_name, batch_index, predictions, targets
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    safe_model = model_name.replace("/", "_")
    safe_system = system_name.replace("/", "_")
    torch.save(
        {
            "model": model_name,
            "system": system_name,
            "batch_index": batch_index,
            "prediction": torch.stack(predictions, dim=1).cpu(),
            "target": torch.stack(targets, dim=1).cpu(),
        },
        directory / "{}__{}__batch{:04d}.pt".format(
            safe_model, safe_system, batch_index
        ),
    )


def _compile_test_dataset(system, args, dataset_leads):
    try:
        return CompileTestDatasetLead(
            ratio=args.ratio,
            subcat=getattr(args, "split", "test"),
            toggle=system.toggle,
            lead=dataset_leads,
            include_static=False,
        )
    except ZeroDivisionError as error:
        raise ValueError(
            "{} has zero samples at ratio={}; increase --ratio".format(
                system.name, args.ratio
            )
        ) from error


def _evaluate_model_on_system(
    ledger, model_name, model, kind, vae, system, args
):
    rollout_leads = dense_leads(system, args.through)
    report_leads = reported_leads(
        system, args.through, args.requested_report_leads
    )
    extra_leads = [lead - 1 for lead in report_leads if lead > 1]
    dataset_leads = extra_leads if extra_leads else 0
    combined, _, sizes = _compile_test_dataset(
        system, args, dataset_leads
    )
    loader = DataLoader(
        combined,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )
    print(
        "system={} toggle={} samples={} rollout=1..{} report={}".format(
            system.name,
            system.toggle,
            sum(sizes),
            rollout_leads[-1],
            list(report_leads),
        ),
        flush=True,
    )

    stepper = _make_stepper(
        model,
        kind,
        args.nfe,
        vae=vae,
        latent_state_transition=args.latent_state_transition,
        rollout_relaxation=args.rollout_relaxation,
    )
    is_latent = kind in (
        "lgs-flow",
        "a1-flow",
        "a2s-flow",
        "a4s-direct",
        "matched-history-flow",
    )

    for batch_index, batch in enumerate(loader):
        if args.max_batches and batch_index >= args.max_batches:
            break
        if not batch_index_is_selected(
            batch_index, args.start_batch, args.max_batches
        ):
            continue
        truth = _ground_truth(batch, report_leads, args.device)
        pixel_state = _initial_pixel_state(batch, args.device)
        if is_latent:
            state = _initial_latent_state(vae, pixel_state)
        else:
            state = pixel_state

        predictions = []
        targets = []
        with torch.amp.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=args.device.startswith("cuda"),
        ):
            for lead in rollout_leads:
                state, latent_or_pixel = stepper.step(state)
                if lead not in report_leads:
                    continue
                if is_latent:
                    prediction = vae.decode(latent_or_pixel).float()
                else:
                    prediction = latent_or_pixel.float()
                target = truth[lead]
                predictions.append(prediction.detach())
                targets.append(target)
                n_samples = prediction.shape[0]

                if "l2re" in args.metric_names:
                    ledger.add_batch(
                        system.name,
                        model_name,
                        lead,
                        "l2re",
                        relative_l2_error(prediction, target).item(),
                        n_samples,
                    )
                if "historical_batch_l2re" in args.metric_names:
                    ledger.add_batch(
                        system.name,
                        model_name,
                        lead,
                        "historical_batch_l2re",
                        historical_batch_relative_l2_error(
                            prediction, target
                        ).item(),
                        n_samples,
                    )
                if "log_spectral_distance" in args.metric_names:
                    ledger.add_batch(
                        system.name,
                        model_name,
                        lead,
                        "log_spectral_distance",
                        log_spectral_distance(
                            prediction[:, : system.n_physical_channels],
                            target[:, : system.n_physical_channels],
                        ).item(),
                        n_samples,
                    )
                if (
                    "temporal_autocorrelation_error_lag1"
                    in args.metric_names
                    and lead >= 2
                ):
                    prediction_sequence = torch.stack(
                        predictions, dim=1
                    )[:, :, : system.n_physical_channels]
                    target_sequence = torch.stack(
                        targets, dim=1
                    )[:, :, : system.n_physical_channels]
                    ledger.add_batch(
                        system.name,
                        model_name,
                        lead,
                        "temporal_autocorrelation_error_lag1",
                        temporal_autocorrelation_error(
                            prediction_sequence,
                            target_sequence,
                            lag=1,
                        ).item(),
                        n_samples,
                    )

        if args.save_predictions:
            _save_batch_predictions(
                args.save_predictions,
                model_name,
                system.name,
                batch_index,
                predictions,
                targets,
            )
        print(
            "  batch={}/{} complete".format(batch_index + 1, len(loader)),
            flush=True,
        )


def _write_summary(ledger, output_path, through):
    expected = {
        lead: tuple(system.name for system in eligible_systems(lead))
        for lead in range(1, through + 1)
    }
    metrics = ledger.metric_names
    summary = {
        metric: ledger.summarize(
            metric, expected_systems_by_lead=expected
        )
        for metric in metrics
    }
    summary_path = Path(output_path).with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary_path


def main():
    args = _parse_args()
    args.metric_names = parse_metric_names(args.metrics)
    if args.report_leads == "dense":
        args.requested_report_leads = None
    else:
        args.requested_report_leads = tuple(
            int(value)
            for value in args.report_leads.split(",")
            if value.strip()
        )
    if (
        args.requested_report_leads is not None
        and "temporal_autocorrelation_error_lag1" in args.metric_names
    ):
        raise ValueError(
            "lag-1 autocorrelation requires dense report leads"
        )
    assignments = parse_model_assignments(args.model)
    selected_systems = _select_systems(args.systems)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA is unavailable")
        torch.cuda.manual_seed_all(args.seed)
    set_data_path(args.data_root)

    metadata = {
        "git_commit": _git_commit(),
        "data_root": str(Path(args.data_root).resolve()),
        "split": args.split,
        "models": [
            {"name": name, "checkpoint": str(Path(path).resolve())}
            for name, path in assignments
        ],
        "vae_checkpoint": (
            str(Path(args.vae_checkpoint).resolve())
            if args.vae_checkpoint
            else None
        ),
        "systems": [system.name for system in selected_systems],
        "physical_channels_by_system": {
            system.name: system.n_physical_channels
            for system in selected_systems
        },
        "through": args.through,
        "report_leads": (
            "dense"
            if args.requested_report_leads is None
            else list(args.requested_report_leads)
        ),
        "metrics": list(args.metric_names),
        "ratio": args.ratio,
        "batch_size": args.batch_size,
        "start_batch": args.start_batch,
        "max_batches": args.max_batches,
        "nfe": args.nfe,
        "rollout_relaxation": args.rollout_relaxation,
        "latent_state_transition": args.latent_state_transition,
        "device": args.device,
        "seed": args.seed,
        "strict_checkpoint": not args.allow_partial_checkpoint,
    }
    ledger = ResultLedger("dense-rollout", metadata=metadata)

    def evaluate_assignment(assignment):
        model_name, checkpoint = assignment
        kind = infer_model_kind(model_name)
        is_latent = kind in (
            "lgs-flow",
            "a1-flow",
            "a2s-flow",
            "a4s-direct",
            "matched-history-flow",
        )
        if is_latent and not args.vae_checkpoint:
            raise ValueError(
                "--vae-checkpoint is required for {}".format(model_name)
            )
        model = build_model(
            model_name,
            checkpoint,
            args.device,
            strict=not args.allow_partial_checkpoint,
        )
        vae = (
            build_vae(
                args.vae_checkpoint,
                args.device,
                strict=not args.allow_partial_checkpoint,
            )
            if is_latent
            else None
        )
        for system in selected_systems:
            _evaluate_model_on_system(
                ledger, model_name, model, kind, vae, system, args
            )
        del model
        if vae is not None:
            del vae
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    evaluate_with_matched_numpy_sampling(assignments, evaluate_assignment)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.save(output_path)
    summary_path = _write_summary(ledger, output_path, args.through)
    print("saved raw ledger: {}".format(output_path))
    print("saved summary: {}".format(summary_path))


if __name__ == "__main__":
    main()
