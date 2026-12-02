#!/usr/bin/env python3
"""E6 full-transition latency, memory, parameter, and FLOP profiling."""

import argparse
import json
from pathlib import Path
import statistics

import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader

from eval_rebuttal.dense_rollout import (
    _git_commit,
    _initial_latent_state,
    _initial_pixel_state,
    _make_stepper,
)
from eval_rebuttal.modeling import (
    build_model,
    build_vae,
    infer_model_kind,
    parse_model_assignments,
)
from eval_rebuttal.systems import SYSTEMS
from pygpt_dataset import CompileTestDatasetLead, set_data_path


LATENT_KINDS = (
    "lgs-flow",
    "a1-flow",
    "a2s-flow",
    "a4s-direct",
    "matched-history-flow",
)
FLOW_KINDS = (
    "lgs-flow",
    "a1-flow",
    "a2s-flow",
    "matched-history-flow",
)


def parameter_counts(model):
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }


def per_sample_gflops(counted_flops, batch_size):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    return counted_flops / batch_size / 1.0e9


def nfe_for_model_kind(model_kind, requested_nfe):
    return requested_nfe if model_kind in FLOW_KINDS else 1


def validate_profile_report(report):
    required = (
        "model",
        "model_kind",
        "batch_size",
        "precision",
        "nfe_per_physical_step",
        "parameters",
        "components",
        "peak_memory",
    )
    missing = [key for key in required if key not in report]
    if missing:
        raise ValueError("profile report missing: {}".format(missing))
    if report["model_kind"] in LATENT_KINDS:
        component_missing = [
            key
            for key in ("latent_step", "decoded_step")
            if key not in report["components"]
        ]
        if component_missing:
            raise ValueError(
                "latent profile missing components: {}".format(
                    component_missing
                )
            )


def _autocast(function):
    def wrapped():
        with torch.no_grad(), torch.amp.autocast(
            "cuda", dtype=torch.bfloat16
        ):
            return function()

    return wrapped


def _time_cuda(function, warmup, iterations):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    elapsed = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        elapsed.append(start.elapsed_time(end))
    return {
        "mean_ms": sum(elapsed) / len(elapsed),
        "median_ms": statistics.median(elapsed),
        "min_ms": min(elapsed),
        "max_ms": max(elapsed),
        "warmup": warmup,
        "iterations": iterations,
    }


def _count_flops(function, batch_size):
    torch.cuda.synchronize()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        with_flops=True,
        record_shapes=True,
    ) as profiler:
        function()
        torch.cuda.synchronize()
    counted = sum(
        int(event.flops or 0) for event in profiler.key_averages()
    )
    return {
        "counted_flops": counted,
        "counted_gflops_per_sample": per_sample_gflops(
            counted, batch_size
        ),
    }


def _measure_peak_memory(function):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    function()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return {
        "baseline_allocated_bytes": baseline,
        "allocated_bytes": peak,
        "incremental_peak_bytes": max(0, peak - baseline),
        "allocated_gib": peak / (1024.0 ** 3),
        "incremental_peak_gib": max(0, peak - baseline) / (1024.0 ** 3),
    }


def _component(function, batch_size, warmup, iterations, count_flops=True):
    result = _time_cuda(function, warmup, iterations)
    if count_flops:
        result.update(_count_flops(function, batch_size))
    return result


def _first_batch(system_name, ratio, batch_size, num_workers):
    by_name = {system.name: system for system in SYSTEMS}
    if system_name not in by_name:
        raise ValueError("unknown system: {}".format(system_name))
    system = by_name[system_name]
    combined, _, sizes = CompileTestDatasetLead(
        ratio=ratio,
        subcat="test",
        toggle=system.toggle,
        lead=0,
        include_static=False,
    )
    if sum(sizes) == 0:
        raise ValueError(
            "ratio {} selected no samples for {}; increase --ratio".format(
                ratio, system_name
            )
        )
    loader = DataLoader(
        combined,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return next(iter(loader)), sum(sizes)


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Profile one complete autoregressive physical transition"
    )
    parser.add_argument(
        "--model",
        required=True,
        help="One NAME=CHECKPOINT assignment",
    )
    parser.add_argument("--vae-checkpoint")
    parser.add_argument("--system", default="FNO-v3")
    parser.add_argument("--data-root", default="<DATA_ROOT>")
    parser.add_argument("--ratio", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--nfe", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--allow-partial-checkpoint", action="store_true")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _profile(args):
    if not args.device.startswith("cuda"):
        raise ValueError("E6 profiling requires a CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if args.warmup < 0 or args.iterations < 1:
        raise ValueError("warmup must be nonnegative and iterations positive")

    assignment = parse_model_assignments([args.model])
    model_name, checkpoint = assignment[0]
    kind = infer_model_kind(model_name)
    is_latent = kind in LATENT_KINDS
    if is_latent and not args.vae_checkpoint:
        raise ValueError(
            "--vae-checkpoint is required for latent-space models"
        )

    set_data_path(args.data_root)
    batch, available_samples = _first_batch(
        args.system, args.ratio, args.batch_size, args.num_workers
    )
    actual_batch_size = batch[0].shape[0]
    strict = not args.allow_partial_checkpoint
    model = build_model(
        model_name, checkpoint, args.device, strict=strict
    )
    vae = (
        build_vae(args.vae_checkpoint, args.device, strict=strict)
        if is_latent
        else None
    )
    pixel_state = _initial_pixel_state(batch, args.device)
    stepper = _make_stepper(model, kind, args.nfe)
    components = {}

    if is_latent:
        encode_cache = _autocast(
            lambda: _initial_latent_state(vae, pixel_state)
        )
        state = encode_cache()
        latent_step = _autocast(lambda: stepper.step(state))
        _, example_latent = latent_step()
        decode = _autocast(lambda: vae.decode(example_latent))
        decoded_step = _autocast(
            lambda: vae.decode(stepper.step(state)[1])
        )

        components["initial_four_frame_encode"] = _component(
            encode_cache,
            actual_batch_size,
            args.warmup,
            args.iterations,
        )
        components["per_frame_encode"] = dict(
            components["initial_four_frame_encode"]
        )
        for key in ("mean_ms", "median_ms", "min_ms", "max_ms"):
            components["per_frame_encode"][key] /= 4.0
        for key in ("counted_flops", "counted_gflops_per_sample"):
            components["per_frame_encode"][key] /= 4.0
        components["latent_step"] = _component(
            latent_step,
            actual_batch_size,
            args.warmup,
            args.iterations,
        )
        components["decode"] = _component(
            decode,
            actual_batch_size,
            args.warmup,
            args.iterations,
        )
        components["decoded_step"] = _component(
            decoded_step,
            actual_batch_size,
            args.warmup,
            args.iterations,
        )
        peak_memory = _measure_peak_memory(decoded_step)
        effective_nfe = nfe_for_model_kind(kind, args.nfe)
        codec_parameters = parameter_counts(vae)
        parameters = parameter_counts(model)
        parameters["active"] = parameters["total"]
    else:
        state = pixel_state
        pixel_step = _autocast(lambda: stepper.step(state))
        components["pixel_step"] = _component(
            pixel_step,
            actual_batch_size,
            args.warmup,
            args.iterations,
        )
        components["decoded_step"] = dict(components["pixel_step"])
        peak_memory = _measure_peak_memory(pixel_step)
        effective_nfe = 1
        codec_parameters = None
        parameters = parameter_counts(model)
        parameters["active"] = parameters["total"]

    report = {
        "schema_version": 1,
        "experiment": "E6-full-pipeline-profile",
        "model": model_name,
        "model_kind": kind,
        "checkpoint": str(Path(checkpoint).resolve()),
        "vae_checkpoint": (
            str(Path(args.vae_checkpoint).resolve())
            if args.vae_checkpoint
            else None
        ),
        "system": args.system,
        "available_samples": available_samples,
        "batch_size": actual_batch_size,
        "precision": "bfloat16-autocast",
        "device": args.device,
        "device_name": torch.cuda.get_device_name(args.device),
        "git_commit": _git_commit(),
        "strict_checkpoint": strict,
        "nfe_per_physical_step": effective_nfe,
        "parameters": parameters,
        "codec_parameters": codec_parameters,
        "components": components,
        "peak_memory": peak_memory,
        "deployment_accounting": {
            "initial_cache_construction": "encode four observed frames once",
            "encode_per_autoregressive_step": False,
            "latent_only_step": "predictor integration only",
            "decoded_step": "predictor integration plus one decode",
        },
        "flop_counting_note": (
            "FLOPs are operator counts reported by torch.profiler. "
            "Unsupported fused kernels, including some attention kernels, "
            "may be omitted; latency is the authoritative end-to-end measure."
        ),
    }
    validate_profile_report(report)
    return report


def main():
    args = _parse_args()
    report = _profile(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("wrote {}".format(output))
    print(
        "model={} nfe={} decoded_ms={:.3f} peak_GiB={:.3f}".format(
            report["model"],
            report["nfe_per_physical_step"],
            report["components"]["decoded_step"]["mean_ms"],
            report["peak_memory"]["allocated_gib"],
        )
    )


if __name__ == "__main__":
    main()
