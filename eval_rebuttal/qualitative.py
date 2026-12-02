#!/usr/bin/env python3
"""E8 same-sample trajectory and residual panels with shared color scales."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from eval_rebuttal.physical_time import (
    format_physical_duration,
    load_time_manifest,
)


def parse_assignments(values):
    assignments = []
    for value in values:
        if "=" not in value:
            raise ValueError("prediction must be NAME=PATH")
        name, path = value.split("=", 1)
        if not name or not path:
            raise ValueError("prediction must be NAME=PATH")
        assignments.append((name, Path(path)))
    return tuple(assignments)


def load_prediction_files(assignments):
    payloads = []
    for name, path in assignments:
        payload = torch.load(
            str(path), map_location="cpu", weights_only=False
        )
        payloads.append((name, path, payload))
    if not payloads:
        raise ValueError("at least one prediction file is required")

    reference = payloads[0][2]
    predictions = {}
    sources = {}
    for name, path, payload in payloads:
        if (
            payload["system"] != reference["system"]
            or payload["batch_index"] != reference["batch_index"]
        ):
            raise ValueError(
                "prediction files must use the same system and batch"
            )
        if payload["target"].shape != reference["target"].shape or not torch.equal(
            payload["target"], reference["target"]
        ):
            raise ValueError("prediction files must contain identical targets")
        if payload["prediction"].shape != reference["target"].shape:
            raise ValueError("prediction and target shapes must match")
        predictions[name] = payload["prediction"].float()
        sources[name] = str(path.resolve())
    return {
        "system": reference["system"],
        "batch_index": int(reference["batch_index"]),
        "target": reference["target"].float(),
        "predictions": predictions,
        "sources": sources,
    }


def _lead_title(system, lead, time_manifest):
    entry = time_manifest.get(system, {})
    duration_label = format_physical_duration(entry, lead)
    if duration_label is None:
        return "step {}".format(lead)
    return "step {} ({})".format(lead, duration_label)


def plot_qualitative(
    bundle,
    output,
    sample_index=0,
    channel=0,
    leads=(1, 5, 10, 20),
    time_manifest=None,
):
    target = bundle["target"]
    if sample_index < 0 or sample_index >= target.shape[0]:
        raise IndexError("sample index is outside the saved batch")
    if channel < 0 or channel >= target.shape[2]:
        raise IndexError("channel is outside the saved fields")
    invalid = [lead for lead in leads if lead < 1 or lead > target.shape[1]]
    if invalid:
        raise ValueError(
            "unavailable leads {}; saved range is 1..{}".format(
                invalid, target.shape[1]
            )
        )
    if time_manifest is None:
        time_manifest = {}

    model_names = list(bundle["predictions"])
    row_labels = ["Ground truth"]
    row_labels.extend(model_names)
    row_labels.extend("{} residual".format(name) for name in model_names)
    figure, axes = plt.subplots(
        len(row_labels),
        len(leads),
        figsize=(3.0 * len(leads), 2.5 * len(row_labels)),
        squeeze=False,
        constrained_layout=True,
    )

    for column, lead in enumerate(leads):
        index = lead - 1
        truth = target[sample_index, index, channel]
        predictions = [
            bundle["predictions"][name][sample_index, index, channel]
            for name in model_names
        ]
        field_min = min(
            tensor.min().item() for tensor in [truth] + predictions
        )
        field_max = max(
            tensor.max().item() for tensor in [truth] + predictions
        )
        residuals = [prediction - truth for prediction in predictions]
        residual_limit = max(
            (residual.abs().max().item() for residual in residuals),
            default=1.0,
        )
        if residual_limit == 0:
            residual_limit = 1.0

        fields = [truth] + predictions
        for row, field in enumerate(fields):
            axes[row, column].imshow(
                field.numpy(),
                cmap="viridis",
                vmin=field_min,
                vmax=field_max,
                origin="lower",
            )
        for offset, residual in enumerate(residuals):
            axes[len(fields) + offset, column].imshow(
                residual.numpy(),
                cmap="coolwarm",
                vmin=-residual_limit,
                vmax=residual_limit,
                origin="lower",
            )
        axes[0, column].set_title(
            _lead_title(bundle["system"], lead, time_manifest)
        )

    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(label)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(
        "{} — sample {}, channel {}".format(
            bundle["system"], sample_index, channel
        )
    )
    figure.savefig(output, dpi=220)
    plt.close(figure)


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Plot same-sample GT, model predictions, and residuals"
    )
    parser.add_argument(
        "--prediction",
        action="append",
        required=True,
        help="NAME=prediction-file; repeat for models",
    )
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--leads", default="1,5,10,20")
    parser.add_argument(
        "--time-manifest",
        default=str(Path(__file__).with_name("physical_time.json")),
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    assignments = parse_assignments(args.prediction)
    bundle = load_prediction_files(assignments)
    leads = tuple(int(value) for value in args.leads.split(","))
    time_manifest = load_time_manifest(args.time_manifest)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    plot_qualitative(
        bundle,
        output,
        sample_index=args.sample_index,
        channel=args.channel,
        leads=leads,
        time_manifest=time_manifest,
    )
    metadata = {
        "experiment": "E8-qualitative",
        "system": bundle["system"],
        "batch_index": bundle["batch_index"],
        "sample_index": args.sample_index,
        "channel": args.channel,
        "leads": list(leads),
        "prediction_sources": bundle["sources"],
        "shared_field_scale_across_models": True,
        "symmetric_residual_scale": True,
    }
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("wrote {} and {}".format(output, metadata_path))


if __name__ == "__main__":
    main()
