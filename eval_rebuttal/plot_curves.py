#!/usr/bin/env python3
"""Create aggregate and per-system E1/E2/E3 curves from a raw ledger."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_rebuttal.results import ResultLedger
from eval_rebuttal.systems import SYSTEMS, eligible_systems


METRIC_LABELS = {
    "l2re": "Relative L2 error",
    "log_spectral_distance": "Log spectral distance",
    "temporal_autocorrelation_error_lag1": "Lag-1 autocorrelation error",
}


def build_curve_data(ledger, metric, expected_systems_by_lead):
    return {
        "metric": metric,
        "aggregate": ledger.summarize(
            metric, expected_systems_by_lead=expected_systems_by_lead
        ),
        "per_system": ledger.system_means(metric),
    }


def _selected_rows(rows, models):
    if not models:
        return rows
    selected = set(models)
    return [row for row in rows if row["model"] in selected]


def format_denominator_segments(rows):
    """Compact the per-lead evaluated-system count for figure captions."""
    by_lead = {}
    for row in rows:
        lead = int(row["lead"])
        count = int(row["n_systems"])
        if lead in by_lead and by_lead[lead] != count:
            raise ValueError("models disagree on denominator at lead {}".format(lead))
        by_lead[lead] = count
    if not by_lead:
        return ""
    ordered = sorted(by_lead.items())
    segments = []
    start, previous, count = ordered[0][0], ordered[0][0], ordered[0][1]
    for lead, next_count in ordered[1:]:
        if lead == previous + 1 and next_count == count:
            previous = lead
            continue
        segments.append((start, previous, count))
        start, previous, count = lead, lead, next_count
    segments.append((start, previous, count))
    labels = []
    for start, stop, count in segments:
        if start == stop:
            horizon = "step {}".format(start)
        else:
            horizon = "steps {}–{}".format(start, stop)
        labels.append("n={} ({})".format(count, horizon))
    return "Eligible systems: " + ", ".join(labels)


def _plot_aggregate(rows, metric, output):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["model"]].append(row)
    figure, axis = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    for model, model_rows in sorted(grouped.items()):
        model_rows.sort(key=lambda row: row["lead"])
        axis.plot(
            [row["lead"] for row in model_rows],
            [row["mean"] for row in model_rows],
            marker="o",
            markersize=3,
            linewidth=1.8,
            label=model,
        )
    axis.set_xlabel("Rollout step")
    axis.set_ylabel(METRIC_LABELS.get(metric, metric))
    axis.set_title(format_denominator_segments(rows), fontsize=8)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.savefig(output, dpi=220)
    plt.close(figure)


def _plot_per_system(rows, metric, output):
    system_order = [system.name for system in SYSTEMS]
    present = {row["system"] for row in rows}
    systems = [name for name in system_order if name in present]
    columns = 4
    row_count = (len(systems) + columns - 1) // columns
    figure, axes = plt.subplots(
        row_count,
        columns,
        figsize=(3.3 * columns, 2.6 * row_count),
        squeeze=False,
        sharex=False,
        sharey=False,
        constrained_layout=True,
    )
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["system"], row["model"])].append(row)
    for axis, system in zip(axes.flat, systems):
        models = sorted(
            model for candidate_system, model in grouped if candidate_system == system
        )
        for model in models:
            model_rows = sorted(
                grouped[(system, model)], key=lambda row: row["lead"]
            )
            axis.plot(
                [row["lead"] for row in model_rows],
                [row["mean"] for row in model_rows],
                linewidth=1.4,
                label=model,
            )
        axis.set_title(system)
        axis.grid(alpha=0.2)
    for axis in axes.flat[len(systems):]:
        axis.set_visible(False)
    if systems:
        axes.flat[0].legend(frameon=False, fontsize=7)
    figure.supxlabel("Rollout step")
    figure.supylabel(METRIC_LABELS.get(metric, metric))
    figure.savefig(output, dpi=220)
    plt.close(figure)


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Plot denominator-safe dense rollout curves"
    )
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--metric", default="l2re")
    parser.add_argument(
        "--model", action="append", help="Optional model filter; repeat"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-system-output")
    return parser.parse_args()


def main():
    args = _parse_args()
    ledger = ResultLedger.load(args.ledger)
    observed = ledger.system_means(args.metric)
    if not observed:
        raise ValueError("ledger has no metric {}".format(args.metric))
    max_lead = max(row["lead"] for row in observed)
    expected = {
        lead: tuple(system.name for system in eligible_systems(lead))
        for lead in range(1, max_lead + 1)
    }
    data = build_curve_data(ledger, args.metric, expected)
    data["aggregate"] = _selected_rows(data["aggregate"], args.model)
    data["per_system"] = _selected_rows(data["per_system"], args.model)
    if not data["aggregate"]:
        raise ValueError("model filter selected no rows")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    _plot_aggregate(data["aggregate"], args.metric, output)
    if args.per_system_output:
        per_system_output = Path(args.per_system_output)
        per_system_output.parent.mkdir(parents=True, exist_ok=True)
        _plot_per_system(
            data["per_system"], args.metric, per_system_output
        )
    data_path = output.with_suffix(".data.json")
    data_path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("wrote {} and {}".format(output, data_path))


if __name__ == "__main__":
    main()
