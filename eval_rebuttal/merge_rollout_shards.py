#!/usr/bin/env python3
"""Merge disjoint batch-window shards from one rollout protocol."""

import argparse
import json
from pathlib import Path

from eval_rebuttal.results import ResultLedger
from eval_rebuttal.systems import eligible_systems


_PROTOCOL_KEYS = (
    "data_root",
    "models",
    "vae_checkpoint",
    "systems",
    "physical_channels_by_system",
    "through",
    "report_leads",
    "metrics",
    "ratio",
    "batch_size",
    "nfe",
    "seed",
    "strict_checkpoint",
)


def _window(metadata):
    start = int(metadata.get("start_batch", 0))
    stop = int(metadata.get("max_batches", 0))
    if start < 0 or stop <= start:
        raise ValueError(
            "shards require a finite nonempty batch window; got [{}, {})".format(
                start, stop
            )
        )
    return start, stop


def merge_rollout_shards(paths):
    paths = tuple(Path(path) for path in paths)
    if not paths:
        raise ValueError("at least one rollout shard is required")
    ledgers = [ResultLedger.load(path) for path in paths]
    reference = ledgers[0]
    protocol = {
        key: reference.metadata.get(key) for key in _PROTOCOL_KEYS
    }
    for path, ledger in zip(paths[1:], ledgers[1:]):
        candidate = {
            key: ledger.metadata.get(key) for key in _PROTOCOL_KEYS
        }
        if candidate != protocol:
            raise ValueError(
                "protocol mismatch in shard {}".format(path.resolve())
            )

    ordered = sorted(
        (
            _window(ledger.metadata),
            path,
            ledger,
        )
        for path, ledger in zip(paths, ledgers)
    )
    if ordered[0][0][0] != 0:
        raise ValueError(
            "first batch window must start at zero; got {}".format(
                list(ordered[0][0])
            )
        )
    for previous, current in zip(ordered, ordered[1:]):
        if current[0][0] < previous[0][1]:
            raise ValueError(
                "overlapping batch windows: {} and {}".format(
                    list(previous[0]), list(current[0])
                )
            )
        if current[0][0] > previous[0][1]:
            raise ValueError(
                "gapped batch windows: {} and {}".format(
                    list(previous[0]), list(current[0])
                )
            )

    merged = ResultLedger(
        "dense-rollout-sharded",
        metadata={
            **protocol,
            "batch_windows": [list(window) for window, _, _ in ordered],
            "source_ledgers": [
                str(path.resolve()) for _, path, _ in ordered
            ],
            "source_metadata": [
                ledger.metadata for _, _, ledger in ordered
            ],
        },
    )
    for _, _, ledger in ordered:
        for row in ledger.batch_rows:
            merged.add_batch(
                row["system"],
                row["model"],
                row["lead"],
                row["metric"],
                row["value"],
                row["n_samples"],
            )
    return merged


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Merge disjoint dense-rollout batch-window shards"
    )
    parser.add_argument("--ledger", action="append", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    merged = merge_rollout_shards(args.ledger)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.save(output)
    max_lead = max(row["lead"] for row in merged.batch_rows)
    expected = {
        lead: tuple(system.name for system in eligible_systems(lead))
        for lead in range(1, max_lead + 1)
    }
    summary = {
        metric: merged.summarize(
            metric, expected_systems_by_lead=expected
        )
        for metric in merged.metric_names
    }
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("wrote {} and {}".format(output, summary_path))


if __name__ == "__main__":
    main()
