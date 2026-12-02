#!/usr/bin/env python3
"""Merge independently evaluated model ledgers without losing provenance."""

import argparse
import json
from pathlib import Path

from eval_rebuttal.results import ResultLedger
from eval_rebuttal.systems import eligible_systems


def merge_ledgers(paths):
    paths = tuple(Path(path) for path in paths)
    if not paths:
        raise ValueError("at least one ledger is required")
    ledgers = [ResultLedger.load(path) for path in paths]
    merged = ResultLedger(
        "dense-rollout-merged",
        metadata={
            "source_ledgers": [str(path.resolve()) for path in paths],
            "source_metadata": [
                ledger.metadata for ledger in ledgers
            ],
        },
    )
    seen_result_groups = set()
    for ledger in ledgers:
        ledger_groups = {
            (
                row["system"],
                row["model"],
                row["lead"],
                row["metric"],
            )
            for row in ledger.batch_rows
        }
        overlap = seen_result_groups & ledger_groups
        if overlap:
            raise ValueError(
                "overlapping results across ledgers: {}".format(
                    sorted(overlap)
                )
            )
        seen_result_groups.update(ledger_groups)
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
        description="Merge per-model dense rollout ledgers"
    )
    parser.add_argument("--ledger", action="append", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    merged = merge_ledgers(args.ledger)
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
