#!/usr/bin/env python3
"""E5 join accuracy, token count, latency, memory, and parameter results."""

import argparse
import csv
import json
from pathlib import Path

from eval_rebuttal.history_methods import matched_budget_uniform_schedule
from eval_rebuttal.pyramid_audit import pyramid_token_accounting
from eval_rebuttal.results import ResultLedger
from eval_rebuttal.systems import eligible_systems


def _field_tokens(model):
    normalized = model.upper()
    if normalized == "A1":
        return 4 * 16 * 16
    if normalized in ("E5B-UNIFORM", "UNIFORM-HISTORY"):
        return matched_budget_uniform_schedule().field_tokens
    if (
        normalized == "LGS"
        or normalized.startswith("A3S")
        or normalized in ("A2S", "A4S")
    ):
        return pyramid_token_accounting()["pyramid_tokens"]
    return None


def build_comparison(
    ledger,
    profiles,
    models,
    metric,
    lead,
    expected_systems,
):
    summaries = {
        row["model"]: row
        for row in ledger.summarize(
            metric,
            expected_systems_by_lead={int(lead): expected_systems},
        )
        if row["lead"] == int(lead)
    }
    rows = []
    for model in models:
        accuracy = summaries.get(model)
        profile = profiles.get(model)
        decoded = (
            profile["components"]["decoded_step"] if profile else None
        )
        batch_size = profile["batch_size"] if profile else None
        decoded_ms = decoded["mean_ms"] if decoded else None
        rows.append(
            {
                "model": model,
                "lead": int(lead),
                "metric": metric,
                "metric_mean": accuracy["mean"] if accuracy else None,
                "n_systems": accuracy["n_systems"] if accuracy else 0,
                "expected_n_systems": len(expected_systems),
                "missing_systems": (
                    accuracy["missing_systems"]
                    if accuracy
                    else sorted(expected_systems)
                ),
                "accuracy_complete": (
                    accuracy["complete"] if accuracy else False
                ),
                "field_tokens": _field_tokens(model),
                "decoded_ms": decoded_ms,
                "profile_batch_size": batch_size,
                "throughput_samples_per_second": (
                    batch_size * 1000.0 / decoded_ms
                    if decoded_ms
                    else None
                ),
                "peak_memory_gib": (
                    profile["peak_memory"]["allocated_gib"]
                    if profile
                    else None
                ),
                "active_parameters": (
                    profile["parameters"]["active"] if profile else None
                ),
                "total_parameters": (
                    profile["parameters"]["total"] if profile else None
                ),
                "nfe_per_physical_step": (
                    profile["nfe_per_physical_step"]
                    if profile
                    else None
                ),
                "profile_available": profile is not None,
            }
        )
    return rows


def _assignment(value):
    if "=" not in value:
        raise ValueError("profile must be NAME=PATH")
    name, path = value.split("=", 1)
    return name, path


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Build the E5 pyramid accuracy/compute comparison"
    )
    parser.add_argument("--ledger", required=True)
    parser.add_argument(
        "--profile",
        action="append",
        default=[],
        help="NAME=profile.json; repeat for each model",
    )
    parser.add_argument(
        "--models", default="LGS,A1,A2S", help="Comma-separated display names"
    )
    parser.add_argument("--metric", default="l2re")
    parser.add_argument("--lead", type=int, default=10)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    ledger = ResultLedger.load(args.ledger)
    profile_sources = dict(_assignment(value) for value in args.profile)
    profiles = {
        name: json.loads(Path(path).read_text(encoding="utf-8"))
        for name, path in profile_sources.items()
    }
    models = tuple(
        model.strip() for model in args.models.split(",") if model.strip()
    )
    expected = tuple(
        system.name for system in eligible_systems(args.lead)
    )
    rows = build_comparison(
        ledger, profiles, models, args.metric, args.lead, expected
    )
    payload = {
        "experiment": "E5-pyramid-comparison",
        "source_ledger": str(Path(args.ledger).resolve()),
        "profile_sources": {
            name: str(Path(path).resolve())
            for name, path in profile_sources.items()
        },
        "token_accounting_note": (
            "Field tokens only: submitted/A2S/A4S use 2^2+4^2+8^2+16^2=340; "
            "A1 uses four 16^2 fields=1024. The one context token is not "
            "included in either count."
        ),
        "rows": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    csv_output = output.with_suffix(".csv")
    with csv_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                key for key in rows[0] if key != "missing_systems"
            ],
        )
        writer.writeheader()
        writer.writerows(
            {
                key: value
                for key, value in row.items()
                if key != "missing_systems"
            }
            for row in rows
        )
    print("wrote {} and {}".format(output, csv_output))


if __name__ == "__main__":
    main()
