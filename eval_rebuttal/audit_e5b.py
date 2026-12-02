#!/usr/bin/env python3
"""Strictly validate the final E5b ledger before rebuttal insertion."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from eval_rebuttal.results import ResultLedger
from eval_rebuttal.systems import SYSTEMS


REBUTTAL_LEADS = (1, 5, 10)


def validate_e5b_results(
    ledger, summary, model="E5B-Uniform", leads=REBUTTAL_LEADS
):
    expected_systems = {system.name for system in SYSTEMS}
    system_rows = [
        row
        for row in ledger.system_means("l2re")
        if row["model"] == model and row["lead"] in leads
    ]
    report_means = {}
    report_samples = {}
    for lead in leads:
        rows = [row for row in system_rows if row["lead"] == lead]
        observed = {row["system"] for row in rows}
        missing = sorted(expected_systems - observed)
        unexpected = sorted(observed - expected_systems)
        if missing:
            raise ValueError(
                "lead {} missing systems: {}".format(
                    lead, ", ".join(missing)
                )
            )
        if unexpected:
            raise ValueError(
                "lead {} unexpected systems: {}".format(
                    lead, ", ".join(unexpected)
                )
            )
        report_means[lead] = sum(row["mean"] for row in rows) / len(rows)
        report_samples[lead] = sum(row["n_samples"] for row in rows)

    summary_rows = [
        row
        for row in summary.get("l2re", ())
        if row.get("model") == model and row.get("lead") in leads
    ]
    for lead in leads:
        matches = [row for row in summary_rows if row["lead"] == lead]
        if len(matches) != 1:
            raise ValueError(
                "expected one l2re summary row for lead {}, found {}".format(
                    lead, len(matches)
                )
            )
        row = matches[0]
        if not math.isclose(
            row["mean"], report_means[lead], rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                "summary mismatch at lead {}: {} != {}".format(
                    lead, row["mean"], report_means[lead]
                )
            )
        if row.get("n_systems") != len(expected_systems):
            raise ValueError(
                "summary denominator mismatch at lead {}".format(lead)
            )
        if "complete" in row and not row["complete"]:
            raise ValueError(
                "summary marks lead {} incomplete".format(lead)
            )

    return {
        "model": model,
        "metric": "l2re",
        "aggregation": "batch-weighted within system; uniform over systems",
        "expected_systems": len(expected_systems),
        "leads": list(leads),
        "l2re_fraction": {
            str(lead): report_means[lead] for lead in leads
        },
        "l2re_percent": {
            str(lead): round(report_means[lead] * 100.0, 6)
            for lead in leads
        },
        "n_samples": {
            str(lead): report_samples[lead] for lead in leads
        },
    }


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Validate final E5b results and emit rebuttal values"
    )
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="E5B-Uniform")
    return parser.parse_args()


def main():
    args = _parse_args()
    ledger_path = Path(args.ledger)
    summary_path = Path(args.summary)
    ledger = ResultLedger.load(ledger_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    report = validate_e5b_results(ledger, summary, model=args.model)
    report["sources"] = {
        "ledger": str(ledger_path.resolve()),
        "ledger_sha256": _sha256(ledger_path),
        "summary": str(summary_path.resolve()),
        "summary_sha256": _sha256(summary_path),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
