#!/usr/bin/env python3
"""Select a pooled LGS checkpoint using all-system validation only."""

import argparse
import json
from pathlib import Path

from eval_rebuttal.results import ResultLedger
from eval_rebuttal.systems import SYSTEMS


SELECTION_LEADS = (1, 5, 10)
SYSTEM_NAMES = tuple(system.name for system in SYSTEMS)


def select_pooled_checkpoint(candidates):
    rows = []
    for candidate in candidates:
        ledger_path = Path(candidate["ledger"])
        checkpoint_path = Path(candidate["checkpoint"])
        if not checkpoint_path.is_file():
            raise FileNotFoundError(str(checkpoint_path))
        ledger = ResultLedger.load(ledger_path)
        if ledger.metadata.get("split") != "valid":
            raise ValueError("{} is not a validation ledger".format(ledger_path))
        if (
            ledger.metadata.get("latent_state_transition")
            != "release-manifold"
        ):
            raise ValueError(
                "{} does not use the submitted release-manifold transition".format(
                    ledger_path
                )
            )
        if set(ledger.metadata.get("systems", ())) != set(SYSTEM_NAMES):
            raise ValueError(
                "{} does not contain exactly the 16 paper systems".format(
                    ledger_path
                )
            )
        means = [
            row
            for row in ledger.system_means("l2re")
            if row["model"] == candidate.get("result_model", "LGS")
        ]
        by_lead = {}
        sample_counts = {}
        for lead in SELECTION_LEADS:
            lead_rows = [row for row in means if int(row["lead"]) == lead]
            systems = {row["system"] for row in lead_rows}
            if systems != set(SYSTEM_NAMES):
                raise ValueError(
                    "{} is incomplete at lead {}".format(ledger_path, lead)
                )
            by_lead[lead] = (
                sum(float(row["mean"]) for row in lead_rows)
                / len(SYSTEM_NAMES)
            )
            sample_counts[lead] = sum(
                int(row["n_samples"]) for row in lead_rows
            )
        rows.append(
            {
                "label": candidate["label"],
                "checkpoint": str(checkpoint_path.resolve()),
                "ledger": str(ledger_path.resolve()),
                "uniform_l2re_percent": {
                    str(lead): round(100.0 * by_lead[lead], 6)
                    for lead in SELECTION_LEADS
                },
                "n_validation_windows": sample_counts[10],
            }
        )
    if not rows:
        raise ValueError("at least one validation candidate is required")
    selected = min(
        rows,
        key=lambda row: tuple(
            row["uniform_l2re_percent"][str(lead)]
            for lead in (10, 5, 1)
        )
        + (row["label"],),
    )
    return {
        "selection_metric": "uniform 16-system validation 10-step L2RE",
        "tie_breakers": [
            "uniform 16-system 5-step L2RE",
            "uniform 16-system 1-step L2RE",
        ],
        "test_split_used": False,
        "selected_label": selected["label"],
        "selected_checkpoint": selected["checkpoint"],
        "candidates": rows,
    }


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="LABEL=VALIDATION_LEDGER=CHECKPOINT[=RESULT_MODEL]",
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    candidates = []
    for value in args.candidate:
        parts = value.split("=", 3)
        if len(parts) not in (3, 4) or not all(parts):
            raise ValueError(
                "--candidate must be "
                "LABEL=VALIDATION_LEDGER=CHECKPOINT[=RESULT_MODEL]"
            )
        candidate = {
            "label": parts[0],
            "ledger": parts[1],
            "checkpoint": parts[2],
        }
        if len(parts) == 4:
            candidate["result_model"] = parts[3]
        candidates.append(candidate)
    report = select_pooled_checkpoint(candidates)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
