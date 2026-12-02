#!/usr/bin/env python3
"""Select an LGS recovery checkpoint using validation rollout only."""

import argparse
import json
from pathlib import Path

from eval_rebuttal.results import ResultLedger


SELECTION_LEADS = (1, 5, 10, 20)


def select_validation_checkpoint(candidates):
    rows = []
    for candidate in candidates:
        ledger_path = Path(candidate["ledger"])
        checkpoint_path = Path(candidate["checkpoint"])
        if not checkpoint_path.is_file():
            raise FileNotFoundError(str(checkpoint_path))
        ledger = ResultLedger.load(ledger_path)
        if ledger.metadata.get("split") != "valid":
            raise ValueError(
                "{} is not a validation ledger".format(ledger_path)
            )
        if ledger.metadata.get("systems") != ["PA-NS"]:
            raise ValueError(
                "{} is not restricted to PA-NS".format(ledger_path)
            )
        means = [
            row
            for row in ledger.system_means("l2re")
            if row["system"] == "PA-NS"
        ]
        result_model = candidate.get("result_model")
        if result_model is not None:
            means = [
                row for row in means if row["model"] == result_model
            ]
        models = {row["model"] for row in means}
        if len(models) != 1:
            raise ValueError(
                "{} must contain exactly one model".format(ledger_path)
            )
        by_lead = {int(row["lead"]): row for row in means}
        if set(by_lead) != set(SELECTION_LEADS):
            raise ValueError(
                "{} validation endpoints are incomplete".format(ledger_path)
            )
        rows.append(
            {
                "label": candidate["label"],
                "checkpoint": str(checkpoint_path.resolve()),
                "ledger": str(ledger_path.resolve()),
                "l2re_percent": {
                    str(lead): round(by_lead[lead]["mean"] * 100.0, 6)
                    for lead in SELECTION_LEADS
                },
                "n_validation_windows": by_lead[20]["n_samples"],
            }
        )
    if not rows:
        raise ValueError("at least one validation candidate is required")
    selected = min(
        rows,
        key=lambda row: tuple(
            row["l2re_percent"][str(lead)]
            for lead in (20, 10, 5, 1)
        )
        + (row["label"],),
    )
    return {
        "selection_metric": "validation 20-step L2RE",
        "tie_breakers": ["10-step L2RE", "5-step L2RE", "1-step L2RE"],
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
    report = select_validation_checkpoint(candidates)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
