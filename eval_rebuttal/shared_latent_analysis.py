#!/usr/bin/env python3
"""E7 correlation between per-system reconstruction and rollout error."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from eval_rebuttal.results import ResultLedger
from eval_rebuttal.systems import SYSTEMS


def _family(system):
    if system.startswith("FNO-"):
        return "FNO-v"
    if system.startswith("PA-"):
        return "PDEArena"
    if system.startswith("PB-"):
        return "PDEBench"
    if system.startswith("W-"):
        return "The Well"
    raise ValueError("unknown system family: {}".format(system))


def _pearson(left, right):
    if len(left) < 2:
        return None
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum(
        (x - left_mean) * (y - right_mean)
        for x, y in zip(left, right)
    )
    left_scale = math.sqrt(sum((x - left_mean) ** 2 for x in left))
    right_scale = math.sqrt(sum((y - right_mean) ** 2 for y in right))
    if left_scale == 0 or right_scale == 0:
        return None
    return numerator / (left_scale * right_scale)


def _ranks(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while (
            end < len(order)
            and values[order[end]] == values[order[cursor]]
        ):
            end += 1
        average_rank = (cursor + 1 + end) / 2.0
        for position in range(cursor, end):
            ranks[order[position]] = average_rank
        cursor = end
    return ranks


def _correlations(rows):
    reconstruction = [row["reconstruction_error"] for row in rows]
    rollout = [row["rollout_error"] for row in rows]
    return {
        "n_systems": len(rows),
        "pearson": _pearson(reconstruction, rollout),
        "spearman": _pearson(
            _ranks(reconstruction), _ranks(rollout)
        ),
    }


def paired_reconstruction_rollout(
    reconstruction_ledger,
    rollout_ledger,
    reconstruction_model,
    rollout_model,
    rollout_lead,
    expected_systems,
    reconstruction_metric="l2re",
    rollout_metric="l2re",
):
    reconstruction = {
        row["system"]: row["mean"]
        for row in reconstruction_ledger.system_means(reconstruction_metric)
        if row["model"] == reconstruction_model and row["lead"] == 0
    }
    rollout = {
        row["system"]: row["mean"]
        for row in rollout_ledger.system_means(rollout_metric)
        if row["model"] == rollout_model
        and row["lead"] == int(rollout_lead)
    }
    expected = sorted(set(expected_systems))
    rows = [
        {
            "system": system,
            "family": _family(system),
            "reconstruction_error": reconstruction[system],
            "rollout_error": rollout[system],
        }
        for system in expected
        if system in reconstruction and system in rollout
    ]
    result = {
        "reconstruction_model": reconstruction_model,
        "rollout_model": rollout_model,
        "rollout_lead": int(rollout_lead),
        "reconstruction_metric": reconstruction_metric,
        "rollout_metric": rollout_metric,
        "expected_n_systems": len(expected),
        "paired_systems": [row["system"] for row in rows],
        "missing_reconstruction": sorted(
            set(expected) - set(reconstruction)
        ),
        "missing_rollout": sorted(set(expected) - set(rollout)),
        "rows": rows,
    }
    result.update(_correlations(rows))
    result["complete"] = (
        result["n_systems"] == result["expected_n_systems"]
        and not result["missing_reconstruction"]
        and not result["missing_rollout"]
    )
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)
    result["by_family"] = {
        family: _correlations(family_rows)
        for family, family_rows in sorted(by_family.items())
    }
    return result


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Relate PhyVAE reconstruction quality to rollout error"
    )
    parser.add_argument("--reconstruction-ledger", required=True)
    parser.add_argument("--rollout-ledger", required=True)
    parser.add_argument("--reconstruction-model", default="PhyVAE-c16")
    parser.add_argument("--rollout-model", default="LGS")
    parser.add_argument("--rollout-lead", type=int, default=10)
    parser.add_argument("--reconstruction-metric", default="l2re")
    parser.add_argument("--rollout-metric", default="l2re")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    reconstruction = ResultLedger.load(args.reconstruction_ledger)
    rollout = ResultLedger.load(args.rollout_ledger)
    result = paired_reconstruction_rollout(
        reconstruction,
        rollout,
        args.reconstruction_model,
        args.rollout_model,
        args.rollout_lead,
        tuple(system.name for system in SYSTEMS),
        reconstruction_metric=args.reconstruction_metric,
        rollout_metric=args.rollout_metric,
    )
    payload = {
        "experiment": "E7-shared-latent-analysis",
        "reconstruction_ledger": str(
            Path(args.reconstruction_ledger).resolve()
        ),
        "rollout_ledger": str(Path(args.rollout_ledger).resolve()),
        "analysis": result,
    }
    Path(args.output).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("wrote {}".format(args.output))


if __name__ == "__main__":
    main()
