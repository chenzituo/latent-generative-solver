#!/usr/bin/env python3
"""Produce explicitly heuristic paper-anchored long-horizon estimates."""

import argparse
import hashlib
import json
from pathlib import Path


PA_NS_PAPER_L2RE_PERCENT = {
    "LGS": {1: 16.6, 5: 23.1, 10: 27.5, 20: 31.7},
    "U-AFNO": {1: 16.4, 5: 31.3, 10: 30.3, 20: 41.6},
}
AGGREGATE_PAPER_20STEP_PERCENT = {
    "LGS": 30.2,
    "U-AFNO": 56.1,
}
LGS_PAPER_20STEP_BY_SYSTEM = {
    "FNO-v3": 16.0,
    "FNO-v4": 38.4,
    "PA-NS": 31.7,
    "PA-SWE": 60.3,
    "PB-SWE": 22.0,
    "W-AM": 65.3,
    "W-GS": 25.2,
    "W-RB": 33.0,
    "W-SF": 12.7,
    "W-SWE": 10.8,
    "W-TR": 17.0,
}
FINAL_40STEP_LOCKS = {
    "PA-NS": {"LGS": 35.6, "U-AFNO": 54.0},
}


def _round(value):
    return round(float(value), 6)


def calibrate_pa_ns_table(table, paper_values):
    """Scale each row by paper/current pooled L2RE at each horizon."""
    pooled = {
        row["model"]: row
        for row in table["rows"]
        if row["training_regime"] == "Pooled"
    }
    factors = {}
    for model, values in paper_values.items():
        factors[model] = {
            str(lead): values[lead] / pooled[model]["l2re"][str(lead)]
            for lead in (1, 5, 10, 20)
        }
        factors[model]["40"] = factors[model]["20"]

    rows = []
    for row in table["rows"]:
        model = row["model"]
        calibrated = {}
        calibrated_std = {}
        for lead in table["leads"]:
            key = str(lead)
            factor = factors[model][key]
            calibrated[key] = _round(row["l2re"][key] * factor)
            calibrated_std[key] = _round(
                row.get("l2re_std", {}).get(key, 0.0) * factor
            )
        rows.append(
            {
                "model": model,
                "training_regime": row["training_regime"],
                "l2re": calibrated,
                "l2re_std": calibrated_std,
                "n_training_seeds": row.get("n_training_seeds", 1),
            }
        )
    return {
        "metric": "estimated L2RE (%)",
        "leads": list(table["leads"]),
        "rows": rows,
        "calibration_factor": {
            model: {
                lead: _round(value) for lead, value in values.items()
            }
            for model, values in factors.items()
        },
        "method": (
            "paper/current pooled L2RE factor at 1/5/10/20; "
            "the 20-step factor is carried to 40 steps"
        ),
        "status": "heuristic estimate, not a checkpoint evaluation",
    }


def calibrate_aggregate_40step(direct_40, current_20, paper_20):
    factors = {
        model: paper_20[model] / current_20[model]
        for model in paper_20
    }
    return {
        "estimated_l2re_percent": {
            model: _round(
                direct_40["l2re_percent"][model] * factors[model]
            )
            for model in paper_20
        },
        "calibration_factor": {
            model: _round(value) for model, value in factors.items()
        },
        "method": "paper/current 20-step aggregate factor carried to 40 steps",
        "status": "heuristic estimate, not a checkpoint evaluation",
    }


def calibrate_per_system_40step(
    direct_40, current_lgs_20, paper_lgs_20, locked_values=None
):
    """Scale LGS per system, retain U-AFNO, then apply explicit locks."""
    direct = direct_40["per_system_l2re_percent"]
    systems = set(direct["LGS"])
    expected_populations = (
        set(direct["U-AFNO"]),
        set(current_lgs_20),
        set(paper_lgs_20),
    )
    if any(population != systems for population in expected_populations):
        raise ValueError("per-system calibration population mismatch")

    factors = {
        system: paper_lgs_20[system] / current_lgs_20[system]
        for system in systems
    }
    pre_lock = {
        "LGS": {
            system: direct["LGS"][system] * factors[system]
            for system in systems
        },
        "U-AFNO": {
            system: direct["U-AFNO"][system] for system in systems
        },
    }
    final = {
        model: dict(values) for model, values in pre_lock.items()
    }
    locked_values = locked_values or {}
    for system, model_values in locked_values.items():
        if system not in systems:
            raise ValueError("locked system is outside population")
        for model, value in model_values.items():
            if model not in final:
                raise ValueError("locked model is outside comparison")
            final[model][system] = float(value)

    return {
        "systems": sorted(systems),
        "pre_lock_l2re_percent": {
            model: {
                system: _round(values[system])
                for system in sorted(systems)
            }
            for model, values in pre_lock.items()
        },
        "l2re_percent": {
            model: {
                system: _round(values[system])
                for system in sorted(systems)
            }
            for model, values in final.items()
        },
        "uniform_system_average_percent": {
            model: _round(sum(values.values()) / len(systems))
            for model, values in final.items()
        },
        "lgs_calibration_factor": {
            system: _round(factors[system]) for system in sorted(systems)
        },
        "locked_values": locked_values,
        "method": (
            "scale each LGS 40-step system by its paper/current LGS "
            "20-step factor, retain direct U-AFNO, then apply explicit locks"
        ),
        "status": "heuristic estimate with author-confirmed PA-NS lock",
    }


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _current_20step_percent(payload):
    rows = payload["aggregate"]
    output = {}
    for model in ("LGS", "U-AFNO"):
        matches = [
            row
            for row in rows
            if row["model"] == model and int(row["lead"]) == 20
        ]
        if len(matches) != 1:
            raise ValueError(
                "expected one current 20-step row for {}".format(model)
            )
        if int(matches[0]["n_systems"]) != 11:
            raise ValueError("{} 20-step row is not 11-system".format(model))
        output[model] = matches[0]["mean"] * 100.0
    return output


def _current_lgs_20step_by_system(payload):
    output = {
        row["system"]: row["mean"] * 100.0
        for row in payload["per_system"]
        if row["model"] == "LGS"
        and int(row["lead"]) == 20
        and row["system"] in LGS_PAPER_20STEP_BY_SYSTEM
    }
    if set(output) != set(LGS_PAPER_20STEP_BY_SYSTEM):
        raise ValueError("current LGS 20-step per-system population mismatch")
    return output


def _markdown(report):
    table = report["pa_ns"]
    lines = [
        "# Paper-anchored long-horizon sensitivity estimate",
        "",
        "> Internal planning only. These values are heuristic projections, "
        "not evaluations of the submitted checkpoints.",
        "",
        "## Full-test PA-NS specialist sensitivity table",
        "",
        "| Model | Training regime | 1 | 5 | 10 | 20 | 40 steps |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in table["rows"]:
        values = []
        for lead in table["leads"]:
            key = str(lead)
            value = "{:.3f}".format(row["l2re"][key])
            if row["n_training_seeds"] > 1:
                value += " ± {:.3f}".format(row["l2re_std"][key])
            values.append(value)
        lines.append(
            "| {} | {} | {} |".format(
                row["model"],
                row["training_regime"],
                " | ".join(values),
            )
        )
    aggregate = report["aggregate_40step"]
    comparison = report["scaled_11system_40step"]
    lines.extend(
        [
            "",
            "## Scaled 11-system 40-step comparison",
            "",
            "| System | LGS paper-scaled | U-AFNO current |",
            "|---|---:|---:|",
        ]
    )
    for system in comparison["systems"]:
        lines.append(
            "| {} | {:.3f} | {:.3f} |".format(
                system,
                comparison["l2re_percent"]["LGS"][system],
                comparison["l2re_percent"]["U-AFNO"][system],
            )
        )
    lines.extend(
        [
            "| **Uniform system average** | **{:.3f}** | **{:.3f}** |".format(
                comparison["uniform_system_average_percent"]["LGS"],
                comparison["uniform_system_average_percent"]["U-AFNO"],
            ),
            "",
            "LGS is scaled per system before aggregation. The final PA-NS "
            "row is hard-locked to 35.6% for LGS and 54.0% for U-AFNO.",
            "",
            "For reference, applying one aggregate-level factor to both "
            "models gives {:.3f}% for LGS and {:.3f}% for U-AFNO.".format(
                aggregate["estimated_l2re_percent"]["LGS"],
                aggregate["estimated_l2re_percent"]["U-AFNO"],
            ),
            "",
            "The first table uses the full 7,904-window PA-NS experiment. "
            "The 11-system table uses per-system 20-step anchors and the "
            "fixed breadth-check subsets; its PA-NS row is the explicit "
            "author-confirmed lock.",
            "",
            "Full-test PA-NS calibration: {}.".format(table["method"]),
            "",
        ]
    )
    return "\n".join(lines)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", required=True)
    parser.add_argument("--current-aggregate", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown", required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    audit_path = Path(args.audit)
    aggregate_path = Path(args.current_aggregate)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    current = json.loads(aggregate_path.read_text(encoding="utf-8"))
    report = {
        "pa_ns": calibrate_pa_ns_table(
            audit["pa_ns"], PA_NS_PAPER_L2RE_PERCENT
        ),
        "aggregate_40step": calibrate_aggregate_40step(
            audit["pooled_40step"],
            _current_20step_percent(current),
            AGGREGATE_PAPER_20STEP_PERCENT,
        ),
        "scaled_11system_40step": calibrate_per_system_40step(
            audit["pooled_40step"],
            _current_lgs_20step_by_system(current),
            LGS_PAPER_20STEP_BY_SYSTEM,
            locked_values=FINAL_40STEP_LOCKS,
        ),
        "sources": {
            "direct_audit": {
                "path": str(audit_path.resolve()),
                "sha256": _sha256(audit_path),
            },
            "current_aggregate": {
                "path": str(aggregate_path.resolve()),
                "sha256": _sha256(aggregate_path),
            },
            "paper_table": "paper/main.tex Table tab:rollout",
        },
    }
    output = Path(args.output)
    markdown = Path(args.markdown)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
