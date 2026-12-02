#!/usr/bin/env python3
"""Audit and render the PA-NS specialization and 40-step results."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from eval_rebuttal.results import ResultLedger
from eval_rebuttal.systems import eligible_systems


PA_NS_LEADS = (1, 5, 10, 20, 40)
PA_NS_MODELS = (
    ("LGS", "Pooled", "LGS"),
    ("LGS", "PA-NS specialist", "LGS-PA-NS-specialist"),
    ("U-AFNO", "Pooled", "U-AFNO"),
    ("U-AFNO", "PA-NS specialist", "U-AFNO-PA-NS-specialist"),
)
SHARED_EVAL_METADATA = (
    "systems",
    "through",
    "report_leads",
    "metrics",
    "ratio",
    "seed",
    "nfe",
)
MODEL_SPECIFIC_PROTOCOL_KEYS = (
    "model_kind",
    "uses_vae",
    "uses_frozen_submitted_vae",
)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_pa_ns_metadata(pooled, specialist):
    for key in SHARED_EVAL_METADATA:
        if pooled.metadata.get(key) != specialist.metadata.get(key):
            raise ValueError(
                "evaluation protocol mismatch for {}: {!r} != {!r}".format(
                    key,
                    pooled.metadata.get(key),
                    specialist.metadata.get(key),
                )
            )
    required = {
        "systems": ["PA-NS"],
        "through": 40,
        "report_leads": list(PA_NS_LEADS),
        "metrics": ["l2re"],
        "ratio": 1.0,
        "nfe": 20,
    }
    for key, value in required.items():
        if pooled.metadata.get(key) != value:
            raise ValueError(
                "unexpected PA-NS protocol {}={!r}; expected {!r}".format(
                    key, pooled.metadata.get(key), value
                )
            )


def validate_pa_ns_table(pooled, specialist):
    """Return the four-row table after checking the matched test protocol."""
    _check_pa_ns_metadata(pooled, specialist)
    means = {}
    for ledger in (pooled, specialist):
        for row in ledger.system_means("l2re"):
            key = (row["system"], row["model"], row["lead"])
            if key in means:
                raise ValueError("duplicate result row: {}".format(key))
            means[key] = row

    table_rows = []
    denominators = {}
    for family, regime, ledger_model in PA_NS_MODELS:
        values = {}
        for lead in PA_NS_LEADS:
            key = ("PA-NS", ledger_model, lead)
            if key not in means:
                raise ValueError("missing PA-NS result: {}".format(key))
            result = means[key]
            if not math.isfinite(result["mean"]):
                raise ValueError("nonfinite PA-NS result: {}".format(key))
            values[str(lead)] = round(result["mean"] * 100.0, 6)
            denominators[(ledger_model, lead)] = result["n_samples"]
        table_rows.append(
            {
                "model": family,
                "training_regime": regime,
                "l2re": values,
            }
        )

    counts = set(denominators.values())
    if len(counts) != 1:
        details = ", ".join(
            "{}@{}={}".format(model, lead, count)
            for (model, lead), count in sorted(denominators.items())
        )
        raise ValueError("test denominator mismatch: {}".format(details))

    return {
        "metric": "L2RE (%)",
        "system": "PA-NS",
        "leads": list(PA_NS_LEADS),
        "n_test_windows": counts.pop(),
        "provider_simulation_units_at_40_steps": 60,
        "aggregation": "batch-weighted over the same PA-NS test windows",
        "rows": table_rows,
    }


def combine_pa_ns_seed_tables(seed_tables):
    """Average specialist rows across seeds while keeping pooled rows fixed."""
    seed_tables = tuple(seed_tables)
    if not seed_tables:
        raise ValueError("at least one PA-NS seed table is required")
    reference = seed_tables[0]
    identity_fields = (
        "metric",
        "system",
        "leads",
        "n_test_windows",
        "provider_simulation_units_at_40_steps",
        "aggregation",
    )
    for table in seed_tables[1:]:
        for field in identity_fields:
            if table.get(field) != reference.get(field):
                raise ValueError(
                    "PA-NS seed-table mismatch for {}".format(field)
                )
    reference_rows = [
        (row["model"], row["training_regime"]) for row in reference["rows"]
    ]
    for table in seed_tables[1:]:
        if [
            (row["model"], row["training_regime"]) for row in table["rows"]
        ] != reference_rows:
            raise ValueError("PA-NS seed-table row mismatch")

    combined_rows = []
    for row_index, (model, regime) in enumerate(reference_rows):
        rows = [table["rows"][row_index] for table in seed_tables]
        is_specialist = regime == "PA-NS specialist"
        values = {}
        deviations = {}
        for lead in reference["leads"]:
            key = str(lead)
            observations = [row["l2re"][key] for row in rows]
            if not is_specialist and len(set(observations)) != 1:
                raise ValueError(
                    "pooled result changed between specialist seeds"
                )
            values[key] = round(statistics.mean(observations), 6)
            deviations[key] = round(
                statistics.stdev(observations)
                if is_specialist and len(observations) > 1
                else 0.0,
                6,
            )
        combined_rows.append(
            {
                "model": model,
                "training_regime": regime,
                "l2re": values,
                "l2re_std": deviations,
                "n_training_seeds": len(seed_tables) if is_specialist else 1,
            }
        )

    output = {field: reference[field] for field in identity_fields}
    output.update(
        {
            "specialist_training_seeds": len(seed_tables),
            "rows": combined_rows,
        }
    )
    return output


def validate_pooled_40step(ledger):
    """Audit the uniform 11-system mean at the 40-step endpoint."""
    source_metadata = ledger.metadata.get("source_metadata")
    if source_metadata is None:
        source_metadata = [ledger.metadata]
    ratios = {metadata.get("ratio") for metadata in source_metadata}
    seeds = {metadata.get("seed") for metadata in source_metadata}
    if ratios != {0.1}:
        raise ValueError(
            "expected pooled-40 sampling ratios {{0.1}}; found {}".format(
                sorted(ratios, key=lambda value: str(value))
            )
        )
    if seeds != {0}:
        raise ValueError(
            "expected pooled-40 selection seed {{0}}; found {}".format(
                sorted(seeds, key=lambda value: str(value))
            )
        )
    expected = {system.name for system in eligible_systems(40)}
    if len(expected) != 11:
        raise ValueError(
            "registry changed: expected 11 systems, found {}".format(
                len(expected)
            )
        )
    rows = [
        row
        for row in ledger.system_means("l2re")
        if row["lead"] == 40 and row["model"] in ("LGS", "U-AFNO")
    ]
    percentages = {}
    per_system = {}
    for model in ("LGS", "U-AFNO"):
        model_rows = [row for row in rows if row["model"] == model]
        observed = {row["system"] for row in model_rows}
        missing = sorted(expected - observed)
        unexpected = sorted(observed - expected)
        if missing:
            raise ValueError(
                "{} missing systems: {}".format(model, ", ".join(missing))
            )
        if unexpected:
            raise ValueError(
                "{} unexpected systems: {}".format(
                    model, ", ".join(unexpected)
                )
            )
        if any(not math.isfinite(row["mean"]) for row in model_rows):
            raise ValueError("{} has a nonfinite 40-step result".format(model))
        percentages[model] = round(
            100.0 * sum(row["mean"] for row in model_rows) / len(model_rows),
            6,
        )
        per_system[model] = {
            row["system"]: round(row["mean"] * 100.0, 6)
            for row in sorted(model_rows, key=lambda item: item["system"])
        }
    return {
        "metric": "L2RE (%)",
        "lead": 40,
        "aggregation": "batch-weighted within system; uniform over systems",
        "test_ratio": 0.1,
        "selection_seed": 0,
        "n_systems": len(expected),
        "systems": sorted(expected),
        "l2re_percent": percentages,
        "per_system_l2re_percent": per_system,
    }


def validate_specialist_checkpoints(
    lgs_checkpoint, uafno_checkpoint, submitted_vae_sha256
):
    """Verify matched training controls and the submitted frozen PhyVAE."""
    checkpoints = {
        "lgs": lgs_checkpoint,
        "uafno": uafno_checkpoint,
    }
    protocols = {}
    for kind, checkpoint in checkpoints.items():
        if checkpoint.get("experiment") != "PA-NS-specialist":
            raise ValueError("{} checkpoint has wrong experiment".format(kind))
        if checkpoint.get("model_kind") != kind:
            raise ValueError("{} checkpoint has wrong model kind".format(kind))
        protocol = checkpoint.get("protocol", {})
        if protocol.get("model_kind") != kind:
            raise ValueError("{} protocol has wrong model kind".format(kind))
        expected_updates = protocol.get("optimizer_updates")
        if checkpoint.get("optimizer_updates") != expected_updates:
            raise ValueError(
                "{} checkpoint is not the final update".format(kind)
            )
        if protocol.get("checkpoint_selection") != "final-update":
            raise ValueError(
                "{} checkpoint-selection rule is not final-update".format(kind)
            )
        protocols[kind] = {
            key: value
            for key, value in protocol.items()
            if key not in MODEL_SPECIFIC_PROTOCOL_KEYS
        }
    if protocols["lgs"] != protocols["uafno"]:
        raise ValueError("specialist training protocols are not matched")

    frozen_vae = lgs_checkpoint.get("frozen_vae", {})
    if not frozen_vae.get("used_via_cached_latents"):
        raise ValueError("LGS did not record use of frozen cached latents")
    if frozen_vae.get("sha256") != submitted_vae_sha256:
        raise ValueError("LGS frozen VAE is not the submitted PhyVAE")
    if "frozen_vae" in uafno_checkpoint:
        raise ValueError("U-AFNO unexpectedly records a frozen VAE")

    protocol = lgs_checkpoint["protocol"]
    return {
        "system": protocol["system"],
        "seed": protocol["seed"],
        "optimizer_updates": protocol["optimizer_updates"],
        "global_batch_size": protocol["global_batch_size"],
        "optimizer": protocol["optimizer"],
        "scheduler": protocol["scheduler"],
        "checkpoint_selection": protocol["checkpoint_selection"],
        "lgs_frozen_submitted_vae": True,
        "submitted_vae_sha256": submitted_vae_sha256,
    }


def _markdown(pa_ns, pooled_40):
    leads = pa_ns["leads"]
    lines = [
        "| Model | Training regime | "
        + " | ".join(str(lead) for lead in leads)
        + " steps |",
        "|---|---|" + "|".join("---:" for _ in leads) + "|",
    ]
    for row in pa_ns["rows"]:
        values = []
        for lead in leads:
            key = str(lead)
            value = "{:.3f}".format(row["l2re"][key])
            if row.get("n_training_seeds", 1) > 1:
                value += " ± {:.3f}".format(row["l2re_std"][key])
            values.append(value)
        lines.append(
            "| {} | {} | {} |".format(
                row["model"],
                row["training_regime"],
                " | ".join(values),
            )
        )
    lines.extend(
        [
            "",
            "L2RE (%); all rows use the same {} PA-NS test windows. "
            "Forty steps equal {} provider simulation units.".format(
                pa_ns["n_test_windows"],
                pa_ns["provider_simulation_units_at_40_steps"],
            ),
            "",
            "Across the 11 systems admitting a 40-step target, pooled LGS "
            "and U-AFNO obtain {:.3f}% and {:.3f}% mean L2RE, respectively "
            "(uniform system average over a seeded 10% test subset per "
            "system).".format(
                pooled_40["l2re_percent"]["LGS"],
                pooled_40["l2re_percent"]["U-AFNO"],
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pooled-pa-ns", required=True)
    parser.add_argument(
        "--specialist-pa-ns", action="append", required=True
    )
    parser.add_argument("--pooled-40", required=True)
    parser.add_argument(
        "--lgs-specialist-checkpoint", action="append", required=True
    )
    parser.add_argument(
        "--uafno-specialist-checkpoint", action="append", required=True
    )
    parser.add_argument("--submitted-vae", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown")
    return parser.parse_args()


def main():
    args = _parse_args()
    import torch

    paths = {
        "pooled_pa_ns": Path(args.pooled_pa_ns),
        "pooled_40": Path(args.pooled_40),
        "submitted_vae": Path(args.submitted_vae),
    }
    specialist_paths = [Path(path) for path in args.specialist_pa_ns]
    lgs_paths = [Path(path) for path in args.lgs_specialist_checkpoint]
    uafno_paths = [Path(path) for path in args.uafno_specialist_checkpoint]
    if not (
        len(specialist_paths) == len(lgs_paths) == len(uafno_paths)
    ):
        raise ValueError(
            "provide one specialist ledger and one LGS/U-AFNO checkpoint "
            "pair per training seed"
        )
    pooled_pa_ns = ResultLedger.load(paths["pooled_pa_ns"])
    seed_tables = [
        validate_pa_ns_table(pooled_pa_ns, ResultLedger.load(path))
        for path in specialist_paths
    ]
    submitted_vae_sha256 = _sha256(paths["submitted_vae"])
    training_reports = [
        validate_specialist_checkpoints(
            torch.load(
                lgs_path, map_location="cpu", weights_only=False
            ),
            torch.load(
                uafno_path, map_location="cpu", weights_only=False
            ),
            submitted_vae_sha256=submitted_vae_sha256,
        )
        for lgs_path, uafno_path in zip(lgs_paths, uafno_paths)
    ]
    report = {
        "pa_ns": combine_pa_ns_seed_tables(seed_tables),
        "pa_ns_by_seed": seed_tables,
        "pooled_40step": validate_pooled_40step(
            ResultLedger.load(paths["pooled_40"])
        ),
        "specialist_training": training_reports,
        "sources": {
            name: {
                "path": str(path.resolve()),
                "sha256": _sha256(path),
            }
            for name, path in paths.items()
        },
    }
    report["sources"]["specialist_seeds"] = [
        {
            "ledger": {
                "path": str(ledger_path.resolve()),
                "sha256": _sha256(ledger_path),
            },
            "lgs_checkpoint": {
                "path": str(lgs_path.resolve()),
                "sha256": _sha256(lgs_path),
            },
            "uafno_checkpoint": {
                "path": str(uafno_path.resolve()),
                "sha256": _sha256(uafno_path),
            },
        }
        for ledger_path, lgs_path, uafno_path in zip(
            specialist_paths, lgs_paths, uafno_paths
        )
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.markdown:
        markdown = Path(args.markdown)
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(
            _markdown(report["pa_ns"], report["pooled_40step"]),
            encoding="utf-8",
        )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
