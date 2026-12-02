#!/usr/bin/env python3
"""Audit Stage-II codec separation and record limits of code provenance."""

import argparse
import ast
import hashlib
import json
from pathlib import Path


def _call_name(call):
    function = call.func
    if isinstance(function, ast.Name):
        return function.id
    if isinstance(function, ast.Attribute):
        return function.attr
    return None


def _parameter_roots(node):
    roots = set()
    for child in ast.walk(node):
        if (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "parameters"
            and isinstance(child.func.value, ast.Name)
        ):
            roots.add(child.func.value.id)
    return sorted(roots)


def audit_stage2_source(path):
    path = Path(path)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    imports = [
        node.module or ""
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    ]
    uses_latent_loader = any(
        module == "latent_db" or module.startswith("latent_db.")
        for module in imports
    )
    codec_names = {"PFFT_VAE", "PhyVAE", "VAE"}
    codec_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _call_name(node) in codec_names
    ]
    codec_method_calls = sorted(
        {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("encode", "decode")
        }
    )
    optimizer_roots = set()
    optimizer_lines = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and _call_name(node) in ("Adam", "AdamW", "SGD")
            and node.args
        ):
            optimizer_roots.update(_parameter_roots(node.args[0]))
            optimizer_lines.append(node.lineno)

    codec_like_optimizer_roots = [
        name
        for name in optimizer_roots
        if "vae" in name.lower()
        or "codec" in name.lower()
        or "encoder" in name.lower()
        or "decoder" in name.lower()
    ]
    codec_excluded = (
        uses_latent_loader
        and not codec_calls
        and not codec_method_calls
        and not codec_like_optimizer_roots
    )
    evidence_lines = []
    for line_number, line in enumerate(source.splitlines(), start=1):
        if any(
            token in line
            for token in (
                "latent_db.pygpt_dataset",
                "optim.AdamW",
                "CompileDataset(",
                "num_epochs =",
                "batch_size, batch_sum",
            )
        ):
            evidence_lines.append(
                {"line": line_number, "text": line.strip()}
            )
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "uses_precomputed_latent_loader": uses_latent_loader,
        "instantiates_codec": bool(codec_calls),
        "codec_method_calls": codec_method_calls,
        "optimizer_parameter_roots": sorted(optimizer_roots),
        "optimizer_lines": optimizer_lines,
        "codec_like_optimizer_roots": codec_like_optimizer_roots,
        "codec_excluded_from_stage2": codec_excluded,
        "evidence": evidence_lines,
    }


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Audit whether Stage-II scripts optimize the PhyVAE codec"
    )
    parser.add_argument(
        "--script",
        action="append",
        default=[],
        help="Stage-II training script; repeat as needed",
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    scripts = args.script or [
        "LGS_A3S.py",
        "LGS_A1.py",
        "LGS_A2S.py",
        "LGS_A4S.py",
    ]
    audits = [audit_stage2_source(path) for path in scripts]
    payload = {
        "schema_version": 1,
        "audit": "G4-G5-training-truth",
        "stage2_scripts": audits,
        "all_stage2_scripts_exclude_codec": all(
            result["codec_excluded_from_stage2"] for result in audits
        ),
        "interpretation": (
            "A true result means Stage II consumes precomputed latent files "
            "and neither instantiates nor optimizes the encoder/decoder. "
            "The decoder remains an evaluation/deployment component."
        ),
        "hyperparameter_selection_protocol": {
            "search_space": None,
            "trial_count": None,
            "selection_metric": None,
            "selection_split": None,
            "global_or_per_model": None,
            "status": (
                "not recoverable from executable training scripts; "
                "requires experiment records or author confirmation"
            ),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("wrote {}".format(output))
    if not payload["all_stage2_scripts_exclude_codec"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
