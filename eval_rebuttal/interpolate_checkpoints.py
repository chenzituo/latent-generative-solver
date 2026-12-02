#!/usr/bin/env python3
"""Create a model-only LGS checkpoint along a parent/child weight segment."""

import argparse
from pathlib import Path

import torch

from eval_rebuttal.train_specialist import _atomic_save, _clean_state_dict, _sha256


def interpolate_state_dicts(parent, child, alpha):
    """Linearly interpolate compatible floating tensors."""
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if set(parent) != set(child):
        raise ValueError("checkpoint state dictionaries have different keys")
    result = {}
    for key in parent:
        left, right = parent[key], child[key]
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError("incompatible checkpoint tensor: {}".format(key))
        if left.is_floating_point() or left.is_complex():
            result[key] = left.lerp(right, alpha)
        else:
            result[key] = right.clone() if alpha >= 0.5 else left.clone()
    return result


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--child", required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    parent_path = Path(args.parent)
    child_path = Path(args.child)
    parent_payload = torch.load(parent_path, map_location="cpu", weights_only=False)
    child_payload = torch.load(child_path, map_location="cpu", weights_only=False)
    state = interpolate_state_dicts(
        _clean_state_dict(parent_payload["model_state_dict"]),
        _clean_state_dict(child_payload["model_state_dict"]),
        args.alpha,
    )
    payload = {
        "model_state_dict": state,
        "experiment": "LGS-validation-checkpoint-interpolation",
        "protocol": {
            "architecture_changed": False,
            "optimizer_state_valid": False,
            "selection_split": "valid",
            "test_split_used_for_selection": False,
            "alpha": float(args.alpha),
            "parent": {
                "path": str(parent_path.resolve()),
                "sha256": _sha256(parent_path),
            },
            "child": {
                "path": str(child_path.resolve()),
                "sha256": _sha256(child_path),
            },
        },
    }
    _atomic_save(payload, Path(args.output))


if __name__ == "__main__":
    main()
