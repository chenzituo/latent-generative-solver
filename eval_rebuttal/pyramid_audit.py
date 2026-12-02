#!/usr/bin/env python3
"""G1 implementation truth and token accounting for the submitted pyramid."""

import argparse
import hashlib
import json
from pathlib import Path


def pyramid_token_accounting(latent_resolution=16, pooling=(8, 4, 2, 1)):
    if len(pooling) != 4 or any(factor < 1 for factor in pooling):
        raise ValueError("pooling must contain four positive factors")
    if any(latent_resolution % factor for factor in pooling):
        raise ValueError("pooling factors must divide latent resolution")
    resolutions = [latent_resolution // factor for factor in pooling]
    tokens = [resolution ** 2 for resolution in resolutions]
    pyramid_tokens = sum(tokens)
    full_tokens = len(pooling) * latent_resolution ** 2
    return {
        "history_frames": 4,
        "latent_resolution": latent_resolution,
        "pooling_factors_oldest_to_newest": list(pooling),
        "resolutions": resolutions,
        "tokens_by_frame": tokens,
        "pyramid_tokens": pyramid_tokens,
        "full_resolution_tokens": full_tokens,
        "token_reduction_fraction": 1.0 - pyramid_tokens / full_tokens,
    }


def _evidence(path, patterns):
    source = Path(path).read_text(encoding="utf-8")
    rows = []
    for line_number, line in enumerate(source.splitlines(), start=1):
        if any(pattern in line for pattern in patterns):
            rows.append({"line": line_number, "text": line.strip()})
    return {
        "path": str(Path(path).resolve()),
        "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "lines": rows,
    }


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Record the exact submitted pyramid and context lifetime"
    )
    parser.add_argument("--network-source", default="pygpt_network.py")
    parser.add_argument("--rollout-source", default="eval_rebuttal/rollout.py")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = _parse_args()
    payload = {
        "schema_version": 1,
        "audit": "G1-pyramid-context-truth",
        "classification": (
            "fixed four-frame spatial-resolution history pyramid"
        ),
        "persistent_temporal_memory_beyond_four_frames": False,
        "within_transition_context": (
            "one learned-width context token is initialized for each "
            "predictor call, updated sequentially across the four spatial "
            "levels, and discarded after that call"
        ),
        "autoregressive_state": (
            "four latent frames; after prediction the oldest is removed "
            "and the predicted newest latent is appended"
        ),
        "accounting": pyramid_token_accounting(),
        "network_evidence": _evidence(
            args.network_source,
            (
                "z4 = F.avg_pool2d(z04, 8)",
                "z3_, z3 = F.avg_pool2d(z03, 8)",
                "z2_, z2 = F.avg_pool2d(z02, 4)",
                "z1_, z1 = F.avg_pool2d(z01, 2)",
                "z = torch.ones(b, 1, self.embed_dim",
                "z is discarded in the end",
            ),
        ),
        "rollout_evidence": _evidence(
            args.rollout_source,
            (
                "z3 = F.avg_pool2d(z04, 8)",
                "z2 = F.avg_pool2d(z03, 4)",
                "z1 = F.avg_pool2d(z02, 2)",
                "return (z03, z02, z01, prediction)",
            ),
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("wrote {}".format(output))


if __name__ == "__main__":
    main()
