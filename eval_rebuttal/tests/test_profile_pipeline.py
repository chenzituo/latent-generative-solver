import unittest

import torch

from eval_rebuttal.profile_pipeline import (
    nfe_for_model_kind,
    parameter_counts,
    per_sample_gflops,
    validate_profile_report,
)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.active = torch.nn.Linear(3, 2)
        self.frozen = torch.nn.Parameter(
            torch.ones(4), requires_grad=False
        )


class ProfilePipelineTests(unittest.TestCase):
    def test_parameter_counts_distinguish_total_and_trainable(self):
        counts = parameter_counts(TinyModel())

        self.assertEqual(counts["total"], 12)
        self.assertEqual(counts["trainable"], 8)

    def test_flops_are_normalized_per_sample(self):
        self.assertAlmostEqual(
            per_sample_gflops(counted_flops=8_000_000_000, batch_size=4),
            2.0,
        )

    def test_matched_history_reports_requested_nfe(self):
        self.assertEqual(
            nfe_for_model_kind("matched-history-flow", 20), 20
        )
        self.assertEqual(nfe_for_model_kind("a4s-direct", 20), 1)

    def test_profile_report_requires_full_transition_fields(self):
        report = {
            "model": "LGS",
            "model_kind": "lgs-flow",
            "batch_size": 1,
            "precision": "bfloat16",
            "nfe_per_physical_step": 20,
            "parameters": {"active": 10, "total": 10},
            "components": {
                "latent_step": {"mean_ms": 2.0},
                "decoded_step": {"mean_ms": 3.0},
            },
            "peak_memory": {"allocated_bytes": 100},
        }

        validate_profile_report(report)

        del report["components"]["decoded_step"]
        with self.assertRaises(ValueError):
            validate_profile_report(report)


if __name__ == "__main__":
    unittest.main()
