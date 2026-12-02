import unittest

from eval_rebuttal.pyramid_comparison import build_comparison
from eval_rebuttal.results import ResultLedger


class PyramidComparisonTests(unittest.TestCase):
    def test_comparison_joins_accuracy_profile_and_token_accounting(self):
        ledger = ResultLedger("dense-rollout")
        ledger.add_batch("FNO-v3", "LGS", 10, "l2re", 0.2, 4)
        ledger.add_batch("FNO-v3", "A1", 10, "l2re", 0.3, 4)
        ledger.add_batch(
            "FNO-v3", "E5B-Uniform", 10, "l2re", 0.25, 4
        )
        profiles = {
            "LGS": {
                "batch_size": 2,
                "components": {"decoded_step": {"mean_ms": 10.0}},
                "peak_memory": {"allocated_gib": 3.0},
                "parameters": {"active": 100, "total": 100},
                "nfe_per_physical_step": 20,
            }
        }

        rows = build_comparison(
            ledger,
            profiles,
            models=("LGS", "A1", "E5B-Uniform"),
            metric="l2re",
            lead=10,
            expected_systems=("FNO-v3", "FNO-v4"),
        )

        self.assertEqual(rows[0]["model"], "LGS")
        self.assertAlmostEqual(rows[0]["throughput_samples_per_second"], 200.0)
        self.assertEqual(rows[0]["field_tokens"], 340)
        self.assertEqual(rows[1]["field_tokens"], 1024)
        self.assertIsNone(rows[1]["decoded_ms"])
        self.assertEqual(rows[0]["missing_systems"], ["FNO-v4"])
        self.assertEqual(rows[2]["field_tokens"], 331)


if __name__ == "__main__":
    unittest.main()
