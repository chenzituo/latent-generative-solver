import unittest

from eval_rebuttal.results import ResultLedger
from eval_rebuttal.shared_latent_analysis import paired_reconstruction_rollout


class SharedLatentAnalysisTests(unittest.TestCase):
    def test_pairing_reports_missing_systems_and_correlation(self):
        reconstruction = ResultLedger("reconstruction")
        rollout = ResultLedger("dense-rollout")
        for system, recon_value, rollout_value in (
            ("FNO-v3", 0.1, 0.2),
            ("FNO-v4", 0.2, 0.4),
            ("FNO-v5", 0.3, 0.6),
        ):
            reconstruction.add_batch(
                system, "PhyVAE", 0, "l2re", recon_value, 1
            )
            rollout.add_batch(
                system, "LGS", 10, "l2re", rollout_value, 1
            )
        reconstruction.add_batch(
            "PA-NS", "PhyVAE", 0, "l2re", 0.4, 1
        )

        result = paired_reconstruction_rollout(
            reconstruction,
            rollout,
            reconstruction_model="PhyVAE",
            rollout_model="LGS",
            rollout_lead=10,
            expected_systems=("FNO-v3", "FNO-v4", "FNO-v5", "PA-NS"),
        )

        self.assertEqual(result["n_systems"], 3)
        self.assertEqual(result["missing_rollout"], ["PA-NS"])
        self.assertAlmostEqual(result["pearson"], 1.0)
        self.assertAlmostEqual(result["spearman"], 1.0)
        self.assertFalse(result["complete"])


if __name__ == "__main__":
    unittest.main()
