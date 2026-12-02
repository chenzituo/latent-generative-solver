import tempfile
import unittest
from pathlib import Path

from eval_rebuttal.results import ResultLedger


class ResultLedgerTests(unittest.TestCase):
    def test_summary_is_uniform_over_systems_and_reports_denominator(self):
        ledger = ResultLedger(experiment="dense-rollout")
        ledger.add_batch(
            system="system-a",
            model="LGS",
            lead=5,
            metric="l2re",
            value=0.10,
            n_samples=100,
        )
        ledger.add_batch(
            system="system-b",
            model="LGS",
            lead=5,
            metric="l2re",
            value=0.30,
            n_samples=1,
        )

        summary = ledger.summarize(metric="l2re")

        self.assertEqual(summary[0]["model"], "LGS")
        self.assertEqual(summary[0]["lead"], 5)
        self.assertAlmostEqual(summary[0]["mean"], 0.20)
        self.assertEqual(summary[0]["n_systems"], 2)
        self.assertEqual(summary[0]["n_samples"], 101)

    def test_summary_exposes_missing_systems_in_expected_population(self):
        ledger = ResultLedger(experiment="dense-rollout")
        ledger.add_batch("system-a", "LGS", 20, "l2re", 0.10, 4)

        summary = ledger.summarize(
            metric="l2re",
            expected_systems_by_lead={20: ("system-a", "system-b")},
        )

        self.assertFalse(summary[0]["complete"])
        self.assertEqual(summary[0]["expected_n_systems"], 2)
        self.assertEqual(summary[0]["missing_systems"], ["system-b"])

    def test_json_round_trip_preserves_raw_batches_and_metadata(self):
        ledger = ResultLedger(
            experiment="spectral-rollout",
            metadata={"checkpoint": "models/example.pth"},
        )
        ledger.add_batch("system-a", "LGS", 3, "lsd", 0.25, 8)

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "result.json"
            ledger.save(path)
            restored = ResultLedger.load(path)

        self.assertEqual(restored.experiment, "spectral-rollout")
        self.assertEqual(
            restored.metadata["checkpoint"], "models/example.pth"
        )
        self.assertEqual(restored.summarize("lsd")[0]["n_samples"], 8)

    def test_system_means_are_batch_weighted_and_public(self):
        ledger = ResultLedger(experiment="dense-rollout")
        ledger.add_batch("system-a", "LGS", 5, "l2re", 0.10, 3)
        ledger.add_batch("system-a", "LGS", 5, "l2re", 0.30, 1)
        ledger.add_batch("system-b", "LGS", 5, "lsd", 2.0, 4)

        rows = ledger.system_means(metric="l2re")

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["system"], "system-a")
        self.assertEqual(rows[0]["model"], "LGS")
        self.assertEqual(rows[0]["lead"], 5)
        self.assertEqual(rows[0]["metric"], "l2re")
        self.assertAlmostEqual(rows[0]["mean"], 0.15)
        self.assertEqual(rows[0]["n_samples"], 4)
        self.assertEqual(ledger.metric_names, ("l2re", "lsd"))


if __name__ == "__main__":
    unittest.main()
