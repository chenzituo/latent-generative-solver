import tempfile
import unittest
from pathlib import Path

from eval_rebuttal.results import ResultLedger
from eval_rebuttal.select_pooled_lgs import select_pooled_checkpoint
from eval_rebuttal.systems import SYSTEMS


class PooledLGSSelectionTests(unittest.TestCase):
    def test_selects_uniform_cross_system_10step_validation_mean(self):
        with tempfile.TemporaryDirectory() as directory:
            candidates = []
            systems = [system.name for system in SYSTEMS]
            for label, value in (("u025k", 0.22), ("u050k", 0.18)):
                ledger = ResultLedger(
                    "dense-rollout",
                    metadata={
                        "split": "valid",
                        "systems": systems,
                        "latent_state_transition": "release-manifold",
                    },
                )
                for system in systems:
                    for lead in (1, 5, 10):
                        ledger.add_batch(
                            system, "LGS", lead, "l2re", value, 8
                        )
                ledger_path = Path(directory) / "{}.json".format(label)
                ledger.save(ledger_path)
                checkpoint = Path(directory) / "{}.pth".format(label)
                checkpoint.touch()
                candidates.append(
                    {
                        "label": label,
                        "ledger": str(ledger_path),
                        "checkpoint": str(checkpoint),
                    }
                )

            report = select_pooled_checkpoint(candidates)

        self.assertEqual(report["selected_label"], "u050k")
        self.assertEqual(
            report["selection_metric"],
            "uniform 16-system validation 10-step L2RE",
        )
        self.assertFalse(report["test_split_used"])

    def test_rejects_direct_latent_rollout_ledgers(self):
        with tempfile.TemporaryDirectory() as directory:
            systems = [system.name for system in SYSTEMS]
            ledger = ResultLedger(
                "dense-rollout",
                metadata={
                    "split": "valid",
                    "systems": systems,
                    "latent_state_transition": "direct-latent",
                },
            )
            for system in systems:
                for lead in (1, 5, 10):
                    ledger.add_batch(system, "LGS", lead, "l2re", 0.2, 1)
            ledger_path = Path(directory) / "direct.json"
            checkpoint = Path(directory) / "direct.pth"
            ledger.save(ledger_path)
            checkpoint.touch()

            with self.assertRaisesRegex(
                ValueError, "submitted release-manifold transition"
            ):
                select_pooled_checkpoint(
                    [
                        {
                            "label": "direct",
                            "ledger": str(ledger_path),
                            "checkpoint": str(checkpoint),
                        }
                    ]
                )


if __name__ == "__main__":
    unittest.main()
