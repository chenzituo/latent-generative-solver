import tempfile
import unittest
from pathlib import Path

from eval_rebuttal.results import ResultLedger
from eval_rebuttal.select_lgs_recovery import select_validation_checkpoint


class LgsRecoverySelectionTests(unittest.TestCase):
    def test_result_model_selects_one_row_from_shared_validation_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = ResultLedger(
                "dense-rollout",
                metadata={"split": "valid", "systems": ["PA-NS"]},
            )
            for model, value in (("LGS", 0.4), ("LGS-specialist", 0.3)):
                for lead in (1, 5, 10, 20):
                    ledger.add_batch(
                        "PA-NS", model, lead, "l2re", value, 8
                    )
            ledger_path = Path(directory) / "shared.json"
            ledger.save(ledger_path)
            checkpoint = Path(directory) / "candidate.pth"
            checkpoint.touch()

            report = select_validation_checkpoint(
                [
                    {
                        "label": "pooled",
                        "ledger": str(ledger_path),
                        "checkpoint": str(checkpoint),
                        "result_model": "LGS",
                    }
                ]
            )

        self.assertEqual(
            report["candidates"][0]["l2re_percent"]["20"], 40.0
        )

    def test_selects_lowest_validation_20step_without_test_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            candidates = []
            for label, value in (("candidate-a", 0.4), ("candidate-b", 0.3)):
                ledger = ResultLedger(
                    "dense-rollout",
                    metadata={"split": "valid", "systems": ["PA-NS"]},
                )
                for lead in (1, 5, 10, 20):
                    ledger.add_batch(
                        "PA-NS", "LGS-PA-NS-specialist", lead,
                        "l2re", value, 8
                    )
                path = Path(directory) / "{}.json".format(label)
                ledger.save(path)
                checkpoint = Path(directory) / "{}.pth".format(label)
                checkpoint.touch()
                candidates.append(
                    {
                        "label": label,
                        "ledger": str(path),
                        "checkpoint": str(checkpoint),
                    }
                )

            report = select_validation_checkpoint(candidates)

        self.assertEqual(report["selected_label"], "candidate-b")
        self.assertEqual(report["selection_metric"], "validation 20-step L2RE")
        self.assertFalse(report["test_split_used"])


if __name__ == "__main__":
    unittest.main()
