import copy
import unittest

from eval_rebuttal.audit_e5b import validate_e5b_results
from eval_rebuttal.results import ResultLedger
from eval_rebuttal.systems import SYSTEMS


def complete_fixture():
    ledger = ResultLedger("dense-rollout-merged")
    for lead, value in ((1, 0.10), (5, 0.20), (10, 0.30)):
        for system in SYSTEMS:
            ledger.add_batch(
                system.name,
                "E5B-Uniform",
                lead,
                "l2re",
                value,
                4,
            )
    expected = {
        lead: tuple(system.name for system in SYSTEMS)
        for lead in (1, 5, 10)
    }
    summary = {"l2re": ledger.summarize("l2re", expected)}
    return ledger, summary


class AuditE5bTests(unittest.TestCase):
    def test_complete_result_recomputes_rebuttal_percentages(self):
        ledger, summary = complete_fixture()

        report = validate_e5b_results(ledger, summary)

        self.assertEqual(report["model"], "E5B-Uniform")
        self.assertEqual(report["expected_systems"], 16)
        self.assertEqual(
            report["l2re_percent"],
            {"1": 10.0, "5": 20.0, "10": 30.0},
        )

    def test_missing_system_is_rejected(self):
        ledger, summary = complete_fixture()
        ledger._batches = [
            row
            for row in ledger._batches
            if not (row["lead"] == 10 and row["system"] == "W-VE")
        ]

        with self.assertRaisesRegex(ValueError, "missing systems.*W-VE"):
            validate_e5b_results(ledger, summary)

    def test_summary_disagreement_is_rejected(self):
        ledger, summary = complete_fixture()
        bad_summary = copy.deepcopy(summary)
        row = next(
            row
            for row in bad_summary["l2re"]
            if row["lead"] == 5
        )
        row["mean"] += 0.01

        with self.assertRaisesRegex(ValueError, "summary mismatch.*lead 5"):
            validate_e5b_results(ledger, bad_summary)


if __name__ == "__main__":
    unittest.main()
