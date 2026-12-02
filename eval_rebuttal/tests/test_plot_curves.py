import unittest

from eval_rebuttal.plot_curves import (
    build_curve_data,
    format_denominator_segments,
)
from eval_rebuttal.results import ResultLedger


class PlotCurveTests(unittest.TestCase):
    def test_curve_data_keeps_aggregate_and_per_system_values(self):
        ledger = ResultLedger("dense-rollout")
        ledger.add_batch("A", "LGS", 1, "l2re", 0.1, 10)
        ledger.add_batch("B", "LGS", 1, "l2re", 0.3, 1)

        data = build_curve_data(
            ledger, "l2re", expected_systems_by_lead={1: ("A", "B")}
        )

        self.assertAlmostEqual(data["aggregate"][0]["mean"], 0.2)
        self.assertEqual(data["aggregate"][0]["n_systems"], 2)
        self.assertTrue(data["aggregate"][0]["complete"])
        self.assertEqual(
            [row["system"] for row in data["per_system"]], ["A", "B"]
        )

    def test_denominator_note_compacts_adjacent_equal_populations(self):
        rows = [
            {"lead": 1, "n_systems": 16},
            {"lead": 2, "n_systems": 16},
            {"lead": 3, "n_systems": 15},
            {"lead": 1, "n_systems": 16},
        ]

        self.assertEqual(
            format_denominator_segments(rows),
            "Eligible systems: n=16 (steps 1–2), n=15 (step 3)",
        )


if __name__ == "__main__":
    unittest.main()
