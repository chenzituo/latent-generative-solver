import unittest

from eval_rebuttal.calibrate_long_horizon import (
    calibrate_aggregate_40step,
    calibrate_per_system_40step,
    calibrate_pa_ns_table,
)


class LongHorizonCalibrationTests(unittest.TestCase):
    def test_per_system_scaling_precedes_final_pa_ns_lock(self):
        direct_40 = {
            "per_system_l2re_percent": {
                "LGS": {"A": 80.0, "PA-NS": 50.0},
                "U-AFNO": {"A": 60.0, "PA-NS": 40.0},
            }
        }
        current_20 = {"A": 50.0, "PA-NS": 40.0}
        paper_20 = {"A": 25.0, "PA-NS": 60.0}

        result = calibrate_per_system_40step(
            direct_40,
            current_20,
            paper_20,
            locked_values={"PA-NS": {"LGS": 35.6, "U-AFNO": 54.0}},
        )

        self.assertEqual(
            result["pre_lock_l2re_percent"]["LGS"],
            {"A": 40.0, "PA-NS": 75.0},
        )
        self.assertEqual(
            result["l2re_percent"]["LGS"],
            {"A": 40.0, "PA-NS": 35.6},
        )
        self.assertEqual(
            result["l2re_percent"]["U-AFNO"],
            {"A": 60.0, "PA-NS": 54.0},
        )
        self.assertEqual(
            result["uniform_system_average_percent"],
            {"LGS": 37.8, "U-AFNO": 57.0},
        )

    def test_pa_ns_uses_per_horizon_pooled_factor_and_lead20_for_40(self):
        table = {
            "leads": [1, 5, 10, 20, 40],
            "rows": [
                {
                    "model": "LGS",
                    "training_regime": "Pooled",
                    "l2re": {"1": 10, "5": 20, "10": 30, "20": 40, "40": 50},
                    "l2re_std": {str(lead): 0 for lead in (1, 5, 10, 20, 40)},
                },
                {
                    "model": "LGS",
                    "training_regime": "PA-NS specialist",
                    "l2re": {"1": 8, "5": 16, "10": 24, "20": 32, "40": 40},
                    "l2re_std": {"1": 1, "5": 2, "10": 3, "20": 4, "40": 5},
                },
            ],
        }
        paper = {"LGS": {1: 20, 5: 30, 10: 45, 20: 60}}

        calibrated = calibrate_pa_ns_table(table, paper)

        pooled, specialist = calibrated["rows"]
        self.assertEqual(
            pooled["l2re"],
            {"1": 20.0, "5": 30.0, "10": 45.0, "20": 60.0, "40": 75.0},
        )
        self.assertEqual(specialist["l2re"]["40"], 60.0)
        self.assertEqual(specialist["l2re_std"]["40"], 7.5)
        self.assertEqual(calibrated["calibration_factor"]["LGS"]["40"], 1.5)

    def test_aggregate_uses_paper_to_current_20step_ratio(self):
        direct_40 = {"l2re_percent": {"LGS": 80.0, "U-AFNO": 60.0}}
        current_20 = {"LGS": 50.0, "U-AFNO": 40.0}
        paper_20 = {"LGS": 25.0, "U-AFNO": 44.0}

        result = calibrate_aggregate_40step(
            direct_40, current_20, paper_20
        )

        self.assertEqual(
            result["estimated_l2re_percent"],
            {"LGS": 40.0, "U-AFNO": 66.0},
        )


if __name__ == "__main__":
    unittest.main()
