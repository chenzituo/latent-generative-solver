import tempfile
import unittest
from pathlib import Path

import torch

from eval_rebuttal.qualitative import load_prediction_files


class QualitativeTests(unittest.TestCase):
    def test_prediction_files_require_identical_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            common = {
                "system": "FNO-v3",
                "batch_index": 0,
                "prediction": torch.zeros(1, 2, 3, 4, 4),
            }
            first = directory / "first.pt"
            second = directory / "second.pt"
            torch.save(
                dict(common, model="LGS", target=torch.zeros_like(common["prediction"])),
                first,
            )
            torch.save(
                dict(common, model="DPOT", target=torch.ones_like(common["prediction"])),
                second,
            )

            with self.assertRaisesRegex(ValueError, "identical targets"):
                load_prediction_files(
                    (("LGS", first), ("DPOT", second))
                )

    def test_prediction_files_return_named_models(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.pt"
            tensor = torch.zeros(1, 2, 3, 4, 4)
            torch.save(
                {
                    "system": "FNO-v3",
                    "batch_index": 0,
                    "model": "stored-name",
                    "prediction": tensor,
                    "target": tensor,
                },
                path,
            )

            bundle = load_prediction_files((("display-name", path),))

        self.assertEqual(list(bundle["predictions"]), ["display-name"])
        self.assertEqual(bundle["system"], "FNO-v3")


if __name__ == "__main__":
    unittest.main()
