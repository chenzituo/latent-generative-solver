import tempfile
import unittest
from pathlib import Path

from eval_rebuttal.merge_ledgers import merge_ledgers
from eval_rebuttal.results import ResultLedger


class MergeLedgersTests(unittest.TestCase):
    def test_independent_model_ledgers_merge_into_one_result(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            lgs_path = directory / "lgs.json"
            dpot_path = directory / "dpot.json"
            lgs = ResultLedger("dense-rollout", {"checkpoint": "lgs.pth"})
            lgs.add_batch("FNO-v3", "LGS", 5, "l2re", 0.1, 8)
            lgs.save(lgs_path)
            dpot = ResultLedger("dense-rollout", {"checkpoint": "dpot.pth"})
            dpot.add_batch("FNO-v3", "DPOT", 5, "l2re", 0.2, 8)
            dpot.save(dpot_path)

            merged = merge_ledgers((lgs_path, dpot_path))

        rows = merged.summarize("l2re")
        self.assertEqual([row["model"] for row in rows], ["DPOT", "LGS"])
        self.assertEqual(merged.metadata["source_ledgers"], [
            str(lgs_path.resolve()),
            str(dpot_path.resolve()),
        ])

    def test_overlapping_model_results_fail_instead_of_double_counting(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index in range(2):
                path = Path(directory) / "part{}.json".format(index)
                ledger = ResultLedger("dense-rollout")
                ledger.add_batch(
                    "FNO-v3", "LGS", 5, "l2re", 0.1 + index, 8
                )
                ledger.save(path)
                paths.append(path)

            with self.assertRaisesRegex(ValueError, "overlapping results"):
                merge_ledgers(paths)


if __name__ == "__main__":
    unittest.main()
