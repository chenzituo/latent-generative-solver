import tempfile
import unittest
from pathlib import Path

from eval_rebuttal.merge_rollout_shards import merge_rollout_shards
from eval_rebuttal.results import ResultLedger


def _write_shard(path, start_batch, max_batches, value):
    ledger = ResultLedger(
        "dense-rollout",
        metadata={
            "models": [{"name": "LGS", "checkpoint": "/models/lgs.pth"}],
            "systems": ["FNO-v3"],
            "through": 20,
            "ratio": 0.1,
            "batch_size": 8,
            "start_batch": start_batch,
            "max_batches": max_batches,
            "nfe": 20,
            "seed": 0,
            "strict_checkpoint": True,
        },
    )
    ledger.add_batch("FNO-v3", "LGS", 5, "l2re", value, 8)
    ledger.save(path)


class MergeRolloutShardsTests(unittest.TestCase):
    def test_disjoint_batch_windows_are_concatenated(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.json"
            second = Path(directory) / "second.json"
            _write_shard(first, 0, 8, 0.1)
            _write_shard(second, 8, 16, 0.3)

            merged = merge_rollout_shards([first, second])

            rows = merged.system_means("l2re")
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(rows[0]["mean"], 0.2)
            self.assertEqual(
                merged.metadata["batch_windows"], [[0, 8], [8, 16]]
            )

    def test_overlapping_batch_windows_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.json"
            second = Path(directory) / "second.json"
            _write_shard(first, 0, 8, 0.1)
            _write_shard(second, 7, 16, 0.3)

            with self.assertRaisesRegex(
                ValueError, "overlapping batch windows"
            ):
                merge_rollout_shards([first, second])

    def test_gapped_batch_windows_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.json"
            second = Path(directory) / "second.json"
            _write_shard(first, 0, 8, 0.1)
            _write_shard(second, 9, 16, 0.3)

            with self.assertRaisesRegex(
                ValueError, "gapped batch windows"
            ):
                merge_rollout_shards([first, second])

    def test_first_batch_window_must_start_at_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            shard = Path(directory) / "part.json"
            _write_shard(shard, 8, 16, 0.1)

            with self.assertRaisesRegex(
                ValueError, "first batch window must start at zero"
            ):
                merge_rollout_shards([shard])

    def test_protocol_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.json"
            second = Path(directory) / "second.json"
            _write_shard(first, 0, 8, 0.1)
            _write_shard(second, 8, 16, 0.3)
            ledger = ResultLedger.load(second)
            ledger.metadata["seed"] = 1
            ledger.save(second)

            with self.assertRaisesRegex(ValueError, "protocol mismatch"):
                merge_rollout_shards([first, second])
