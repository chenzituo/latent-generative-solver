import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import ConcatDataset, Subset

from eval_rebuttal.pooled_lgs import (
    POOLED_DATASET_NAMES,
    add_future_targets,
    checkpoint_updates,
    load_pooled_dataset,
    pooled_protocol,
    reweight_pooled_samples,
)


class _ToyLatentVideo(torch.utils.data.Dataset):
    def __init__(self):
        self.data = torch.arange(10, dtype=torch.float32).view(10, 1, 1, 1)
        self.valid_idx = list(range(6))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return tuple(self.data[index + offset] for offset in range(5)) + (0,) * 9


class PooledLGSProtocolTests(unittest.TestCase):
    def test_future_targets_filter_last_start_and_append_next_frame(self):
        base = _ToyLatentVideo()
        combined = ConcatDataset([Subset(base, base.valid_idx)])

        augmented, weights, sizes = add_future_targets(combined)

        self.assertEqual(sizes, [5])
        self.assertEqual(len(weights), 5)
        self.assertEqual(augmented[0][-1].item(), 5.0)
        self.assertEqual(augmented[4][-1].item(), 9.0)

    def test_multiple_future_targets_preserve_temporal_order(self):
        base = _ToyLatentVideo()
        combined = ConcatDataset([Subset(base, base.valid_idx)])

        augmented, weights, sizes = add_future_targets(
            combined, future_steps=2
        )

        self.assertEqual(sizes, [4])
        self.assertEqual(len(weights), 4)
        self.assertEqual(
            [value.item() for value in augmented[0][-2:]],
            [5.0, 6.0],
        )
        self.assertEqual(
            [value.item() for value in augmented[3][-2:]],
            [8.0, 9.0],
        )
    def test_protocol_matches_paper_and_records_selection_gate(self):
        args = SimpleNamespace(
            batch_size=16,
            updates=100_000,
            steps_per_epoch=2_000,
            warmup_fraction=0.1,
            learning_rate=2.5e-5,
            beta2=0.95,
            weight_decay=1.0e-4,
            seed=0,
        )

        protocol = pooled_protocol(args, world_size=4)

        self.assertEqual(protocol["training_regime"], "pooled")
        self.assertEqual(protocol["optimizer_updates"], 100_000)
        self.assertEqual(protocol["global_batch_size"], 64)
        self.assertEqual(protocol["optimizer"]["learning_rate"], 2.5e-5)
        self.assertEqual(protocol["optimizer"]["betas"], (0.90, 0.95))
        self.assertEqual(protocol["scheduler"]["warmup_fraction"], 0.1)
        self.assertEqual(protocol["checkpoint_selection"], "validation-only")
        self.assertFalse(protocol["test_split_used_for_selection"])
        self.assertTrue(protocol["uses_frozen_submitted_vae"])

    def test_loader_uses_all_system_training_data(self):
        sentinel = object()
        with patch(
            "eval_rebuttal.pooled_lgs.LatentCompileDataset",
            return_value=sentinel,
        ) as loader:
            self.assertIs(load_pooled_dataset("/data", ratio=0.5), sentinel)
            loader.assert_called_once_with(ratio=0.5, subcat="train")

    def test_source_recipe_allows_200k_updates_and_beta2_0995(self):
        args = SimpleNamespace(
            batch_size=16,
            updates=200_000,
            steps_per_epoch=2_000,
            warmup_fraction=0.1,
            learning_rate=2.5e-5,
            beta2=0.995,
            weight_decay=1.0e-4,
            seed=3,
            protocol="source-recovery",
        )

        protocol = pooled_protocol(args, world_size=4)

        self.assertEqual(protocol["protocol_variant"], "source-recovery")
        self.assertEqual(protocol["optimizer_updates"], 200_000)
        self.assertEqual(protocol["optimizer"]["betas"], (0.90, 0.995))
        self.assertEqual(
            protocol["provenance_basis"],
            "LGS.py optimizer and 100 epochs x 2000 updates",
        )

    def test_current_paper_recipe_combines_200k_updates_with_beta2_095(self):
        args = SimpleNamespace(
            batch_size=16,
            updates=200_000,
            steps_per_epoch=2_000,
            warmup_fraction=0.1,
            learning_rate=2.5e-5,
            beta2=0.95,
            weight_decay=1.0e-4,
            seed=5,
            protocol="current-paper",
        )

        protocol = pooled_protocol(args, world_size=4)

        self.assertEqual(protocol["protocol_variant"], "current-paper")
        self.assertEqual(protocol["optimizer_updates"], 200_000)
        self.assertEqual(protocol["optimizer"]["betas"], (0.90, 0.95))
        self.assertEqual(
            protocol["provenance_basis"],
            "current paper/main.tex training schedule and optimizer text",
        )

    def test_validation_candidates_are_fixed_before_training(self):
        self.assertEqual(
            checkpoint_updates(100_000),
            (25_000, 50_000, 75_000, 100_000),
        )

    def test_family_reweighting_preserves_total_mass_and_requested_ratio(self):
        sizes = [2] * len(POOLED_DATASET_NAMES)
        base = [0.5] * sum(sizes)

        weighted = reweight_pooled_samples(
            base,
            sizes,
            {"PA-SWE": 2.0, "FNO-v4": 2.0},
        )

        masses = []
        offset = 0
        for size in sizes:
            masses.append(sum(weighted[offset : offset + size]))
            offset += size
        pa_swe = masses[POOLED_DATASET_NAMES.index("PA-SWE")]
        easy = masses[POOLED_DATASET_NAMES.index("W-VE")]
        self.assertAlmostEqual(sum(weighted), sum(base))
        self.assertAlmostEqual(pa_swe / easy, 2.0)


if __name__ == "__main__":
    unittest.main()
