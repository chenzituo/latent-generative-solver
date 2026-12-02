import unittest

import torch

from eval_rebuttal.metrics import (
    historical_batch_relative_l2_error,
    log_spectral_distance,
    relative_l2_error,
    temporal_autocorrelation_error,
)


class SpectralMetricTests(unittest.TestCase):
    def test_log_spectral_distance_is_translation_invariant(self):
        target = torch.rand(2, 3, 16, 16)
        translated = torch.roll(target, shifts=(3, -2), dims=(-2, -1))

        distance = log_spectral_distance(translated, target)

        self.assertLess(distance.item(), 1e-5)

    def test_temporal_autocorrelation_error_detects_destroyed_order(self):
        base = torch.arange(6, dtype=torch.float32).view(1, 6, 1, 1, 1)
        target = base.expand(1, 6, 1, 4, 4)
        reversed_middle = target[:, [0, 4, 3, 2, 1, 5]]

        identical = temporal_autocorrelation_error(target, target, lag=1)
        reordered = temporal_autocorrelation_error(reversed_middle, target, lag=1)

        self.assertAlmostEqual(identical.item(), 0.0)
        self.assertGreater(reordered.item(), 0.1)

    def test_relative_l2_error_averages_per_sample_ratios(self):
        target = torch.stack((torch.ones(1, 2, 2), 2 * torch.ones(1, 2, 2)))
        prediction = torch.zeros_like(target)

        error = relative_l2_error(prediction, target)

        self.assertAlmostEqual(error.item(), 1.0)

    def test_historical_batch_l2re_uses_one_norm_ratio(self):
        target = torch.stack((torch.ones(1, 1, 1), 10 * torch.ones(1, 1, 1)))
        prediction = torch.stack((torch.zeros(1, 1, 1), 10 * torch.ones(1, 1, 1)))

        per_sample = relative_l2_error(prediction, target)
        historical = historical_batch_relative_l2_error(
            prediction, target, eps=0.0
        )

        self.assertAlmostEqual(per_sample.item(), 0.5)
        self.assertAlmostEqual(historical.item(), 1.0 / (101.0 ** 0.5))


if __name__ == "__main__":
    unittest.main()
