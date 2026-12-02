import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from eval_rebuttal.dense_rollout import (
    _compile_test_dataset,
    _ground_truth,
    batch_index_is_selected,
    evaluate_with_matched_numpy_sampling,
    parse_metric_names,
)


class DenseRolloutSamplingTests(unittest.TestCase):
    def test_validation_split_is_forwarded_to_dataset_loader(self):
        system = SimpleNamespace(name="PA-NS", toggle=3)
        args = SimpleNamespace(ratio=0.1, split="valid")
        with patch(
            "eval_rebuttal.dense_rollout.CompileTestDatasetLead",
            return_value=("dataset", "weights", [8]),
        ) as loader:
            result = _compile_test_dataset(
                system, args, dataset_leads=[4, 9]
            )

        self.assertEqual(result, ("dataset", "weights", [8]))
        loader.assert_called_once_with(
            ratio=0.1,
            subcat="valid",
            toggle=3,
            lead=[4, 9],
            include_static=False,
        )

    def test_sparse_endpoint_targets_follow_requested_lead_order(self):
        batch = tuple(torch.tensor([value]) for value in range(7))

        truth = _ground_truth(batch, leads=(1, 5, 40), device="cpu")

        self.assertEqual(truth[1].item(), 4)
        self.assertEqual(truth[5].item(), 5)
        self.assertEqual(truth[40].item(), 6)

    def test_l2_only_endpoint_evaluation_rejects_unknown_metrics(self):
        self.assertEqual(parse_metric_names("l2re"), ("l2re",))
        with self.assertRaisesRegex(ValueError, "unknown metrics"):
            parse_metric_names("l2re,not-a-metric")

    def test_each_model_receives_the_same_numpy_dataset_samples(self):
        np.random.seed(17)
        observed = {}

        def evaluate(model_name):
            observed[model_name] = np.random.choice(
                1000, size=20, replace=False
            ).tolist()

        evaluate_with_matched_numpy_sampling(
            ("LGS", "DPOT-396M"), evaluate
        )

        self.assertEqual(observed["LGS"], observed["DPOT-396M"])

    def test_batch_window_uses_exclusive_upper_bound(self):
        selected = [
            index
            for index in range(40)
            if batch_index_is_selected(index, start_batch=8, max_batches=16)
        ]
        self.assertEqual(selected, list(range(8, 16)))

    def test_zero_sample_ratio_fails_with_actionable_context(self):
        system = SimpleNamespace(name="PA-NS", toggle=3)
        args = SimpleNamespace(ratio=0.01)
        with patch(
            "eval_rebuttal.dense_rollout.CompileTestDatasetLead",
            side_effect=ZeroDivisionError("division by zero"),
        ):
            with self.assertRaisesRegex(
                ValueError,
                r"PA-NS has zero samples at ratio=0\.01; increase --ratio",
            ):
                _compile_test_dataset(system, args, dataset_leads=[4, 9])


if __name__ == "__main__":
    unittest.main()
