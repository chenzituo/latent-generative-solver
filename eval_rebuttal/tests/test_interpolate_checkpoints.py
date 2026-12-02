import unittest

import torch

from eval_rebuttal.interpolate_checkpoints import interpolate_state_dicts


class CheckpointInterpolationTests(unittest.TestCase):
    def test_interpolates_floating_tensors(self):
        parent = {"weight": torch.tensor([0.0, 2.0])}
        child = {"weight": torch.tensor([4.0, 6.0])}

        result = interpolate_state_dicts(parent, child, alpha=0.25)

        self.assertTrue(torch.equal(result["weight"], torch.tensor([1.0, 3.0])))

    def test_rejects_mismatched_keys_and_invalid_alpha(self):
        with self.assertRaises(ValueError):
            interpolate_state_dicts({"a": torch.ones(1)}, {"b": torch.ones(1)}, 0.5)
        with self.assertRaises(ValueError):
            interpolate_state_dicts({"a": torch.ones(1)}, {"a": torch.ones(1)}, 1.1)


if __name__ == "__main__":
    unittest.main()
