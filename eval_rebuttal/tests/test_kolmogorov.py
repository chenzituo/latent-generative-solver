import unittest

import torch
from torch.utils.data import DataLoader, Dataset

from eval_rebuttal.kolmogorov import (
    configure_lgs_resolution,
    evaluate_one_step,
    KolmogorovTrajectoryDataset,
    RelativeL2Accumulator,
)


class KolmogorovProtocolTests(unittest.TestCase):
    def test_public_split_and_windows_are_fixed(self):
        trajectories = torch.arange(
            2500 * 2 * 8 * 2 * 2, dtype=torch.float32
        ).reshape(2500, 2, 8, 2, 2)

        train = KolmogorovTrajectoryDataset(
            trajectories, split="train", train_fraction=0.1, resolution=2
        )
        valid = KolmogorovTrajectoryDataset(
            trajectories, split="valid", resolution=2
        )
        test = KolmogorovTrajectoryDataset(
            trajectories, split="test", resolution=2
        )

        self.assertEqual(train.trajectory_indices, tuple(range(200)))
        self.assertEqual(len(train), 200 * 4)
        self.assertEqual(len(valid), 450 * 4)
        self.assertEqual(len(test), 50 * 4)

        frames = train[-1]
        self.assertEqual(len(frames), 5)
        self.assertTrue(all(frame.shape == (3, 2, 2) for frame in frames))
        self.assertTrue(torch.equal(frames[-1][:2], trajectories[199, :, 7]))
        self.assertEqual(torch.count_nonzero(frames[-1][2]).item(), 0)

    def test_relative_l2_is_invariant_to_batch_boundaries(self):
        target = torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape(4, 1, 1, 1)
        prediction = target + torch.tensor([1.0, 0.0, -1.0, 2.0]).reshape(
            4, 1, 1, 1
        )

        whole = RelativeL2Accumulator()
        whole.update(prediction, target)
        split = RelativeL2Accumulator()
        split.update(prediction[:1], target[:1])
        split.update(prediction[1:], target[1:])

        expected = torch.linalg.vector_norm(prediction - target) / torch.linalg.vector_norm(
            target
        )
        self.assertAlmostEqual(whole.compute(), expected.item(), places=7)
        self.assertAlmostEqual(split.compute(), expected.item(), places=7)

    def test_256_resolution_adapter_preserves_pyramid_shapes(self):
        class Predictor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                for index, side in enumerate((16, 8, 4, 2, 32, 64)):
                    self.register_buffer(
                        "s_pos{}".format(index), torch.zeros(side * side, 4)
                    )
                self.out_proj = torch.nn.Linear(4, 2, bias=False)

        model = torch.nn.Module()
        model.lgs_pred = Predictor()
        configure_lgs_resolution(model, 256)

        tokens = [
            torch.zeros(1, side * side, 4) for side in (4, 8, 16, 32)
        ]
        positioned = model.lgs_pred.add_pos(*tokens)
        outputs = model.lgs_pred.out_proj_parallel(*positioned)

        self.assertEqual(
            [tuple(value.shape) for value in outputs],
            [(1, 2, 4, 4), (1, 2, 8, 8), (1, 2, 16, 16), (1, 2, 32, 32)],
        )

    def test_one_step_evaluation_uses_four_history_frames_and_fifth_target(self):
        class FiveFrames(Dataset):
            def __len__(self):
                return 3

            def __getitem__(self, _):
                history = tuple(torch.zeros(3, 8, 8) for _ in range(4))
                return history + (torch.ones(3, 8, 8),)

        class IdentityVAE(torch.nn.Module):
            def encode(self, value):
                return value, torch.zeros_like(value)

            def decode(self, value):
                return value

        class UnitPredictor(torch.nn.Module):
            def lgs_pred(self, z3, z2, z1, z0, *times):
                return z3, z2, z1, z0 + 1

        result = evaluate_one_step(
            UnitPredictor(),
            IdentityVAE(),
            DataLoader(FiveFrames(), batch_size=2),
            device=torch.device("cpu"),
            nfe=1,
        )

        self.assertEqual(result["samples"], 3)
        self.assertAlmostEqual(result["l2re"], 0.0, places=7)


if __name__ == "__main__":
    unittest.main()
