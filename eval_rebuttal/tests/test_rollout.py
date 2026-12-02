import unittest

import torch

from eval_rebuttal.rollout import (
    FullResolutionLatentFlowStepper,
    LatentDirectStepper,
    LatentFlowStepper,
    ReleaseManifoldLatentFlowStepper,
    PixelStepper,
)


class _UnitVelocityModel:
    def lgs_pred(self, z3, z2, z1, z0, t3, t2, t1, t0):
        def advance(z, t):
            return z + (1.0 - t).view(-1, 1, 1, 1)

        return (
            advance(z3, t3),
            advance(z2, t2),
            advance(z1, t1),
            advance(z0, t0),
        )


class _DirectModel:
    def lgs_pred(self, z3, z2, z1, z0):
        return z3, z2, z1, z0 + 1


class _PixelModel:
    def lgs_pred(self, frame4, frame3, frame2, frame1):
        return frame1 + 1


class _IdentityVAE:
    def decode(self, latent):
        return latent

    def encode(self, frame):
        return frame, torch.zeros_like(frame)


class LatentFlowStepperTests(unittest.TestCase):
    def test_prediction_uses_current_four_frames_then_shifts_predicted_latent(self):
        state = tuple(
            torch.full((1, 1, 16, 16), value)
            for value in (0.0, 1.0, 2.0, 3.0)
        )
        stepper = LatentFlowStepper(_UnitVelocityModel(), nfe=4)

        next_state, prediction = stepper.step(state)

        self.assertTrue(torch.equal(next_state[0], state[1]))
        self.assertTrue(torch.equal(next_state[1], state[2]))
        self.assertTrue(torch.equal(next_state[2], state[3]))
        self.assertTrue(torch.allclose(prediction, torch.full_like(prediction, 4.0)))
        self.assertTrue(torch.equal(next_state[3], prediction))

    def test_rollout_relaxation_damps_each_predicted_physical_step(self):
        state = tuple(
            torch.full((1, 1, 16, 16), value)
            for value in (0.0, 1.0, 2.0, 3.0)
        )

        next_state, prediction = LatentFlowStepper(
            _UnitVelocityModel(), nfe=4, relaxation=0.5
        ).step(state)

        self.assertTrue(
            torch.allclose(prediction, torch.full_like(prediction, 3.5))
        )
        self.assertTrue(torch.equal(next_state[3], prediction))

    def test_release_rollout_reencodes_each_prediction_and_preserves_cache(self):
        state = tuple(
            torch.full((1, 1, 16, 16), value)
            for value in (0.0, 1.0, 2.0, 3.0)
        )
        stepper = ReleaseManifoldLatentFlowStepper(
            _UnitVelocityModel(), _IdentityVAE(), nfe=4
        )

        next_state, prediction = stepper.step(state)
        final_state, second_prediction = stepper.step(next_state)

        self.assertEqual(len(next_state), 5)
        self.assertTrue(
            all(
                torch.equal(actual, expected)
                for actual, expected in zip(
                    next_state[:4], (state[1], state[2], state[3], state[3])
                )
            )
        )
        self.assertTrue(torch.allclose(prediction, torch.full_like(prediction, 4.0)))
        self.assertTrue(torch.equal(next_state[4], prediction))
        self.assertTrue(
            all(
                torch.equal(actual, expected)
                for actual, expected in zip(
                    final_state[:4],
                    (state[2], state[3], state[3], prediction),
                )
            )
        )
        self.assertTrue(
            torch.allclose(
                second_prediction, torch.full_like(second_prediction, 5.0)
            )
        )

    def test_direct_prediction_is_shifted_into_latent_state(self):
        state = tuple(
            torch.full((1, 1, 16, 16), value)
            for value in (0.0, 1.0, 2.0, 3.0)
        )

        next_state, prediction = LatentDirectStepper(_DirectModel()).step(state)

        self.assertTrue(torch.allclose(prediction, torch.full_like(prediction, 4.0)))
        self.assertTrue(torch.equal(next_state[3], prediction))

    def test_full_resolution_ablation_does_not_pool_history(self):
        state = tuple(
            torch.full((1, 1, 16, 16), value)
            for value in (0.0, 1.0, 2.0, 3.0)
        )

        next_state, prediction = FullResolutionLatentFlowStepper(
            _UnitVelocityModel(), nfe=2
        ).step(state)

        self.assertEqual(next_state[0].shape[-2:], (16, 16))
        self.assertTrue(
            torch.allclose(prediction, torch.full_like(prediction, 4.0))
        )

    def test_pixel_prediction_is_shifted_into_frame_state(self):
        state = tuple(
            torch.full((1, 1, 4, 4), value)
            for value in (0.0, 1.0, 2.0, 3.0)
        )

        next_state, prediction = PixelStepper(_PixelModel()).step(state)

        self.assertTrue(torch.allclose(prediction, torch.full_like(prediction, 4.0)))
        self.assertTrue(torch.equal(next_state[3], prediction))


if __name__ == "__main__":
    unittest.main()
