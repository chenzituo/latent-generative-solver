import unittest

import torch
import torch.nn as nn

from eval_rebuttal.history_methods import (
    MatchedBudgetHistoryLGS,
    MatchedBudgetLatentFlowStepper,
    history_transition_pairs,
    matched_budget_uniform_schedule,
)


class HistoryMethodTests(unittest.TestCase):
    def test_uniform_schedule_matches_submitted_token_budget(self):
        schedule = matched_budget_uniform_schedule()

        self.assertEqual(schedule.resolutions, (5, 5, 5, 16))
        self.assertEqual(schedule.field_tokens, 331)
        self.assertEqual(schedule.submitted_token_delta, -9)

    def test_uniform_history_builds_aligned_transition_pairs(self):
        frames = tuple(
            torch.full((1, 2, 16, 16), float(index))
            for index in range(5)
        )

        starts, targets = history_transition_pairs(
            frames, matched_budget_uniform_schedule()
        )

        self.assertEqual(
            tuple(value.shape[-2:] for value in starts),
            ((5, 5), (5, 5), (5, 5), (16, 16)),
        )
        self.assertEqual(
            tuple(value.shape[-2:] for value in targets),
            ((5, 5), (5, 5), (5, 5), (16, 16)),
        )
        self.assertEqual(
            tuple(value.mean().item() for value in starts),
            (0.0, 1.0, 2.0, 3.0),
        )
        self.assertEqual(
            tuple(value.mean().item() for value in targets),
            (1.0, 2.0, 3.0, 4.0),
        )

    def test_training_model_changes_only_history_representation(self):
        class EchoPredictor(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_shapes = None

            def forward(self, *values):
                fields = values[:4]
                self.input_shapes = tuple(
                    value.shape[-2:] for value in fields
                )
                return fields

        predictor = EchoPredictor()
        model = MatchedBudgetHistoryLGS(predictor=predictor)
        frames = tuple(
            torch.full((1, 2, 16, 16), float(index))
            for index in range(5)
        )
        zeros = (torch.zeros(1, 1),) * 8

        loss = model(*frames, *zeros)

        self.assertEqual(
            predictor.input_shapes,
            ((5, 5), (5, 5), (5, 5), (16, 16)),
        )
        self.assertAlmostEqual(loss.item(), 4.0)

    def test_comparator_has_same_trainable_parameter_count_as_pfft(self):
        from pygpt_network import PFFT

        kwargs = {
            "layers": 1,
            "embed_dim": 32,
            "num_heads": 4,
            "ff_hidden_dim": 64,
            "d_vae": 2,
            "dropout": 0.0,
        }
        comparator = MatchedBudgetHistoryLGS(**kwargs)
        submitted = PFFT(**kwargs)

        comparator_parameters = sum(
            parameter.numel() for parameter in comparator.parameters()
        )
        submitted_parameters = sum(
            parameter.numel() for parameter in submitted.parameters()
        )
        self.assertEqual(comparator_parameters, submitted_parameters)

    def test_rollout_preserves_full_latent_cache_and_uses_uniform_inputs(self):
        class IncrementPredictor(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_shapes = None

            def forward(self, *values):
                fields = values[:4]
                self.input_shapes = tuple(
                    value.shape[-2:] for value in fields
                )
                return tuple(value + 1.0 for value in fields)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.lgs_pred = IncrementPredictor()

        model = Model()
        stepper = MatchedBudgetLatentFlowStepper(model, nfe=1)
        state = tuple(
            torch.full((1, 2, 16, 16), float(index))
            for index in range(4)
        )

        next_state, prediction = stepper.step(state)

        self.assertEqual(
            model.lgs_pred.input_shapes,
            ((5, 5), (5, 5), (5, 5), (16, 16)),
        )
        self.assertEqual(prediction.shape[-2:], (16, 16))
        self.assertAlmostEqual(prediction.mean().item(), 4.0)
        self.assertIs(next_state[0], state[1])
        self.assertIs(next_state[1], state[2])
        self.assertIs(next_state[2], state[3])
        self.assertIs(next_state[3], prediction)


if __name__ == "__main__":
    unittest.main()
