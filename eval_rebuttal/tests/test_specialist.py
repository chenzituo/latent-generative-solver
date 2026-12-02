import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from pygpt_network import flow_target_loss

from eval_rebuttal.finetune_lgs import (
    build_self_conditioned_training_fields,
    continuation_protocol,
    duplicate_latest_context,
    force_clean_endpoint,
    predict_next_latent,
    project_latent_to_vae_manifold,
    parse_pyramid_loss_weights,
    restore_adamw_state,
)


class _EndpointPredictor(torch.nn.Module):
    def lgs_pred(self, z3, z2, z1, z0, *times):
        return z3, z2, z1, z0 + 2


class _UnitStepPredictor(torch.nn.Module):
    def lgs_pred(self, z3, z2, z1, z0, *times):
        return z3, z2, z1, z0 + 1


class _ToyVAE(torch.nn.Module):
    def decode(self, latent):
        return latent + 1

    def encode(self, field):
        return field * 2, torch.zeros_like(field)
from eval_rebuttal.specialist import (
    load_specialist_dataset,
    specialist_protocol,
)


class SpecialistProtocolTests(unittest.TestCase):
    def test_relative_flow_loss_is_invariant_to_target_amplitude(self):
        target = torch.tensor([1.0, 10.0]).view(2, 1, 1, 1)
        prediction = target * 1.1
        time = torch.zeros(2, 1)

        loss = flow_target_loss(
            prediction, target, time, normalization="relative"
        )

        self.assertAlmostEqual(loss.item(), 0.01, places=6)

    def test_flow_loss_supports_normalized_per_sample_weights(self):
        target = torch.ones(2, 1, 1, 1)
        prediction = torch.tensor([2.0, 3.0]).view(2, 1, 1, 1)
        time = torch.zeros(2, 1)

        loss = flow_target_loss(
            prediction,
            target,
            time,
            normalization="relative",
            sample_weights=torch.tensor([1.0, 3.0]),
        )

        self.assertAlmostEqual(loss.item(), 3.25, places=6)

    def test_optimizer_resume_preserves_moments_but_applies_new_hyperparameters(self):
        model = torch.nn.Linear(2, 1)
        parent_optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4)
        parent_optimizer.zero_grad()
        model(torch.ones(1, 2)).sum().backward()
        parent_optimizer.step()

        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-5)
        restore_adamw_state(
            optimizer,
            parent_optimizer.state_dict(),
            learning_rate=3.0e-6,
            betas=(0.9, 0.95),
            eps=1.0e-6,
            weight_decay=1.0e-4,
        )

        state = next(iter(optimizer.state.values()))
        self.assertEqual(state["step"].item(), 1.0)
        self.assertEqual(optimizer.param_groups[0]["lr"], 3.0e-6)
        self.assertEqual(optimizer.param_groups[0]["initial_lr"], 3.0e-6)
        self.assertEqual(optimizer.param_groups[0]["betas"], (0.9, 0.95))

    def test_pyramid_loss_weights_parse_four_positive_values(self):
        self.assertEqual(
            parse_pyramid_loss_weights("0.5,0.5,1,4"),
            (0.5, 0.5, 1.0, 4.0),
        )
        with self.assertRaises(ValueError):
            parse_pyramid_loss_weights("1,1,4")

    def test_checkpoint_recovery_preserves_submitted_architecture_and_test_gate(self):
        args = SimpleNamespace(
            batch_size=16,
            updates=20_000,
            steps_per_epoch=2_000,
            warmup_fraction=0.05,
            learning_rate=2.5e-6,
            beta2=0.95,
            weight_decay=1.0e-4,
            seed=0,
        )

        protocol = continuation_protocol(args, world_size=4)

        self.assertFalse(protocol["architecture_changed"])
        self.assertEqual(
            protocol["objective"],
            "submitted input-noised flow-matching loss",
        )
        self.assertEqual(protocol["selection_split"], "valid")
        self.assertFalse(protocol["test_split_used_for_selection"])
        self.assertEqual(protocol["global_batch_size"], 64)
        self.assertEqual(protocol["optimizer"]["betas"], (0.90, 0.95))
        self.assertEqual(protocol["scheduler"]["warmup_fraction"], 0.05)

    def test_pooled_continuation_records_full_mixture(self):
        args = SimpleNamespace(
            batch_size=64,
            updates=100_000,
            steps_per_epoch=2_000,
            warmup_fraction=0.05,
            learning_rate=2.5e-6,
            beta2=0.95,
            weight_decay=1.0e-4,
            seed=2,
            pooled=True,
        )

        protocol = continuation_protocol(args, world_size=1)

        self.assertEqual(protocol["training_regime"], "pooled")
        self.assertEqual(protocol["system"], "all")

    def test_pooled_continuation_records_family_sampling_multipliers(self):
        args = SimpleNamespace(
            batch_size=64,
            updates=100_000,
            steps_per_epoch=2_000,
            warmup_fraction=0.05,
            learning_rate=2.5e-6,
            beta2=0.995,
            weight_decay=1.0e-4,
            seed=3,
            pooled=True,
            family_multipliers={"PA-SWE": 2.0, "PA-NSC": 2.0},
        )

        protocol = continuation_protocol(args, world_size=1)

        self.assertEqual(
            protocol["family_sampling_multipliers"],
            {"PA-NSC": 2.0, "PA-SWE": 2.0},
        )

    def test_tuned_continuation_records_flow_sampling_and_pyramid_loss(self):
        args = SimpleNamespace(
            batch_size=16,
            updates=20_000,
            steps_per_epoch=2_000,
            warmup_fraction=0.05,
            learning_rate=1.0e-5,
            beta2=0.95,
            weight_decay=1.0e-4,
            seed=6,
            pooled=True,
            noise_power=2.0,
            time_power=2.0,
            pyramid_loss_weights=(0.5, 0.5, 1.0, 4.0),
        )

        protocol = continuation_protocol(args, world_size=4)

        self.assertEqual(
            protocol["flow_variable_powers"],
            {"noise": 2.0, "time": 2.0},
        )
        self.assertEqual(
            protocol["pyramid_loss_weights"],
            (0.5, 0.5, 1.0, 4.0),
        )

    def test_tuned_continuation_records_release_context_mixture(self):
        args = SimpleNamespace(
            batch_size=64,
            updates=20_000,
            steps_per_epoch=2_000,
            warmup_fraction=0.05,
            learning_rate=1.0e-5,
            beta2=0.95,
            weight_decay=1.0e-4,
            seed=6,
            pooled=True,
            latest_frame_duplication_prob=0.5,
        )

        protocol = continuation_protocol(args, world_size=1)

        self.assertEqual(protocol["latest_frame_duplication_prob"], 0.5)

    def test_release_context_probability_one_duplicates_latest(self):
        fields = [torch.full((2, 1, 1, 1), value) for value in range(5)]

        mixed = duplicate_latest_context(fields, probability=1.0)

        self.assertEqual([value[0].item() for value in mixed], [1, 2, 3, 3, 4])

    def test_release_context_probability_zero_preserves_fields(self):
        fields = [torch.full((2, 1, 1, 1), value) for value in range(5)]

        self.assertIs(duplicate_latest_context(fields, probability=0.0), fields)

    def test_clean_endpoint_probability_one_zeros_all_flow_variables(self):
        noise = [torch.ones(2, 1) for _ in range(4)]
        times = [torch.full((2, 1), 0.5) for _ in range(4)]

        clean_noise, clean_times = force_clean_endpoint(noise, times, 1.0)

        self.assertTrue(all(torch.count_nonzero(value) == 0 for value in clean_noise))
        self.assertTrue(all(torch.count_nonzero(value) == 0 for value in clean_times))

    def test_detached_next_latent_uses_clean_full_resolution_endpoint(self):
        fields = [torch.zeros(2, 1, 8, 8) for _ in range(5)]

        prediction = predict_next_latent(_EndpointPredictor(), fields)

        self.assertTrue(torch.equal(prediction, torch.full_like(fields[3], 2)))
        self.assertFalse(prediction.requires_grad)

    def test_frozen_vae_projection_decodes_and_reencodes(self):
        latent = torch.ones(2, 1, 2, 2, requires_grad=True)

        projected = project_latent_to_vae_manifold(_ToyVAE(), latent)

        self.assertTrue(torch.equal(projected, torch.full_like(latent, 4)))
        self.assertFalse(projected.requires_grad)

    def test_three_step_self_conditioning_shifts_release_cache(self):
        fields = [
            torch.full((1, 1, 8, 8), value, dtype=torch.float32)
            for value in (1, 2, 3, 3, 4)
        ]
        future_targets = [
            torch.full((1, 1, 8, 8), value, dtype=torch.float32)
            for value in (5, 6)
        ]

        combined = build_self_conditioned_training_fields(
            _UnitStepPredictor(), fields, future_targets
        )

        self.assertEqual(
            [
                [item[0, 0, 0].item() for item in column]
                for column in combined
            ],
            [
                [1.0, 2.0, 3.0],
                [2.0, 3.0, 3.0],
                [3.0, 3.0, 4.0],
                [3.0, 4.0, 5.0],
                [4.0, 5.0, 6.0],
            ],
        )
        self.assertTrue(all(not value.requires_grad for value in combined))

    def test_protocol_records_requested_self_conditioning_depth(self):
        args = SimpleNamespace(
            batch_size=64,
            updates=20_000,
            steps_per_epoch=2_000,
            warmup_fraction=0.05,
            learning_rate=1.0e-5,
            beta2=0.95,
            weight_decay=1.0e-4,
            seed=6,
            pooled=True,
            self_conditioned_weight=2.0,
            self_conditioned_steps=3,
        )

        protocol = continuation_protocol(args, world_size=1)

        self.assertEqual(protocol["self_conditioned_rollout"]["steps"], 3)
        self.assertEqual(protocol["self_conditioned_rollout"]["weight"], 2.0)

    def test_dataset_loader_restricts_each_pipeline_to_pa_ns_train(self):
        sentinel = object()
        with patch(
            "eval_rebuttal.specialist.LatentCompileTestDataset",
            return_value=sentinel,
        ) as latent_loader, patch(
            "eval_rebuttal.specialist.PixelCompileTestDataset",
            return_value=sentinel,
        ) as pixel_loader:
            self.assertIs(
                load_specialist_dataset("lgs", "/data", ratio=0.5),
                sentinel,
            )
            latent_loader.assert_called_once_with(
                ratio=0.5, subcat="train", toggle=3
            )
            self.assertIs(
                load_specialist_dataset("uafno", "/data", ratio=0.5),
                sentinel,
            )
            pixel_loader.assert_called_once_with(
                ratio=0.5, subcat="train", toggle=3
            )

    def test_lgs_and_uafno_share_the_decision_relevant_protocol(self):
        lgs = specialist_protocol("lgs", seed=0)
        uafno = specialist_protocol("uafno", seed=0)

        for key in (
            "system",
            "train_split",
            "test_split",
            "optimizer_updates",
            "global_batch_size",
            "optimizer",
            "scheduler",
            "checkpoint_selection",
            "seed",
        ):
            self.assertEqual(lgs[key], uafno[key])
        self.assertEqual(lgs["system"], "PA-NS")
        self.assertEqual(lgs["optimizer_updates"], 200_000)
        self.assertEqual(lgs["checkpoint_selection"], "final-update")
        self.assertTrue(lgs["uses_frozen_submitted_vae"])
        self.assertFalse(uafno["uses_vae"])


if __name__ == "__main__":
    unittest.main()
