import unittest
import math
import copy

from eval_rebuttal.audit_long_horizon import (
    PA_NS_LEADS,
    combine_pa_ns_seed_tables,
    validate_pa_ns_table,
    validate_pooled_40step,
    validate_specialist_checkpoints,
)
from eval_rebuttal.results import ResultLedger
from eval_rebuttal.systems import eligible_systems


def _pa_ns_ledger(models):
    ledger = ResultLedger(
        "dense-rollout",
        metadata={
            "systems": ["PA-NS"],
            "through": 40,
            "report_leads": list(PA_NS_LEADS),
            "metrics": ["l2re"],
            "ratio": 1.0,
            "seed": 0,
            "nfe": 20,
        },
    )
    for model_index, model in enumerate(models):
        for lead in PA_NS_LEADS:
            for value, count in ((0.01 * lead + model_index, 5), (0.02 * lead + model_index, 3)):
                ledger.add_batch("PA-NS", model, lead, "l2re", value, count)
    return ledger


class PaNsTableAuditTests(unittest.TestCase):
    def test_builds_four_rows_with_batch_weighted_values(self):
        pooled = _pa_ns_ledger(("LGS", "U-AFNO"))
        specialist = _pa_ns_ledger(
            ("LGS-PA-NS-specialist", "U-AFNO-PA-NS-specialist")
        )

        report = validate_pa_ns_table(pooled, specialist)

        self.assertEqual(report["leads"], list(PA_NS_LEADS))
        self.assertEqual(report["provider_simulation_units_at_40_steps"], 60)
        self.assertEqual(
            [(row["model"], row["training_regime"]) for row in report["rows"]],
            [
                ("LGS", "Pooled"),
                ("LGS", "PA-NS specialist"),
                ("U-AFNO", "Pooled"),
                ("U-AFNO", "PA-NS specialist"),
            ],
        )
        self.assertAlmostEqual(report["rows"][0]["l2re"]["1"], 1.375)
        self.assertEqual(report["n_test_windows"], 8)

    def test_rejects_different_test_denominators(self):
        pooled = _pa_ns_ledger(("LGS", "U-AFNO"))
        specialist = _pa_ns_ledger(
            ("LGS-PA-NS-specialist", "U-AFNO-PA-NS-specialist")
        )
        specialist._batches[0]["n_samples"] += 1

        with self.assertRaisesRegex(ValueError, "test denominator mismatch"):
            validate_pa_ns_table(pooled, specialist)

    def test_rejects_sparse_or_wrong_protocol_metadata(self):
        pooled = _pa_ns_ledger(("LGS", "U-AFNO"))
        specialist = _pa_ns_ledger(
            ("LGS-PA-NS-specialist", "U-AFNO-PA-NS-specialist")
        )
        specialist.metadata["nfe"] = 10

        with self.assertRaisesRegex(ValueError, "evaluation protocol mismatch.*nfe"):
            validate_pa_ns_table(pooled, specialist)

    def test_rejects_nonfinite_rollout_value(self):
        pooled = _pa_ns_ledger(("LGS", "U-AFNO"))
        specialist = _pa_ns_ledger(
            ("LGS-PA-NS-specialist", "U-AFNO-PA-NS-specialist")
        )
        specialist._batches[-1]["value"] = math.nan

        with self.assertRaisesRegex(ValueError, "nonfinite"):
            validate_pa_ns_table(pooled, specialist)

    def test_combines_specialist_seeds_without_recounting_pooled_model(self):
        pooled = _pa_ns_ledger(("LGS", "U-AFNO"))
        first = validate_pa_ns_table(
            pooled,
            _pa_ns_ledger(
                ("LGS-PA-NS-specialist", "U-AFNO-PA-NS-specialist")
            ),
        )
        second = copy.deepcopy(first)
        for row in second["rows"]:
            if row["training_regime"] == "PA-NS specialist":
                row["l2re"]["40"] += 2.0

        combined = combine_pa_ns_seed_tables((first, second))

        pooled_row = combined["rows"][0]
        specialist_row = combined["rows"][1]
        self.assertEqual(pooled_row["n_training_seeds"], 1)
        self.assertEqual(specialist_row["n_training_seeds"], 2)
        self.assertAlmostEqual(
            specialist_row["l2re_std"]["40"], math.sqrt(2), places=6
        )
        self.assertEqual(combined["specialist_training_seeds"], 2)


class Pooled40StepAuditTests(unittest.TestCase):
    def test_uniformly_averages_exactly_the_eligible_eleven_systems(self):
        ledger = ResultLedger(
            "dense-rollout-merged",
            metadata={"source_metadata": [{"ratio": 0.1, "seed": 0}]},
        )
        systems = eligible_systems(40)
        self.assertEqual(len(systems), 11)
        for model_index, model in enumerate(("LGS", "U-AFNO")):
            for system_index, system in enumerate(systems):
                ledger.add_batch(
                    system.name,
                    model,
                    40,
                    "l2re",
                    0.1 * model_index + 0.01 * system_index,
                    system_index + 1,
                )

        report = validate_pooled_40step(ledger)

        self.assertEqual(report["n_systems"], 11)
        self.assertEqual(
            report["systems"], sorted(system.name for system in systems)
        )
        self.assertAlmostEqual(report["l2re_percent"]["LGS"], 5.0)
        self.assertAlmostEqual(report["l2re_percent"]["U-AFNO"], 15.0)
        self.assertEqual(report["test_ratio"], 0.1)
        self.assertEqual(report["selection_seed"], 0)

    def test_missing_system_is_rejected(self):
        ledger = ResultLedger(
            "dense-rollout-merged",
            metadata={"source_metadata": [{"ratio": 0.1, "seed": 0}]},
        )
        systems = eligible_systems(40)
        for model in ("LGS", "U-AFNO"):
            for system in systems:
                if model == "LGS" and system.name == systems[0].name:
                    continue
                ledger.add_batch(system.name, model, 40, "l2re", 0.1, 2)

        with self.assertRaisesRegex(ValueError, "missing systems"):
            validate_pooled_40step(ledger)

    def test_rejects_mixed_or_unexpected_sampling_protocol(self):
        ledger = ResultLedger(
            "dense-rollout-merged",
            metadata={
                "source_metadata": [
                    {"ratio": 0.1, "seed": 0},
                    {"ratio": 0.2, "seed": 0},
                ]
            },
        )
        with self.assertRaisesRegex(ValueError, "sampling ratios"):
            validate_pooled_40step(ledger)


class SpecialistCheckpointAuditTests(unittest.TestCase):
    @staticmethod
    def _checkpoint(kind):
        protocol = {
            "model_kind": kind,
            "system": "PA-NS",
            "system_toggle": 3,
            "train_split": "train",
            "test_split": "test",
            "optimizer_updates": 200_000,
            "global_batch_size": 64,
            "optimizer": {"name": "AdamW"},
            "scheduler": {"name": "cosine"},
            "checkpoint_selection": "final-update",
            "seed": 0,
            "uses_vae": kind == "lgs",
            "uses_frozen_submitted_vae": kind == "lgs",
        }
        checkpoint = {
            "experiment": "PA-NS-specialist",
            "model_kind": kind,
            "protocol": protocol,
            "optimizer_updates": 200_000,
        }
        if kind == "lgs":
            checkpoint["frozen_vae"] = {
                "sha256": "submitted-vae-hash",
                "used_via_cached_latents": True,
            }
        return checkpoint

    def test_accepts_matched_final_checkpoints_and_frozen_vae(self):
        report = validate_specialist_checkpoints(
            self._checkpoint("lgs"),
            self._checkpoint("uafno"),
            submitted_vae_sha256="submitted-vae-hash",
        )

        self.assertEqual(report["optimizer_updates"], 200_000)
        self.assertEqual(report["checkpoint_selection"], "final-update")
        self.assertTrue(report["lgs_frozen_submitted_vae"])

    def test_rejects_checkpoint_not_at_final_update(self):
        lgs = self._checkpoint("lgs")
        lgs["optimizer_updates"] -= 1

        with self.assertRaisesRegex(ValueError, "not the final update"):
            validate_specialist_checkpoints(
                lgs,
                self._checkpoint("uafno"),
                submitted_vae_sha256="submitted-vae-hash",
            )


if __name__ == "__main__":
    unittest.main()
