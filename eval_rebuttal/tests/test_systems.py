import unittest

from eval_rebuttal.systems import (
    SYSTEMS,
    dense_leads,
    eligible_systems,
    reported_leads,
)


class SystemRegistryTests(unittest.TestCase):
    def test_pdearena_names_match_submitted_benchmark_toggles(self):
        toggles = {system.name: system.toggle for system in SYSTEMS}

        self.assertEqual(toggles["PA-NS"], 3)
        self.assertEqual(toggles["PA-NSC"], 4)

    def test_sparse_report_leads_keep_requested_pa_ns_endpoints(self):
        pa_ns = next(system for system in SYSTEMS if system.name == "PA-NS")

        self.assertEqual(
            reported_leads(pa_ns, 40, (1, 5, 10, 20, 40)),
            (1, 5, 10, 20, 40),
        )
        with self.assertRaisesRegex(ValueError, "exceeds"):
            reported_leads(pa_ns, 40, (1, 60))

    def test_twenty_step_population_matches_the_paper_denominator(self):
        names = [system.name for system in eligible_systems(lead=20)]

        self.assertEqual(len(SYSTEMS), 16)
        self.assertEqual(len(names), 11)
        self.assertNotIn("FNO-v5", names)
        self.assertNotIn("PA-NSC", names)
        self.assertNotIn("PB-CNSL", names)
        self.assertNotIn("PB-CNSH", names)
        self.assertNotIn("W-VE", names)

    def test_well_system_toggles_match_dataset_loader(self):
        toggles = {system.name: system.toggle for system in SYSTEMS}

        self.assertEqual(
            {name: toggles[name] for name in (
                "W-AM", "W-GS", "W-SWE", "W-RB", "W-SF", "W-TR", "W-VE"
            )},
            {
                "W-AM": 10,
                "W-GS": 9,
                "W-SWE": 11,
                "W-RB": 12,
                "W-SF": 13,
                "W-TR": 14,
                "W-VE": 15,
            },
        )

    def test_padded_systems_expose_only_physical_channels_to_diagnostics(self):
        channels = {
            system.name: system.n_physical_channels for system in SYSTEMS
        }

        self.assertEqual(channels["FNO-v3"], 1)
        self.assertEqual(channels["PB-SWE"], 1)
        self.assertEqual(channels["W-GS"], 2)
        self.assertEqual(channels["PA-SWE"], 3)

    def test_dense_leads_stop_at_available_ground_truth(self):
        fno_v5 = next(system for system in SYSTEMS if system.name == "FNO-v5")

        leads = dense_leads(fno_v5, through=20)

        self.assertEqual(leads, tuple(range(1, 17)))


if __name__ == "__main__":
    unittest.main()
