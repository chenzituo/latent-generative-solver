import unittest

from eval_rebuttal.physical_time import (
    format_physical_duration,
    physical_duration,
    validate_time_entry,
)


class PhysicalTimeTests(unittest.TestCase):
    def test_unknown_timestep_stays_unknown_instead_of_being_inferred(self):
        entry = {"dt": None, "unit": None, "source": None}

        self.assertIsNone(physical_duration(entry, lead=20))

    def test_known_timestep_requires_provenance(self):
        entry = {"dt": 0.25, "unit": "s", "source": None}

        with self.assertRaisesRegex(ValueError, "source"):
            validate_time_entry("example-system", entry)

    def test_documented_duration_range_overrides_scalar_timestep(self):
        entry = {
            "dt": None,
            "unit": "h",
            "source": "provider time coordinate",
            "durations": {"20": [109, 110]},
        }

        self.assertEqual([109, 110], physical_duration(entry, lead=20))

    def test_documented_duration_range_requires_ordered_positive_bounds(self):
        entry = {
            "dt": None,
            "unit": "h",
            "source": "provider time coordinate",
            "durations": {"20": [110, 109]},
        }

        with self.assertRaisesRegex(ValueError, "duration"):
            validate_time_entry("example-system", entry)

    def test_duration_range_has_compact_human_readable_label(self):
        entry = {
            "dt": None,
            "unit": "h",
            "source": "provider time coordinate",
            "durations": {"20": [109, 110]},
        }

        self.assertEqual("109–110 h", format_physical_duration(entry, lead=20))


if __name__ == "__main__":
    unittest.main()
