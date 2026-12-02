import unittest

from pygpt_utils_raw import _pdearena_uncond_trajectories_per_file


class RawValidationSplitTests(unittest.TestCase):
    def test_pa_nsc_validation_capacity_matches_test_files(self):
        self.assertEqual(_pdearena_uncond_trajectories_per_file("train"), 100)
        self.assertEqual(_pdearena_uncond_trajectories_per_file("valid"), 25)
        self.assertEqual(_pdearena_uncond_trajectories_per_file("test"), 25)


if __name__ == "__main__":
    unittest.main()
