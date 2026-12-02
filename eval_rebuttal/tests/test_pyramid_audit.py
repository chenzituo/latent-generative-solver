import unittest

from eval_rebuttal.pyramid_audit import pyramid_token_accounting


class PyramidAuditTests(unittest.TestCase):
    def test_submitted_four_frame_schedule_has_340_field_tokens(self):
        result = pyramid_token_accounting(
            latent_resolution=16, pooling=(8, 4, 2, 1)
        )

        self.assertEqual(result["resolutions"], [2, 4, 8, 16])
        self.assertEqual(result["tokens_by_frame"], [4, 16, 64, 256])
        self.assertEqual(result["pyramid_tokens"], 340)
        self.assertEqual(result["full_resolution_tokens"], 1024)
        self.assertAlmostEqual(result["token_reduction_fraction"], 684 / 1024)


if __name__ == "__main__":
    unittest.main()
