import unittest

from eval_rebuttal.modeling import infer_model_kind, parse_model_assignments


class ModelFactoryTests(unittest.TestCase):
    def test_model_kind_is_inferred_from_paper_names(self):
        self.assertEqual(infer_model_kind("LGS"), "lgs-flow")
        self.assertEqual(infer_model_kind("A3S_k00"), "lgs-flow")
        self.assertEqual(infer_model_kind("A1"), "a1-flow")
        self.assertEqual(infer_model_kind("A2S"), "a2s-flow")
        self.assertEqual(infer_model_kind("A4S"), "a4s-direct")
        self.assertEqual(
            infer_model_kind("E5B-Uniform"), "matched-history-flow"
        )
        self.assertEqual(infer_model_kind("U-AFNO"), "uafno")
        self.assertEqual(
            infer_model_kind("U-AFNO-404M"), "uafno-base"
        )
        self.assertEqual(infer_model_kind("CNextUNet"), "cnext")
        self.assertEqual(infer_model_kind("DPOT"), "dpot")
        self.assertEqual(infer_model_kind("DPOT-396M"), "dpot-base")

    def test_specialist_display_names_reuse_submitted_architectures(self):
        self.assertEqual(
            infer_model_kind("LGS-PA-NS-specialist"), "lgs-flow"
        )
        self.assertEqual(
            infer_model_kind("U-AFNO-PA-NS-specialist"), "uafno"
        )

    def test_unknown_model_kind_fails_visibly(self):
        with self.assertRaisesRegex(ValueError, "unknown model"):
            infer_model_kind("mystery")

    def test_model_assignments_preserve_display_name_and_checkpoint(self):
        assignments = parse_model_assignments(
            ["A3S_k00=models/k00.pth", "LGS=models/main.pth"]
        )

        self.assertEqual(
            assignments,
            [
                ("A3S_k00", "models/k00.pth"),
                ("LGS", "models/main.pth"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
