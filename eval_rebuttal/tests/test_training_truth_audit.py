import tempfile
import unittest
from pathlib import Path

from eval_rebuttal.training_truth_audit import audit_stage2_source


class TrainingTruthAuditTests(unittest.TestCase):
    def test_precomputed_latent_training_excludes_codec_from_optimizer(self):
        source = """
from latent_db.pygpt_dataset import CompileDataset
PGPT = Predictor()
optimizer = optim.AdamW(PGPT.parameters(), lr=1e-4)
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.py"
            path.write_text(source, encoding="utf-8")

            result = audit_stage2_source(path)

        self.assertTrue(result["uses_precomputed_latent_loader"])
        self.assertEqual(result["optimizer_parameter_roots"], ["PGPT"])
        self.assertFalse(result["instantiates_codec"])
        self.assertTrue(result["codec_excluded_from_stage2"])

    def test_joint_codec_optimizer_is_not_reported_as_frozen(self):
        source = """
from pixel_dataset import CompileDataset
vae = PFFT_VAE()
model = Predictor()
optimizer = optim.AdamW(list(model.parameters()) + list(vae.parameters()))
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.py"
            path.write_text(source, encoding="utf-8")

            result = audit_stage2_source(path)

        self.assertTrue(result["instantiates_codec"])
        self.assertFalse(result["codec_excluded_from_stage2"])


if __name__ == "__main__":
    unittest.main()
