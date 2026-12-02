import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from eval_rebuttal.train_matched_history import (
    _atomic_torch_save,
    _checkpoint_payload,
)


class TrainingCheckpointTests(unittest.TestCase):
    def test_checkpoint_payload_is_plain_and_self_describing(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda _: 1.0
        )
        args = SimpleNamespace(
            epochs=100,
            steps_per_epoch=2000,
            batch_size=16,
            seed=0,
        )

        payload = _checkpoint_payload(
            model,
            optimizer,
            scheduler,
            epoch=1,
            losses=np.zeros(100),
            args=args,
        )

        self.assertEqual(payload["epoch"], 1)
        self.assertEqual(payload["history_resolutions"], [5, 5, 5, 16])
        self.assertEqual(payload["field_tokens"], 331)
        self.assertTrue(
            all(
                not key.startswith("module.")
                for key in payload["model_state_dict"]
            )
        )

    def test_atomic_save_replaces_latest_without_leaving_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "latest.pth"
            _atomic_torch_save({"epoch": 0}, destination)
            _atomic_torch_save({"epoch": 1}, destination)

            self.assertEqual(
                torch.load(destination, weights_only=False)["epoch"], 1
            )
            self.assertFalse(
                destination.with_suffix(".pth.tmp").exists()
            )


if __name__ == "__main__":
    unittest.main()
