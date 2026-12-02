import unittest

import torch

from eval_rebuttal.reconstruction_eval import reconstruct


class IdentityVAE:
    def __init__(self):
        self.calls = []

    def encode(self, frame):
        self.calls.append("encode")
        return frame + 1, None

    def decode(self, latent):
        self.calls.append("decode")
        return latent - 1


class ReconstructionEvalTests(unittest.TestCase):
    def test_reconstruct_uses_encoder_then_decoder(self):
        frame = torch.arange(96, dtype=torch.float32).reshape(2, 3, 4, 4)
        vae = IdentityVAE()

        result = reconstruct(vae, frame)

        self.assertEqual(vae.calls, ["encode", "decode"])
        self.assertTrue(torch.equal(result, frame))


if __name__ == "__main__":
    unittest.main()
