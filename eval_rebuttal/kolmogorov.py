"""Deterministic data and evaluation utilities for Kolmogorov adaptation."""

import math
import types
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from eval_rebuttal.rollout import LatentFlowStepper


PUBLIC_SPLITS = {
    "train": (0, 2000),
    "valid": (2000, 2450),
    "test": (2450, 2500),
}


class RelativeL2Accumulator:
    """Batch-boundary-invariant relative L2 over an evaluation split."""

    def __init__(self):
        self.squared_error = 0.0
        self.squared_target = 0.0

    def update(self, prediction, target):
        self.squared_error += (prediction.float() - target.float()).pow(2).sum().item()
        self.squared_target += target.float().pow(2).sum().item()

    def compute(self):
        if self.squared_target <= 0.0:
            raise ValueError("relative L2 requires nonzero target energy")
        return math.sqrt(self.squared_error / self.squared_target)


def configure_lgs_resolution(model, resolution):
    """Configure the submitted PFlowFT token geometry for 128 or 256 inputs."""
    resolution = int(resolution)
    if resolution == 128:
        return model
    if resolution != 256:
        raise ValueError("LGS Kolmogorov evaluation supports 128 or 256 inputs")
    predictor = model.lgs_pred

    def add_pos_256(self, z3, z2, z1, z0):
        batch_size = z3.shape[0]
        positions = (self.s_pos2, self.s_pos1, self.s_pos0, self.s_pos4)
        return tuple(
            value + position.unsqueeze(0).expand(batch_size, -1, -1)
            for value, position in zip((z3, z2, z1, z0), positions)
        )

    def out_proj_parallel_256(self, s3, s2, s1, s0):
        batch_size = s3.shape[0]
        outputs = []
        for value, side in zip((s3, s2, s1, s0), (4, 8, 16, 32)):
            outputs.append(
                self.out_proj(value)
                .permute(0, 2, 1)
                .reshape(batch_size, -1, side, side)
            )
        return tuple(outputs)

    predictor.add_pos = types.MethodType(add_pos_256, predictor)
    predictor.out_proj_parallel = types.MethodType(
        out_proj_parallel_256, predictor
    )
    return model


@torch.no_grad()
def evaluate_one_step(model, vae, dataloader, *, device, nfe=20):
    """Evaluate one-step decoded L2RE without depending on batch boundaries."""
    model.eval()
    vae.eval()
    stepper = LatentFlowStepper(model, nfe=nfe)
    prediction_metric = RelativeL2Accumulator()
    reconstruction_metric = RelativeL2Accumulator()
    samples = 0
    for batch in dataloader:
        if len(batch) != 5:
            raise ValueError("Kolmogorov evaluation requires five-frame windows")
        frames = [value.to(device=device, dtype=torch.float32) for value in batch]
        amp = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else nullcontext()
        )
        with amp:
            history = tuple(vae.encode(value)[0] for value in frames[:4])
            _, prediction_latent = stepper.step(history)
            prediction = vae.decode(prediction_latent)
            target_latent = vae.encode(frames[4])[0]
            reconstruction = vae.decode(target_latent)
        prediction_metric.update(prediction, frames[4])
        reconstruction_metric.update(reconstruction, frames[4])
        samples += int(frames[4].shape[0])
    return {
        "l2re": prediction_metric.compute(),
        "vae_l2re": reconstruction_metric.compute(),
        "samples": samples,
        "nfe": int(nfe),
    }


class KolmogorovTrajectoryDataset(Dataset):
    """Five-frame windows from the cited Re=222 velocity dataset."""

    def __init__(
        self,
        trajectories,
        *,
        split,
        train_fraction=1.0,
        resolution=256,
    ):
        if tuple(trajectories.shape[:3]) != (2500, 2, 8):
            raise ValueError(
                "expected public Kolmogorov tensor shaped [2500, 2, 8, H, W]"
            )
        if split not in PUBLIC_SPLITS:
            raise ValueError("split must be one of train, valid, or test")
        if not 0.0 < float(train_fraction) <= 1.0:
            raise ValueError("train_fraction must be in (0, 1]")
        start, stop = PUBLIC_SPLITS[split]
        if split == "train":
            stop = start + max(1, math.floor((stop - start) * train_fraction))
        elif train_fraction != 1.0:
            raise ValueError("train_fraction only applies to the train split")
        self.trajectories = trajectories
        self.trajectory_indices = tuple(range(start, stop))
        self.resolution = int(resolution)
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")

    def __len__(self):
        return len(self.trajectory_indices) * 4

    def __getitem__(self, index):
        trajectory_offset, window_start = divmod(index % len(self), 4)
        trajectory_index = self.trajectory_indices[trajectory_offset]
        frames = self.trajectories[
            trajectory_index, :, window_start : window_start + 5
        ].permute(1, 0, 2, 3)
        if frames.shape[-2:] != (self.resolution, self.resolution):
            frames = F.interpolate(
                frames.float(),
                size=(self.resolution, self.resolution),
                mode="bilinear",
                align_corners=False,
            )
        padding = torch.zeros(
            (5, 1, self.resolution, self.resolution), dtype=frames.dtype
        )
        frames = torch.cat((frames, padding), dim=1)
        return tuple(frames.unbind(dim=0))
