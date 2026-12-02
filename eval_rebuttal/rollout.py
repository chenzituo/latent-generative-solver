"""Autoregressive rollout state machines."""

import torch
import torch.nn.functional as F


class LatentFlowStepper:
    """Advance a four-frame latent cache with PF-ODE Euler integration."""

    def __init__(self, model, nfe=20, relaxation=1.0):
        if nfe < 1:
            raise ValueError("nfe must be at least 1")
        if not 0.0 < relaxation <= 1.0:
            raise ValueError("relaxation must be in (0, 1]")
        self.model = model
        self.nfe = int(nfe)
        self.relaxation = float(relaxation)

    @torch.no_grad()
    def step(self, state):
        if len(state) != 4:
            raise ValueError("latent state must contain four frames")
        z04, z03, z02, z01 = state
        batch_size = z04.shape[0]
        device = z04.device

        z3 = F.avg_pool2d(z04, 8)
        z2 = F.avg_pool2d(z03, 4)
        z1 = F.avg_pool2d(z02, 2)
        z0 = z01.clone()

        dt = 1.0 / self.nfe
        for index in range(self.nfe):
            time_value = index * dt
            times = tuple(
                torch.full(
                    (batch_size, 1),
                    time_value,
                    dtype=z0.dtype,
                    device=device,
                )
                for _ in range(4)
            )
            predictions = self.model.lgs_pred(
                z3, z2, z1, z0, *times
            )
            updated = []
            for current, prediction, time in zip(
                (z3, z2, z1, z0), predictions, times
            ):
                remaining = (1.0 - time).view(-1, 1, 1, 1)
                updated.append(
                    current + (prediction - current) / remaining * dt
                )
            z3, z2, z1, z0 = updated

        prediction = (
            state[-1] + self.relaxation * (z0 - state[-1])
        ).detach()
        return (z03, z02, z01, prediction), prediction


class ReleaseManifoldLatentFlowStepper:
    """Reproduce the submitted LGS rollout, including VAE projection.

    The released evaluator shifts the four-frame latent cache before each
    transition and carries the decoded/re-encoded prediction separately.  A
    five-item state stores those two pieces after the first step:
    ``(cache_0, cache_1, cache_2, cache_3, projected_prediction)``.
    """

    def __init__(self, model, vae, nfe=20, relaxation=1.0):
        self.flow = LatentFlowStepper(
            model, nfe=nfe, relaxation=relaxation
        )
        self.vae = vae

    @torch.no_grad()
    def step(self, state):
        if len(state) == 4:
            cache = state
            projected_prediction = state[-1]
        elif len(state) == 5:
            cache = state[:4]
            projected_prediction = state[4]
        else:
            raise ValueError("release latent state must contain four or five frames")

        shifted_cache = (
            cache[1],
            cache[2],
            cache[3],
            projected_prediction,
        )
        _, prediction = self.flow.step(shifted_cache)
        decoded = self.vae.decode(prediction)
        projected_prediction, _ = self.vae.encode(decoded)
        projected_prediction = projected_prediction.detach()
        return shifted_cache + (projected_prediction,), prediction


class FullResolutionLatentFlowStepper:
    """A1 transition: use all four history latents at full resolution."""

    def __init__(self, model, nfe=20):
        if nfe < 1:
            raise ValueError("nfe must be at least 1")
        self.model = model
        self.nfe = int(nfe)

    @torch.no_grad()
    def step(self, state):
        if len(state) != 4:
            raise ValueError("latent state must contain four frames")
        current_state = tuple(value.clone() for value in state)
        batch_size = current_state[0].shape[0]
        dt = 1.0 / self.nfe
        for index in range(self.nfe):
            time_value = index * dt
            times = tuple(
                torch.full(
                    (batch_size, 1),
                    time_value,
                    dtype=current_state[0].dtype,
                    device=current_state[0].device,
                )
                for _ in range(4)
            )
            predictions = self.model.lgs_pred(*current_state, *times)
            current_state = tuple(
                current + (prediction - current)
                / (1.0 - time).view(-1, 1, 1, 1)
                * dt
                for current, prediction, time in zip(
                    current_state, predictions, times
                )
            )
        prediction = current_state[-1].detach()
        return (state[1], state[2], state[3], prediction), prediction


class LatentDirectStepper:
    """Advance a four-frame latent cache with a direct latent predictor."""

    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def step(self, state):
        if len(state) != 4:
            raise ValueError("latent state must contain four frames")
        z04, z03, z02, z01 = state
        prediction = self.model.lgs_pred(
            F.avg_pool2d(z04, 8),
            F.avg_pool2d(z03, 4),
            F.avg_pool2d(z02, 2),
            z01,
        )[-1].detach()
        return (z03, z02, z01, prediction), prediction


class PixelStepper:
    """Advance a four-frame pixel-space autoregressive model."""

    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def step(self, state):
        if len(state) != 4:
            raise ValueError("pixel state must contain four frames")
        frame4, frame3, frame2, frame1 = state
        prediction = self.model.lgs_pred(
            frame4, frame3, frame2, frame1
        ).detach()
        return (frame3, frame2, frame1, prediction), prediction
