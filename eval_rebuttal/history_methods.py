"""Matched-budget history representations for rebuttal experiment E5b."""

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pygpt_network import PFFT


SUBMITTED_FIELD_TOKENS = 2**2 + 4**2 + 8**2 + 16**2


@dataclass(frozen=True)
class HistorySchedule:
    """Spatial resolutions assigned to an oldest-to-newest history window."""

    resolutions: Tuple[int, ...]

    @property
    def field_tokens(self):
        return sum(resolution**2 for resolution in self.resolutions)

    @property
    def submitted_token_delta(self):
        return self.field_tokens - SUBMITTED_FIELD_TOKENS


def matched_budget_uniform_schedule():
    """Uniformly compress the first three frames and retain latest detail."""

    return HistorySchedule((5, 5, 5, 16))


def history_transition_pairs(frames, schedule):
    """Return aligned oldest-to-newest start/target pairs for one window."""

    if len(frames) != len(schedule.resolutions) + 1:
        raise ValueError("history training requires one target after the window")
    starts = tuple(
        F.adaptive_avg_pool2d(frame, resolution)
        for frame, resolution in zip(frames[:-1], schedule.resolutions)
    )
    targets = tuple(
        F.adaptive_avg_pool2d(frame, resolution)
        for frame, resolution in zip(frames[1:], schedule.resolutions)
    )
    return starts, targets


def _spatial_position(resolution, embed_dim, frequencies):
    centers = torch.linspace(
        0,
        1,
        resolution + 1,
        dtype=frequencies.dtype,
        device=frequencies.device,
    )
    positions = (centers[:-1] + centers[1:]) / 2
    pos_x = positions.unsqueeze(0)
    pos_y = positions.unsqueeze(1)
    pos_x = pos_x.unsqueeze(-1) * frequencies
    pos_y = pos_y.unsqueeze(-1) * frequencies
    embedding_x = torch.cat([torch.sin(pos_x), torch.cos(pos_x)], dim=-1)
    embedding_y = torch.cat([torch.sin(pos_y), torch.cos(pos_y)], dim=-1)
    return (embedding_x + embedding_y).reshape(-1, embed_dim)


class MatchedBudgetPFFT(PFFT):
    """PFFT with a uniform-compressed, matched-budget history schedule."""

    def __init__(self, schedule=None, **kwargs):
        self.schedule = schedule or matched_budget_uniform_schedule()
        if len(self.schedule.resolutions) != 4:
            raise ValueError("PFFT requires exactly four history resolutions")
        super().__init__(**kwargs)
        for index, resolution in enumerate(
            reversed(self.schedule.resolutions)
        ):
            setattr(
                self,
                "s_pos{}".format(index),
                _spatial_position(
                    resolution, self.embed_dim, self.s_div_term
                ),
            )

    def out_proj_parallel(self, *embeddings):
        batch_size = embeddings[0].shape[0]
        outputs = []
        for embedding, resolution in zip(
            embeddings, self.schedule.resolutions
        ):
            output = self.out_proj(embedding).permute(0, 2, 1)
            outputs.append(
                output.reshape(batch_size, -1, resolution, resolution)
            )
        return tuple(outputs)


class MatchedBudgetHistoryLGS(nn.Module):
    """Flow-matching loss with uniform compression of older history."""

    def __init__(self, predictor=None, schedule=None, **predictor_kwargs):
        super().__init__()
        self.schedule = schedule or matched_budget_uniform_schedule()
        if predictor is None:
            predictor = MatchedBudgetPFFT(
                schedule=self.schedule, **predictor_kwargs
            )
        elif predictor_kwargs:
            raise ValueError(
                "predictor kwargs cannot be used with an injected predictor"
            )
        self.lgs_pred = predictor

    def forward(
        self,
        z04,
        z03,
        z02,
        z01,
        z00,
        k3,
        k2,
        k1,
        k0,
        t3,
        t2,
        t1,
        t0,
    ):
        frames = tuple(
            value.detach() for value in (z04, z03, z02, z01, z00)
        )
        starts, targets = history_transition_pairs(frames, self.schedule)
        noises = tuple(torch.randn_like(value) for value in starts)
        bridges = []
        times = (t3, t2, t1, t0)
        noise_levels = (k3, k2, k1, k0)
        for start, target, noise, time, noise_level in zip(
            starts, targets, noises, times, noise_levels
        ):
            time_field = time.view(-1, 1, 1, 1)
            noise_field = ((1.0 - time) * noise_level).view(
                -1, 1, 1, 1
            )
            bridges.append(
                start
                + time_field * (target - start)
                - noise_field * (start - noise)
            )
        predictions = self.lgs_pred(*bridges, *times)

        loss = predictions[0].new_zeros(())
        for prediction, target, time in zip(predictions, targets, times):
            denominator = (1.0 - time).clamp_min(0.05).view(
                -1, 1, 1, 1
            )
            loss = loss + ((prediction - target) / denominator).pow(
                2
            ).mean()
        return loss


class MatchedBudgetLatentFlowStepper:
    """Advance a full latent cache using the matched-budget representation."""

    def __init__(self, model, nfe=20, schedule=None):
        if nfe < 1:
            raise ValueError("nfe must be at least 1")
        self.model = model
        self.nfe = int(nfe)
        self.schedule = schedule or matched_budget_uniform_schedule()

    @torch.no_grad()
    def step(self, state):
        if len(state) != len(self.schedule.resolutions):
            raise ValueError("latent state must contain four frames")
        fields = tuple(
            F.adaptive_avg_pool2d(frame, resolution)
            for frame, resolution in zip(
                state, self.schedule.resolutions
            )
        )
        batch_size = fields[0].shape[0]
        step_size = 1.0 / self.nfe
        for index in range(self.nfe):
            time_value = index * step_size
            times = tuple(
                torch.full(
                    (batch_size, 1),
                    time_value,
                    dtype=fields[0].dtype,
                    device=fields[0].device,
                )
                for _ in fields
            )
            predictions = self.model.lgs_pred(*fields, *times)
            fields = tuple(
                field
                + (prediction - field)
                / (1.0 - time).view(-1, 1, 1, 1)
                * step_size
                for field, prediction, time in zip(
                    fields, predictions, times
                )
            )
        prediction = fields[-1].detach()
        return (
            state[1],
            state[2],
            state[3],
            prediction,
        ), prediction
