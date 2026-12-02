"""Metrics used by the rebuttal rollout analyses."""

import torch


def relative_l2_error(prediction, target, eps=1e-12):
    """Mean per-sample relative L2 error."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    difference = (prediction.float() - target.float()).flatten(1)
    reference = target.float().flatten(1)
    per_sample = torch.linalg.vector_norm(difference, dim=1) / torch.linalg.vector_norm(
        reference, dim=1
    ).clamp_min(eps)
    return per_sample.mean()


def historical_batch_relative_l2_error(prediction, target, eps=1e-4):
    """Released evaluator's single norm ratio over the complete batch."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    numerator = torch.linalg.vector_norm(
        prediction.float() - target.float()
    )
    denominator = torch.linalg.vector_norm(target.float())
    return numerator / (denominator + eps)


def radial_power_spectrum(fields):
    """Return per-sample, per-channel radially averaged FFT power.

    Args:
        fields: Tensor shaped ``[batch, channels, height, width]``.
    """
    if fields.ndim != 4:
        raise ValueError("fields must have shape [batch, channels, height, width]")

    height, width = fields.shape[-2:]
    spectrum = torch.fft.fft2(fields.float(), norm="ortho")
    power = spectrum.real.square() + spectrum.imag.square()

    ky = torch.fft.fftfreq(height, device=fields.device) * height
    kx = torch.fft.fftfreq(width, device=fields.device) * width
    radius = torch.sqrt(ky[:, None].square() + kx[None, :].square())
    bins = torch.floor(radius).to(torch.long)
    n_bins = int(bins.max().item()) + 1

    flat_bins = bins.reshape(-1)
    flat_power = power.reshape(*power.shape[:2], -1)
    radial = torch.zeros(
        *power.shape[:2], n_bins, dtype=power.dtype, device=power.device
    )
    radial.scatter_add_(
        -1, flat_bins.expand(*power.shape[:2], -1), flat_power
    )
    counts = torch.bincount(flat_bins, minlength=n_bins).to(power.dtype)
    return radial / counts.clamp_min(1)


def log_spectral_distance(prediction, target, eps=1e-8):
    """Mean absolute distance between radial log-power spectra."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    pred_power = radial_power_spectrum(prediction)
    target_power = radial_power_spectrum(target)
    return (
        torch.log(pred_power.clamp_min(eps))
        .sub(torch.log(target_power.clamp_min(eps)))
        .abs()
        .mean()
    )


def temporal_autocorrelation(sequence, lag=1, eps=1e-8):
    """Return a Pearson temporal autocorrelation for each sample.

    ``sequence`` must be shaped ``[batch, time, channels, height, width]``.
    """
    if sequence.ndim != 5:
        raise ValueError(
            "sequence must have shape [batch, time, channels, height, width]"
        )
    if lag < 1 or lag >= sequence.shape[1]:
        raise ValueError("lag must be between 1 and time - 1")

    earlier = sequence[:, :-lag].float().flatten(1)
    later = sequence[:, lag:].float().flatten(1)
    earlier = earlier - earlier.mean(dim=1, keepdim=True)
    later = later - later.mean(dim=1, keepdim=True)
    numerator = (earlier * later).sum(dim=1)
    denominator = torch.sqrt(
        earlier.square().sum(dim=1) * later.square().sum(dim=1)
    )
    return numerator / denominator.clamp_min(eps)


def temporal_autocorrelation_error(prediction, target, lag=1):
    """Mean absolute error between predicted and target autocorrelation."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    return (
        temporal_autocorrelation(prediction, lag)
        .sub(temporal_autocorrelation(target, lag))
        .abs()
        .mean()
    )
