"""Niveles loguniformes por parche, compartidos entre los dos brazos del ensayo."""

import math
import torch


def sample_peaks(batch, low, high, generator, device, distribution="loguniform"):
    if distribution not in ("uniform", "loguniform"):
        raise ValueError("Distribucion desconocida")
    if not (math.isfinite(low) and math.isfinite(high) and 0 <= low <= high):
        raise ValueError("Se requiere 0 <= low <= high < inf")
    if distribution == "loguniform" and low <= 0:
        raise ValueError("Loguniform requiere low > 0")
    u = torch.rand((batch, 1, 1, 1), generator=generator, device="cpu")
    if distribution == "uniform":
        return (low + u * (high - low)).to(device)
    return (math.log(low) + u * (math.log(high) - math.log(low))).exp().to(device)


def add_matched_noise(clean, peaks, noise_type, generator):
    """Retorna observacion y sigma equivalente (escala 0-255); sin clip."""
    if not torch.isfinite(clean).all() or (clean < 0).any():
        raise ValueError("La referencia debe ser finita y no negativa")
    sigma = 255 * (clean.mean(dim=(1, 2, 3), keepdim=True) / peaks).sqrt()
    if noise_type == "poisson":
        noisy = torch.poisson(clean * peaks, generator=generator) / peaks
    elif noise_type == "gaussian":
        noisy = clean + (sigma / 255) * torch.randn(clean.shape, device=clean.device,
                                                   dtype=clean.dtype, generator=generator)
    else:
        raise ValueError(f"Ruido desconocido: {noise_type}")
    return noisy, sigma
