"""Spectral descriptor extraction and FFT-FiLM cross-modal text calibration."""

from typing import Tuple

import torch
import torch.nn as nn


def extract_fft_descriptor(
    z_spatial: torch.Tensor,
    num_bands: int = 4,
    noise_std: float = 0.1,
    training: bool = False,
) -> torch.Tensor:
    """Compute a rotation-invariant spectral descriptor from spatial patch features.

    Extracts three spatial statistics (overall energy S_E, average activation S_M,
    and local spatial gradient magnitude S_V), applies a 2-D orthonormal FFT to
    each statistic, and radially pools magnitudes into ``num_bands`` logarithmic
    frequency bands, returning a ``[B, 3 * num_bands]`` descriptor.
    """
    if z_spatial.ndim != 4:
        raise ValueError(
            f"z_spatial must have shape [B, C, H, W], got {tuple(z_spatial.shape)}"
        )

    batch_size, _, height, width = z_spatial.shape
    if height == 0 or width == 0:
        raise ValueError("z_spatial must have non-empty spatial dimensions")

    if training and noise_std > 0.0:
        z_spatial = z_spatial + torch.randn_like(z_spatial) * noise_std

    # Spatial statistics: energy, mean activation, and local gradient magnitude
    s_e = torch.linalg.norm(z_spatial, dim=1)
    s_m = z_spatial.mean(dim=1)

    diff_y = torch.zeros_like(s_e)
    diff_x = torch.zeros_like(s_e)
    diff_y[:, :-1, :] = s_e[:, 1:, :] - s_e[:, :-1, :]
    diff_x[:, :, :-1] = s_e[:, :, 1:] - s_e[:, :, :-1]
    s_v = torch.sqrt(diff_x.square() + diff_y.square() + 1e-8)

    stats = torch.stack([s_e, s_m, s_v], dim=1)

    # 2-D FFT in float32 for numerical stability across fp16/fp32 trunks
    spectrum = torch.fft.fftshift(
        torch.fft.fft2(stats.float(), dim=(-2, -1), norm="ortho"),
        dim=(-2, -1),
    )
    magnitude = spectrum.abs()

    # Logarithmic radial frequency bands
    y = torch.arange(height, device=z_spatial.device, dtype=torch.float32) - (height // 2)
    x = torch.arange(width, device=z_spatial.device, dtype=torch.float32) - (width // 2)
    radius = torch.sqrt(y[:, None].square() + x[None, :].square())
    radius_norm = radius / radius.max().clamp_min(1.0)

    log_scale = torch.log2(1.0 + radius_norm * ((2 ** num_bands) - 1))
    band_ids = torch.floor(log_scale).long().clamp(0, num_bands - 1)

    pooled = []
    for band in range(num_bands):
        band_mask = band_ids == band
        if not torch.any(band_mask):
            pooled.append(magnitude.new_zeros(batch_size, 3))
        else:
            pooled.append(magnitude[:, :, band_mask].mean(dim=-1))

    return torch.cat(pooled, dim=1)


class FFTFiLM(nn.Module):
    """Frequency-conditioned Feature-wise Linear Modulation (FFT-FiLM) for text embeddings."""

    def __init__(self, text_dim: int, spectral_dim: int = 12) -> None:
        super().__init__()
        self.film_proj = nn.Linear(spectral_dim, 2 * text_dim)
        self.gate_a = nn.Parameter(torch.zeros(1))
        self.gate_o = nn.Parameter(torch.zeros(1))
        self.gate_c = nn.Parameter(torch.zeros(1))

        # Zero-init so modulation starts as an identity mapping
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)

    def get_film_params(self, f_fft: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project spectral descriptors ``[B, spectral_dim]`` to ``(gamma, beta)`` each ``[B, D]``."""
        gamma, beta = self.film_proj(f_fft).chunk(2, dim=-1)
        return gamma, beta

    def forward(
        self,
        t_a: torch.Tensor,
        t_o: torch.Tensor,
        t_c: torch.Tensor,
        f_fft: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Explicitly materialize modulated text embeddings ``[B, N, D]``."""
        batch_size = f_fft.size(0)
        gamma, beta = self.get_film_params(f_fft)
        gamma = gamma.unsqueeze(1)
        beta = beta.unsqueeze(1)

        g_a = torch.sigmoid(self.gate_a)
        g_o = torch.sigmoid(self.gate_o)
        g_c = torch.sigmoid(self.gate_c)

        t_a_mod = t_a.unsqueeze(0).expand(batch_size, -1, -1) * (1.0 + g_a * gamma) + (g_a * beta)
        t_o_mod = t_o.unsqueeze(0).expand(batch_size, -1, -1) * (1.0 + g_o * gamma) + (g_o * beta)
        t_c_mod = t_c.unsqueeze(0).expand(batch_size, -1, -1) * (1.0 + g_c * gamma) + (g_c * beta)
        return t_a_mod, t_o_mod, t_c_mod

    @staticmethod
    def compute_similarity(
        v_norm: torch.Tensor,
        t_base: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        gate: nn.Parameter,
    ) -> torch.Tensor:
        """Compute ``v_i . (t_n * (1 + g * gamma_i) + g * beta_i)`` without materializing ``[B, N, D]``.

        Mathematically identical to dot-product against ``forward()`` outputs while
        scaling cleanly to Open-World candidate sets (e.g., 28k+ MIT-States pairs).
        """
        g = torch.sigmoid(gate)
        v_scaled = v_norm * (1.0 + g * gamma)
        bias = (v_norm * (g * beta)).sum(dim=-1, keepdim=True)
        return torch.matmul(v_scaled, t_base.t()) + bias
