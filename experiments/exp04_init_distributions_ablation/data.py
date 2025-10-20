from __future__ import annotations
import torch

def sample_circle(n: int = 1024, noise: float = 0.01, device=None) -> torch.Tensor:
    t = torch.linspace(0, 2.0 * torch.pi, steps=n + 1, device=device)[:-1]
    xy = torch.stack([torch.cos(t), torch.sin(t)], dim=-1)
    if noise and noise > 0:
        xy = xy + noise * torch.randn_like(xy)
    return xy

def sample_uniform_square(n: int = 1024, device=None) -> torch.Tensor:
    return -1.0 + 2.0 * torch.rand((n, 2), device=device)

def sample_noisy_circle(n: int = 1024, noise: float = 0.10, device=None) -> torch.Tensor:
    return sample_circle(n=n, noise=noise, device=device)

def sample_gaussian_disc(n: int = 1024, sigma: float = 0.6, device=None) -> torch.Tensor:
    """Isotropic Gaussian then clipped to unit disc."""
    x = sigma * torch.randn((n, 2), device=device)
    # Soft projection to unit ball to avoid extreme outliers.
    r = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    mask = (r > 1.0).squeeze(-1)
    if mask.any():
        x[mask] = x[mask] / r[mask]
    return x
