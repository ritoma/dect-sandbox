from __future__ import annotations
import torch


def sample_circle(n: int = 1024, noise: float = 0.01, device: str | torch.device | None = None) -> torch.Tensor:
    """Return (n,2) approximately unit-circle points with small radial noise."""
    device = torch.device(device) if device is not None else None
    t = torch.linspace(0, 2.0 * torch.pi, steps=n + 1, device=device)[:-1]
    xy = torch.stack([torch.cos(t), torch.sin(t)], dim=-1)
    if noise and noise > 0:
        xy = xy + noise * torch.randn_like(xy)
    return xy


def sample_uniform_square(n: int = 1024, device: str | torch.device | None = None) -> torch.Tensor:
    """Return (n,2) uniform samples from [-1,1]^2."""
    device = torch.device(device) if device is not None else None
    return -1.0 + 2.0 * torch.rand((n, 2), device=device)


def sample_noisy_circle(n: int = 1024, noise: float = 0.10, device: str | torch.device | None = None) -> torch.Tensor:
    """Return (n,2) circle with larger Gaussian noise (heavier corruption)."""
    return sample_circle(n=n, noise=noise, device=device)
