from __future__ import annotations
import torch

from dect.directions import generate_uniform_directions

def sample_sphere(n: int = 4096, noise: float = 0.01, device=None) -> torch.Tensor:
    """Uniform on S^2 with small Gaussian radial noise."""
    g = torch.randn((n, 3), device=device)
    g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    if noise and noise > 0:
        g = g + noise * torch.randn_like(g)
        g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return g

def sample_uniform_cube(n: int = 4096, device=None) -> torch.Tensor:
    """Uniform in [-1,1]^3."""
    return -1.0 + 2.0 * torch.rand((n, 3), device=device)

def sample_noisy_sphere(n: int = 4096, noise: float = 0.10, device=None) -> torch.Tensor:
    return sample_sphere(n=n, noise=noise, device=device)

def generate_3d_directions(k: int = 64, device=None, seed: int = 0) -> torch.Tensor:
    """
    3D directions on S^2 using DECT's built-in generator.
    Returns shape (3, k), reproducible via 'seed'.
    """
    device_str = str(device) if device is not None else 'cpu'
    return generate_uniform_directions(num_thetas=k, d=3, seed=seed, device=device_str)
