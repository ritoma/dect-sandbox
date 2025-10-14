from __future__ import annotations
import torch
from torch import Tensor

@torch.no_grad()
def _sigma_from_lambda(lam: float) -> float:
    # Smoothness ~ 1/λ. Clamp to avoid NaNs.
    return float(max(1.0 / float(lam), 1e-4))

def compute_ipt(
    x: Tensor,
    v: Tensor,
    radius: float,
    resolution: int,
    lam: float,
    normalize: bool = False,
) -> Tensor:
    """
    Differentiable Inner-Product Transform proxy.

    For each direction t, project points: nh = x @ v[:, t].
    Build a Gaussian-KDE on a height grid h in [-radius, radius] with
    bandwidth σ ≈ 1/λ:
        IPT[t, r] = sum_i exp( - (nh_i - h_r)^2 / (2 σ^2) )

    Args:
        x: (N, D)
        v: (D, T)
        radius: scalar radius for the height grid.
        resolution: number of height samples (R).
        lam: λ controls sharpness; σ = 1/λ.
        normalize: if True, scale each (t, :) to [0, 1].

    Returns:
        Tensor of shape (T, R).
    """
    device = x.device
    T = int(v.shape[1])
    R = int(resolution)
    nh = x @ v  # (N, T)
    h = torch.linspace(-radius, radius, R, device=device).view(1, R)  # (1, R)

    sigma = _sigma_from_lambda(lam)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)

    # Broadcast: (N, T, 1) vs (1, R) -> (N, T, R)
    diff = nh.unsqueeze(-1) - h  # (N, T, R)
    kern = torch.exp(- (diff * diff) * inv_2s2)  # (N, T, R)
    ipt = kern.sum(dim=0)  # (T, R)

    if normalize:
        denom = ipt.amax(dim=-1, keepdim=True).clamp_min(1e-12)
        ipt = ipt / denom

    return ipt
