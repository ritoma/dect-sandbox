from __future__ import annotations

from typing import Optional
import torch


def project_to_unit_ball(x: torch.Tensor) -> torch.Tensor:
    """Project points to the unit ball in-place-safe (returns a new tensor)."""
    norms = x.norm(dim=-1, keepdim=True).clamp(min=1.0)
    return x / norms


@torch.no_grad()
def chamfer_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    k_subsample: Optional[int] = None,
) -> torch.Tensor:
    """
    Symmetric Chamfer distance with optional random subsampling for speed.

    Args:
        x: Tensor of shape (Nx, D).
        y: Tensor of shape (Ny, D).
        k_subsample: If set, uniformly subsample k points from each set.

    Returns:
        Scalar tensor with the mean symmetric Chamfer distance.
    """
    if k_subsample is not None:
        if x.size(0) > k_subsample:
            idx = torch.randperm(x.size(0), device=x.device)[:k_subsample]
            x = x.index_select(0, idx)
        if y.size(0) > k_subsample:
            idy = torch.randperm(y.size(0), device=y.device)[:k_subsample]
            y = y.index_select(0, idy)

    # Pairwise distances.
    dxy = torch.cdist(x, y, p=2)
    # Mean of nearest-neighbour distances in each direction.
    cd = dxy.min(dim=1).values.mean() + dxy.min(dim=0).values.mean()
    return cd


def saturation_rate(
    x: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor | float,
    lam: float,
    thresh: float = 8.0,
) -> torch.Tensor:
    """
    Fraction of logits whose absolute value exceeds a threshold, as a proxy for
    sigmoid saturation. The logits are lam * (⟨x, v⟩ - h).

    Shapes:
        - x: (N, D) point set being optimised.
        - v: (D, T) directions.
        - h: scalar, (R,), (1, R), (T, R), or broadcastable to (T, R).

    Returns:
        Scalar tensor in [0, 1] representing the saturated fraction.
    """
    nh = x @ v  # (N, T)
    # Align h to broadcast against nh. We want logits over thresholds too.
    if isinstance(h, (int, float)):
        logits = lam * (nh - float(h))  # (N, T)
    else:
        h_t = torch.as_tensor(h, device=nh.device, dtype=nh.dtype)
        if h_t.dim() == 1:  # (R,)
            h_t = h_t.view(1, -1)  # (1, R)
        # Broadcast: (N, T, R) from nh (N, T) and h_t (1, R) or (T, R).
        logits = lam * (nh.unsqueeze(-1) - h_t)

    saturated = (logits.abs() > float(thresh)).to(nh.dtype)
    return saturated.float().mean()
