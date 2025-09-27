from __future__ import annotations

from typing import Iterable, Mapping, Sequence
import matplotlib.pyplot as plt
import numpy as np
import torch


def _to_np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def plot_loss_curves(
    series: Sequence[Mapping[str, Iterable[float]]],
    title: str,
    ylabel: str,
    outpath: str,
) -> None:
    """
    Plot multiple loss curves.

    Args:
        series: Sequence of dicts with keys {'x', 'y', 'label'}.
        title: Figure title.
        ylabel: Y-axis label.
        outpath: Path to save the figure.
    """
    plt.figure()
    for s in series:
        x = _to_np(s['x'])
        y = _to_np(s['y'])
        label = s.get('label', None)
        plt.plot(x, y, label=label)
    plt.grid(True, alpha=0.3)
    plt.xlabel('Steps')
    plt.ylabel(ylabel)
    plt.title(title)
    if any('label' in s for s in series):
        plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def plot_grad_saturation(
    steps: Iterable[float],
    grad_norm: Iterable[float],
    saturation: Iterable[float],
    outpath: str,
    title: str = 'Gradient norm and saturation over time',
) -> None:
    """Plot grad norm and saturation on twin y-axes."""
    x = _to_np(list(steps))
    g = _to_np(list(grad_norm))
    s = _to_np(list(saturation))

    fig, ax1 = plt.subplots()
    ax1.plot(x, g, label='Grad norm')
    ax1.set_xlabel('Steps')
    ax1.set_ylabel('Grad norm')
    ax1.grid(True, which='both', alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(x, s, linestyle='--', label='Saturation')
    ax2.set_ylabel('Saturation')

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_clouds(
    target_xy: np.ndarray | torch.Tensor,
    recon_xy: np.ndarray | torch.Tensor,
    outpath: str,
    title: str = 'Target vs reconstruction',
) -> None:
    """Scatter two 2D clouds side-by-side for quick qualitative checks."""
    tgt = _to_np(target_xy)
    rec = _to_np(recon_xy)

    plt.figure()
    plt.scatter(tgt[:, 0], tgt[:, 1], s=6, alpha=0.7, label='Target')
    plt.scatter(rec[:, 0], rec[:, 1], s=6, alpha=0.7, label='Reconstruction')
    plt.axis('equal')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
