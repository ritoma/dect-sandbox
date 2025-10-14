from __future__ import annotations

import argparse
from pathlib import Path
import csv
import torch
import torch.nn.functional as F

from dect.directions import generate_2d_directions
from dect.ect import compute_ect
from dect.ect_fn import scaled_sigmoid

# Local utils.
import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.utils.logging import CSVLogger, make_run_id
from experiments.utils.metrics import project_to_unit_ball, chamfer_distance, saturation_rate
from experiments.utils.plots import plot_loss_curves, plot_clouds
from experiments.exp03_dect_vs_ipt_inversion.ipt_proxy import compute_ipt

# Reuse simple 2D generators inline to avoid circular imports.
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

def build_init(name: str, n: int, device) -> torch.Tensor:
    if name == 'uniform':
        return sample_uniform_square(n=n, device=device)
    elif name == 'noisy':
        return sample_noisy_circle(n=n, noise=0.15, device=device)
    else:
        raise ValueError('init must be "uniform" or "noisy".')

def run_method(
    method: str,
    x: torch.Tensor,
    target_x: torch.Tensor,
    v: torch.Tensor,
    res: int,
    lam: float,
    steps: int,
    lr: float,
    log_every: int,
    radius: float,
    device: torch.device,
    cd_weight: float,
):
    """
    method: 'dect' or 'ipt'
    Returns: dict with curves and final x.
    """
    x = x.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)

    # Precompute target transform.
    if method == 'dect':
        with torch.no_grad():
            target_T = compute_ect(
                x=target_x, v=v, radius=radius,
                resolution=res, scale=lam, ect_fn=scaled_sigmoid
            )[0]  # (T, R)
        transform = lambda z: compute_ect(
            x=z, v=v, radius=radius,
            resolution=res, scale=lam, ect_fn=scaled_sigmoid
        )[0]
    elif method == 'ipt':
        with torch.no_grad():
            target_T = compute_ipt(
                x=target_x, v=v, radius=radius,
                resolution=res, lam=lam, normalize=False
            )  # (T, R)
        transform = lambda z: compute_ipt(
            x=z, v=v, radius=radius,
            resolution=res, lam=lam, normalize=False
        )
    else:
        raise ValueError('method must be "dect" or "ipt"')

    # Fixed heights for saturation proxy (same grid as transforms).
    h = torch.linspace(-radius, radius, res, device=device)

    steps_axis, loss_axis, grad_axis, sat_axis, cham_axis = [], [], [], [], []
    for t in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        Tz = transform(x)
        loss_dect = F.mse_loss(Tz, target_T)
        # Optional Chamfer regulariser (only for DECT; IPT keeps pure transform loss).
        if method == 'dect' and cd_weight > 0.0:
            # Use subsample for speed since this runs every log step anyway.
            loss_cd = chamfer_distance(x, target_x, k_subsample=2048)
            loss = loss_dect + cd_weight * loss_cd
        else:
            loss = loss_dect
        loss.backward()
        gnorm = x.grad.norm().item()
        opt.step()
        with torch.no_grad():
            x.copy_(project_to_unit_ball(x))

        if (t % log_every == 0) or (t == 1) or (t == steps):
            with torch.no_grad():
                cham = chamfer_distance(x, target_x, k_subsample=2048).item()
                sat = saturation_rate(x, v, h, lam=lam, thresh=8.0).item()
            steps_axis.append(t)
            loss_axis.append(loss.item())
            grad_axis.append(gnorm)
            sat_axis.append(sat)
            cham_axis.append(cham)

    return {
        'x_final': x.detach(),
        'steps': steps_axis,
        'loss': loss_axis,
        'grad': grad_axis,
        'sat': sat_axis,
        'cham': cham_axis,
    }

def main() -> None:
    p = argparse.ArgumentParser('E3: DECT vs IPT inversion compare')
    p.add_argument('--res', type=int, default=128)
    p.add_argument('--lam', type=float, default=32.0)  # res/4 at res=128
    p.add_argument('--init', type=str, choices=['uniform','noisy'], default='uniform')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--lr', type=float, default=1e-1)
    p.add_argument('--npts', type=int, default=1024)
    p.add_argument('--ndir', type=int, default=64)
    p.add_argument('--log_every', type=int, default=25)
    p.add_argument('--cd_weight', type=float, default=0.0, help='Weight of Chamfer regularisation term for DECT branch (default: 0.0).')
    args = p.parse_args()

    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    out_fig = ROOT / 'docs' / 'figures'
    out_tab = ROOT / 'docs' / 'tables'
    out_fig.mkdir(parents=True, exist_ok=True); out_tab.mkdir(parents=True, exist_ok=True)

    run_id = make_run_id(args.res, args.lam, args.init, args.seed)

    # Data + directions.
    radius = 1.0
    target = sample_circle(n=args.npts, noise=0.01, device=device)
    x0 = build_init(args.init, n=args.npts, device=device)
    x0 = project_to_unit_ball(x0)
    v = generate_2d_directions(args.ndir).to(device)  # (2, T)

    # Run both methods.
    dect = run_method(
        method='dect', x=x0, target_x=target, v=v,
        res=args.res, lam=args.lam, steps=args.steps, lr=args.lr,
        log_every=args.log_every, radius=radius, device=device,
        cd_weight=args.cd_weight,
    )
    ipt = run_method(
        method='ipt', x=x0, target_x=target, v=v,
        res=args.res, lam=args.lam, steps=args.steps, lr=args.lr,
        log_every=args.log_every, radius=radius, device=device,
        cd_weight=0.0,
    )

    # C1: Loss overlay.
    plot_loss_curves(
        series=[
            {'x': dect['steps'], 'y': dect['loss'], 'label': 'DECT'},
            {'x': ipt['steps'],  'y': ipt['loss'],  'label': 'IPT'},
        ],
        title=f'E3/C1: Loss overlay (res={args.res}, λ={args.lam:g}, init={args.init})',
        ylabel='MSE(transform, target)',
        outpath=str(out_fig / f"C1_loss_overlay_res{args.res}_lam{args.lam:g}_{args.init}.png"),
    )

    # C2: Final clouds (two panels).
    import matplotlib.pyplot as plt
    tgt = target.detach().cpu().numpy()
    x_d = dect['x_final'].cpu().numpy()
    x_i = ipt['x_final'].cpu().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6))
    for ax, pts, title in zip(axes, (x_d, x_i), ('DECT', 'IPT')):
        ax.scatter(tgt[:,0], tgt[:,1], s=6, alpha=0.5, label='Target')
        ax.scatter(pts[:,0], pts[:,1], s=6, alpha=0.7, label='Recon')
        ax.set_aspect('equal'); ax.set_xlim(-1.3,1.3); ax.set_ylim(-1.3,1.3)
        ax.set_title(title)
    axes[0].legend(loc='upper right', fontsize=8)
    fig.suptitle(f'E3/C2: Final clouds (res={args.res}, λ={args.lam:g}, init={args.init})')
    fig.tight_layout()
    out_clouds = out_fig / f"C2_finalclouds_res{args.res}_lam{args.lam:g}_{args.init}.png"
    fig.savefig(out_clouds, dpi=150); plt.close(fig)

    # Compute EMD/Chamfer on 256 subsample, once per method.
    def emd256(a: torch.Tensor, b: torch.Tensor) -> float:
        with torch.no_grad():
            if a.shape[0] > 256:
                ia = torch.randperm(a.shape[0])[:256]
                ib = torch.randperm(b.shape[0])[:256]
                return chamfer_distance(a[ia], b[ib], k_subsample=None).item()
            else:
                return chamfer_distance(a, b, k_subsample=None).item()

    emd256_dect = emd256(dect['x_final'], target)
    emd256_ipt  = emd256(ipt['x_final'],  target)

    # Append table with both methods.
    table = out_tab / 'T3_dect_vs_ipt.csv'
    fieldnames = [
        'run_id','res','lam','init','seed','method',
        'final_loss','final_chamfer','emd256_final',
        'mean_grad_norm','mean_saturation','cd_weight'
    ]
    logger = CSVLogger(table, fieldnames)

    for method, R, emd256_val, cdw in (
        ('DECT', dect, emd256_dect, args.cd_weight),
        ('IPT',  ipt,  emd256_ipt,  0.0),
    ):
        logger.log({
            'run_id': run_id, 'res': args.res, 'lam': args.lam,
            'init': args.init, 'seed': args.seed, 'method': method,
            'final_loss': float(R['loss'][-1]),
            'final_chamfer': float(R['cham'][-1]),
            'emd256_final': float(emd256_val),
            'mean_grad_norm': float(sum(R['grad'])/len(R['grad'])),
            'mean_saturation': float(sum(R['sat'])/len(R['sat'])),
            'cd_weight': float(cdw),
        })

    print('Saved:',
          out_fig / f"C1_loss_overlay_res{args.res}_lam{args.lam:g}_{args.init}.png",
          out_clouds,
          'and updated', table)

if __name__ == '__main__':
    main()
