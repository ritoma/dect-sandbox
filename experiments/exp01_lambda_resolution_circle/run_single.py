from __future__ import annotations

import argparse
from pathlib import Path
import torch
import torch.nn.functional as F

from dect.directions import generate_2d_directions
from dect.ect import compute_ect
from dect.ect_fn import scaled_sigmoid

# Local utils
import sys
ROOT = Path(__file__).resolve().parents[2]  # ...\dect-sandbox
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.utils.logging import CSVLogger, make_run_id
from experiments.utils.metrics import project_to_unit_ball, chamfer_distance, saturation_rate
from experiments.utils.plots import plot_loss_curves, plot_grad_saturation, plot_clouds


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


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


def build_init(name: str, n: int, device: torch.device) -> torch.Tensor:
    if name == 'uniform':
        x0 = sample_uniform_square(n=n, device=device)
    elif name == 'noisy':
        x0 = sample_noisy_circle(n=n, noise=0.15, device=device)
    else:
        raise ValueError(f'Unknown init "{name}". Use "uniform" or "noisy".')
    return x0


def main() -> None:
    p = argparse.ArgumentParser(description='E1: λ–resolution on a 2D circle (single run).')
    p.add_argument('--res', type=int, required=True)
    p.add_argument('--lam', type=float, required=True)
    p.add_argument('--init', type=str, choices=['uniform', 'noisy'], required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=800)
    p.add_argument('--lr', type=float, default=1e-1)
    p.add_argument('--npts', type=int, default=1024)
    p.add_argument('--ndir', type=int, default=64)
    p.add_argument('--log_every', type=int, default=25)
    p.add_argument('--cd_weight', type=float, default=0.0, help='Weight of Chamfer regularisation term (default: 0.0).')
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    out_fig = ROOT / 'docs' / 'figures'
    out_tab = ROOT / 'docs' / 'tables'
    out_curves = out_tab / 'E1_curves'
    out_clouds = out_tab / 'E1_clouds'
    for pth in (out_fig, out_tab, out_curves, out_clouds):
        pth.mkdir(parents=True, exist_ok=True)

    run_id = make_run_id(args.res, args.lam, args.init, args.seed)

    # Target and initial clouds.
    target = sample_circle(n=args.npts, noise=0.01, device=device)
    x = build_init(args.init, n=args.npts, device=device).detach().clone()
    x = project_to_unit_ball(x)
    x.requires_grad_(True)

    # Directions, radius.
    v = generate_2d_directions(args.ndir).to(device)  # (2, T)
    radius = 1.0

    # Precompute target ECT.
    with torch.no_grad():
        target_ect = compute_ect(
            x=target, v=v, radius=radius,
            resolution=args.res, scale=args.lam, ect_fn=scaled_sigmoid
        )[0]  # (T, R)

    # Optimiser.
    opt = torch.optim.Adam([x], lr=args.lr)

    # Logging buffers.
    steps_axis, loss_axis, grad_axis, sat_axis, cham_axis = [], [], [], [], []

    # Heights vector for saturation proxy.
    h = torch.linspace(-radius, radius, args.res, device=device)  # (R,)

    for t in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)

        ect = compute_ect(
            x=x, v=v, radius=radius,
            resolution=args.res, scale=args.lam, ect_fn=scaled_sigmoid
        )[0]  # (T, R)

        # Loss: MSE between ECTs (+ optional Chamfer regulariser).
        loss_dect = F.mse_loss(ect, target_ect)
        if args.cd_weight > 0.0:
            loss_cd = chamfer_distance(x, target, k_subsample=2048 if args.npts > 2048 else None)
            loss = loss_dect + args.cd_weight * loss_cd
        else:
            loss = loss_dect
        loss.backward()
        gnorm = x.grad.norm().item()
        opt.step()

        # Keep points inside unit ball.
        with torch.no_grad():
            x.copy_(project_to_unit_ball(x))

        # Periodic metrics.
        if (t % args.log_every == 0) or (t == 1) or (t == args.steps):
            with torch.no_grad():
                cham = chamfer_distance(x, target, k_subsample=2048 if args.npts > 2048 else None).item()
                sat = saturation_rate(x, v, h, lam=args.lam, thresh=8.0).item()
            steps_axis.append(t)
            loss_axis.append(loss.item())
            grad_axis.append(gnorm)
            sat_axis.append(sat)
            cham_axis.append(cham)

    # Save per-run curves (for overlays).
    import csv
    curves_csv = out_curves / f'{run_id}_curves.csv'
    with curves_csv.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['step', 'loss', 'grad_norm', 'saturation', 'chamfer'])
        writer.writeheader()
        for i in range(len(steps_axis)):
            writer.writerow({
                'step': int(steps_axis[i]),
                'loss': float(loss_axis[i]),
                'grad_norm': float(grad_axis[i]),
                'saturation': float(sat_axis[i]),
                'chamfer': float(cham_axis[i]),
            })

    # Save final clouds (for A3).
    torch.save(target.detach().cpu(), out_clouds / 'target_circle.pt')
    torch.save(x.detach().cpu(), out_clouds / f'{run_id}_final.pt')

    # Save figures for this single run.
    from experiments.utils.plots import plot_loss_curves, plot_grad_saturation, plot_clouds
    plot_loss_curves(
        series=[{'x': steps_axis, 'y': loss_axis, 'label': f'λ={args.lam:g}, res={args.res}'}],
        title='E1: Loss vs steps', ylabel='MSE(ECT, target)',
        outpath=str(out_fig / f"E1_loss_{run_id}.png"),
    )
    plot_grad_saturation(
        steps=steps_axis, grad_norm=grad_axis, saturation=sat_axis,
        outpath=str(out_fig / f"E1_grad_sat_{run_id}.png"),
        title='E1: Gradient norm and saturation',
    )
    plot_clouds(
        target_xy=target.detach(), recon_xy=x.detach(),
        outpath=str(out_fig / f"E1_finalclouds_{run_id}.png"),
        title='E1: Target vs reconstruction',
    )

    # Compute optional EMD on 256-point subsample before logging.
    with torch.no_grad():
        if x.shape[0] > 256:
            idx_x = torch.randperm(x.shape[0])[:256]
            idx_t = torch.randperm(target.shape[0])[:256]
            emd256_final = chamfer_distance(x[idx_x], target[idx_t], k_subsample=None).item()
        else:
            emd256_final = chamfer_distance(x, target, k_subsample=None).item()

    # Append summary row.
    logger = CSVLogger(
        path=out_tab / 'E1_runs.csv',
        fieldnames=[
            'run_id','res','lam','init','seed','steps',
            'final_loss','final_chamfer','emd256_final',
            'mean_grad_norm','mean_saturation','cd_weight'
        ],
    )
    logger.log({
        'run_id': run_id, 'res': args.res, 'lam': args.lam, 'init': args.init,
        'seed': args.seed, 'steps': args.steps,
        'final_loss': float(loss_axis[-1]),
        'final_chamfer': float(cham_axis[-1]),
        'emd256_final': float(emd256_final),
        'mean_grad_norm': float(sum(grad_axis) / len(grad_axis)),
        'mean_saturation': float(sum(sat_axis) / len(sat_axis)),
        'cd_weight': float(args.cd_weight),
    })

    print('Saved:',
          out_fig / f"E1_loss_{run_id}.png",
          out_fig / f"E1_grad_sat_{run_id}.png",
          out_fig / f"E1_finalclouds_{run_id}.png",
          '\nCurves:', curves_csv,
          '\nClouds:', out_clouds / f"{run_id}_final.pt",
          '\nUpdated:', out_tab / 'E1_runs.csv')


if __name__ == '__main__':
    main()
