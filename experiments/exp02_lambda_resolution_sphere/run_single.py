from __future__ import annotations
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F

from dect.ect import compute_ect
from dect.ect_fn import scaled_sigmoid

import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.utils.logging import CSVLogger, make_run_id
from experiments.utils.metrics import project_to_unit_ball, chamfer_distance, saturation_rate
from experiments.utils.plots import plot_loss_curves, plot_grad_saturation
from experiments.exp02_lambda_resolution_sphere.data import (
    sample_sphere, sample_uniform_cube, sample_noisy_sphere, generate_3d_directions
)

def set_seed(seed: int) -> None:
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)

def build_init(name: str, n: int, device) -> torch.Tensor:
    if name == 'cube':
        return sample_uniform_cube(n=n, device=device)
    elif name == 'noisy':
        return sample_noisy_sphere(n=n, noise=0.15, device=device)
    else:
        raise ValueError('init must be "cube" or "noisy".')

def main() -> None:
    p = argparse.ArgumentParser('E2: 3D sphere replicate (single run)')
    p.add_argument('--res', type=int, default=64)
    p.add_argument('--lam', type=float, required=True)
    p.add_argument('--init', type=str, choices=['cube','noisy'], required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--lr', type=float, default=1e-1)
    p.add_argument('--npts', type=int, default=4096)
    p.add_argument('--ndir', type=int, default=96)
    p.add_argument('--log_every', type=int, default=25)
    p.add_argument('--cd_weight', type=float, default=0.0, help='Weight of Chamfer regularisation term (default: 0.0).')
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    out_fig = ROOT / 'docs' / 'figures'
    out_tab = ROOT / 'docs' / 'tables'
    out_fig.mkdir(parents=True, exist_ok=True); out_tab.mkdir(parents=True, exist_ok=True)

    run_id = make_run_id(args.res, args.lam, args.init, args.seed).replace('uniform','cube')

    # Target and init clouds (3D).
    target = sample_sphere(n=args.npts, noise=0.01, device=device)
    x = build_init(args.init, n=args.npts, device=device).detach().clone()
    x = project_to_unit_ball(x); x.requires_grad_(True)

    # Directions and target ECT.
    v = generate_3d_directions(args.ndir, device=device, seed=args.seed)   # (3, T)
    radius = 1.0
    with torch.no_grad():
        target_ect = compute_ect(x=target, v=v, radius=radius,
                                 resolution=args.res, scale=args.lam,
                                 ect_fn=scaled_sigmoid)[0]  # (T, R)

    opt = torch.optim.Adam([x], lr=args.lr)

    steps_axis, loss_axis, grad_axis, sat_axis = [], [], [], []
    h = torch.linspace(-radius, radius, args.res, device=device)

    for t in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)

        ect = compute_ect(x=x, v=v, radius=radius,
                          resolution=args.res, scale=args.lam,
                          ect_fn=scaled_sigmoid)[0]

        loss_dect = F.mse_loss(ect, target_ect)
        if args.cd_weight > 0.0:
            loss_cd = chamfer_distance(x, target, k_subsample=4096).item()  # 3D is large; keep subsample
            loss = loss_dect + args.cd_weight * loss_cd
        else:
            loss = loss_dect
        loss.backward()
        gnorm = x.grad.norm().item()
        opt.step()

        with torch.no_grad():
            x.copy_(project_to_unit_ball(x))

        if (t % args.log_every == 0) or (t == 1) or (t == args.steps):
            with torch.no_grad():
                # Subsample for speed in 3D.
                cham = chamfer_distance(x, target, k_subsample=4096).item()
                sat = saturation_rate(x, v, h, lam=args.lam, thresh=8.0).item()
            steps_axis += [t]; loss_axis += [loss.item()]
            grad_axis += [gnorm]; sat_axis += [sat]

    # Figures (B-series).
    plot_loss_curves(
        series=[{'x': steps_axis, 'y': loss_axis, 'label': f'λ={args.lam:g}, res={args.res}'}],
        title='E2/B1: Loss vs steps (3D sphere)', ylabel='MSE(ECT, target)',
        outpath=str(out_fig / f"B1_loss_{run_id}.png"),
    )
    plot_grad_saturation(
        steps=steps_axis, grad_norm=grad_axis, saturation=sat_axis,
        outpath=str(out_fig / f"B2_grad_sat_{run_id}.png"),
        title='E2/B2: Grad norm and saturation (3D sphere)',
    )

    # Compute EMD on 256-point subsample before logging.
    with torch.no_grad():
        if x.shape[0] > 256:
            idx_x = torch.randperm(x.shape[0])[:256]
            idx_t = torch.randperm(target.shape[0])[:256]
            emd256_final = chamfer_distance(x[idx_x], target[idx_t], k_subsample=None).item()
        else:
            emd256_final = chamfer_distance(x, target, k_subsample=None).item()

    # Table row.
    CSVLogger(
        path=out_tab / 'T2_lambda_resolution_sphere.csv',
        fieldnames=[
            'run_id','res','lam','init','seed','steps',
            'final_loss','mean_grad_norm','mean_saturation',
            'emd256_final','cd_weight'
        ],
    ).log({
        'run_id': run_id, 'res': args.res, 'lam': args.lam, 'init': args.init,
        'seed': args.seed, 'steps': args.steps,
        'final_loss': float(loss_axis[-1]),
        'mean_grad_norm': float(sum(grad_axis)/len(grad_axis)),
        'mean_saturation': float(sum(sat_axis)/len(sat_axis)),
        'emd256_final': float(emd256_final),
        'cd_weight': float(args.cd_weight),
    })

    print('Saved:',
          out_fig / f"B1_loss_{run_id}.png",
          out_fig / f"B2_grad_sat_{run_id}.png",
          'and updated', out_tab / 'T2_lambda_resolution_sphere.csv')

if __name__ == '__main__':
    main()
