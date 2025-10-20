from __future__ import annotations
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
import sys

from dect.directions import generate_2d_directions
from dect.ect import compute_ect
from dect.ect_fn import scaled_sigmoid

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.utils.logging import CSVLogger, make_run_id
from experiments.utils.metrics import project_to_unit_ball, chamfer_distance, saturation_rate
from experiments.utils.plots import plot_loss_curves, plot_grad_saturation, plot_clouds
from experiments.exp04_init_distributions_ablation.data import (
    sample_circle, sample_uniform_square, sample_noisy_circle, sample_gaussian_disc
)

def build_init(name: str, n: int, device) -> torch.Tensor:
    if name == 'uniform-square':
        return sample_uniform_square(n=n, device=device)
    if name == 'noisy-circle':
        return sample_noisy_circle(n=n, noise=0.15, device=device)
    if name == 'gaussian-disc':
        return sample_gaussian_disc(n=n, sigma=0.6, device=device)
    raise ValueError('init must be one of: uniform-square, noisy-circle, gaussian-disc.')

def main() -> None:
    p = argparse.ArgumentParser('E4: initialisation ablation (single run)')
    p.add_argument('--res', type=int, default=128)
    p.add_argument('--lam', type=float, required=True)
    p.add_argument('--init', type=str, required=True,
                    choices=['uniform-square','noisy-circle','gaussian-disc'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--lr', type=float, default=1e-1)
    p.add_argument('--npts', type=int, default=1024)
    p.add_argument('--ndir', type=int, default=64)
    p.add_argument('--log_every', type=int, default=25)
    p.add_argument('--cd_weight', type=float, default=0.0, help='Weight of Chamfer regularisation term (default: 0.0).')
    args = p.parse_args()

    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    out_fig = ROOT / 'docs' / 'figures'
    out_tab = ROOT / 'docs' / 'tables'
    out_fig.mkdir(parents=True, exist_ok=True); out_tab.mkdir(parents=True, exist_ok=True)

    run_id = make_run_id(args.res, args.lam, args.init, args.seed)

    # Target circle and init.
    target = sample_circle(n=args.npts, noise=0.01, device=device)
    x = build_init(args.init, n=args.npts, device=device).detach().clone()
    x = project_to_unit_ball(x); x.requires_grad_(True)

    v = generate_2d_directions(args.ndir).to(device)
    radius = 1.0

    with torch.no_grad():
        target_ect = compute_ect(x=target, v=v, radius=radius,
                                 resolution=args.res, scale=args.lam,
                                 ect_fn=scaled_sigmoid)[0]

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
            loss_cd = chamfer_distance(x, target, k_subsample=2048).item()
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
                cham = chamfer_distance(x, target, k_subsample=2048).item()
                sat = saturation_rate(x, v, h, lam=args.lam, thresh=8.0).item()
            steps_axis.append(t)
            loss_axis.append(loss.item())
            grad_axis.append(gnorm)
            sat_axis.append(sat)

    # Pre-run plots.
    plot_loss_curves(
        series=[{'x': steps_axis, 'y': loss_axis, 'label': f'{args.init}'}],
        title=f'E4: Loss vs steps (res={args.res}, λ={args.lam:g}, init={args.init})',
        ylabel='MSE(ECT, target)',
        outpath=str(out_fig / f"D_loss_res{args.res}_lam{args.lam:g}_{args.init}_s{args.seed}.png"),
    )
    plot_grad_saturation(
        steps=steps_axis, grad_norm=grad_axis, saturation=sat_axis,
        title=f'E4: Grad norm and saturation (res={args.res}, λ={args.lam:g}, init={args.init})',
        outpath=str(out_fig / f"D_grad_sat_res{args.res}_lam{args.lam:g}_{args.init}_s{args.seed}.png"),
    )

    with torch.no_grad():
        if x.shape[0] > 256:
            idx_x = torch.randperm(x.shape[0])[:256]
            idx_t = torch.randperm(target.shape[0])[:256]
            emd256_final = chamfer_distance(x[idx_x], target[idx_t], k_subsample=None).item()
        else:
            emd256_final = chamfer_distance(x, target, k_subsample=None).item()

    CSVLogger(
        path=out_tab / 'T4_init_ablation.csv',
        fieldnames=[
            'run_id','res','lam','init','seed','steps',
            'final_loss','final_chamfer','emd256_final',
            'mean_grad_norm','mean_saturation','cd_weight'
        ],
    ).log({
        'run_id': run_id, 'res': args.res, 'lam': args.lam, 'init': args.init, 'seed': args.seed,
        'steps': args.steps, 'final_loss': float(loss_axis[-1]),
        'final_chamfer': float(cham), 'mean_grad_norm': float(sum(grad_axis)/len(grad_axis)),
        'mean_saturation': float(sum(sat_axis)/len(sat_axis)),
        'emd256_final': float(emd256_final),
        'cd_weight': float(args.cd_weight),
    })

    print('Saved per-run D-figures and updated T4.')

if __name__ == '__main__':
    main()
