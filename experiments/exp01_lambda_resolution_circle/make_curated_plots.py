from __future__ import annotations

import csv
from pathlib import Path
import torch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CURVES = ROOT / 'docs' / 'tables' / 'E1_curves'
CLOUDS = ROOT / 'docs' / 'tables' / 'E1_clouds'
FIGS = ROOT / 'docs' / 'figures'
FIGS.mkdir(parents=True, exist_ok=True)

def load_curve(run_id: str):
    rows = []
    with (CURVES / f'{run_id}_curves.csv').open('r', newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({k: float(r[k]) for k in ('step', 'loss', 'grad_norm', 'saturation', 'chamfer')})
    return rows

def plot_A1_A2(res: int, init: str = 'uniform'):
    lams = [res/4, res/2, res]
    # A1: Loss overlays.
    plt.figure()
    for lam in lams:
        rid = f'res{res}_lam{lam:g}_{init}_s0'
        rows = load_curve(rid)
        x = [r['step'] for r in rows]
        y = [r['loss'] for r in rows]
        plt.plot(x, y, label=f'λ={lam:g}')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Steps'); plt.ylabel('MSE(ECT, target)')
    plt.title(f'E1/A1: Loss vs steps (res={res}, init={init})')
    plt.legend()
    plt.tight_layout()
    out1 = FIGS / f'E1_A1_loss_res{res}_{init}.png'
    plt.savefig(out1, dpi=150); plt.close()

    # A2: Grad-norm & saturation overlays.
    # Grad-norm.
    plt.figure()
    for lam in lams:
        rid = f'res{res}_lam{lam:g}_{init}_s0'
        rows = load_curve(rid)
        x = [r['step'] for r in rows]
        g = [r['grad_norm'] for r in rows]
        plt.plot(x, g, label=f'λ={lam:g}')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Steps'); plt.ylabel('Grad norm')
    plt.title(f'E1/A2: Grad norm (res={res}, init={init})')
    plt.legend()
    plt.tight_layout()
    out2g = FIGS / f'E1_A2_grad_res{res}_{init}.png'
    plt.savefig(out2g, dpi=150); plt.close()

    # Saturation.
    plt.figure()
    for lam in lams:
        rid = f'res{res}_lam{lam:g}_{init}_s0'
        rows = load_curve(rid)
        x = [r['step'] for r in rows]
        s = [r['saturation'] for r in rows]
        plt.plot(x, s, label=f'λ={lam:g}')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Steps'); plt.ylabel('Saturation')
    plt.title(f'E1/A2: Saturation (res={res}, init={init})')
    plt.legend()
    plt.tight_layout()
    out2s = FIGS / f'E1_A2_sat_res{res}_{init}.png'
    plt.savefig(out2s, dpi=150); plt.close()

    print('Wrote:', out1, out2g, out2s)

def plot_A3(res: int, init: str = 'uniform'):
    lams = [res/4, res/2, res]
    target = torch.load(CLOUDS / 'target_circle.pt').numpy()

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, lam in zip(axes, lams):
        rid = f'res{res}_lam{lam:g}_{init}_s0'
        rec = torch.load(CLOUDS / f'{rid}_final.pt').numpy()
        ax.scatter(target[:, 0], target[:, 1], s=6, alpha=0.5, label='Target')
        ax.scatter(rec[:, 0], rec[:, 1], s=6, alpha=0.7, label='Recon')
        ax.set_aspect('equal')
        ax.set_title(f'λ={lam:g}')
        ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
        if lam == lams[0]:
            ax.legend(loc='upper right', fontsize=8)
    fig.suptitle(f'E1/A3: Final clouds (res={res}, init={init})')
    fig.tight_layout()
    out3 = FIGS / f'E1_A3_clouds_res{res}_{init}.png'
    fig.savefig(out3, dpi=150); plt.close(fig)
    print('Wrote:', out3)

def main():
    for res in (64, 128):
        plot_A1_A2(res, init='uniform')
        plot_A3(res, init='uniform')

if __name__ == '__main__':
    main()
