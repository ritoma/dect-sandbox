from __future__ import annotations
import subprocess, sys, csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'experiments' / 'exp04_init_distributions_ablation' / 'run_single.py'
OUT_TAB = ROOT / 'docs' / 'tables' / 'T4_init_ablation.csv'
OUT_FIG = ROOT / 'docs' / 'figures' / 'D1_losses_inits_vs_lambda.png'

def run_grid():
    res = 128
    lams = [res/4, res]  # 32, 128
    inits = ['uniform-square', 'noisy-circle', 'gaussian-disc']
    steps = 600
    lr = 0.1
    ndir = 64
    npts = 1024
    seed = 0

    for lam in lams:
        for init in inits:
            print(f'Running: res={res} lam={lam:g} init={init}')
            cmd = [sys.executable, str(RUN),
                   '--res', str(res), '--lam', str(lam),
                   '--init', init, '--seed', str(seed),
                   '--steps', str(steps), '--lr', str(lr),
                   '--ndir', str(ndir), '--npts', str(npts)]
            c = subprocess.run(cmd, cwd=str(ROOT))
            if c.returncode != 0:
                raise SystemExit('Run failed.')

def build_D1():
    # Read T4 and plot final loss curves grouped by lambda, lines = inits.
    if not OUT_TAB.exists():
        print('No T4 table found; skipping D1.')
        return

    # Group rows by lam -> list of (init, final_loss).
    rows = []
    with OUT_TAB.open('r', newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    # Keep latest per (lam, init, seed) by max steps.
    key = lambda r: (int(r['res']), float(r['lam']), r['init'], int(r['seed']))
    best = {}
    for r in rows:
        k = key(r)
        if (k not in best) or (int(r['steps']) > int(best[k]['steps'])):
            best[k] = r
    rows = list(best.values())

    # Prepare figure with two subplots (λ = res/4 and λ = res).
    res = 128.0
    lam_orders = [res/4, res]
    init_order = ['uniform-square', 'noisy-circle', 'gaussian-disc']
    init_labels = {'uniform-square': 'Uniform square', 'noisy-circle': 'Noisy circle', 'gaussian-disc': 'Gaussian disc'}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for ax, lam in zip(axes, lam_orders):
        xs = list(range(len(init_order)))
        ys = []
        for init in init_order:
            # Find the matching row; fallback to NaN if missing.
            val = None
            for r in rows:
                if float(r['lam']) == float(lam) and r['init'] == init:
                    val = float(r['final_loss']); break
            ys.append(val if val is not None else float('nan'))
        ax.plot(xs, ys, marker='o')
        ax.set_xticks(xs, [init_labels[i] for i in init_order], rotation=15)
        ax.set_title(f'λ = {lam:g}, res = 128')
        ax.set_ylabel('Final loss (MSE ECT)')
        ax.grid(True, alpha=0.3)

    fig.suptitle('E4/D1: Effect of initialisation vs λ on final DECT loss')
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=150)
    plt.close(fig)
    print(f'Saved D1 figure: {OUT_FIG}')

def main():
    run_grid()
    build_D1()

if __name__ == '__main__':
    main()
