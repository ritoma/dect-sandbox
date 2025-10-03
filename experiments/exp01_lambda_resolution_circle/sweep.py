from __future__ import annotations

import csv
import itertools
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # ...\dect-sandbox
RUN_SINGLE = ROOT / 'experiments' / 'exp01_lambda_resolution_circle' / 'run_single.py'
OUT_TAB = ROOT / 'docs' / 'tables'
OUT_TAB.mkdir(parents=True, exist_ok=True)

def main() -> None:
    # Grid definition.
    res_list = [64, 128]
    inits = ['uniform', 'noisy']
    seeds = [0]
    steps = 400
    lr = 0.1
    ndir = 64
    npts = 1024

    runs = []
    for res in res_list:
        lams = [res / 4, res / 2, res]  # λ choices tied to resolution.
        for lam, init, seed in itertools.product(lams, inits, seeds):
            runs.append((int(res), float(lam), init, int(seed)))

    print(f'Planned runs: {len(runs)}')
    for i, (res, lam, init, seed) in enumerate(runs, 1):
        print(f'[{i}/{len(runs)}] res={res} lam={lam:g} init={init} seed={seed}')
        cmd = [
            sys.executable,
            str(RUN_SINGLE),
            '--res', str(res),
            '--lam', str(lam),
            '--init', init,
            '--seed', str(seed),
            '--steps', str(steps),
            '--lr', str(lr),
            '--ndir', str(ndir),
            '--npts', str(npts),
        ]
        # Inherit environment so CUDA etc. works.
        completed = subprocess.run(cmd, cwd=str(ROOT))
        if completed.returncode != 0:
            raise SystemExit(f'Run failed for res={res}, lam={lam}, init={init}, seed={seed}')

    # Collate a clean table specific to this experiment.
    src_csv = OUT_TAB / 'E1_runs.csv'
    dst_csv = OUT_TAB / 'T1_lambda_resolution_circle.csv'

    if not src_csv.exists():
        raise SystemExit(f'Missing source CSV: {src_csv}')

    # Read, filter and sort.
    rows = []
    with src_csv.open('r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                res = int(row['res'])
                lam = float(row['lam'])
                init = row['init']
            except Exception:
                continue
            if res in (64, 128) and lam in (res/4, res/2, res) and init in ('uniform', 'noisy'):
                rows.append(row)

    # Sort by res, lam, init, seed.
    def _key(r):
        res = int(r['res'])
        lam = float(r['lam'])
        init = r['init']
        seed = int(r['seed'])
        lam_order = {res/4: 0, res/2: 1, res: 2}.get(lam, 99)
        init_order = {'uniform': 0, 'noisy': 1}.get(init, 99)
        return (res, lam_order, init_order, seed)

    rows.sort(key=_key)

    # Write destination CSV.
    fieldnames = [
        'run_id', 'res', 'lam', 'init', 'seed', 'steps',
        'final_loss', 'final_chamfer', 'mean_grad_norm', 'mean_saturation'
    ]
    with dst_csv.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, '') for k in fieldnames})

    print(f'Wrote summary: {dst_csv}')

if __name__ == '__main__':
    main()
