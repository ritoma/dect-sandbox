from __future__ import annotations

import csv
import itertools
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # ...\dect-sandbox
RUN_SINGLE = ROOT / 'experiments' / 'exp02_lambda_resolution_sphere' / 'run_single.py'
OUT_TAB = ROOT / 'docs' / 'tables'
OUT_TAB.mkdir(parents=True, exist_ok=True)

def main() -> None:
    # Grid: res=64; λ in {res/4, res}; init in {cube, noisy}; single seed.
    res_list = [64]
    inits = ['cube', 'noisy']
    seeds = [0]
    steps = 600
    lr = 0.1
    ndir = 96
    npts = 4096

    runs = []
    for res in res_list:
        lams = [res / 4, res]
        for lam, init, seed in itertools.product(lams, inits, seeds):
            runs.append((int(res), float(lam), init, int(seed)))

    print(f'Planned runs: {len(runs)}')
    for i, (res, lam, init, seed) in enumerate(runs, 1):
        print(f'[{i}/{len(runs)}] res={res} lam={lam:g} init={init} seed={seed}')
        cmd = [
            sys.executable, str(RUN_SINGLE),
            '--res', str(res),
            '--lam', str(lam),
            '--init', init,
            '--seed', str(seed),
            '--steps', str(steps),
            '--lr', str(lr),
            '--ndir', str(ndir),
            '--npts', str(npts),
        ]
        completed = subprocess.run(cmd, cwd=str(ROOT))
        if completed.returncode != 0:
            raise SystemExit(f'Run failed: res={res}, lam={lam}, init={init}, seed={seed}')

    # Dedupe T2 if the sweep is re-run multiple times.
    src = OUT_TAB / 'T2_lambda_resolution_sphere.csv'
    if src.exists():
        keep = {}
        with src.open('r', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                rid = row['run_id']
                steps = int(row.get('steps', 0))
                if (rid not in keep) or (steps > int(keep[rid].get('steps', 0))):
                    keep[rid] = row

        rows = list(keep.values())

        rows.sort(key=lambda r: (
            int(r['res']),
            {float(r['res'])/4: 0, float(r['res']): 1}.get(float(r['lam']), 99),
            {'cube': 0, 'noisy': 1}.get(r['init'], 99),
            int(r['seed'])
        ))

        fields = ['run_id','res','lam','init','seed','steps','final_loss','mean_grad_norm','mean_saturation']
        with src.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, '') for k in fields})

        print(f'De-duplicated and rewrote: {src} ({len(rows)} rows).')
    else:
        print('No T2 table found to de-dupe (it will be created by the runs).')

if __name__ == '__main__':
    main()
