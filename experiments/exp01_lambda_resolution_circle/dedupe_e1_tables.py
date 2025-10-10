from __future__ import annotations
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
src = ROOT / 'docs' / 'tables' / 'E1_runs.csv'
dst = ROOT / 'docs' / 'tables' / 'T1_lambda_resolution_circle.csv'

keep = {}  # run_id -> row with max steps
with src.open('r', newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        rid = row['run_id']
        steps = int(row.get('steps', 0))
        if (rid not in keep) or (steps > int(keep[rid].get('steps', 0))):
            keep[rid] = row

# Filter to grid.
rows = []
for r in keep.values():
    res = int(r['res'])
    lam = float(r['lam'])
    init = r['init']
    if res in (64, 128) and lam in (res/4, res/2, res) and init in ('uniform', 'noisy'):
        rows.append(r)

# Sort nicely.
def key(r):
    res = int(r['res']); lam = float(r['lam']); init = r['init']; seed = int(r['seed'])
    order = {res/4:0, res/2:1, res:2}.get(lam, 99)
    return (res, order, {'uniform':0,'noisy':1}.get(init,99), seed)

rows.sort(key=key)

fields = ['run_id','res','lam','init','seed','steps','final_loss','final_chamfer','mean_grad_norm','mean_saturation']
with dst.open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for r in rows:
        w.writerow({k:r.get(k,'') for k in fields})

print(f'Wrote de-duplicated summary: {dst} ({len(rows)} rows).')
