from __future__ import annotations
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'experiments' / 'exp03_dect_vs_ipt_inversion' / 'compare.py'

def main() -> None:
    res = 128
    lam = res / 4
    inits = ['uniform', 'noisy']
    for i, init in enumerate(inits, 1):
        print(f'[{i}/{len(inits)}] res={res} lam={lam:g} init={init}')
        cmd = [sys.executable, str(RUN),
               '--res', str(res),
               '--lam', str(lam),
               '--init', init,
               '--steps', '600',
               '--lr', '0.1',
               '--ndir', '64',
               '--npts', '1024',
               '--log_every', '25']
        completed = subprocess.run(cmd, cwd=str(ROOT))
        if completed.returncode != 0:
            raise SystemExit('Compare run failed.')

if __name__ == '__main__':
    main()
