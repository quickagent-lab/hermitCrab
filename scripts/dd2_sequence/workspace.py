"""Keep shipped snapshots read-only and all generated data outside the package."""
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = Path(os.environ.get('DD2_RUN', HERE.parents[1]/'outputs'/'dd2-run')).resolve()
if D.is_relative_to(HERE):
    raise ValueError('DD2_RUN must be outside the source directory')
marker = D/'mode.txt'
mode = marker.read_text().strip() if marker.exists() else None
resume = mode == 'resume'
parent = HERE/'snapshots'/('candidate' if resume else 'parent')/'sequence.hvis'


def prior_hashes():
    names = ['parent', 'candidate'] if resume else ['parent']
    seen = set()
    for name in names:
        path = HERE/'snapshots'/name/'train_hashes.txt'
        seen.update(path.read_text().splitlines())
    return seen


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ('replay', 'retrain', 'resume'):
        raise SystemExit('workspace.py replay|retrain|resume')
    D.mkdir(parents=True, exist_ok=False)
    marker.write_text(sys.argv[1]+'\n')
    if sys.argv[1] == 'replay':
        for name in ('sequence.hvis', 'probe.pt'):
            shutil.copyfile(HERE/'snapshots'/'candidate'/name, D/name)
        shutil.copyfile(HERE/'results'/'fit.json', D/'fit.json')
    print(D)
elif mode not in ('replay', 'retrain', 'resume'):
    raise RuntimeError('Initialize a new DD2_RUN using workspace.py first')
