"""Freeze R23 heads before constructing any new assessment boards."""
import argparse
from pathlib import Path
import platform

import numpy as np

from r17_run import digest, write
from r22_run import log
from r23_lab import SEEDS, SIZES, all_maps, boards, check, dataset, evaluate, sources, train


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    pins = sources()
    rows, used = dataset()
    models, blob = train(rows)
    head, probes = out / 'compact.r23h', out / 'probes.npz'
    check(len(blob) <= 160*1024, 'head budget')
    with head.open('xb') as f:
        f.write(blob)
    with probes.open('xb') as f:
        np.savez_compressed(f, **{k: v[-1] for k,v in models.items()})
    ranks = {k: v[1].shape[1] for k,v in models.items()}
    write(out / 'fit.json', dict(hashes=pins, seeds=SEEDS, sizes=SIZES, train=len(rows),
          excluded=len(used), compact=digest(head), probes=digest(probes), bytes=len(blob),
          ranks=ranks, python=platform.python_version(), numpy=np.__version__))
    print('frozen', ranks, len(blob), flush=True)
    for split in SIZES:
        batch = boards(split, used)
        scores, error = evaluate(models, head, batch)
        log(out / (split + '.jsonl.gz'), (dict(board=b, scores={k: v[i].tolist()
            for k, v in scores.items()}) for i, b in enumerate(batch)))
        used.update(all_maps(batch))
        print(split, len(batch), error, flush=True)
    check(pins == sources(), 'input drift')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('out', type=Path)
    run(cli.parse_args().out)
