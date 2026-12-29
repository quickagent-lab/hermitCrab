"""Fit exactly once before generating development and blind observations."""
import argparse
import gzip
import json
from pathlib import Path
import platform

import numpy as np

from r17_run import digest, write
from r22_lab import (ARMS, SEEDS, SIZES, all_maps, boards, evaluate, excluded_maps,
                     extract, fit, onehot, sources, training)


def log(path, rows):
    with gzip.GzipFile(str(path), 'xb', mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, separators=(',', ':'), allow_nan=False) + '\n').encode())


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    pins = sources()
    used = excluded_maps()
    rows = training(used)
    log(out / 'train.jsonl.gz', rows)
    goals, histories, x = zip(*rows)
    obs = extract(goals, histories)
    models = {k: fit(obs[k], onehot(x)) for k in ARMS}
    weight = out / 'heads.npz'
    with weight.open('xb') as f:
        np.savez_compressed(f, **{k: models[k][-1] for k in ARMS})
    ranks = {k: m[1].shape[1] for k, m in models.items()}
    write(out / 'fit.json', dict(hashes=pins, seeds=SEEDS, sizes=SIZES, weights=digest(weight),
          ranks=ranks, python=platform.python_version(), numpy=np.__version__))
    print('frozen', ranks, flush=True)
    used.update(x for r in rows for x in r)
    for split in ('dev', 'blind'):
        batch = boards(split, used)
        scores = evaluate(models, batch)
        log(out / (split + '.jsonl.gz'), (dict(board=b, scores={k: v[i].tolist()
            for k, v in scores.items()}) for i, b in enumerate(batch)))
        used.update(all_maps(batch))
        print(split, len(batch), flush=True)
    if pins != sources():
        raise ValueError('input drift')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('out', type=Path)
    run(cli.parse_args().out)
