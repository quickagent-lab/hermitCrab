"""Run all predeclared encodings on fresh challenges, once."""
import argparse
import gzip
import json
from pathlib import Path
import platform

import numpy as np

from r17_run import write
from r20_lab import Native
from r21_lab import SEEDS, SIZES, WEIGHTS, Scorer, boards, evaluate, prior_maps, sources, values


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(hashes=sources(), seeds=SEEDS, sizes=SIZES, python=platform.python_version(),
                    numpy=np.__version__)
    excluded = prior_maps()
    with np.load(WEIGHTS, allow_pickle=False) as frozen, Native() as native, Scorer() as scorer:
        weights = dict(frozen)
        write(out / 'manifest.json', dict(manifest, fingerprint=native.fingerprint))
        for split in SIZES:
            batch = boards(split, excluded)
            with gzip.GzipFile(str(out / (split + '.jsonl.gz')), 'xb', mtime=0) as f:
                for i, board in enumerate(batch):
                    row = dict(i=i, board=board, arms=evaluate(board, native, scorer, weights))
                    f.write((json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n').encode())
                    excluded.update(values(board))
            print(split, len(batch), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('out', type=Path)
    run(cli.parse_args().out)
