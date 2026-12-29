"""Freeze the closed-form encoders before generating any held-out challenge."""
import argparse
import gzip
import json
from pathlib import Path
import platform

import numpy as np

from r17_run import ARCHIVE, HERE, digest, write
from r20_lab import BRAIN, EAR, ROOT, Native, SEEDS, SIZES, boards, evaluate, fit, maps, training


def hashes():
    files = [EAR, BRAIN, ARCHIVE.parent / 'r20/PROTOCOL.md', ROOT / 'hermitcrab_rs/Cargo.lock']
    files.extend(ROOT / 'hermitcrab_rs/src' / name for name in (
        'hcom1_operator.rs', 'hippocampus_v2/clause_hippo_256.rs', 'bin/r20_probe.rs', 'reasoning_layer.rs'))
    files.extend(HERE / (name + '.py') for name in (
        'r17_lab', 'r17_run', 'r19_policy', 'r20_lab', 'r20_run', 'r20_audit', 'test_r20'))
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'weights.npz'
    with Native() as native:
        weights = fit(native)
        with path.open('xb') as f:
            np.savez_compressed(f, **weights)
        write(out / 'fit.json', dict(fingerprint=native.fingerprint, hashes=hashes(), seeds=SEEDS,
                                     sizes=SIZES, python=platform.python_version(), numpy=np.__version__,
                                     weights=digest(path)))
    print('frozen', digest(path), flush=True)
    excluded = set(training())
    with np.load(path, allow_pickle=False) as stored, Native() as native:
        frozen = dict(stored)
        for split in ('dev', 'blind'):
            batch = boards(split, excluded)
            with gzip.GzipFile(str(out / (split + '.jsonl.gz')), 'xb', mtime=0) as f:
                for i, board in enumerate(batch):
                    row = dict(i=i, board=board, arms=evaluate(native, board, frozen))
                    f.write((json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n').encode())
                    excluded.update(maps(board))
            print(split, len(batch), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('out', type=Path)
    run(cli.parse_args().out)
