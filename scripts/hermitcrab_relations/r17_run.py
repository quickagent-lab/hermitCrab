"""Train last-epoch heads, then seal and replay on previously untouched boards."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform

from r17_lab import FAMILIES, MODES, SEEDS, SIZE, events, pause
from r17_policy import BASE, EPOCHS, LEARNT, examples, fit, play

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / 'docs/hermitcrab-relations/r17'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    paths = [HERE / name for name in ('r17_lab.py', 'r17_policy.py', 'r17_run.py', 'test_r17.py')]
    return {p.name: digest(p) for p in paths + [ARCHIVE / 'PROTOCOL.md', ARCHIVE / 'parents.json']}


def write(path, record):
    with path.open('x', encoding='utf8') as f:
        json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def variants(fit_data):
    for name in BASE:
        yield name, name, None
    for name in LEARNT:
        for seed in SEEDS:
            key = 'masked' if name == 'masked' else 'frozen'
            yield f'{name}/{seed}', name, fit_data['models'][f'{key}/{seed}']['weights']


def train(out):
    out.mkdir(exist_ok=True, parents=True)
    manifest = dict(sources=sources(), python=platform.python_version(), families=FAMILIES,
                    sizes=SIZE, seeds=SEEDS, epochs=EPOCHS, models={})
    rows, dev = examples('train'), examples('dev')
    manifest['rows'] = [len(rows), len(dev)]
    print('train/dev rows:', manifest['rows'], flush=True)
    for seed in SEEDS:
        for name in ('frozen', 'masked'):
            model = fit(rows, dev, seed, name == 'masked')
            manifest['models'][f'{name}/{seed}'] = model
            print(name, seed, 'last dev NLL:', model['dev_logloss'][-1], flush=True)
    write(out / 'fit.json', manifest)


def replay(out):
    checkpoint = out / 'fit.json'
    data = json.loads(checkpoint.read_text())
    if data['sources'] != sources():
        raise ValueError('source changed since training')
    with gzip.GzipFile(filename=str(out / 'ledger.jsonl.gz'), mode='xb', mtime=0) as f:
        for index in range(SIZE['blind']):
            board, _, reference, keys = pause('blind', index)
            branches = {}
            for mode in MODES:
                stream = events(keys, reference, mode)
                traces = {label: play(board, reference, stream, arm, w)
                          for label, arm, w in variants(data)}
                branches[mode] = dict(stream=stream, traces=traces)
            record = dict(index=index, snapshot=board, branches=branches)
            f.write((json.dumps(record, separators=(',', ':')) + '\n').encode())
    print('blind boards:', SIZE['blind'], 'checkpoint:', digest(checkpoint))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    train(args.output)
    replay(args.output)
