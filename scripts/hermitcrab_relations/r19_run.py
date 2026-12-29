"""Train fixed-last heads, then write one fresh blind ledger."""
import argparse
import gzip
import json
import platform
from pathlib import Path
from random import Random
from statistics import mean, pstdev

from r17_lab import LIMIT, MODES, available, events, update, validate
from r17_policy import EPOCHS, fit
from r17_run import ARCHIVE, HERE, digest, write
from r18_policy import features, newly_enabled
from r19_policy import (ARMS, PARENT, PINS, ROOT, SEEDS, SIZES, WIDTH, Frozen,
                        board_at, readout, simulate, vector)


def hashes():
    paths = [ARCHIVE.parent / 'r19/PROTOCOL.md', ROOT / 'hermitcrab_rs/Cargo.lock']
    paths.extend(ROOT / 'hermitcrab_rs/src' / p for p in (
        'hcom1_operator.rs', 'hippocampus_v2/clause_hippo_256.rs', 'bin/r19_frozen.rs'))
    paths.extend(HERE / (name + '.py') for name in (
        'r17_lab', 'r17_run', 'r17_policy', 'r17_audit', 'r18_policy', 'r19_policy',
        'r19_run', 'r19_audit', 'test_r19'))
    return {**PINS, **{str(p.relative_to(ROOT)): digest(p) for p in paths}}


def parent(seed):
    model = json.loads(PARENT.read_text())['models'][str(seed - 1000)]
    return {k: model[k] for k in ('prior', 'bonus')}


def examples(split, stack):
    if split not in ('train', 'dev'):
        raise ValueError(split)
    rows = []
    rng = Random('r19/explore/' + split)
    for i in range(SIZES[split]):
        board, _, book, keys = board_at(split, i)
        for mode in MODES:
            state = json.loads(json.dumps(board))
            known = state['known']
            for event in events(keys, book, mode):
                op = validate(event, book)
                if op:
                    known[op] = event[2]
                for task in state['tasks']:
                    if task['solved'] is not None:
                        continue
                    plan = available(task, known)[:LIMIT]
                    if not plan:
                        continue
                    x, eligible = features(task, known, event, op, board['known'])
                    if eligible:
                        raw = readout(stack, task, known, board['known'])
                        fresh = newly_enabled(task, known, board['known'])
                    probe = dict(task, local=task['local'][:], failed=task['failed'][:])
                    won = update(probe, plan, known)
                    if eligible:
                        rows.append((x, raw, int(won and probe['solved'] in fresh)))
                    if rng.random() < .45:
                        task.update(probe)
    return rows


def train(out):
    out.mkdir(exist_ok=True, parents=True)
    with Frozen() as stack:
        data = dict(hashes=hashes(), fingerprint=stack.fingerprint, python=platform.python_version(),
                    sizes=SIZES, epochs=EPOCHS, models={})
        train_rows, dev = [examples(split, stack) for split in ('train', 'dev')]
        data['unique_inputs'] = len(stack.cache)
    data['counts'] = [[len(rows), sum(y for _, _, y in rows)] for rows in (train_rows, dev)]
    scale = [[mean(col), max(1e-6, pstdev(col))] for col in zip(*(raw for _, raw, _ in train_rows))]
    data['scale'] = scale
    for seed in SEEDS:
        model = dict(parent(seed), dev_nll={})
        for arm in WIDTH:
            rows = [[(vector(x, raw, scale, arm), y) for x, raw, y in group] for group in (train_rows, dev)]
            head = fit(*rows, seed, False)
            model[arm] = head['weights']
            model['dev_nll'][arm] = head['dev_logloss']
        data['models'][str(seed)] = model
    write(out / 'fit.json', data)
    print('frozen', data['counts'], data['fingerprint'], flush=True)


def replay(out):
    data = json.loads((out / 'fit.json').read_text())
    with Frozen() as stack, gzip.GzipFile(str(out / 'ledger.jsonl.gz'), 'xb', mtime=0) as f:
        if data['hashes'] != hashes() or data['fingerprint'] != stack.fingerprint:
            raise ValueError('input drift')
        for i in range(SIZES['blind']):
            board, _, book, keys = board_at('blind', i)
            branches = {}
            for mode in MODES:
                stream = events(keys, book, mode)
                traces = {f'{a}/{seed}': simulate(board, book, stream, m, a, data['scale'], stack)
                          for seed, m in data['models'].items() for a in ARMS}
                branches[mode] = [stream, traces]
            row = dict(index=i, snapshot=board, branches=branches)
            f.write((json.dumps(row, separators=(',', ':')) + '\n').encode())
        print('blind unique inputs:', len(stack.cache), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    train(args.out)
    replay(args.out)
