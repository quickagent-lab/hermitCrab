"""Reconstruct splits, verify answers by forward substitution and replay fitted probes."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from r17_run import digest, write
from r22_lab import (ARMS, SEEDS, SIZES, all_maps, boards, evaluate, excluded_maps,
                     extract, fit, onehot, sources, training)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    with gzip.open(path, 'rt') as f:
        return [json.loads(line) for line in f]


def valid(g, h, k):
    return all(k[int(h[i])] == g[i] for i in range(8))


def verify(batch, used):
    items = all_maps(batch)
    check(len(items) == len(set(items)) == 11 * len(batch), 'duplicate maps')
    check(used.isdisjoint(items), 'overlap')
    for b in batch:
        check(len(set(b['labels'])) == 2, 'unchanged label')
        for h, label in zip(b['h'], b['labels'], strict=True):
            matches = [i for i, k in enumerate(b['keys']) if valid(b['g'], h, k)]
            check(matches == [label], 'nonunique or incorrect answer')
    used.update(items)


def metrics(scores, y):
    check(np.isfinite(scores).all(), 'nonfinite')
    winners = scores == scores.max(axis=2, keepdims=True)
    credit = winners / winners.sum(axis=2, keepdims=True)
    i = np.arange(len(y))[:, None]
    j = np.arange(2)[None, :]
    return dict(correct=credit[i, j, y].mean(1), wrong=credit[i, 1-j, y].mean(1),
                empty=credit[i, 2, y].mean(1),
                both=(scores[i, j, y] > scores[i, j, y[:, ::-1]]).all(1).astype(float))


def summarize(scores, y):
    n = len(y)
    rng = np.random.default_rng(22009)
    index = rng.integers(n, size=(10000, n), dtype=np.int32)
    def ci(v):
        q = np.quantile(v[index].mean(1), [.025, .975])
        return [float(v.mean()), *q.tolist()]
    result, vectors = {}, {}
    for arm, values in scores.items():
        m = metrics(values, y)
        vectors[arm] = m['correct']
        for k in ('wrong', 'empty'):
            m['vs_' + k] = m['correct'] - m[k]
        result[arm] = {k: ci(v) for k, v in m.items()}
    first = next((a for a in ARMS if result[a]['correct'][1] <= .125 or
                  min(result[a][k][1] for k in ('vs_wrong', 'vs_empty')) <= 0), None)
    changes = {a+'-'+b: ci(vectors[a]-vectors[b]) for a, b in zip('BCD', 'ABC')}
    return dict(boards=n, arms=result, differences=changes, first_unconfirmed=first)


def audit(out, record):
    meta = json.loads((out / 'fit.json').read_text())
    check(meta['hashes'] == sources() and meta['weights'] == digest(out / 'heads.npz'), 'inputs')
    check(meta['sizes'] == SIZES and meta['seeds'] == SEEDS, 'split drift')
    used = excluded_maps()
    rows = load(out / 'train.jsonl.gz')
    check(rows == training(used) and len(rows) == SIZES['train'], 'training drift')
    check(all(valid(*r) and used.isdisjoint(r) for r in rows), 'training label')
    check(len(set((g,h) for g,h,_ in rows)) == len(rows), 'duplicate train question')
    train_maps = set(x for r in rows for x in r)
    used.update(train_maps)
    goals, histories, targets = zip(*rows)
    obs = extract(goals, histories)
    models = {}
    with np.load(out / 'heads.npz', allow_pickle=False) as saved:
        for arm in ARMS:
            models[arm] = fit(obs[arm], onehot(targets))
            check(models[arm][1].shape[1] == meta['ranks'][arm], 'rank')
            np.testing.assert_allclose(models[arm][-1], saved[arm], atol=1e-8, rtol=1e-8)
    report = dict(train_maps=len(train_maps), native_rows=len(rows))
    for split in ('dev', 'blind'):
        ledger = load(out / (split + '.jsonl.gz'))
        batch = [row['board'] for row in ledger]
        check(batch == boards(split, used) and len(batch) == SIZES[split], 'board drift')
        verify(batch, used)
        scores = evaluate(models, batch)
        logged = {k: np.array([r['scores'][k] for r in ledger]) for k in scores}
        for k in scores:
            np.testing.assert_allclose(scores[k], logged[k], atol=1e-8, rtol=1e-8)
        report[split] = summarize(logged, np.array([b['labels'] for b in batch]))
        report['native_rows'] += 3 * len(batch)
    check(meta['hashes'] == sources(), 'post-run drift')
    path = out / 'report.json'
    if record:
        write(path, report)
    else:
        check(json.loads(path.read_text()) == report, 'summary drift')
    print('verified', report['native_rows'], 'native rows,', len(models), 'refits')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('out', type=Path)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    audit(args.out, args.record)
