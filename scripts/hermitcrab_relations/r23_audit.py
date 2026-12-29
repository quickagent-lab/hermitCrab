"""Refit the heads and check paired scores and independent candidate substitution."""
import argparse
import json
from pathlib import Path

import numpy as np

from r17_run import digest, write
from r22_audit import metrics
from r23_lab import (SIZES, SEEDS, boards, check, dataset, evaluate, load, sources,
                     train, verify)


def summarize(scores, labels):
    n = len(labels)
    idx = np.random.default_rng(23009).integers(n, size=(10000, n), dtype=np.int32)
    def ci(v):
        lo, hi = np.quantile(v[idx].mean(1), [.025, .975])
        return [float(v.mean()), float(lo), float(hi)]
    arms = {}
    top = {}
    for arm, v in scores.items():
        m = metrics(v, labels)
        top[arm] = m['correct']
        for mode in ('wrong','empty'):
            m['vs_'+mode] = m['correct'] - m[mode]
        arms[arm] = {k:ci(value) for k,value in m.items()}
    pairs = [('C','A'),('C','B'),('compact','native'),('compact','linear'),
             ('D','C'),('Q','C'),('compact','C')]
    diff = {a+'-'+b: ci(top[a]-top[b]) for a,b in pairs}
    small = arms['compact']
    gates = [min(diff[k][1] for k in ('C-A','C-B')) > 0,
             min(diff['compact-native'][1], diff['compact-linear'][1], small['vs_wrong'][1],
                 small['vs_empty'][1], small['correct'][1]-.125) > 0,
             diff['D-C'][1] > 0]
    return dict(boards=n, arms=arms, differences=diff, gates=gates,
                confirmed=sum(1 for i in range(3) if all(gates[:i+1])))


def audit(out, record):
    meta = json.loads((out/'fit.json').read_text())
    check(meta['hashes'] == sources() and meta['seeds'] == SEEDS and meta['sizes'] == SIZES, 'pins')
    head, probes = out/'compact.r23h', out/'probes.npz'
    check(digest(head) == meta['compact'] and digest(probes) == meta['probes'], 'head hash')
    rows, used = dataset()
    check(len(rows) == meta['train'] and len(used) == meta['excluded'], 'old maps')
    models, blob = train(rows)
    check(len(blob) == meta['bytes'] <= 160*1024 and blob == head.read_bytes(), 'head refit')
    with np.load(probes, allow_pickle=False) as saved:
        check(set(saved.files) == set(models), 'arm list')
        for name, model in models.items():
            np.testing.assert_array_equal(model[-1], saved[name])
            check(model[1].shape[1] == meta['ranks'][name], 'rank')
    report = dict(native_rows=len(rows), compact_rows=0)
    for split in SIZES:
        ledger = load(out / (split+'.jsonl.gz'))
        batch = [r['board'] for r in ledger]
        check(batch == boards(split, used) and len(batch) == SIZES[split], 'boards')
        verify(batch, used)
        observed, err = evaluate(models, head, batch)
        logged = {k: np.asarray([r['scores'][k] for r in ledger]) for k in observed}
        for k in observed:
            np.testing.assert_allclose(observed[k], logged[k], atol=1e-8, rtol=1e-8)
        report[split] = summarize(logged, np.array([b['labels'] for b in batch]))
        report[split]['max_query_error'] = err
        report['native_rows'] += len(batch)*3
        report['compact_rows'] += len(batch)*3
    check(meta['hashes'] == sources(), 'final pins')
    path = out / 'report.json'
    if record:
        write(path, report)
    else:
        check(json.loads(path.read_text()) == report, 'statistics drift')
    print('verified', report['native_rows'], 'native rows,', report['compact_rows'],
          'head queries,', len(models)+1, 'refits')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('out', type=Path)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    audit(args.out, args.record)
