"""Replay through native weights; audit outcomes with R17's pointwise interpreter."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from r17_audit import average, certify, judge, paired, require, summary
from r17_lab import MODES, TICKS, events
from r17_run import digest, write
from r18_policy import HOLD
from r19_policy import ARMS, SEEDS, SIZES, Frozen, board_at, simulate
from r19_run import hashes, parent


def audit(out):
    checkpoint, ledger = out / 'fit.json', out / 'ledger.jsonl.gz'
    data = json.loads(checkpoint.read_text())
    models = data['models']
    require(data['hashes'] == hashes(), 'source mismatch')
    require(list(models) == list(map(str, SEEDS)), 'seed mismatch')
    for seed, model in models.items():
        require(all(model[k] == v for k, v in parent(int(seed)).items()), 'R18 changed')
    labels = [(f'{a}/{s}', a, s) for s in models for a in ARMS]
    boards, modes, seeds = defaultdict(list), defaultdict(list), defaultdict(list)
    count = n = 0
    changes, cases = Counter(), {}
    with Frozen() as stack, gzip.open(ledger, 'rt') as f:
        require(stack.fingerprint == data['fingerprint'], 'weight mismatch')
        for i, line in enumerate(f):
            row = json.loads(line)
            board, private, book, keys = board_at('blind', i)
            require(row['index'] == i and row['snapshot'] == board, 'invalid snapshot')
            require(set(row['branches']) == set(MODES), 'intervention set')
            certify(board, private, book)
            cluster = defaultdict(list)
            for mode in MODES:
                stream, traces = row['branches'][mode]
                require(stream == events(keys, book, mode), 'message mismatch')
                require(set(traces) == {x[0] for x in labels}, 'missing arm')
                rows = defaultdict(list)
                for label, arm, seed in labels:
                    trace = traces[label]
                    expected = simulate(board, book, stream, models[seed], arm, data['scale'], stack)
                    require(trace == expected, 'policy mismatch')
                    for tick, record in enumerate(trace):
                        require(record[-1] >= HOLD[tick] + 2 * (TICKS - 1 - tick), 'reserve')
                    stats, missed = judge(board, private, book, stream, trace, arm, mode)
                    rows[arm].append(stats)
                    seeds[label].append(stats)
                    if arm != 'full':
                        full = traces[f'full/{seed}']
                        changes[arm] += int(any(x[2] != y[2] for x, y in zip(trace, full, strict=True)))
                    count += 1
                for arm in ARMS:
                    mean_row = average(rows[arm])
                    cluster[arm].append(mean_row)
                    modes[arm, mode].append(mean_row)
                for seed, a, b in zip(models, rows['full'], rows['joint'], strict=True):
                    delta = a['recovered'] - b['recovered']
                    kind = 'win' if delta > 0 else 'loss'
                    if delta and kind not in cases:
                        cases[kind] = dict(board=i, mode=mode, seed=seed, delta=delta,
                                           full=traces['full/' + seed], joint=traces['joint/' + seed])
            for arm in ARMS:
                boards[arm].append(average(cluster[arm]))
            n += 1
    require(n == SIZES['blind'] and count == n * len(MODES) * len(labels), 'incomplete ledger')
    differences = {arm: {field: paired(boards['full'], boards[arm], field)
                         for field in ('solved', 'recovered', 'cost', 'per100')}
                   for arm in ARMS if arm != 'full'}
    passed = all(differences[a]['recovered'][1] > 0 and differences[a]['solved'][1] > -.05
                 for a in ('joint', 'refit', 'ear'))
    return dict(boards=n, traces=count, ticks=count * TICKS, fingerprint=stack.fingerprint,
                unique_native_inputs=len(stack.cache), changed_actions_vs_full=dict(changes),
                criteria=dict(transfer=passed, gap=differences['no_gap']['recovered'][1] > 0),
                aggregate={a: summary(v) for a, v in boards.items()}, full_minus=differences,
                by_mode={a: {m: summary(modes[a, m]) for m in MODES} for a in ARMS},
                by_seed={label: summary(v) for label, v in seeds.items()}, examples=cases,
                sha256={p.name: digest(p) for p in (checkpoint, ledger)})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('out', type=Path)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    results = audit(args.out)
    target = args.out / 'report.json'
    if args.record:
        write(target, results)
    else:
        require(json.loads(target.read_text()) == results, 'report mismatch')
    print('OK', results['boards'], results['traces'], results['ticks'], results['criteria'])
