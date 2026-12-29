"""Recompute every decision and independently certify proofs, costs and admission."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from r17_audit import average, certify, judge, paired, require, summary
from r17_lab import MODES, TICKS, events
from r17_run import digest, write
from r18_policy import ARMS, BASES, HOLD, SIZES, board_at, choose, rollout
from r18_run import NEW_SEEDS, hashes, priors, utility


def audit(out):
    checkpoint = out / 'fit.json'
    ledger = out / 'ledger.jsonl.gz'
    fit = json.loads(checkpoint.read_text())
    require(fit['hashes'] == hashes(), 'changed inputs')
    models = fit['models']
    require(list(models) == list(map(str, NEW_SEEDS)), 'seed mismatch')
    require({k: m['prior'] for k, m in models.items()} == priors(), 'parent mismatch')
    labels = [(a, a, None) for a in BASES]
    labels.extend((f'{a}/{seed}', a, seed) for seed in models for a in ARMS)
    per_board, per_seed, per_mode = defaultdict(list), defaultdict(list), defaultdict(list)
    held = Counter({seed: 0 for seed in models})
    count = n = 0
    cases = {}
    with gzip.open(ledger, 'rt') as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            board, private, book, keys = board_at('blind', i)
            require(row['index'] == i and row['snapshot'] == board, 'wrong board')
            certify(board, private, book)
            require(set(row['branches']) == set(MODES), 'missing intervention')
            choices = {k: choose(board, m) for k, m in models.items()}
            require(row['choices'] == choices, 'bad pre-event choice')
            for seed, choice in choices.items():
                held[seed] += int(choice == 'joint')
            cluster = defaultdict(list)
            for mode in MODES:
                stream, traces = row['branches'][mode]
                require(stream == events(keys, book, mode), 'wrong event')
                require(set(traces) == {x[0] for x in labels}, 'labels')
                by_arm = defaultdict(list)
                for label, arm, seed in labels:
                    trace = traces[label]
                    active = choices[seed] if arm == 'adaptive' else arm
                    if arm == 'adaptive':
                        require(trace == traces[f'{active}/{seed}'], 'not chosen trajectory')
                    else:
                        require(trace == rollout(board, book, stream, arm, models.get(seed)), 'policy')
                    if active in ('joint', 'reserve', 'structure_hold'):
                        for tick, record in enumerate(trace):
                            floor = HOLD[tick] + 2 * (TICKS - 1 - tick)
                            require(record[-1] >= floor, 'reserved funds spent')
                    stats, missed = judge(board, private, book, stream, trace, arm, mode)
                    require(stats['solved'] + stats['recovered'] == utility(board, trace), 'reward')
                    by_arm[arm].append(stats)
                    if seed:
                        per_seed[label].append(stats)
                    if arm == 'adaptive' and missed and mode in ('both', 'delayed') and mode not in cases:
                        cases[mode] = dict(board=i, label=label, action=active, missed=missed,
                                           reasons=[private[j][0] for j in missed], trace=trace)
                    count += 1
                for arm, rows in by_arm.items():
                    averaged = average(rows)
                    cluster[arm].append(averaged)
                    per_mode[arm, mode].append(averaged)
            for arm, rows in cluster.items():
                per_board[arm].append(average(rows))
            n += 1
    require(n == SIZES['blind'][0] and count == n * len(MODES) * len(labels), 'incomplete run')
    differences = {}
    for a, b in [('adaptive', 'greedy'), ('adaptive', 'joint'), ('reserve', 'greedy'),
                 ('priority', 'greedy'), ('joint', 'priority'), ('joint', 'reserve'),
                 ('joint', 'greedy'), ('adaptive', 'structure_hold'), ('adaptive', 'r9_gate')]:
        differences[f'{a}-{b}'] = {k: paired(per_board[a], per_board[b], k)
                                   for k in ('solved', 'recovered', 'per100', 'cost')}
    gates = {key: diff['recovered'][1] > 0 and diff['solved'][1] > -.05
             for key, diff in differences.items() if key in ('adaptive-greedy', 'adaptive-joint')}
    return dict(boards=n, traces=count, ticks=count * TICKS, held_boards=dict(held), criteria=gates,
                audit='all admissions, budgets, no-repeat checks, policies and proofs passed',
                sha256={p.name: digest(p) for p in (checkpoint, ledger)},
                aggregate={k: summary(v) for k, v in per_board.items()}, paired=differences,
                by_mode={a: {m: summary(per_mode[a, m]) for m in MODES} for a in per_board},
                by_seed={k: summary(v) for k, v in per_seed.items()}, failures=cases)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('out', type=Path)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    report = audit(args.out)
    target = args.out / 'report.json'
    if args.record:
        write(target, report)
    else:
        require(json.loads(target.read_text()) == report, 'report mismatch')
    print('OK:', report['boards'], 'boards;', report['traces'], 'traces;', report['ticks'], 'ticks')
    print('gates:', report['criteria'])
