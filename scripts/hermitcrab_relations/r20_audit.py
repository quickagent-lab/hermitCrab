"""Independent pointwise certificates, native replays and paired board statistics."""
import argparse
import gzip
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from r17_run import digest, write
from r20_lab import ARMS, Native, SEEDS, SIZES, boards, evaluate, maps, training
from r20_run import hashes

EPS = 1e-6


def require(ok, message):
    if not ok:
        raise ValueError(message)


def correct(board):
    """Do not use generator composition, shift or orbit code to find answers."""
    require(len(set(maps(board))) == 19, 'duplicate')
    require(all(''.join(sorted(x)) == '01234567' for x in maps(board)), 'not a permutation')
    answers = []
    for a, b in [('a', 'b'), ('b', 'a')]:
        table = []
        for key in board['keys']:
            images = []
            for i in range(8):
                for op in (board['history'], board[a], board[b], key):
                    i = int(op[i])
                images.append(str(i))
            table.append(''.join(images))
        require(sorted(table) == sorted(board['goals']), 'unbalanced bank')
        answers.append([table.index(x) for x in board['goals']])
    pairs = list(zip(*answers, strict=True))
    require(all(a != b for a, b in pairs), 'order does not matter')
    return pairs


def rank(scores, answer):
    best = scores[answer]
    higher = sum(x > best + EPS for x in scores)
    tied = sum(abs(x - best) <= EPS for x in scores)
    return (0. if higher else 1. / tied,
            mean(1. / (higher + j + 1) for j in range(tied)))


def measure(record, answers, keys):
    hits, reciprocal, pair, deltas = [], [], [], []
    signal, blocks = [[], []], [[], []]
    for (rows, drift), targets in zip(record['scores'], answers, strict=True):
        require(len(rows) == 2 and isfinite(drift), 'invalid order pair')
        deltas.append(drift)
        margins = []
        for k, target in enumerate(targets):
            require(len(rows[k]) == 8, 'candidate count')
            dots = []
            for j, (score, evidence, decision) in enumerate(rows[k]):
                require(isfinite(score) and 0 <= evidence < 2, 'invalid reading')
                signal[j == target].append(int(evidence > 0))
                blocks[j == target].append(int(decision == 'BLOCK_CONFLICT'))
                dots.append(score)
            acc, rr = rank(dots, target)
            hits.append(acc)
            reciprocal.append(rr)
            margins.append(dots[target] - dots[targets[1-k]])
        pair.append(int(min(margins) > EPS))
    decoded = [[int(int(c) == v) for c, v in zip(x, y, strict=True)]
               for x, y in zip(keys, record['decoded'], strict=True)]
    return dict(top1=mean(hits), mrr=mean(reciprocal), order=mean(pair), max_delta=max(deltas),
                shifted=mean(int(x > EPS) for x in deltas), positive=mean(signal[1]),
                negative=mean(signal[0]), block_wrong=mean(blocks[0]), block_right=mean(blocks[1]),
                symbol=mean(mean(row) for row in decoded), exact=mean(int(all(row)) for row in decoded))


def interval(values, z=1.96):
    m = mean(values)
    r = z * stdev(values) / sqrt(len(values))
    return [m, m - r, m + r]


def summarize(rows):
    summary = {}
    for arm in ARMS:
        vals = [row[arm] for row in rows]
        summary[arm] = {k: mean(x[k] for x in vals) for k in vals[0]}
        summary[arm]['max_delta'] = max(x['max_delta'] for x in vals)
        summary[arm]['top1_ci'] = interval([x['top1'] for x in vals])
    contrasts = {}
    for arm in ('B', 'C'):
        delta = interval([row[arm]['top1'] - row['A']['top1'] for row in rows], 2.242)
        contrasts[arm] = dict(delta=delta, passed=delta[1] > 0 and summary[arm]['top1_ci'][1] > .125)
    return dict(boards=len(rows), queries=len(rows)*16, pairs=len(rows)*8,
                candidate_checks=len(rows)*128, arms=summary, vs_A=contrasts)


def audit(out):
    info = json.loads((out / 'fit.json').read_text())
    require(info['hashes'] == hashes() and info['weights'] == digest(out / 'weights.npz'), 'input hashes')
    require(info['seeds'] == SEEDS and info['sizes'] == SIZES, 'split drift')
    result = dict(fit=digest(out / 'fit.json'))
    excluded = set(training())
    with np.load(out / 'weights.npz', allow_pickle=False) as stored, Native() as native:
        require(info['fingerprint'] == native.fingerprint, 'checkpoint fingerprint')
        weights = dict(stored)
        for split in ('dev', 'blind'):
            batch = boards(split, excluded)
            all_values, rows = set(), []
            path = out / (split + '.jsonl.gz')
            with gzip.open(path, 'rt') as f:
                for i, (line, board) in enumerate(zip(f, batch, strict=True)):
                    row = json.loads(line)
                    require(row['i'] == i and row['board'] == board, 'wrong challenge')
                    require(excluded.isdisjoint(maps(board)), 'overlap')
                    all_values.update(maps(board))
                    answers = correct(board)
                    arms = row['arms']
                    require(arms == evaluate(native, board, weights), 'native or probe replay')
                    rows.append({a: measure(arms[a], answers, board['keys']) for a in ARMS})
            excluded.update(all_values)
            result[split] = dict(summarize(rows), ledger=digest(path), unique_maps=len(all_values))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('out', type=Path)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    result = audit(args.out)
    target = args.out / 'report.json'
    if args.record:
        write(target, result)
    else:
        require(json.loads(target.read_text()) == result, 'report drift')
    print('OK', result['blind']['queries'], 'queries per arm', result['blind']['vs_A'])
