"""Independent pointwise ground truth, frozen replay, and board-paired analysis."""
import argparse
import gzip
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from r17_run import digest, write
from r20_audit import EPS, interval, rank, require
from r20_lab import Native
from r21_lab import (ARMS, SEEDS, SIZES, WEIGHTS, Scorer, boards, evaluate,
                     prior_maps, sources, values)


def certify(board):
    ops = values(board)
    require(len(set(ops)) == 44 and all(''.join(sorted(v)) == '01234567' for v in ops), 'maps')
    programs = {'L0': 'X', 'L1': 'hX', 'Hswap': 'sX', 'L2': 'haX',
                'L3': 'habX', 'L4': 'hbaX', 'L5': 'hXab'}
    table = dict(h=board['history'], s=board['other'], a=board['a'], b=board['b'])
    answers = {}
    for level, program in programs.items():
        outputs = []
        for key in board['keys']:
            images = []
            for start in range(8):
                v = start
                for op in program:
                    v = int((key if op == 'X' else table[op])[v])
                images.append(str(v))
            outputs.append(''.join(images))
        goals = board['goals'][level]
        require(len(set(outputs)) == 8 and sorted(outputs) == sorted(goals), 'unbalanced or wrong goals')
        answers[level] = [outputs.index(v) for v in goals]
    for p, q in [('L1','Hswap'), ('L3','L4')]:
        require(board['goals'][p] == board['goals'][q], 'target mismatch')
        require(all(x != y for x, y in zip(answers[p], answers[q], strict=True)), 'same answer')
    return answers


def summarize_rows(rows):
    return {k: mean(r[k] for r in rows) for k in rows[0]}


def measure(rows, targets):
    stats = []
    for r, t in zip(rows, targets, strict=True):
        raw, bare, gap, evid, decisions = zip(*r['scores'], strict=True)
        require(len(raw) == 8 and all(map(isfinite, raw + bare + gap + evid)), 'scores')
        top, rr = rank(gap, t)
        control = rank(bare, t)[0]
        wrong = [i for i in range(8) if i != t]
        extras = {}
        for side in ('left', 'right'):
            extras[side + '_active'] = int(any(v > 0 for layer in r[side] for v in layer))
        stats.append(dict(raw=rank(raw, t)[0], bare=control, top1=top, mrr=rr, gain=top-control,
                          changed=int(r['context_delta'] > EPS), evidence_top=rank(evid, t)[0],
                          true_on=int(evid[t] > 0), false_on=mean(int(evid[i] > 0) for i in wrong),
                          block_true=int(decisions[t] == 'BLOCK_CONFLICT'),
                          block_wrong=mean(int(decisions[i] == 'BLOCK_CONFLICT') for i in wrong), **extras))
    return summarize_rows(stats)


def both(levels, answers, a, b):
    flags = []
    for i, (x, y) in enumerate(zip(answers[a], answers[b], strict=True)):
        first, second = [levels[k][i]['scores'] for k in (a, b)]
        require([v[:2] for v in first] == [v[:2] for v in second], 'unpaired bare results')
        flags.append(int(first[x][2] - first[y][2] > EPS and second[y][2] - second[x][2] > EPS))
    return mean(flags)


def one_board(record, answers, keys):
    levels = record['levels']
    result = {level: measure(rows, answers[level]) for level, rows in levels.items()}
    symbols = [int(x == int(y)) for decoded, key in zip(record['decoded'], keys, strict=True)
               for x, y in zip(decoded, key, strict=True)]
    result['controls'] = dict(symbol=mean(symbols), order=both(levels, answers, 'L3', 'L4'),
                              self_match=mean(rank(row, i)[0] for i, row in enumerate(record['self_scores'])))
    if 'L1' in levels:
        result['controls']['history'] = both(levels, answers, 'L1', 'Hswap')
    return result


def aggregate(rows):
    result = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        result[k] = summarize_rows(vals)
        if k != 'controls':
            for field in ('raw', 'top1', 'gain'):
                result[k][field + '_ci'] = interval([r[field] for r in vals])
    return result


def gate(c):
    for i in range(6):
        level = c[f'L{i}']
        if level['top1_ci'][1] <= .125 or (i and level['gain_ci'][1] <= 0):
            return f'L{i}'
    return None


def audit(out):
    manifest = json.loads((out / 'manifest.json').read_text())
    require(manifest['hashes'] == sources(), 'sources changed')
    require(manifest['seeds'] == SEEDS and manifest['sizes'] == SIZES, 'split mismatch')
    excluded = prior_maps()
    report = dict(manifest=digest(out / 'manifest.json'))
    with np.load(WEIGHTS, allow_pickle=False) as frozen, Native() as native, Scorer() as scorer:
        require(manifest['fingerprint'] == native.fingerprint, 'weight mismatch')
        weights = dict(frozen)
        for split in SIZES:
            batch = boards(split, excluded)
            samples = {k: [] for k in ARMS}
            current = set()
            path = out / (split + '.jsonl.gz')
            queries = 0
            with gzip.open(path, 'rt') as f:
                for i, (line, board) in enumerate(zip(f, batch, strict=True)):
                    row = json.loads(line)
                    require(row['i'] == i and row['board'] == board, 'challenge mismatch')
                    require(excluded.isdisjoint(values(board)), 'split overlap')
                    current.update(values(board))
                    answers = certify(board)
                    require(row['arms'] == evaluate(board, native, scorer, weights), 'native replay mismatch')
                    for arm in ARMS:
                        rec = row['arms'][arm]
                        queries += sum(map(len, rec['levels'].values()))
                        samples[arm].append(one_board(rec, answers, board['keys']))
            excluded.update(current)
            require(queries == len(batch) * 25 * 8, 'incomplete')
            groups = {k: aggregate(v) for k, v in samples.items()}
            report[split] = dict(ledger=digest(path), boards=len(batch), distinct=len(current),
                                 queries=queries, candidate_checks=queries*8, arms=groups,
                                 first_unconfirmed_C=gate(groups['C']))
    return report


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
        require(json.loads(target.read_text()) == result, 'report mismatch')
    print('OK', result['blind']['queries'], result['blind']['first_unconfirmed_C'])
