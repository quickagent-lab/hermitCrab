"""Fit on disjoint training partitions, freeze, and write one paired blind ledger."""
import argparse
import gzip
import json
import platform
from pathlib import Path
from random import Random
from statistics import mean

from r17_lab import LIMIT, MODES, SEEDS, available, events, update, validate
from r17_policy import EPOCHS, fit
from r17_run import ARCHIVE, HERE, digest, write
from r18_policy import (ARMS, BASES, HOLD, SIZES, SPLITS, board_at, choose, dot,
                        features, newly_enabled, opportunity, rollout)

PRIOR = ARCHIVE / 'fit.json'
PIN = '7a13088673e88089a934d571fb6e7b7f0af4b60fbd71181664736262225c8dfa'
GATE_EPOCHS = 36
NEW_SEEDS = tuple(i + 1000 for i in SEEDS)


def hashes():
    files = [PRIOR, ARCHIVE.parent / 'r18' / 'PROTOCOL.md']
    for stem in ('r17_lab', 'r17_policy', 'r17_run', 'r17_audit', 'r18_policy', 'r18_run',
                 'r18_audit', 'test_r18'):
        files.append(HERE / (stem + '.py'))
    return {str(p.relative_to(HERE.parents[1])): digest(p) for p in files}


def priors():
    if digest(PRIOR) != PIN:
        raise ValueError('R17 checkpoint changed')
    models = json.loads(PRIOR.read_text())['models']
    return {str(seed + 1000): models[f'frozen/{seed}']['weights'] for seed in SEEDS}


def bonus_rows(split):
    rng = Random('r18/explore/' + split)
    rows = []
    for i in range(SIZES[split][0]):
        board, _, book, keys = board_at(split, i)
        for mode in MODES:
            state = json.loads(json.dumps(board))
            known = state['known']
            for event in events(keys, book, mode):
                op = validate(event, book)
                if op:
                    known[op] = event[2]
                for t in state['tasks']:
                    if t['solved'] is not None:
                        continue
                    plan = available(t, known)[:LIMIT]
                    if not plan:
                        continue
                    probe = dict(t, local=t['local'][:], failed=t['failed'][:])
                    won = update(probe, plan, known)
                    if len(known) > len(board['known']):
                        x, eligible = features(t, known, event, op, board['known'])
                        if eligible:
                            new = newly_enabled(t, known, board['known'])
                            rows.append((x, int(won and probe['solved'] in new)))
                    if rng.random() < .45:
                        t.update(probe)
    return rows


def utility(board, trace):
    value = 0
    for _, _, decisions, _ in trace:
        for i, tested, won, _ in decisions:
            if won:
                path = board['tasks'][i]['candidates'][tested[-1]]
                value += 1 + int(any(k not in board['known'] for k in path))
    return value


def gate_rows(split, model):
    rows = []
    for i in range(SIZES[split][1]):
        board, _, book, keys = board_at(split, i, gate=True)
        gains = []
        for mode in MODES:
            stream = events(keys, book, mode)
            fixed = rollout(board, book, stream, 'joint', model)
            free = rollout(board, book, stream, 'priority', model)
            gains.append(utility(board, fixed) - utility(board, free))
        rows.append((opportunity(board), mean(gains)))
    return rows


def gate_fit(rows, dev, seed):
    rng = Random(seed)
    weights = [0.] * len(rows[0][0])
    loss = []
    for epoch in range(GATE_EPOCHS):
        rng.shuffle(rows)
        for x, y in rows:
            err = y - dot(weights, x)
            for j, feature in enumerate(x):
                weights[j] += .06 / (1 + epoch / 6) * (err * feature - .001 * weights[j])
        loss.append(mean((dot(weights, x) - y) ** 2 for x, y in dev))
    return weights, loss


def train(out):
    out.mkdir(exist_ok=True, parents=True)
    data = dict(hashes=hashes(), python=platform.python_version(), sizes=SIZES, families=SPLITS,
                hold=HOLD, seeds=NEW_SEEDS, epochs=[EPOCHS, GATE_EPOCHS], models={})
    frozen = priors()
    train_rows, dev_rows = bonus_rows('train'), bonus_rows('dev')
    data['bonus_rows_positive'] = [[len(rows), sum(y for _, y in rows)] for rows in (train_rows, dev_rows)]
    print('rows/positives', data['bonus_rows_positive'], flush=True)
    for seed in NEW_SEEDS:
        bonus = fit(train_rows, dev_rows, seed, False)
        model = dict(prior=frozen[str(seed)], bonus=bonus['weights'], dev_logloss=bonus['dev_logloss'])
        rows = gate_rows('train', model)
        dev = gate_rows('dev', model)
        model['gate'], model['dev_mse'] = gate_fit(rows, dev, seed)
        model['gate_train_mean'] = mean(y for _, y in rows)
        data['models'][str(seed)] = model
        print(seed, 'dev NLL, MSE:', model['dev_logloss'][-1], model['dev_mse'][-1], flush=True)
    write(out / 'fit.json', data)


def replay(out):
    fit_data = json.loads((out / 'fit.json').read_text())
    if hashes() != fit_data['hashes']:
        raise ValueError('sources changed')
    with gzip.GzipFile(filename=str(out / 'ledger.jsonl.gz'), mode='xb', mtime=0) as f:
        for i in range(SIZES['blind'][0]):
            board, _, book, keys = board_at('blind', i)
            branches = {}
            choices = {seed: choose(board, m) for seed, m in fit_data['models'].items()}
            for mode in MODES:
                stream = events(keys, book, mode)
                traces = {arm: rollout(board, book, stream, arm) for arm in BASES}
                for seed, model in fit_data['models'].items():
                    for arm in ARMS[:-1]:
                        traces[f'{arm}/{seed}'] = rollout(board, book, stream, arm, model)
                    # Choice is fixed before the event fork. Reuse that arm's exact ledger.
                    traces[f'adaptive/{seed}'] = traces[f'{choices[seed]}/{seed}']
                branches[mode] = [stream, traces]
            record = dict(index=i, snapshot=board, choices=choices, branches=branches)
            f.write((json.dumps(record, separators=(',', ':')) + '\n').encode())
    print('blind ledger:', digest(out / 'ledger.jsonl.gz'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    train(args.out)
    replay(args.out)
