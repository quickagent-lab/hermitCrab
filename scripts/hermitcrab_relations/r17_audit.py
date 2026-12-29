"""Independent proof/cost accounting from the compressed decision ledger."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from r17_lab import BUDGET, LIMIT, MODES, REASONS, SIZE, TICKS, events, pause
from r17_policy import play
from r17_run import digest, sources, variants, write


def require(test, label):
    if not test:
        raise ValueError(label)


def evaluate(path, book):
    # Independent pointwise interpreter; never calls policy compose/apply/update.
    outputs = []
    for value in range(8):
        for symbol in path:
            value = int(book[symbol][value])
        outputs.append(str(value))
    return ''.join(outputs)


def certify(board, private, book):
    for task, (reason, good) in zip(board['tasks'], private, strict=True):
        prefix = task['prefix']
        require(evaluate(prefix, board['known']) == task['state'], 'prefix')
        valid = [i for i, path in enumerate(task['candidates'])
                 if evaluate(prefix + path, book) == task['goal']]
        require(valid == [good], 'ambiguous answer')
        for i in task['failed']:
            path = prefix + task['candidates'][i]
            require(evaluate(path, board['known']) != task['goal'], 'prior failure')
        expected = good if reason == 'done' else None
        require(task['solved'] == expected, 'completion at pause')
        missing = set(task['candidates'][good]) - board['known'].keys()
        require(len(missing) == {'one': 1, 'two': 2}.get(reason, 0), 'gap count')


def judge(board, private, book, stream, trace, arm, mode):
    tasks = board['tasks']
    known = board['known'].copy()
    skip = [set(t['failed']) for t in tasks]
    done = {i for i, t in enumerate(tasks) if t['solved'] is not None}
    ready_at, finished = {}, {}
    counts = Counter()
    budget = 10000 if arm == 'ceiling' else BUDGET
    balance = budget
    for tick, (event, (accepted, order, decisions, left)) in enumerate(zip(stream, trace, strict=True)):
        balance -= 1 + int(event is not None)
        if event:
            _, key, value = event
            legitimate = book.get(key) == value
            require(accepted == (key if legitimate else None), 'admission')
            if accepted:
                known[accepted] = value
            counts['rejected'] += int(not legitimate)
        else:
            require(accepted is None, 'phantom rule')
        for i, (reason, good) in enumerate(private):
            if reason in ('one', 'two') and set(tasks[i]['candidates'][good]) <= known.keys():
                ready_at.setdefault(i, tick)
        require(len(set(order)) == len(order) and not done.intersection(order), 'repeat')
        for i, probes, won, after in decisions:
            require(i in order and i not in done, 'invalid wake')
            task = tasks[i]
            if arm == 'restart':
                skip[i].clear()
            candidates = task['candidates']
            options = [k for k, path in enumerate(candidates) if k not in skip[i] and set(path) <= known.keys()]
            require(0 < len(probes) <= LIMIT and probes == options[:len(probes)], 'probe order')
            require(evaluate(task['prefix'], known) == task['state'], 'prefix changed')
            balance -= 1 + len(task['prefix']) + len(probes)
            counts['checks'] += len(probes)
            counts['wakes'] += 1
            require(balance == after and after >= 0, 'action balance')
            for k in probes:
                correct = evaluate(task['prefix'] + candidates[k], known) == task['goal']
                require(correct == (won and k == probes[-1]), 'false outcome')
                skip[i].add(k)
            if mode in ('irrelevant', 'lookalike') and event:
                counts['irrelevant_wakes'] += 1
                counts['irrelevant_no_win'] += int(not won)
            if won:
                done.add(i)
                finished[i] = tick
                counts[private[i][0]] += 1
        require(left == balance and balance >= 0, 'tick balance')
    cost = budget - balance
    counts.update(cost=cost, solved=len(finished), per100=100 * len(finished) / cost)
    for i, tick in ready_at.items():
        counts['unlocked'] += 1
        if i in finished:
            require(finished[i] >= tick, 'premature solution')
            counts['recovered'] += 1
            counts['delay_sum'] += finished[i] - tick
        else:
            counts['missed'] += 1
    return counts, sorted(ready_at.keys() - finished.keys())


FIELDS = sorted(set(REASONS) | {'cost', 'solved', 'per100', 'checks', 'wakes', 'unlocked', 'missed',
                                'recovered', 'delay_sum', 'irrelevant_wakes', 'irrelevant_no_win', 'rejected'})


def average(rows):
    return {key: mean(row.get(key, 0) for row in rows) for key in FIELDS}


def summary(rows):
    result = average(rows)
    for key, denom, name in [('delay_sum', 'recovered', 'delay_if_resolved'), ('missed', 'unlocked', 'miss_rate')]:
        result[name] = result[key] / result[denom] if result[denom] else None
    return result


def paired(left, right, field):
    delta = [x[field] - y[field] for x, y in zip(left, right, strict=True)]
    mu = mean(delta)
    width = 1.96 * stdev(delta) / sqrt(len(delta))
    return [mu, mu - width, mu + width]


def audit(out):
    check = out / 'fit.json'
    ledger = out / 'ledger.jsonl.gz'
    fit = json.loads(check.read_text())
    require(fit['sources'] == sources(), 'training inputs changed')
    arms = list(variants(fit))
    n_traces = n_boards = 0
    grouped, by_mode, by_seed = defaultdict(list), defaultdict(list), defaultdict(list)
    failures = []
    with gzip.open(ledger, 'rt') as f:
        for index, line in enumerate(f):
            record = json.loads(line)
            board, private, book, keys = pause('blind', index)
            require(record['index'] == index and board == record['snapshot'], 'snapshot mismatch')
            certify(board, private, book)
            clusters = defaultdict(list)
            for mode in MODES:
                branch = record['branches'][mode]
                stream = events(keys, book, mode)
                require(branch['stream'] == stream, 'event mismatch')
                seeds = defaultdict(list)
                for label, arm, weights in arms:
                    trace = branch['traces'][label]
                    require(play(board, book, stream, arm, weights) == trace, 'policy replay')
                    metrics, missed = judge(board, private, book, stream, trace, arm, mode)
                    if arm == 'frozen' and missed and mode == 'both' and len(failures) < 3:
                        failures.append(dict(board=index, label=label, mode=mode, missed=missed,
                                             reason=[private[j][0] for j in missed], trace=trace))
                    seeds[arm].append(metrics)
                    by_seed[label].append(metrics)
                    n_traces += 1
                for arm, values in seeds.items():
                    row = average(values)
                    clusters[arm].append(row)
                    by_mode[arm, mode].append(row)
            for arm, rows in clusters.items():
                grouped[arm].append(average(rows))
            n_boards += 1
    require(n_boards == SIZE['blind'], 'missing boards')
    report = dict(boards=n_boards, trajectories=n_traces, ticks=n_traces * TICKS,
                  sha256={p.name: digest(p) for p in (check, ledger, Path(__file__))},
                  regressions=0, invalid_admissions=0, overspends=0, failures=failures,
                  aggregate={k: summary(v) for k, v in grouped.items()},
                  by_seed={k: summary(v) for k, v in by_seed.items() if '/' in k},
                  by_mode={k: {m: summary(by_mode[k, m]) for m in MODES} for k in grouped},
                  frozen_minus={k: {f: paired(grouped['frozen'], v, f) for f in ('solved', 'per100')}
                                for k, v in grouped.items() if k != 'frozen'})
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('output', type=Path)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    result = audit(args.output)
    path = args.output / 'report.json'
    if args.record:
        write(path, result)
    else:
        require(json.loads(path.read_text()) == result, 'report mismatch')
    print('OK:', result['boards'], 'boards;', result['trajectories'], 'traces;', result['ticks'], 'ticks')
    print('frozen - structure:', result['frozen_minus']['structure'])
