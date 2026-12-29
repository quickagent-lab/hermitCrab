"""Visible-state ranking and fixed-last-epoch training. No evaluator imports."""
import json
from math import exp, log
from random import Random

from r17_lab import (BUDGET, LIMIT, MODES, SIZE, TICKS, apply, available, events, pause,
                     update, validate, view)

BASE = ('never', 'all', 'restart', 'periodic', 'literal', 'r9_gate', 'r10_probe', 'structure', 'ceiling')
LEARNT = ('frozen', 'masked', 'misbound', 'decay')
EPOCHS = 10


def probability(w, x):
    dot = sum(a * b for a, b in zip(w, x, strict=True))
    return 1 / (1 + exp(-dot))


def examples(split):
    # Explore random legal trajectories. Label by actually executing a bounded probe
    # on a separate copy, never by consulting the generating answer or hidden reason.
    rows = []
    rng = Random('explore/' + split)
    for index in range(SIZE[split]):
        board, _, reference, keys = pause(split, index)
        for mode in rng.sample(MODES, 3):
            state = json.loads(json.dumps(board))
            known = state['known']
            for event in events(keys, reference, mode):
                op = validate(event, reference)
                if op:
                    known[op] = event[2]
                for task in state['tasks']:
                    if task['solved'] is not None:
                        continue
                    plan = available(task, known)[:LIMIT]
                    if not plan:
                        continue
                    x = view(task, known, event, op, task['local'])
                    probe = dict(task, failed=task['failed'][:], local=task['local'][:])
                    rows.append((x, int(update(probe, plan, known))))
                    if rng.random() < .45:
                        task.update(probe)
    return rows


def fit(rows, dev, seed, mask):
    rng = Random(seed)
    weights = [rng.uniform(-.01, .01) for _ in rows[0][0]]
    if mask:
        weights[-2:] = [0., 0.]
    order = list(range(len(rows)))
    curve = []
    for epoch in range(EPOCHS):
        rng.shuffle(order)
        lr = .05 / (1 + epoch)
        for i in order:
            x, y = rows[i]
            err = y - probability(weights, x)
            for k in range(len(weights) - 2 * mask):
                weights[k] += lr * (err * x[k] - .0001 * weights[k])
        curve.append(-sum(log(max(1e-12, probability(weights, x) if y else
                                  1 - probability(weights, x))) for x, y in dev) / len(dev))
    return {'weights': weights, 'dev_logloss': curve}


def rank(arm, tasks, known, tick, event, op, weights, age):
    scores = []
    for i, task in enumerate(tasks):
        if task['solved'] is not None:
            continue
        local = task['local']
        if arm == 'misbound':
            local = tasks[(i + 1) % len(tasks)]['local']
        elif arm == 'decay':
            local = [z * .7 ** age[i] for z in local]
        x = view(task, known, event, op, local)
        if not x[1] and arm != 'restart':
            continue
        # R9/R10 are explicit mechanism controls, not ports of their algebra weights.
        if arm == 'never' or (arm == 'periodic' and tick % 2 == 0):
            continue
        if arm == 'literal' and not (op and x[8]):
            continue
        if arm == 'r9_gate' and not x[3]:
            continue
        if arm == 'r10_probe' and not (x[3] or (tick % 2 and task['failed'])):
            continue
        if arm in LEARNT:
            confidence = probability(weights, x)
            if confidence < .18:
                continue  # defer low-yield probes; confidence calibrated only by training
            score = confidence / (1 + len(task['prefix']) + min(LIMIT, round(12 * x[2])))
        elif arm == 'structure':
            if not x[3] and tick % 2 == 0:
                continue
            # Strong cheap control: prioritize immediately unlocked probes and short prefixes.
            score = (1 + x[4] + x[3]) / (1 + len(task['prefix']) + min(LIMIT, round(12 * x[2])))
        else:
            score = 0
        scores.append((-score, i))
    return [i for _, i in sorted(scores)]


def play(board, reference, stream, arm, weights=None):
    state = json.loads(json.dumps(board))
    tasks, known = state['tasks'], state['known']
    age = [0] * len(tasks)
    remaining = BUDGET if arm != 'ceiling' else 10000
    logbook = []
    for tick, event in enumerate(stream):
        op = validate(event, reference)
        if op:
            known[op] = event[2]
        remaining -= 1 + int(bool(event))
        reserve = 2 * (TICKS - 1 - tick)
        order = rank(arm, tasks, known, tick, event, op, weights, age)
        actions = []
        for i in order:
            task = tasks[i]
            overhead = 1 + len(task['prefix'])
            room = remaining - reserve - overhead
            if room < 1:
                continue
            restart = arm == 'restart'
            plan = available(task, known, restart)[:min(LIMIT, room)]
            if not plan:
                continue
            if restart:
                task['failed'] = []
                task['local'] = [0, 1.]
            # Prefix revalidation is charged on every visit, even with cached evidence.
            if apply(known, task['prefix']) != task['state']:
                raise ValueError('invalid prefix')
            won = update(task, plan, known)
            used = plan[:plan.index(task['solved']) + 1] if won else plan
            remaining -= overhead + len(used)
            actions.append([i, used, won, remaining])
            age[i] = -1
        age = [a + 1 for a in age]
        logbook.append([op, order, actions, remaining])
    return logbook
