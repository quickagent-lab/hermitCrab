"""R18: fixed-cost reservation and visible-only resumption decisions."""
import json
from statistics import mean

from r17_lab import (BUDGET, FAMILIES, LIMIT, TICKS, apply, available, pause,
                     update, validate, view)
from r17_policy import play, probability, rank

SPLITS = {
    'r18_train': [(5, 1, 1, 1), (4, 2, 1, 1), (3, 3, 2)],
    'r18_dev': [(2, 2, 2, 2), (3, 2, 1, 1, 1)],
    'r18_blind': [(4, 1, 1, 1, 1), (2, 2, 2, 1, 1), (3, 1, 1, 1, 1, 1), (2, 2, 1, 1, 1, 1)],
}
# Use the existing generator's split extension point. Never replace an R17 family.
for name, families in SPLITS.items():
    if name in FAMILIES and FAMILIES[name] != families:
        raise ValueError('split conflict')
    FAMILIES[name] = families

SIZES = {'train': (144, 96), 'dev': (24, 16), 'blind': (128, 0)}
ARMS = ('greedy', 'reserve', 'priority', 'joint', 'adaptive')
BASES = ('structure', 'structure_hold', 'r9_gate', 'ceiling')
HOLD = (15, 10, 5, 0)


def board_at(split, index, gate=False):
    size, extra = SIZES[split]
    if not 0 <= index < (extra if gate else size):
        raise IndexError(index)
    return pause('r18_' + split, index + (size if gate else 0))


def opportunity(board):
    """Before seeing any message, summarize present yields and unresolved dependencies."""
    known = board['known']
    rows = [view(t, known, None, None, t['local']) for t in board['tasks'] if t['solved'] is None]
    return [1.] + [mean(row[j] for row in rows) for j in (1, 2, 5, 6, 7, 9, 10)]


def dot(w, x):
    return sum(a * b for a, b in zip(w, x, strict=True))


def newly_enabled(t, known, initial):
    return [k for k in available(t, known) if any(p not in initial for p in t['candidates'][k])]


def features(t, known, event, accepted, initial):
    ready = available(t, known)
    added = newly_enabled(t, known, initial)
    flags = [float(k in added) for k in ready[:LIMIT]]
    flags += [0.] * (LIMIT - len(flags))
    x = view(t, known, event, accepted, t['local'])
    return x + [len(added) / 8, *flags], bool(sum(flags))


def prioritize(tasks, known, event, op, initial, model):
    scores = []
    for i, task in enumerate(tasks):
        if task['solved'] is not None:
            continue
        x, can_gain = features(task, known, event, op, initial)
        if not x[1]:
            continue
        score = probability(model['prior'], x[:11])
        if can_gain:
            score += probability(model['bonus'], x)
        if score >= .18:
            cost = 1 + len(task['prefix']) + min(LIMIT, round(12 * x[2]))
            scores.append((-score / cost, i))
    return [i for _, i in sorted(scores)]


def choose(board, model):
    return 'joint' if dot(model['gate'], opportunity(board)) > 0 else 'priority'


def rollout(board, book, stream, arm, model=None):
    if arm in ('structure', 'r9_gate', 'ceiling'):
        return play(board, book, stream, arm)
    if arm == 'greedy':
        return play(board, book, stream, 'frozen', model['prior'])
    if arm == 'adaptive':
        arm = choose(board, model)
    if arm not in ('reserve', 'priority', 'joint', 'structure_hold'):
        raise ValueError(arm)
    state = json.loads(json.dumps(board))
    known, tasks = state['known'], state['tasks']
    remaining = BUDGET
    trace = []
    for tick, event in enumerate(stream):
        op = validate(event, book)
        if op:
            known[op] = event[2]
        remaining -= 1 + int(bool(event))
        floor = 2 * (TICKS - tick - 1) + (0 if arm == 'priority' else HOLD[tick])
        if arm in ('reserve', 'structure_hold'):
            kind = 'frozen' if arm == 'reserve' else 'structure'
            w = model['prior'] if model else None
            order = rank(kind, tasks, known, tick, event, op, w, None)
        else:
            order = prioritize(tasks, known, event, op, board['known'], model)
        decisions = []
        for i in order:
            task = tasks[i]
            overhead = 1 + len(task['prefix'])
            room = remaining - floor - overhead
            if room <= 0:
                continue
            plan = available(task, known)[:min(room, LIMIT)]
            if not plan or apply(known, task['prefix']) != task['state']:
                raise ValueError('empty probe or invalid prefix')
            won = update(task, plan, known)
            used = plan[:plan.index(task['solved']) + 1] if won else plan
            remaining -= overhead + len(used)
            decisions.append([i, used, won, remaining])
        trace.append([op, order, decisions, remaining])
    return trace
