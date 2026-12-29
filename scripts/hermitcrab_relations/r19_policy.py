"""R19 frozen readouts. Only validated, already-visible transitions enter the adapter."""
import json
import os
import subprocess
from math import isfinite

from r17_lab import BUDGET, LIMIT, TICKS, apply, available, pause, update, validate
from r17_policy import probability
from r17_run import HERE, digest
from r18_policy import HOLD, features, newly_enabled, rollout

ROOT = HERE.parents[1]
PINS = {
    "checkpoints/hcom1_text_r5c_v3_dyngate/hcom1_text_r5c_v3_dyngate.hcom1": "5d1137a0a3e4ed6a6ad1d6ec2fbd7e904b585e364ece326a7e5100c22baca293",
    "checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1": "ee01bfeff07f286f1526faefc6ccb7d6237499ba0d3d110e9025bf64de787443",
    "docs/hermitcrab-relations/r18/fit.json": "5c9fe7f182370cad549d5a84e31705d3e4690a875876440d417f8960258ee8b7"
}
BRAIN, EAR, PARENT = [ROOT / p for p in PINS]
BIN = ROOT / 'hermitcrab_rs/target/release/r19_frozen'
SIZES = {'train': 144, 'dev': 24, 'blind': 128}
WIDTH = {'refit': 0, 'ear': 2, 'no_gap': 8, 'full': 9}
ARMS = ('joint', *WIDTH, 'wrong_goal')
SEEDS = (19001, 19007, 19013)
INDEX_OFFSET = 30000  # disjoint from R18, multiple of all family counts


def board_at(split, index):
    if not 0 <= index < SIZES[split]:
        raise IndexError(index)
    return pause('r18_' + split, INDEX_OFFSET + index)


def check_pins():
    for name, expected in PINS.items():
        if digest(ROOT / name) != expected:
            raise ValueError('unexpected parent: ' + name)


class Frozen:
    def __enter__(self):
        check_pins()
        self.cache = {}
        self.proc = subprocess.Popen([BIN, EAR, BRAIN], text=True, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, env=dict(os.environ, RAYON_NUM_THREADS='1'))
        self.fingerprint = json.loads(self.proc.stdout.readline())
        if self.fingerprint[0] != 3:
            raise ValueError('not v3')
        return self

    def __exit__(self, kind, value, traceback):
        with self.proc as p:
            p.stdin.close()
            final = p.stdout.readline()
        if p.returncode or json.loads(final) != self.fingerprint:
            raise ValueError('frozen stack failed')
        check_pins()

    def read(self, goal, history, rules, missing):
        key = (goal, history, rules, missing)
        if key not in self.cache:
            payload = dict(goal=goal, history=history, rules=rules, missing=missing)
            self.proc.stdin.write(json.dumps(payload) + '\n')
            self.proc.stdin.flush()
            row = json.loads(self.proc.stdout.readline())
            if len(row) != 9 or not all(map(isfinite, row)):
                raise ValueError('bad feature row')
            self.cache[key] = row
        return self.cache[key]


def readout(stack, task, known, initial, wrong=False):
    fresh = newly_enabled(task, known, initial)
    k = next(i for i in available(task, known)[:LIMIT] if i in fresh)
    path = task['candidates'][k]
    gap = next(j for j, p in enumerate(path) if p not in initial)
    args = task['state'], tuple(known[p] for p in path), gap
    goal = task['goal']
    raw = stack.read(goal, *args)
    if wrong:
        raw = raw[:2] + stack.read(goal[1:] + goal[0], *args)[2:]
    return raw


def vector(x, raw, scale, arm):
    width = WIDTH[arm]
    values = [max(-3., min(3., (v - mu) / sd)) * .25
              for v, (mu, sd) in zip(raw[:width], scale[:width], strict=True)]
    return x + values + [0.] * (9 - width)


def order_at(tasks, known, event, op, initial, model, arm, scale, stack):
    scores = []
    head = 'full' if arm == 'wrong_goal' else arm
    for i, task in enumerate(tasks):
        if task['solved'] is not None:
            continue
        x, eligible = features(task, known, event, op, initial)
        if not x[1]:
            continue
        score = probability(model['prior'], x[:11])
        if eligible:
            raw = readout(stack, task, known, initial, arm == 'wrong_goal') if WIDTH[head] else []
            score += probability(model[head], vector(x, raw, scale, head))
        if score >= .18:
            cost = 1 + len(task['prefix']) + min(LIMIT, round(12 * x[2]))
            scores.append((-score / cost, i))
    return [i for _, i in sorted(scores)]


def simulate(board, book, stream, model, arm, scale, stack):
    if arm == 'joint':
        return rollout(board, book, stream, 'joint', model)
    # Keep the R18 archive byte-identical; test this loop against original joint.
    state = json.loads(json.dumps(board))
    known, tasks = state['known'], state['tasks']
    remaining, trace = BUDGET, []
    for tick, event in enumerate(stream):
        op = validate(event, book)
        if op:
            known[op] = event[2]
        remaining -= 1 + int(bool(event))
        floor = 2 * (TICKS - tick - 1) + HOLD[tick]
        order = order_at(tasks, known, event, op, board['known'], model, arm, scale, stack)
        decisions = []
        for i in order:
            task = tasks[i]
            overhead = 1 + len(task['prefix'])
            room = remaining - floor - overhead
            if room <= 0:
                continue
            plan = available(task, known)[:min(room, LIMIT)]
            if not plan or apply(known, task['prefix']) != task['state']:
                raise ValueError('invalid probe')
            won = update(task, plan, known)
            used = plan[:plan.index(task['solved']) + 1] if won else plan
            remaining -= overhead + len(used)
            decisions.append([i, used, won, remaining])
        trace.append([op, order, decisions, remaining])
    return trace
