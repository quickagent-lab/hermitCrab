"""Matched R20 challenges. Only individual visible maps are encoded."""
import json
import os
from random import Random
import subprocess

import numpy as np

from r17_lab import IDENTITY, compose
from r17_run import HERE, digest
from r19_policy import BRAIN, EAR, ROOT, PINS

BIN = ROOT / 'hermitcrab_rs/target/release/r20_probe'
ARMS = ('A', 'B', 'C', 'B_step')
SEEDS = {'train': 20001, 'dev': 20007, 'blind': 20013}
SIZES = {'train': 512, 'dev': 12, 'blind': 96}


def shuffle(rng):
    return ''.join(rng.sample(IDENTITY, 8))


def training():
    rng = Random(SEEDS['train'])
    values = {}
    while len(values) < SIZES['train']:
        values[shuffle(rng)] = None
    return list(values)


def new_board(rng):
    while True:
        h, a, b = (shuffle(rng) for _ in range(3))
        ab = compose(compose(h, a), b)
        ba = compose(compose(h, b), a)
        # If AB then X equals BA then Y, Y is X after this change of coordinates.
        shift = compose(''.join(str(ba.index(i)) for i in IDENTITY), ab)
        square = compose(shift, shift)
        if square != IDENTITY and compose(square, square) == IDENTITY:
            break
    keys = []
    while len(keys) < 8:
        x = shuffle(rng)
        if x not in keys:
            for _ in range(4):
                keys.append(x)
                x = compose(shift, x)
    rng.shuffle(keys)
    goals = [compose(ab, x) for x in keys]
    rng.shuffle(goals)
    return dict(history=h, a=a, b=b, keys=keys, goals=goals)


def maps(board):
    return [board['history'], board['a'], board['b'], *board['keys'], *board['goals']]


def boards(split, excluded):
    if split not in ('dev', 'blind'):
        raise ValueError(split)
    rng = Random(SEEDS[split])
    selected = []
    while len(selected) < SIZES[split]:
        board = new_board(rng)
        values = maps(board)
        if len(set(values)) == 19 and excluded.isdisjoint(values):
            selected.append(board)
    return selected


def describe(x):
    return '，'.join(f'{i}变为{v}' for i, v in enumerate(x))


def onehot(values):
    return np.eye(8)[[[int(v) for v in x] for x in values]].reshape(-1, 64)


def design(x):
    return np.column_stack((x, np.ones(len(x))))


def ridge(x, y):
    x = design(x)
    penalty = np.eye(x.shape[1]) * .1
    penalty[-1, -1] = 0
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def project(x, w):
    v = design(x) @ w
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def check_inputs():
    for path in (EAR, BRAIN):
        if digest(path) != PINS[str(path.relative_to(ROOT))]:
            raise ValueError('checkpoint mismatch')


class Native:
    def __enter__(self):
        check_inputs()
        self.p = subprocess.Popen([BIN, EAR, BRAIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, env=dict(os.environ, RAYON_NUM_THREADS='6'))
        self.fingerprint = json.loads(self.p.stdout.readline())
        if self.fingerprint[0] != 3:
            raise ValueError('version')
        return self

    def __exit__(self, kind, value, traceback):
        with self.p as p:
            p.stdin.close()
            final = p.stdout.readline()
        if p.returncode or json.loads(final) != self.fingerprint:
            raise ValueError('native inference or frozen check failed')
        check_inputs()

    def call(self, **request):
        self.p.stdin.write(json.dumps(request, ensure_ascii=False, allow_nan=False) + '\n')
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def encode(self, items):
        out = []
        for start in range(0, len(items), 64):
            out.extend(self.call(encode=items[start:start+64]))
        return np.asarray(out)


def fit(native):
    values = training()
    x = onehot(values)
    a, b, q = [native.encode([(query, render(v)) for v in values])
               for query, render in [(False, str), (False, describe), (True, describe)]]
    wk, wq = ridge(x, b), ridge(x, q)
    c = project(x, wk)
    return dict(key=wk, query=wq, A=ridge(a, x), B=ridge(b, x), C=ridge(c, x))


def evaluate(native, board, weights):
    values = maps(board)
    x = onehot(values)
    a, b = [native.encode([(i >= 11, fmt(v)) for i, v in enumerate(values)]) for fmt in (str, describe)]
    c = np.vstack((project(x[:11], weights['key']), project(x[11:], weights['query'])))
    tagged = native.encode([(False, step + describe(board[k])) for k, step in
                            [('a','第一步'), ('b','第二步'), ('b','第一步'), ('a','第二步')]])
    outputs = {}
    for name, vectors in zip(ARMS, (a, b, c, b), strict=True):
        steps = tagged.reshape(2, 2, 128) if name == 'B_step' else vectors[[[1, 2], [2, 1]]]
        scores = native.call(probe=dict(history=vectors[0].tolist(), steps=steps.tolist(),
                                        keys=vectors[3:11].tolist(), goals=vectors[11:].tolist()))
        decoded = (design(vectors[3:11]) @ weights[name[0]]).reshape(8, 8, 8).argmax(axis=2)
        outputs[name] = dict(scores=scores, decoded=decoded.tolist())
    return outputs
