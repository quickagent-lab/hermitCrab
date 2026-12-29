"""Matched ladders and read-only encoders. No answer indices enter the scorer."""
import gzip
import json
import os
from random import Random
import subprocess

import numpy as np

from r17_lab import IDENTITY, compose
from r17_run import ARCHIVE, HERE, digest
from r20_lab import (BRAIN, ROOT, describe, design, maps, new_board, onehot,
                     project, training)
from r20_run import hashes as parent_hashes

BIN = ROOT / 'hermitcrab_rs/target/release/r21_ladder'
PARENT = ARCHIVE.parent / 'r20'
WEIGHTS = PARENT / 'weights.npz'
PINS = {
    "fit.json": "d021fe592c2eef7c021a9ecde1e7c0e3c4ad719b0ca874cf0a0b0f6cc7ff6b54",
    "dev.jsonl.gz": "b4cd70c140357ea473645075bfd49dd7643390197c16917ae51c35490325baf8",
    "blind.jsonl.gz": "323b274bf7390c4223ed07e557a944dd9d96f81f43e036fd1766fb50707df413"
}
SEEDS = {'dev': 21007, 'blind': 21013}
SIZES = {'dev': 8, 'blind': 64}
ARMS = ('A', 'B', 'C', 'B_step')
# Known history, visible rules, and slot where the candidate is later inserted.
LEVELS = {'L0': (None, '', 0), 'L1': ('history', '', 0), 'Hswap': ('other', '', 0),
          'L2': ('history', 'a', 1), 'L3': ('history', 'ab', 2),
          'L4': ('history', 'ba', 2), 'L5': ('history', 'ab', 0)}


def sources():
    for name, expected in PINS.items():
        if digest(PARENT / name) != expected:
            raise ValueError(name)
    info = json.loads((PARENT / 'fit.json').read_text())
    if info['hashes'] != parent_hashes() or info['weights'] != digest(WEIGHTS):
        raise ValueError('R20 changed')
    files = [HERE / name for name in ('r21_lab.py', 'r21_run.py', 'r21_audit.py', 'test_r21.py')]
    files += [ROOT / 'hermitcrab_rs/src/bin/r21_ladder.rs', ARCHIVE.parent / 'r21/PROTOCOL.md', WEIGHTS]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def prior_maps():
    used = set(training())
    for split in SEEDS:
        with gzip.open(PARENT / (split + '.jsonl.gz'), 'rt') as f:
            for line in f:
                used.update(maps(json.loads(line)['board']))
    return used


def chain(*ops):
    value = IDENTITY
    for op in ops:
        value = compose(value, op)
    return value


def ladder(rng):
    raw = new_board(rng)
    h, a, b = raw['history'], raw['a'], raw['b']
    ab = chain(h, a, b)
    inverse = ''.join(str(ab.index(i)) for i in IDENTITY)
    # The same change of coordinates as AB <-> BA, applied to history alone.
    alt = chain(h, inverse, h, b, a)
    keys = raw['keys']
    targets = {'L0': keys[:], 'L1': [chain(h, x) for x in keys],
               'L2': [chain(h, a, x) for x in keys], 'L3': raw['goals'],
               'L5': [chain(h, x, a, b) for x in keys]}
    for goals in targets.values():
        rng.shuffle(goals)
    targets['L4'] = targets['L3']
    targets['Hswap'] = targets['L1']
    return dict(history=h, other=alt, a=a, b=b, keys=keys, goals=targets)


def values(board):
    return [board[k] for k in ('history','other','a','b')] + board['keys'] + [
        x for level in ('L1','L2','L3','L5') for x in board['goals'][level]]


def boards(split, excluded):
    rng = Random(SEEDS[split])
    batch = []
    for _ in range(100000):
        board = ladder(rng)
        ops = values(board)
        if len(set(ops)) == 44 and excluded.isdisjoint(ops):
            batch.append(board)
            if len(batch) == SIZES[split]:
                return batch
    raise ValueError('split exhausted')


class Scorer:
    def __enter__(self):
        self.proc = subprocess.Popen([BIN, BRAIN], text=True, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, env=dict(os.environ, RAYON_NUM_THREADS='6'))
        self.pin = self.proc.stdout.readline().strip()
        if self.pin != '1693994780901826689':
            raise ValueError('unexpected v3 fingerprint')
        return self

    def __exit__(self, kind, value, traceback):
        with self.proc as p:
            p.stdin.close()
            final = p.stdout.readline().strip()
        if p.returncode or self.pin != final:
            raise ValueError('scorer frozen check failed')

    def read(self, history, rules, insert, keys, goals):
        payload = dict(history=history, rules=rules, insert=insert, keys=keys, goals=goals)
        self.proc.stdin.write(json.dumps(payload, allow_nan=False) + '\n')
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())


def evaluate(board, native, scorer, weights):
    ops = values(board)
    # Goal and evidence encoders are asymmetric, including at L0.
    pairs = [(False, x) for x in ops[:12]] + [(True, x) for x in ops[4:]]
    raw = native.encode(pairs)
    text = native.encode([(q, describe(x)) for q, x in pairs])
    structure = np.vstack((project(onehot(ops[:12]), weights['key']),
                           project(onehot(ops[4:]), weights['query'])))
    tags = [(k, i) for k in 'ab' for i in range(3)]
    tagged = native.encode([(False, '第' + '一二三'[i] + '步' + describe(board[k])) for k, i in tags])
    step = dict(zip(tags, tagged.tolist(), strict=True))
    result = {}
    for arm, vectors in zip(ARMS, (raw, text, structure, text), strict=True):
        vec = dict(zip(pairs, vectors.tolist(), strict=True))
        keys = vectors[4:12]
        decoded = (design(keys) @ weights[arm[0]]).reshape(8, 8, 8).argmax(axis=2)
        record = dict(decoded=decoded.tolist(), self_scores=(keys @ keys.T).tolist(), levels={})
        for level, (h, rules, pos) in LEVELS.items():
            if arm == 'B_step' and not rules:
                continue
            history = vec[False, board[h]] if h else None
            slots = [vec[False, board[k]] for k in rules]
            if arm == 'B_step':
                slots = [step[k, i + int(i >= pos)] for i, k in enumerate(rules)]
            goals = [vec[True, x] for x in board['goals'][level]]
            record['levels'][level] = scorer.read(history, slots, pos, keys.tolist(), goals)
        result[arm] = record
    return result
