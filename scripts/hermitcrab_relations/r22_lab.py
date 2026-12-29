"""Frozen R22 representations and matched quadratic probes."""
import gzip
import json
import os
from random import Random
import subprocess

import numpy as np

from r17_lab import IDENTITY, compose
from r17_run import HERE, digest
from r20_lab import BRAIN, ROOT, onehot, project
from r21_lab import PARENT, WEIGHTS, prior_maps, sources as r21_sources, values

BIN = ROOT / 'hermitcrab_rs/target/release/r22_tap'
PINS = {
    "manifest.json": "b2910daf763d453b6abf5e1df9c13409c2ae39d0ce5eb8be9988219414b30a2a",
    "dev.jsonl.gz": "3c6abbc9dfe46e432dbf18898a55862d5524aacf563fe3abd0761dcb2046cbd2",
    "blind.jsonl.gz": "69920fe1793dd805b98f96fe455cffe708bdf7d8c11aaf7b999539b3bf13f4e4"
}
SEEDS = dict(train=22001, dev=22003, blind=22007)
SIZES = dict(train=6144, dev=96, blind=512)
ARMS = 'ABCD'


def sources():
    old = PARENT.parent / 'r21'
    for k, v in PINS.items():
        if digest(old / k) != v:
            raise ValueError(k)
    if r21_sources() != json.loads((old / 'manifest.json').read_text())['hashes']:
        raise ValueError('R21 dependencies changed')
    files = [HERE / f'{k}.py' for k in ('r22_lab', 'r22_run', 'r22_audit', 'test_r22')]
    files.extend(ROOT / 'scripts/r22_tap' / p for p in ('Cargo.lock','Cargo.toml','build.rs','src/main.rs'))
    files += [PARENT.parent / 'r22/PROTOCOL.md', BRAIN, WEIGHTS]
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def excluded_maps():
    blocked = prior_maps()
    for split in ('dev', 'blind'):
        with gzip.open(PARENT.parent / f'r21/{split}.jsonl.gz', 'rt') as f:
            for row in f:
                blocked.update(values(json.loads(row)['board']))
    return blocked


def draw(rng):
    return ''.join(rng.sample(IDENTITY, 8))


def training(excluded):
    rng = Random(SEEDS['train'])
    rows, pairs = [], set()
    while len(rows) < SIZES['train']:
        h, x = draw(rng), draw(rng)
        g = compose(h, x)
        if (h, g) not in pairs and len({g, h, x}) == 3 and excluded.isdisjoint((g, h, x)):
            pairs.add((h, g))
            rows.append([g, h, x])
    return rows


def boards(split, excluded):
    rng = Random(SEEDS[split])
    used = set(excluded)
    batch = []
    for _ in range(SIZES[split]):
        def fresh():
            while True:
                x = draw(rng)
                if x not in used:
                    return x
        g = fresh()
        used.add(g)
        histories, keys = [], []
        for _ in range(2):
            for _ in range(10000):
                h = fresh()
                x = ''.join(g[h.index(i)] for i in IDENTITY)
                if x not in used and h != x:
                    break
            else:
                raise ValueError('exhausted')
            histories.append(h)
            keys.append(x)
            used.update((h, x))
        answers = keys.copy()
        while len(keys) < 8:
            keys.append(fresh())
            used.add(keys[-1])
        rng.shuffle(keys)
        batch.append(dict(g=g, h=histories, keys=keys, labels=[keys.index(x) for x in answers]))
    return batch


def all_maps(batch):
    return [x for b in batch for x in [b['g'], *b['h'], *b['keys']]]


def extract(goals, histories):
    """Only observable G and optional H cross this boundary, never candidates."""
    raw_g = onehot(goals)
    raw_h = onehot([h or IDENTITY for h in histories])
    missing = np.array([h is None for h in histories])
    with np.load(WEIGHTS, allow_pickle=False) as w:
        g = project(raw_g, w['query'])
        h = project(raw_h, w['key'])
    raw_h[missing] = 0
    h[missing] = 0
    data = []
    with subprocess.Popen([BIN, BRAIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, env=dict(os.environ, RAYON_NUM_THREADS='6')) as p:
        pin = p.stdout.readline().strip()
        if pin != '1693994780901826689':
            raise ValueError('unexpected model')
        for start in range(0, len(g), 128):
            rows = [(g[i].tolist(), None if missing[i] else h[i].tolist())
                    for i in range(start, min(start + 128, len(g)))]
            p.stdin.write(json.dumps(rows, allow_nan=False) + '\n')
            p.stdin.flush()
            data.extend(json.loads(p.stdout.readline()))
        p.stdin.close()
        if p.stdout.readline().strip() != pin or p.wait() != 0:
            raise ValueError('frozen tap failed')
    state, gap = map(np.asarray, zip(*data))
    if state.shape != (len(g), 64) or gap.shape != g.shape:
        raise ValueError('incomplete tap')
    return dict(A=np.c_[raw_g, raw_h], B=np.c_[g, h], C=state, D=gap)


def whiten(x):
    mean = x.mean(0)
    v = x - mean
    w, u = np.linalg.eigh(v.T @ v / len(v))
    keep = w > w[-1] * 1e-6
    proj = u[:, keep] / np.sqrt(w[keep] * keep.sum())
    return mean, proj, v @ proj


def kernel(x, y):
    k = x @ y.T
    k += 1
    np.square(k, out=k)
    return k


def fit(x, targets):
    mean, proj, z = whiten(x)
    k = kernel(z, z)
    k.flat[::len(k)+1] += .01
    coef = np.linalg.solve(k, targets)
    return mean, proj, z, coef


def predict(model, x):
    mean, proj, z, coef = model
    return kernel((x - mean) @ proj, z) @ coef


def evaluate(models, batch):
    obs = extract([b['g'] for b in batch for _ in range(3)],
                  [h for b in batch for h in (*b['h'], None)])
    raw = onehot([x for b in batch for x in b['keys']])
    with np.load(WEIGHTS, allow_pickle=False) as w:
        keys = project(raw, w['key'])
    def rank(vectors, table):
        return np.einsum('bqd,bkd->bqk', vectors.reshape(len(batch), 3, -1),
                         table.reshape(len(batch), 8, -1))
    scores = {k: rank(predict(models[k], obs[k]), raw) for k in ARMS}
    scores['native'] = rank(obs['D'], keys)
    return scores
