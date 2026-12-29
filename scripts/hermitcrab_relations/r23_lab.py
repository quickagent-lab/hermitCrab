"""R23: same-key, paired last-layer slot probes. No training rows in compact inference."""
import json
import os
from random import Random
import subprocess

import numpy as np

from r17_lab import IDENTITY
from r17_run import HERE, digest
from r20_lab import BRAIN, ROOT, onehot, project
from r21_lab import PARENT, WEIGHTS
from r22_lab import all_maps, draw, excluded_maps, fit, predict, sources as parent_sources, whiten
from r22_audit import check, load, valid, verify

OLD = PARENT.parent / 'r22'
BIN = ROOT / 'hermitcrab_rs/target/release/r23_tap'
PINS = {
    "fit.json": "182a33540f100dd588d6e59028a52a913c5bc66b03a1e2a9a0c067f59c83f0b3",
    "train.jsonl.gz": "617856125c6a8f4d4a19fa26f53a4bf4b90c5d16d98bfee0268bcda6443ed570",
    "dev.jsonl.gz": "0de83bb643040efa5916a26b54addd536ced68daf399ef78fd05536c9b2b2330",
    "blind.jsonl.gz": "cb4dfdfe3a9501f9d59ab16fff3d0fa8af87cf8e00028b1918dd331a45fa4712"
}
SEEDS = {'dev': 23003, 'blind': 23007}
SIZES = {'dev': 96, 'blind': 512}
ARMS = 'ABCDQ'


def sources():
    for name, expected in PINS.items():
        check(digest(OLD / name) == expected, name)
    check(parent_sources() == json.loads((OLD / 'fit.json').read_text())['hashes'], 'R22 inputs')
    files = [HERE / f'{k}.py' for k in ('r23_lab', 'r23_run', 'r23_audit', 'test_r23')]
    files.extend(ROOT / 'scripts/r23_tap' / name for name in
                 ('Cargo.toml', 'Cargo.lock', 'build.rs', 'src/main.rs', 'src/compact.rs'))
    files += [PARENT.parent / 'r23/PROTOCOL.md', WEIGHTS, BRAIN]
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def dataset():
    rows = load(OLD / 'train.jsonl.gz')
    used = excluded_maps()
    check(len(rows) == 6144 and all(valid(*r) and used.isdisjoint(r) for r in rows), 'train')
    used.update(x for row in rows for x in row)
    for split in SEEDS:
        verify([r['board'] for r in load(OLD / (split + '.jsonl.gz'))], used)
    return rows, used


# R22 matched board generator with different seeds and a larger exclusion set.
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
    goal, history, gap = map(lambda x: np.asarray(x, np.float32).astype(float), zip(*data))
    check(goal.shape == history.shape == (len(g), 64) and gap.shape == g.shape, 'tap shape')
    check(not history[missing].any(), 'absent history')
    return features(goal, history, gap)


def features(g, h, gap):
    u, v = g.reshape(-1, 8, 8), h.reshape(-1, 8, 8)
    pair = np.c_[g, h]
    ordered = np.c_[pair, (u @ v).reshape(-1, 64), (v @ u).reshape(-1, 64)]
    return dict(A=g, B=h, C=pair, D=ordered, Q=gap)


def key_table(strings):
    with np.load(WEIGHTS, allow_pickle=False) as w:
        return project(onehot(strings), w['key'])


def unit(q):
    return q / np.maximum(1e-12, np.linalg.norm(q, axis=1, keepdims=True))


def compact(g, h, y):
    # Solve the cross-only ridge problem, then eliminate the dual support set.
    mg, pg, a = whiten(g)
    mh, ph, b = whiten(h)
    basis = np.linalg.eigh(y.T @ y)[1][:, -32:]
    k = a @ a.T
    k *= b @ b.T
    k.flat[::len(k)+1] += .01
    alpha = np.linalg.solve(k, y @ basis)
    left, right = [], []
    for col in alpha.T:
        w = (a.T * col) @ b
        u, sigma, vt = np.linalg.svd(w, full_matrices=False)
        scale = np.sqrt(sigma[:8])
        left.append((pg @ (u[:, :8] * scale)).T)
        right.append((ph @ (vt[:8].T * scale)).T)
    arrays = [mg, mh, np.asarray(left), np.asarray(right), basis.T]
    return b'R23H0001' + b''.join(x.astype('<f4').tobytes() for x in arrays)


def numpy_query(blob, g, h):
    check(blob[:8] == b'R23H0001' and len(blob) == 147976, 'head format')
    z = np.frombuffer(blob, dtype='<f4', offset=8).astype(float)
    mg, mh, l, r, out = np.split(z, [64, 128, 16512, 32896])
    a = (g - mg) @ l.reshape(-1, 64).T
    b = (h - mh) @ r.reshape(-1, 64).T
    return unit((a*b).reshape(-1, 32, 8).sum(2) @ out.reshape(32, 128))


def rust_query(path, g, h):
    lines = []
    for i in range(0, len(g), 128):
        pairs = list(zip(g[i:i+128].tolist(), h[i:i+128].tolist(), strict=True))
        lines.append(json.dumps(pairs, allow_nan=False))
    p = subprocess.run([BIN, '--head-only', path], input='\n'.join(lines)+'\n',
                       capture_output=True, check=True, text=True)
    return np.vstack([np.asarray(json.loads(line), np.float32).astype(float)
                      for line in p.stdout.splitlines()])


def train(rows):
    goals, histories, labels = zip(*rows)
    obs = extract(goals, histories)
    keys = key_table(labels)
    centered = keys - keys.mean(0)
    cov = centered.T @ centered / len(keys)
    y = np.linalg.solve(cov + .001*np.eye(128), centered.T).T
    models = {}
    for k in ARMS:
        m, p, z, alpha = fit(obs[k], y)
        models[k] = (m, p, z, alpha.astype(np.float32))
    m, p, z = whiten(obs['C'])
    x = np.c_[z, np.ones(len(z))]
    w = np.linalg.solve(x.T @ x + .01*np.eye(x.shape[1]), x.T @ y)
    models['linear'] = (m, p, w.astype(np.float32))
    return models, compact(obs['A'], obs['B'], y)


def evaluate(models, head, batch):
    obs = extract([b['g'] for b in batch for _ in range(3)],
                  [h for b in batch for h in (*b['h'], None)])
    queries = {k: unit(predict(models[k], obs[k])) for k in ARMS}
    m, p, w = models['linear']
    queries['linear'] = unit(((obs['C']-m) @ p) @ w[:-1] + w[-1])
    queries['native'] = obs['Q']
    queries['compact'] = rust_query(head, obs['A'], obs['B'])
    ref = numpy_query(head.read_bytes(), obs['A'], obs['B'])
    error = float(np.abs(queries['compact'] - ref).max())
    check(error <= 1e-5, 'Rust/NumPy difference')
    # The candidate list only becomes visible after query generation.
    keys = key_table([k for board in batch for k in board['keys']]).reshape(-1, 8, 128)
    def score(q):
        return np.einsum('bqd,bkd->bqk', q.reshape(-1, 3, 128), keys)
    scores = {k: score(q) for k, q in queries.items()}
    np.testing.assert_array_equal(scores['compact'].argmax(2), score(ref).argmax(2))
    return scores, error
