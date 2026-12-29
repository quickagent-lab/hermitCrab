"""Check packaged weights and archived measurements without ROM, Torch or NumPy."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def result(name):
    return json.loads((HERE/'results'/f'{name}.json').read_text())


def check():
    meta = result('fit')
    for sub, weights, probe, count in [
        ('parent', meta['parent'], '18eef95b0c9d10dd9271a904deb5ffe6a9e1d38a01f63ad1e338586739b1f79d', 8269),
        ('candidate', meta['weights'], meta['probe'], 22670),
    ]:
        folder = HERE/'snapshots'/sub
        for key, digest in [('sequence.hvis', weights), ('probe.pt', probe)]:
            assert hashlib.sha256((folder/key).read_bytes()).hexdigest() == digest, key
        hashes = (folder/'train_hashes.txt').read_text().splitlines()
        assert len(set(hashes)) == len(hashes) == count
        assert all(len(bytes.fromhex(x)) == 16 for x in hashes)
    assert sum(meta['changed'].values()) == 147856 and len(meta['epochs']) == 6
    samples = result('sample')
    assert len(samples) == len({r['seed'] for r in samples}) == 40
    train = [r for r in samples if r['key'].startswith('train_')]
    assert len(train) == 32 and sum(r['steps'] for r in train) == 24721
    assert sum(r['frames'] for r in train) == 288295
    held = result('held')
    assert sum(held['masks']) == held['count'] == 6005
    losses = held['comparisons']
    for name in ('base','normal'):
        per = losses[name]['per_episode']
        assert len(per) == len(held['masks']) == 8
        avg = sum(a*b for a,b in zip(per,held['masks'])) / held['count']
        assert abs(avg-losses[name]['loss']) < 1e-6
    assert all(a < b for a,b in zip(losses['normal']['per_episode'], losses['base']['per_episode']))
    arena = result('arena')
    assert len(arena) == 24 and sum(r['steps'] for r in arena) == 30510
    parity = result('audit')['parity']
    assert parity['wrong'] == 0 and parity['max'] < 1e-4
    for group, size in [('plain',4),('timing',8)]:
        panel = result('paired')[group]
        for tag in ('base','normal'):
            rows = panel[tag]['rows']
            assert len(rows) == size
            for key in ('score','hurt','lives','stall'):
                assert abs(sum(r[key] for r in rows)/size - panel[tag][key]) < 1e-7
    print('Verified 4 files, 40 samples, 6005 held steps and 24 evaluation episodes.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required; do not use python -O')
    check()
