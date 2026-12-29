"""Round four: new seeds, whole episodes, mutually disjoint collection and arena."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from workspace import D, parent, HERE, resume


def episode(job):
    tag, delay, seed, cap = job
    folder = D / phase / f'{tag}_{delay}'
    folder.mkdir(parents=True, exist_ok=False)
    mode = 'fork' if phase == 'sample' else tag
    timing = 831 + delay if phase == 'arena' and delay >= 150 else 0
    args = [HERE/'target'/'release'/'play', rom, parent, folder, str(delay),
            str(seed), str(cap), mode, str(timing)]
    if mode in ('sense', 'zero_sense'):
        args.append(D/'sense.bin')
    env = dict(os.environ, DD2_MASKS=str(folder/'actions.bin'), RAYON_NUM_THREADS='1')
    env.pop('DD2_PAIRED_BOOT',None)
    if phase == 'arena':
        env['DD2_PAIRED_BOOT'] = '1'
    text = subprocess.check_output(args, env=env, text=True, timeout=480)
    n, frames, score, hurt, lives = map(int, text.split())
    assert (folder/'actions.bin').stat().st_size == 1172 + delay + frames
    assert (folder/'frames.u16').stat().st_size == (n+1)*92160
    assert (folder/'think.f32').stat().st_size == n*256
    if mode == 'fork':
        assert (folder/'forks.bin').stat().st_size == len(range(32,n,40))*(4+3*(2+3*768))
    print(folder.name, n, frames, flush=True)
    return dict(key=folder.name, steps=n, frames=frames, seed=seed, score_changes=score,
                hp_changes=hurt, life_changes=lives)


if __name__ == '__main__':
    rom, phase = sys.argv[1:]
    if not resume or phase not in ('sample','arena'):
        raise SystemExit('Use a fresh resume directory and specify ROM sample|arena')
    if phase == 'sample':
        jobs = [('train' if i < 24 else 'valid' if i < 28 else 'held',
                 40+i, 4132701+i*941, 18000) for i in range(34)]
    else:
        jobs = [(tag, delay, 0, 13500) for delay in (0,13,85,128,159,180,199,217,236,254,271,290)
                for tag in ('base','sense','zero_sense')]
    with ThreadPoolExecutor(int(os.getenv('DD2_JOBS','4'))) as pool:
        rows = list(pool.map(episode,jobs))
    (D/f'{phase}.json').write_text(json.dumps(rows,indent=2))
