"""Disjoint fresh rollouts, each with synchronized wait / action A / action B clips."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from workspace import D, HERE, parent, resume


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(rom, *, dense=False, stream=False, graph=False, history=False):
    stream = stream or graph or history
    if not resume or not __debug__:
        raise RuntimeError('Use a fresh resume workspace with assertions enabled')
    folder = D/'clips'
    folder.mkdir()
    frozen = digest(parent)
    assert frozen == json.loads((HERE/'results'/'fit.json').read_text())['weights']

    def play(i):
        split = 'train' if i < 20 else 'valid' if i < 24 else 'held'
        delay, seed = (137+i, 7542031+i*1877) if dense else (89+i, 6730313+i*1327)
        if stream:
            delay, seed = (289+i, 9300037+i*2111) if graph else (213+i, 8600023+i*2029)
        if history:
            delay, seed = 359+i, 10200017+i*2269
        f = folder/f'{split}_{i}'
        f.mkdir()
        env = dict(os.environ, DD2_PAIRED_BOOT='1', DD2_MASKS=str(f/'actions.bin'), RAYON_NUM_THREADS='1')
        mode = 'normal' if stream else 'fork7' if dense else 'fork6'
        args = [HERE/'target'/'release'/'play',rom,parent,f,str(delay),str(seed),'13500',mode,'0']
        text = subprocess.check_output(args,env=env,text=True,timeout=480)
        steps,frames,*_ = map(int,text.split())
        count = 0
        if not stream:
            count = len(range(32,steps,40))
            assert (f/'forks.bin').stat().st_size == count*(4+3*(2+3*768))
            assert (f/'fork_rgb.u8').stat().st_size == count*3*(6 if dense else 3)*3*120*128
        assert (f/'frames.u16').stat().st_size == (steps+1)*92160
        masks = (f/'actions.bin').read_bytes()
        assert len(masks)==1172+delay+frames
        print(f.name,steps,frames,count,flush=True)
        return dict(key=f.name,split=split,delay=delay,seed=seed,frames=frames,steps=steps,
                    forks=count,trajectory=hashlib.sha256(masks[1172+delay:]).hexdigest())

    with ThreadPoolExecutor(int(os.getenv('DD2_JOBS','8'))) as pool:
        rows = list(pool.map(play,range(30)))
    assert digest(parent)==frozen and len({r['trajectory'] for r in rows})==len(rows)
    (D/'clips.json').write_text(json.dumps(dict(model=frozen,rom=digest(rom),rows=rows,
                                                  ticks=[] if stream else [4,8,12,16,24,32] if dense else [16,56,128]),indent=2))


if __name__=='__main__':
    if len(sys.argv) not in (2,3) or (len(sys.argv)==3 and sys.argv[2] not in ('--dense','--stream','--graph','--history')):
        raise SystemExit('round6.py ROM [--dense|--stream|--graph|--history]')
    collect(Path(sys.argv[1]),dense=sys.argv[2:]==['--dense'],stream=sys.argv[2:]==['--stream'],
            graph=sys.argv[2:]==['--graph'],history=sys.argv[2:]==['--history'])
