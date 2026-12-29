"""One fresh process per episode. Only a frozen memory snapshot crosses processes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import struct
import subprocess
import sys
from workspace import D, HERE, parent, resume


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(rom):
    return {'model':digest(parent), 'rom':digest(rom), 'task':'dd2-stage1-progress-v1'}


def collect(rom, phase):
    assert resume and phase in ('learn1','learn2','learn3','eval')
    scope = identity(rom)
    empty = D/'empty.routes'
    if phase == 'learn1':
        with empty.open('xb') as f:
            f.write(struct.pack('<8sIf',b'HROUTE01',0,1.0))
        (D/'scope.json').write_text(json.dumps(scope,indent=2))
    assert scope == json.loads((D/'scope.json').read_text())
    assert empty.read_bytes()==struct.pack('<8sIf',b'HROUTE01',0,1.0)
    number = 3 if phase=='eval' else int(phase[-1])-1
    active = empty
    if number:
        active = D/f'memory{number}.routes'
        info = json.loads(active.with_suffix('.json').read_text())
        assert scope==info['scope'] and digest(active)==info['digest']
    if phase=='eval':
        jobs = [(tag,delay,0,13500,831+delay if delay>=150 else 0)
                for delay in (0,13,78,132,163,182,202,221,239,258,275,295)
                for tag in ('base','retain','clear')]
    else:
        jobs = [('train',8*number+i+14,0 if i<2 else 570001+number*997+i*67,18000,
                 0 if i<4 else 11751+number*100+i) for i in range(8)]
    root = D/phase
    root.mkdir()

    def play(job):
        tag,delay,seed,cap,timing = job
        folder = root/f'{tag}_{delay}'
        folder.mkdir()
        mode = 'base' if tag=='base' else 'route'
        args = [HERE/'target'/'release'/'play',rom,parent,folder,str(delay),str(seed),str(cap),mode,str(timing)]
        if mode=='route':
            args.append(empty if tag=='clear' else active)
        env = dict(os.environ, DD2_MASKS=str(folder/'actions.bin'),DD2_PAIRED_BOOT='1',RAYON_NUM_THREADS='1')
        out = subprocess.check_output(args,env=env,text=True,timeout=480)
        steps,frames,*_ = map(int,out.split())
        assert (folder/'actions.bin').stat().st_size==1172+delay+frames
        if mode=='route':
            assert (folder/'route.f32').stat().st_size==steps*197*4
        print(folder.name,steps,frames,flush=True)
        return dict(key=folder.name,delay=delay,steps=steps,frames=frames,seed=seed,timing=timing)

    with ThreadPoolExecutor(int(os.getenv('DD2_JOBS','8'))) as pool:
        rows = list(pool.map(play,jobs))
    assert scope == identity(rom)
    (root/'episodes.json').write_text(json.dumps(dict(scope=scope,source=digest(active),rows=rows),indent=2))


if __name__=='__main__':
    collect(Path(sys.argv[1]),sys.argv[2])
