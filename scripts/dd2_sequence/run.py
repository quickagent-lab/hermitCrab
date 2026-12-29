import os, sys, subprocess, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from workspace import D, parent, HERE, resume
rom=sys.argv[1]
phase=sys.argv[2]
if phase=='sample':
    jobs=[('train' if j<32 else 'held',j,(1950331 if resume else 819221)+j*331,18000 if resume else 9000) for j in range(40)]
else:
    assert phase=='arena'
    delays=(31,53,88,127,157,177,193,211,233,251,269,287) if resume else (26,49,82,131,153,171,189,207,225,243,261,279)
    jobs=[(tag,j,0,13500) for j in delays
          for tag in ('base','normal')]

def run(job):
    tag,j,seed,cap=job
    folder=D/phase/f'{tag}_{j}'
    folder.mkdir(exist_ok=False,parents=True)
    model=parent if tag in ('train','held','base') else D/'sequence.hvis'
    args=[HERE/'target'/'release'/'play',rom,model,folder,str(j),str(seed),str(cap),tag,str(831+j if phase=='arena' and j>=150 else 0)]
    env=dict(os.environ,DD2_MASKS=str(folder/'actions.bin'),RAYON_NUM_THREADS='1')
    r=subprocess.run(args,env=env,check=True,text=True,stdout=subprocess.PIPE,timeout=280)
    n,frames,ticks,hits,lives=map(int,r.stdout.split())
    assert (folder/'actions.bin').stat().st_size==1172+j+frames
    assert (folder/'frames.u16').stat().st_size==(n+1)*92160
    assert (folder/'think.f32').stat().st_size==n*256
    print(folder.name,n,frames,ticks,hits,lives,flush=True)
    return dict(key=folder.name,steps=n,frames=frames,score_changes=ticks,hp_changes=hits,life_changes=lives,seed=seed)

with ThreadPoolExecutor(int(os.getenv('DD2_JOBS','4'))) as pool:
    data=list(pool.map(run,jobs))
(D/(phase+'.json')).write_text(json.dumps(data,indent=2))
