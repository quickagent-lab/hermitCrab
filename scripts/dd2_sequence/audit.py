import hashlib, json, torch
from data import load, features, raw_episode, D, parent, np
from score import roles,unroll

def samples(folder):
    t = np.fromfile(folder/'trace.f32',dtype='<f4').reshape(-1,88)
    g = np.fromfile(folder/'gray.u8',dtype='u1').reshape(-1,768).astype(float)
    n = len(t)
    assert len(g)==n+1 and np.isfinite(t).all()
    # Every result is compared to non-adjacent earlier images, to catch rocking back and forth.
    err = np.full(n+1,255.)
    for lag in range(4,25):
        dist = abs(g[lag:]-g[:-lag]).mean(1)
        err[lag:]=np.minimum(err[lag:],dist)
    # Count a loop only if it persists for a window, not for a single repeated frame.
    recurrent = (err[1:] < .85).astype(float)
    quiet = ((t[:,83]+t[:,85])==0) & (t[:,86]>0)
    active = (g[1:].std(1)>12) & (t[:,86]>0)
    bad = np.zeros(n)
    good = np.zeros(n)
    for i in range(24,n-12):
        post=slice(i,i+12)
        if active[post].all() and quiet[post].all():
            bad[i] = np.clip((recurrent[post].mean()-.5)*2,0.,1.)
        # Short credit assignment for actual HUD score changes, not the absolute score.
        if active[i:i+4].all() and not t[i:i+4,84:86].any():
            good[i]=float(t[i:i+4,83] @ np.array([1.,.8,.6,.4]))
    return t,good,bad


def metrics(t,good,bad):
    dur=t[:,82]
    return dict(steps=len(t),frames=int(dur.sum()),positive=int((good>0).sum()),
                loop_steps=int((bad>0).sum()),loop_mass=float(bad.sum()),
                loop_share=float(((bad>0)*dur).sum()/dur.sum()),
                score_changes=int(t[:,83].sum()),damage=int(t[:,84].sum()),
                life_changes=int(t[:,85].sum()),visible=float(t[:,86]@dur/dur.sum()))



@torch.no_grad()
def check():
    torch.set_num_threads(3)
    data=json.loads((D/'arena.json').read_text())
    stats={}
    assert len(data)==24 and len(set(r['key'] for r in data))==24
    for tag in ('base','normal'):
        paths=[D/'arena'/r['key'] for r in data if r['key'].startswith(tag+'_')]
        unique=set()
        rows=[]
        for f in paths:
            t,g,b=samples(f)
            info=metrics(t,g,b)
            assert (t[:,64:73].argmax(1)==t[:,80]).all() and (t[:,73:80].argmax(1)==t[:,81]).all()
            delay=int(f.name.split('_')[1])
            a=(f/'actions.bin').read_bytes()
            assert set(a[:1172+delay])=={0,8} and len(a)==1172+delay+info['frames']
            unique.add(hashlib.sha256(a[1172+delay:]).hexdigest())
            info['end_scene']=int(t[-1,87]); info['key']=f.name
            rows.append(info)
        stats[tag]={'rows':rows,'unique':len(unique)}
        print(tag,len(unique),[round(np.mean([r[k] for r in rows]),4) for k in ('loop_share','score_changes','damage','life_changes')],[r['end_scene'] for r in rows],flush=True)
    m=load(D/'sequence.hvis').eval()
    # Independently recompute the full first normal gameplay episode without RAM/labels.
    f=D/'arena'/stats['normal']['rows'][0]['key']
    item=features(m,f)
    h,pred=unroll(m,[item],'normal')[0]
    expected=np.fromfile(f/'think.f32',dtype='<f4').reshape(-1,64)
    delta=(pred-item[2][:,64:80]).abs()
    stats['parity']={'max':float(delta.max()),'think':float(abs(h.numpy()-expected).max()),
      'wrong':int(((pred[:,:9].argmax(1)!=item[2][:,80])|(pred[:,9:].argmax(1)!=item[2][:,81])).sum())}
    print(stats['parity'])
    assert stats['parity']['max'] < 1e-4 and stats['parity']['wrong']==0
    (D/'audit.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__':check()
