"""Independent round-four checks: authentic masks, live memory, frozen-policy parity."""
import hashlib
import json
import numpy as np
import torch
from audit import samples, metrics
from paired import replay
from sense import D, parent, load, pack, Sense, policy, recurrence, credit_array, branches
from sense_cache import representation


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_collection():
    rows = json.loads((D/'sample.json').read_text())
    assert len(rows) == len({r['seed'] for r in rows}) == 34
    seen = set()
    for r in rows:
        folder = D/'sample'/r['key']
        t = np.fromfile(folder/'trace.f32',dtype='<f4').reshape(-1,88)
        delay = int(folder.name.split('_')[-1])
        seen.add(replay(folder,t,delay,False))
        idx,_,_ = branches(folder,len(t))
        assert len(idx)>0 and np.isfinite(t).all()
    assert len(seen)==len(rows)


def actions(z):
    return torch.stack([x.argmax(1) for x in z.split([9,7],1)],1)


@torch.no_grad()
def parity(folder,net):
    brain = load().eval().requires_grad_(False)
    h,g,s = representation(brain,folder,'normal',recompute=True)
    t = torch.from_numpy(np.fromfile(folder/'trace.f32',dtype='<f4').reshape(-1,88))
    gray = np.fromfile(folder/'gray.u8',dtype='u1').reshape(-1,768)
    a = t[:,80:82].long()
    mem = net.memory(h,pack(a),recurrence(gray)[:-1])
    log = np.fromfile(folder/'sense.f32',dtype='<f4').reshape(-1,30)
    error = float(np.abs(mem.numpy()-log).max())
    assert error<1e-5
    def predict(m):
        offset = net(h,m)
        return torch.cat([policy(brain,u,v,d) for u,v,d in zip(g.split(128),s.split(128),offset.split(128))])
    pred = predict(mem)
    diff = float((pred-t[:,64:80]).abs().max())
    wrong = int((actions(pred)!=a).any(1).sum())
    assert diff<1e-4 and not wrong
    # Teacher-forced interventions isolate the effect of the slot and forecast,
    # not an alternative closed-loop trajectory.
    no_pred = mem.clone()
    no_pred[:,16:28] = 0
    def changed(m):
        return int((actions(predict(m))!=a).any(1).sum())
    return dict(steps=len(h), wrong=wrong, max_logit=diff, max_mem=error,
                active=int((mem[:,-1]>.40).sum()), without_slot=changed(mem*0),
                without_prediction=changed(no_pred))


def audit():
    torch.set_num_threads(3)
    meta = json.loads((D/'sense_fit.json').read_text())
    assert digest(parent)==meta['parent'] and digest(D/'sense.bin')==meta['sense_sha256']
    check_collection()
    rows = json.loads((D/'arena.json').read_text())
    assert len(rows)==len({r['key'] for r in rows})==36
    by = {}
    for row in rows:
        f = D/'arena'/row['key']
        tag,delay = f.name.rsplit('_',1)
        delay = int(delay)
        t,good,bad = samples(f)
        stats = metrics(t,good,bad)
        assert row['steps']==len(t) and stats['frames']==row['frames']
        assert (t[:,64:73].argmax(1)==t[:,80]).all() and (t[:,73:80].argmax(1)==t[:,81]).all()
        prefix = (f/'actions.bin').read_bytes()[:1172+delay]
        assert set(prefix)=={0,8}
        sig = credit_array(t,f)[1].sum(0)
        if tag=='zero_sense':
            assert not np.fromfile(f/'sense.f32',dtype='<f4').any()
        by.setdefault(delay,{})[tag] = dict(stall=stats['loop_share'],score=float(sig[0]),
            harm=float(sig[1]),life=float(sig[2]),steps=len(t),digest=replay(f,t,delay,delay>=150))
    for d,b in by.items():
        assert b['base']==b['zero_sense']
        assert digest(D/'arena'/f'base_{d}'/'trace.f32')==digest(D/'arena'/f'zero_sense_{d}'/'trace.f32')
    report = dict(steps=sum(r['steps'] for r in rows), paired=len(by), rows=by)
    for key in ['plain','timing']:
        group = [v for k,v in by.items() if (k>=150)==(key=='timing')]
        info = {}
        for tag in ('base','sense'):
            info[tag] = {k:float(np.mean([v[tag][k] for v in group])) for k in ('stall','score','harm','life')}
            info[tag]['distinct'] = len({v[tag]['digest'] for v in group})
        info['less_stall'] = sum(v['sense']['stall']<v['base']['stall'] for v in group)
        info['more_stall'] = sum(v['sense']['stall']>v['base']['stall'] for v in group)
        report[key] = info
        print(key,info,flush=True)
    report['parity'] = parity(D/'arena'/'sense_0',Sense.restore())
    print('parity',report['parity'],flush=True)
    (D/'sense_audit.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    audit()
