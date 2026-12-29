"""Paired frozen-memory audit. No learning or checkpoint selection here."""
import json
import numpy as np
from paired import replay
from audit import samples, metrics
from route_memory import stable, nearest, credit_array, avoid
from round5 import D, digest, parent


def load(path):
    return json.loads((D/path).read_text())


def describe(folder,row,centers,low):
    t,g,b = samples(folder)
    assert not row['seed'] and len(t)==row['steps'] and t[:,82].sum()==row['frames']
    a = (t[:,80]*7+t[:,81]).astype(int)
    assert np.array_equal(a,t[:,64:73].argmax(1)*7+t[:,73:80].argmax(1))
    sig = credit_array(t,folder)[1]
    x = np.fromfile(folder/'route.f32',dtype='<f4').reshape(-1,197)
    assert len(x)==len(t) and np.isfinite(x).all()
    ids = nearest(x[:,:128],centers)
    recalled = x[:,194]>0
    changed = a!=x[:,193]
    assert not (changed & ~recalled).any()
    if folder.name.startswith('retain_'):
        # Recheck actual lookups against the archived dictionary.
        assert (x[recalled,192]==ids[recalled]).all()
    else:
        assert not recalled.any()
    ids = stable(ids)
    # Retrospective proxies, not map coordinates or a ground-truth corridor.
    first = {}
    for i,u in enumerate(ids):
        if u>=0 and i>=36:
            first.setdefault(int(u),int(t[:i,82].sum()))
    repeat = sum((int(u),int(v)) in low for u,v in zip(ids[36:],a[36:]))
    target = np.flatnonzero(x[:,195]>=0)
    arrivals = 0
    arrival_steps = set()
    for j in target:
        goal = int(x[j,195])
        assert goal in ids[:j]
        found = np.flatnonzero(ids[j+1:j+97]==goal)
        if len(found):
            arrivals += 1
            arrival_steps.add(int(j+1+found[0]))
    score,hit,life = sig.sum(0).tolist()
    return dict(steps=len(a),stall=metrics(t,g,b)['loop_share'],score=score,hurt=hit,life=life,
                low_choices=repeat,recalls=int(recalled.sum()),changed=int(changed.sum()),
                return_hints=len(target),target_seen_again=arrivals,arrival_steps=sorted(arrival_steps),known=len(first),
                moves=replay(folder,t,row['delay'],bool(row['timing']))),first


def main():
    info = load('memory3.json')
    run = load('eval/episodes.json')
    assert info['scope']==run['scope']==load('scope.json')
    assert digest(parent)==info['scope']['model']
    assert digest(D/'memory3.routes')==info['digest']==run['source']
    growth = []
    for n in range(1,4):
        m = load(f'memory{n}.json')
        group = load(f'learn{n}/episodes.json')
        prev = D/(f'memory{n-1}.routes' if n>1 else 'empty.routes')
        assert group['source']==digest(prev) and group['scope']==m['scope']==info['scope']
        assert digest(D/f'memory{n}.routes')==m['digest']
        growth.append(m['summary'])
    centers = np.asarray(info['centers'],dtype='<f4')
    low = {(u,a) for u,a,r in info['evidence'] if avoid(r)}
    panels = {}
    assert len(run['rows'])==36
    for row in run['rows']:
        tag,delay = row['key'].rsplit('_',1)
        panels.setdefault(int(delay),{})[tag] = row
    assert len(panels)==12
    result = dict(growth=growth,model=info['scope']['model'],memory=info['digest'],rows={},steps=0)
    for d,rows in panels.items():
        assert set(rows)=={'base','clear','retain'}
        folder = {tag:D/'eval'/row['key'] for tag,row in rows.items()}
        for name in ('trace.f32','actions.bin','end.png'):
            assert digest(folder['base']/name)==digest(folder['clear']/name)
        base,early = describe(folder['clear'],rows['clear'],centers,low)
        keep,late = describe(folder['retain'],rows['retain'],centers,low)
        common = early.keys() & late.keys()
        delta = [late[k]-early[k] for k in common]
        result['rows'][d] = dict(base=base,retain=keep,common=len(common),
            earlier=sum(x<0 for x in delta),later=sum(x>0 for x in delta))
        result['steps'] += 2*base['steps']+keep['steps']
    for label,timed in [('plain',False),('timing',True)]:
        group = [v for k,v in result['rows'].items() if (k>=150)==timed]
        summary = {}
        for tag in ('base','retain'):
            summary[tag] = {k:float(np.mean([v[tag][k] for v in group]))
                            for k in ('stall','score','hurt','life','low_choices','known')}
            summary[tag]['distinct'] = len({v[tag]['moves'] for v in group})
        for k in ('recalls','changed','return_hints','target_seen_again'):
            summary[k] = sum(v['retain'][k] for v in group)
        for k in ('common','earlier','later'):
            summary[k] = sum(v[k] for v in group)
        summary['less_stall'] = sum(v['retain']['stall']<v['base']['stall'] for v in group)
        summary['more_stall'] = sum(v['retain']['stall']>v['base']['stall'] for v in group)
        summary['different'] = sum(v['retain']['moves']!=v['base']['moves'] for v in group)
        result[label] = summary
        print(label,summary)
    print('steps',result['steps'])
    (D/'audit5.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
