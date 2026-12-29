"""Fixed predictions, separate cache, temporal and graph-rewrite checks."""
import json
import sys
from collections import Counter
from statistics import median
from time import perf_counter
import torch
from event_cache import T, rows, build, read, digest, K
from expression9 import ROOT, WEIGHTS, Expressions, gates, frozen
from phrases9 import bilateral, pack_paths


def score(c,tag,logits,y):
    pred = logits[...,0]>=0
    c[tag+'_tp'] = int((pred&y).sum())
    c[tag+'_pos'] = int(pred.sum())
    c[tag+'_actual'] = int(y.sum())


def f1(c,tag):
    return 2*c[tag+'_tp']/max(1,c[tag+'_actual']+c[tag+'_pos'])


def correction(g,net,x,a):
    # A controlled change to one post-gate observation. Recompute its suffix
    # and compare to a fresh full graph of the same edited evidence stream.
    t,col = (g.mask[len(x)//2:].nonzero()[0]).tolist()
    t += len(x)//2
    leaf = (g.pairs[int(g.roots[t,col])][1]+1)%len(g.leaves)
    begin = perf_counter()
    _,values,links = g.revise(t,col,leaf)
    revise_ms = (perf_counter()-begin)*1000
    x2 = x.clone()
    x2[t,col] = g.leaves[leaf]
    begin = perf_counter()
    full = Expressions(x2,g.mask)
    full.run(net,a)
    full_ms = (perf_counter()-begin)*1000
    actual = full.states[full.roots]
    revised = g.states[g.roots]
    revised[:,col] = values
    error = float((actual-revised).abs().max())
    assert error<1e-4, error
    return dict(t=t,col=col,extra=len(links),full=len(full.pairs)-1,max_error=error,
                revision_ms=revise_ms,full_ms=full_ms)


def timed(net,x,a):
    costs = {False:[],True:[]}
    outputs = {}
    for i in range(4):
        for share in ((True,False) if i%2 else (False,True)):
            begin = perf_counter()
            g = Expressions(x,gates(net,x),share)
            pred = g.run(net,a)
            dt = (perf_counter()-begin)*1000
            if i:
                costs[share].append(dt)
            if i==3:
                outputs[share] = pred
                if share:
                    graph = g
            del g
    error = float((outputs[True]-outputs[False]).abs().max())
    assert error<1e-4, error
    return graph,outputs[True],dict(shared_ms=median(costs[True]),expanded_ms=median(costs[False]),
                                   error=error,flips=int(((outputs[True]>=0)!=(outputs[False]>=0)).sum()))


def episode(net,name,parts,book):
    xx,aa,yy,_ = parts
    x,a,y = (v.flatten(0,1) for v in (xx,aa,yy))
    # Compare native eight-step resets with one episode-long native call.
    resets = net(xx,aa)[0].flatten(0,1)
    native,mask,_ = net(x[None],a[None])
    g,pred,timing = timed(net,x,a)
    assert torch.equal(mask[0],g.mask)
    err = float((native[0]-pred).abs().max())
    assert err<1e-4,err
    c = Counter(steps=len(x),applications=g.work,leaves=len(g.leaves),nodes=len(g.pairs)-1,
                native_flips=int(((native[0]>=0)!=(pred>=0)).sum()))
    score(c,'window',resets,y)
    score(c,'carry',pred,y)
    # Match the continuous gate schedule but erase state every 8 steps.
    # Unlike native reset, this does not trigger an extra full refresh.
    cleared = torch.zeros_like(g.states[g.roots])
    for t in range(len(x)):
        prev = cleared[t-1] if t%T else torch.zeros_like(cleared[0])
        used = g.mask[t]
        idx = g.links[g.roots[t,used],1]
        cleared[t] = prev
        cleared[t,used] = torch.tanh((g.lv[idx]-prev[used]@g.right[idx])*.45)
    control = net.readout(torch.cat((cleared.flatten(-2),a[:,None,:].expand(-1,K,-1)),dim=-1))
    score(c,'erased',control,y)
    packed = pack_paths(g,book)
    c['packed'] = sum(map(len,packed))
    c['macros'] = sum(j<0 for path in packed for j in path)
    c.update(bilateral(g))
    if name=='valid_20':
        path = ROOT/'trace.pt'
        g.save(path,x,a,name)
        replay,data = Expressions.load(path,net)
        assert torch.equal(replay.run(net,data['action']),pred)
    return dict(counts=c,timing=timing,native_error=err,correction=correction(g,net,x,a),
                f1={k:f1(c,k) for k in ('window','carry','erased')})


@torch.inference_mode()
def audit(split):
    if not __debug__ or split not in ('valid','held'):
        raise ValueError(split)
    torch.set_num_threads(1)
    net = frozen()
    path = ROOT/'macros.pt'
    fingerprint = digest(path)
    if split=='held':
        valid = json.loads((ROOT/'valid.json').read_text())
        assert valid['dictionary']==fingerprint and valid['weights']==WEIGHTS
    book = torch.load(path,weights_only=True,map_location='cpu')
    dest = ROOT/(split+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    # Blind data are transformed only after the dictionary is frozen.
    inputs = read('valid') if split=='valid' else ((r['key'],build(r)) for r in rows('held'))
    episodes = {}
    counts = Counter()
    for name,parts in inputs:
        record = episode(net,name,parts,book)
        episodes[name] = record
        counts.update(record['counts'])
        print(name,record['f1'],flush=True)
    scores = {k:f1(counts,k) for k in ('window','carry','erased')}
    result = dict(weights=WEIGHTS,dictionary=fingerprint,counts=counts,f1=scores,episodes=episodes)
    with dest.open('x') as f:
        json.dump(result,f,indent=2)
    print(counts,scores)


if __name__=='__main__':
    audit(sys.argv[1])
