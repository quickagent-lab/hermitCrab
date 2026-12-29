"""Factorial test: refresh vs reset, holding the cheap motion history fixed."""
from collections import Counter
import json
import torch
from event_cache import D, K, T, read
from expression9 import gates, operands, compose, frozen

ROOT = D/'history'


def prepare(net,x,refresh):
    # Same causal detector and prior motion for all four conditions.
    flat = x.flatten(0,1)
    mask = gates(net,flat).view(-1,T,K)
    if refresh:
        mask[:,0] = True
    values = operands(net,x[mask])
    lv,right = [x.new_zeros(*mask.shape,8,8) for _ in range(2)]
    lv[mask],right[mask] = values
    return mask,lv,right


def update(state,flag,lv,right):
    return torch.where(flag[...,None,None],compose(state,lv,right),state)


def predict(net,state,a):
    return net.readout(torch.cat((state.flatten(-2),a.unsqueeze(-2).expand(*state.shape[:-2],16)),dim=-1))


def forward(net,ops,a,reset):
    mask,lv,right = ops
    state = torch.zeros_like(lv[0,0])
    result = []
    for i in range(len(a)):
        if reset:
            state = torch.zeros_like(state)
        for t in range(T):
            state = update(state,mask[i,t],lv[i,t],right[i,t])
            result.append(state)
    return predict(net,torch.stack(result).view_as(lv),a)


def stats(out,y,hud,mask):
    pred = out[...,0]>=0
    c = Counter(tiles=y.numel(),encodes=int(mask.sum()),steps=len(y)*T)
    def tally(key,p,truth):
        c[key+'tp'] = int((p&truth).sum())
        c[key+'positive'] = int(p.sum())
        c[key+'true'] = int(truth.sum())
    tally('',pred,y)
    tally('start_',pred[:,0],y[:,0])
    tally('last_',pred[:,-1],y[:,-1])
    # Match round 8: exclude the first decision of every window for onset.
    tally('onset_',out[:,1:,:,1]>=0,y[:,1:] & ~y[:,:-1])
    hit = hud[...,1]
    c['hp_events'] = int(hit.sum())
    tally('hp_',pred[hit],y[hit])
    return c


def metric(c,tag=''):
    t,p,n = (c[tag+k] for k in ('tp','positive','true'))
    return dict(precision=t/max(1,p),recall=t/max(1,n),f1=2*t/max(1,p+n))


def factorial(net,parts):
    x,a,y,hud = parts
    result = {}
    for refresh in (False,True):
        ops = prepare(net,x,refresh)
        for reset in (False,True):
            out = forward(net,ops,a,reset)
            tag = ('refresh_' if refresh else 'sparse_')+('reset' if reset else 'carry')
            result[tag] = stats(out,y,hud,ops[0])
    # The legacy window baseline also resets the gate's motion context.
    out,m,_ = net(x,a)
    result['legacy'] = stats(out,y,hud,m)
    return result


def combine(episodes):
    total = {}
    for episode in episodes.values():
        for tag,c in episode.items():
            total.setdefault(tag,Counter()).update(c)
    return {k:dict(counts=v,all=metric(v),start=metric(v,'start_'),last=metric(v,'last_'),
                   onset=metric(v,'onset_'),hp=metric(v,'hp_')) for k,v in total.items()}


if __name__=='__main__':
    torch.set_num_threads(1)
    ROOT.mkdir()
    with torch.inference_mode():
        net = frozen()
        episodes = {key:factorial(net,parts) for key,parts in read('valid')}
        report = combine(episodes)
    (ROOT/'factor_valid.json').write_text(json.dumps(dict(episodes=episodes,results=report),indent=2))
    for tag,r in report.items():
        print(tag,r['all'],r['counts']['encodes'])
