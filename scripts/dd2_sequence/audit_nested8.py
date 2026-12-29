"""Blind last-epoch comparison. All thresholds and modes fixed before held data."""
import json
from collections import Counter
from statistics import median
import sys
import time
import torch
from event_cache import ROOT, T, K, read, parent, digest
from nested8 import Nested

LAST = ROOT/'last'


def restore(name,fit):
    file = LAST/(name+'.pt')
    assert fit['parent']==digest(parent) and digest(file)==fit[name]['sha256']
    net = Nested().eval().requires_grad_(False)
    net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
    return net


def measure(output,y,hud):
    logits,m,_ = output
    counts = Counter(tiles=m.numel(),encoded=int(m.sum()),steps=len(y)*T,
                     silent_steps=int((~m.any(-1)).sum()),updates=int(m[:,1:].sum()))
    # Threshold zero throughout. The first observation always initializes all tiles.
    def score(tag,p,t):
        counts[tag+'tp'] = int((p&t).sum())
        counts[tag+'pos'] = int(p.sum())
        counts[tag+'actual'] = int(t.sum())
    change = logits[...,0]>=0
    score('all_',change,y)
    score('tail_',change[:,-1],y[:,-1])
    new = y[:,1:] & ~y[:,:-1]
    score('onset_',logits[:,1:,:,1]>=0,new)
    score('wake_',m[:,1:],y[:,1:])
    score('newwake_',m[:,1:],new)
    for i,tag in enumerate(('score','hurt','life')):
        # Coincidence with an offline HUD transition, not a hit detector.
        which = hud[:,:,i]
        counts[tag+'_events'] = int(which.sum())
        counts[tag+'_silent'] = int((~m.any(-1)&which).sum())
        score(tag+'_',change[which],y[which])
    return counts


def summary(c):
    def ratio(n,d):
        return n/d if d else None
    result = dict(encoded=c['encoded'],tiles=c['tiles'],steps=c['steps'],silent_steps=c['silent_steps'],
                  fraction=c['encoded']/c['tiles'],updates_per_step=c['encoded']/c['steps'])
    for tag in ('all','tail','onset','wake','newwake','score','hurt','life'):
        tp,pos,actual = (c[tag+'_'+k] for k in ('tp','pos','actual'))
        result[tag] = dict(f1=ratio(2*tp,pos+actual),recall=ratio(tp,actual),precision=ratio(tp,pos),
                           tp=tp,actual=actual,positive=pos)
        if tag in ('score','hurt','life'):
            result[tag].update(events=c[tag+'_events'],silent=c[tag+'_silent'])
    return result


def evaluate(models,parts):
    x,a,y,hud = parts
    net = models['nested']
    scores = {}
    for mode in ('single','dense','periodic','sparse'):
        model = models['single'] if mode=='single' else net
        out = model(x,a,mode)
        scores[mode] = measure(out,y,hud)
    # Remove only the right history term. Keep cache, gate and action untouched.
    hook = net.right.register_forward_hook(lambda _m,_a,o: torch.zeros_like(o))
    try:
        scores['cache_only'] = measure(net(x,a),y,hud)
    finally:
        hook.remove()
    # Only the final prediction is valid: keep last two images and current
    # action unchanged, permute older observations, never score the prefix.
    order = [3,0,5,2,1,4,6,7]
    shuffled = net(x[:,order],a)[0][:,-1,:,0]>=0
    scores['shuffle_tail'] = Counter(tail_tp=int((shuffled&y[:,-1]).sum()),
                                     tail_pos=int(shuffled.sum()),tail_actual=int(y[:,-1].sum()))
    return scores


def benchmark(net,parts):
    # Include motion, wake, gathers, head and state update. Exclude disk, NES and downsampling.
    x,a = parts[:2]
    result = {}
    for batch in (1,32):
        elapsed = {k:[] for k in ('dense','sparse')}
        for rep in range(13):
            start = (rep*7)%(len(x)-batch+1)
            xx,aa = x[start:start+batch],a[start:start+batch]
            for mode in (('dense','sparse') if rep%2 else ('sparse','dense')):
                begin = time.perf_counter_ns()
                for _ in range(4):
                    net(xx,aa,mode)
                if rep>=3:
                    elapsed[mode].append((time.perf_counter_ns()-begin)/1e6/(4*T*batch))
        result[batch] = {k:median(v) for k,v in elapsed.items()}
    return result


@torch.inference_mode()
def audit(split):
    if split not in ('valid','held') or not __debug__:
        raise ValueError(split)
    torch.set_num_threads(1)
    fit = json.loads((LAST/'fit.json').read_text())
    models = {k:restore(k,fit) for k in ('single','nested')}
    totals,episodes = {},{}
    for key,parts in read(split):
        episodes[key] = evaluate(models,parts)
        for tag,c in episodes[key].items():
            totals.setdefault(tag,Counter()).update(c)
    sh = totals.pop('shuffle_tail')
    all_scores = {k:summary(v) for k,v in totals.items()}
    report = dict(split=split,model=fit['nested']['sha256'],episodes=episodes,results=all_scores,
                  shuffled_tail_f1=2*sh['tail_tp']/(sh['tail_pos']+sh['tail_actual']),
                  cpu_ms_per_step=benchmark(models['nested'],parts))
    with (LAST/(split+'.json')).open('x') as f:
        json.dump(report,f,indent=2)
    for tag,s in all_scores.items():
        print(tag,*(round(v,5) for v in [s['fraction'],s['all']['f1'],s['onset']['f1'],s['tail']['f1']]))
    print('shuffled final',report['shuffled_tail_f1'],'cpu',report['cpu_ms_per_step'])


if __name__=='__main__':
    audit(sys.argv[1])
