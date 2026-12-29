"""Predefined paired evaluation. No fit, threshold tuning or checkpoint selection."""
from statistics import median
from time import perf_counter
import sys
import json
import torch
from factor10 import ROOT, read, frozen, prepare, stats, factorial, combine, metric
from expression9 import digest, WEIGHTS
from event_cache import rows, build
from history10 import Selector, sequential

MODES = ('learned','no_keep','no_replay','replay_only','shuffle')


def load_selector():
    fit = json.loads((ROOT/'fit.json').read_text())
    path = ROOT/'selector.pt'
    assert len(fit['epochs'])==12 and digest(path)==fit['sha256'] and fit['parent']==WEIGHTS
    selector = Selector().eval().requires_grad_(False)
    selector.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return selector,fit['sha256']


def measure_cpu(net,selector,x,a):
    # Identical batched feature extraction, causal per-window loop and readout;
    # compare the added cost of selection and replay, not a native NES benchmark.
    durations = {'clear':[],'learned':[]}
    for rep in range(4):
        for mode in (('clear','learned') if rep%2 else ('learned','clear')):
            start = perf_counter()
            ops = prepare(net,x,True)
            sequential(net,selector,x,a,ops,mode)
            took = (perf_counter()-start)*1000
            if rep:
                durations[mode].append(took)
    return {k:median(v) for k,v in durations.items()}


def run(net,selector,parts):
    x,a,y,hud = parts
    results = factorial(net,parts)
    ops = prepare(net,x,True)
    for mode in MODES:
        out,choice = sequential(net,selector,x,a,ops,mode)
        record = stats(out,y,hud,ops[0])
        for i,kind in enumerate(('clear','keep','replay')):
            record[kind] = int((choice==i).sum())
        results[mode] = record
    return results


@torch.inference_mode()
def audit(split):
    if not __debug__ or split not in ('valid','held'):
        raise ValueError(split)
    torch.set_num_threads(1)
    net = frozen()
    selector,sha = load_selector()
    dest = ROOT/(split+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    if split=='held':
        assert json.loads((ROOT/'valid.json').read_text())['selector']==sha
        inputs = ((r['key'],build(r)) for r in rows('held'))
    else:
        inputs = read('valid')
    episodes,timing = {},{}
    for name,parts in inputs:
        result = run(net,selector,parts)
        episodes[name] = result
        timing[name] = measure_cpu(net,selector,*parts[:2])
        print(name,*(round(metric(result[k])['f1'],5) for k in ['legacy','refresh_reset','learned']),flush=True)
    totals = combine(episodes)
    if split=='valid':
        baseline = json.loads((ROOT/'factor_valid.json').read_text())['results']
        assert all(totals[k]==v for k,v in baseline.items())
    for tag,entry in totals.items():
        print(tag,entry['all']['f1'],entry['onset']['f1'])
    with dest.open('x') as f:
        json.dump(dict(split=split,parent=WEIGHTS,selector=sha,results=totals,episodes=episodes,
                       cpu_ms=timing),f,indent=2)


if __name__=='__main__':
    audit(sys.argv[1])
