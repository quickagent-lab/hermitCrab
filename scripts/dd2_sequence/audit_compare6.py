"""One-pass frozen comparison. A successful match means same fork origin, NOT navigation."""
import json
import sys
import torch
from torch.nn import functional as F
from compare6 import (Compare, D, H, W, K, FWD, OFFSETS, align, episodes, digest, parent,
                      move, patches, distort, target)
from data import load


def unpatch(x):
    return x.reshape(-1,H,W,3,8,8).permute(0,3,1,4,2,5).reshape(-1,3,96,128)


def frozen_hcw(vision,x):
    # Same visible area as the comparator; no previous-frame information on either side.
    rgb = F.pad(unpatch(x),(0,0,0,24))
    y,u = torch.meshgrid(torch.linspace(-1,1,120),torch.linspace(-1,1,128),indexing='ij')
    pos = torch.stack([u,y])[None].expand(len(x),-1,-1,-1)
    x = torch.cat([rgb,torch.zeros_like(rgb),pos],1)
    # This snapshot's vision.forward consumes cached b4 features (data.features).
    h = vision.b4(vision.b3(vision.b2(vision.b1(x))))
    return vision(h.contiguous())[1]


def rank(q,k):
    # Only the current fork's pre-state and EARLIER pre-states are in memory.
    # Strict top-1; ties fail. Start at five candidates, never score singleton queries.
    score = F.relu(q@k.T).square()
    other = score.tril(-1).amax(1)
    return int((score.diag()[4:]>other[4:]).sum())


def counts(pred,y):
    return torch.tensor([int((pred&y).sum()),int((pred&~y).sum()),int((~pred&y).sum())])


def report(c):
    tp,fp,fn = c.tolist()
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn))


def evaluate(net,initial,vision,inputs):
    pre,last,future,action = inputs
    n = len(pre)
    key = patches(pre)
    z = net.encode(key)
    history = net.history(z)
    pred = net.predict(z,net.encode(patches(last)),action)
    truth = target(future[:,0],future[:,1:])
    result = dict(forks=n,tests=6*n,queries=(n-4)*6,aligned=0,shifted=0,initial=0,hcw=0,
                  clean=0,hcw_clean=0,mse=float((pred-truth).square().mean()),
                  swapped=float((pred.flip(1)-truth).square().mean()),
                  no_choice=float((pred.mean(1,keepdim=True)-truth).square().mean()))
    old = frozen_hcw(vision,key)
    init = initial.history(initial.encode(key))
    good,bad = torch.zeros(2,3,dtype=torch.long)
    for h in range(3):
        a = patches(future[:,0,h])
        for branch in [1,2]:
            b = patches(future[:,branch,h])
            positive = (a-b).abs().mean((2,3))>=5/255
            truth_offset = torch.randint(len(OFFSETS),(n,))
            view = move(distort(b),FWD[truth_offset])
            q = net.encode(view)
            wait = net.encode(a)
            offset,matched = align(wait,q)
            result['aligned'] += int((offset==truth_offset).sum())
            good += counts(net.difference(wait,matched)>0,positive)
            bad += counts(net.difference(wait,q)>0,positive)
            result['shifted'] += rank(net.history(q),history)
            result['initial'] += rank(initial.history(initial.encode(view)),init)
            result['hcw'] += rank(frozen_hcw(vision,view),old)
            result['clean'] += rank(net.history(net.encode(b)),history)
            result['hcw_clean'] += rank(frozen_hcw(vision,b),old)
    result.update(local=report(good),unregistered=report(bad))
    return result


def aggregate(rows):
    r = list(rows.values())
    total = {k:sum(t[k] for t in r) for k in ('tests','aligned','forks','queries','clean',
                                              'shifted','initial','hcw','hcw_clean')}
    for k in ['local','unregistered']:
        total[k] = report(torch.tensor([[t[k][j] for j in ('tp','fp','fn')] for t in r]).sum(0))
    for k in ['mse','swapped','no_choice']:
        total[k] = sum(t[k]*t['forks'] for t in r)/total['forks']
    return total


@torch.no_grad()
def main(split):
    assert split in ('valid','held') and __debug__
    torch.set_num_threads(4)
    torch.manual_seed(60173)
    initial,net = Compare().eval(),Compare().eval()
    folder = D/'comparison'
    meta = json.loads((folder/'fit.json').read_text())
    assert digest(parent)==meta['parent'] and digest(D/'clips.json')==meta['manifest']
    assert len(meta['epochs'])==24 and digest(folder/'last.pt')==meta['sha256']
    net.load_state_dict(torch.load(folder/'last.pt',map_location='cpu',weights_only=True))
    out = folder/f'{split}.json'
    if out.exists():
        raise FileExistsError(out)
    vision = load().vision.eval()
    torch.manual_seed(66100)
    rows = {name:evaluate(net,initial,vision,inputs) for name,inputs in episodes(split)}
    summary = aggregate(rows)
    runs = json.loads((D/'clips.json').read_text())['rows']
    expected = [r for r in runs if r['split']==split]
    assert len(rows)==(6 if split=='held' else 4)
    assert summary['forks']==sum(r['forks'] for r in expected)
    out.write_text(json.dumps(dict(model=meta['sha256'],summary=summary,rows=rows),indent=2))
    print(split,summary)


if __name__=='__main__':
    main(sys.argv[1])
