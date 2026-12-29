"""Strict top-1 on shuffled local windows and action-vs-wait localization."""
import sys
import json
from collections import Counter
import torch
from torch.nn import functional as F
from track7 import (D,ROOT,EPOCHS,Track,Effect,base,read,appearance,shuffle,
                    state,digest,parent)
from track_cache import CENTERS


def load_frozen():
    folder = ROOT/'last'
    path = folder/'track.pt'
    fit = json.loads((folder/'fit.json').read_text())
    assert len(fit['identity'])==len(fit['effect'])==EPOCHS
    assert digest(path)==fit['sha256'] and digest(parent)==fit['model']
    assert digest(D/'clips.json')==fit['manifest'] and fit['selection']=='last'
    track,head = Track().eval(),Effect().eval()
    w = torch.load(path,map_location='cpu',weights_only=True)
    track.load_state_dict(w['track'])
    head.load_state_dict(w['effect'])
    return base(),track,head,fit['sha256']


def win(scores,target):
    positive = F.one_hot(target,8).bool()
    return scores.masked_fill(~positive,-1e9).amax(1)>scores.masked_fill(positive,-1e9).amax(1)


def match(net,model,tiles,aug):
    view,label = shuffle(tiles)
    x = appearance(net,view,aug).reshape(len(view),10,128)
    pair,first,mid = model(x).unbind(1)
    old = torch.bmm(x[:,:2],x[:,2:].transpose(1,2))
    scrambled = x.clone()
    scrambled[:,0] = x[:,0].roll(len(x)//2,0)
    scores = dict(round6_first=old[:,0],round6_mid=old[:,1],round6_pair=old.sum(1),
                  joint=pair,first_only=first,mid_only=mid,wrong_history=model(scrambled)[:,0])
    return {k:win(v,label) for k,v in scores.items()}


def motion(ids):
    xy = CENTERS[ids]
    estimated = 2*xy[:,1]-xy[:,0]
    distance = (estimated[:,None]-xy[:,2:]).square().sum(-1)
    return distance[:,0]<distance[:,1:].amin(1)


def attend(net,track,head,batch):
    z,old = state(net,track,batch['pre'],batch['before'],False)
    scores = head(z,old,batch['buttons'])
    target = batch['changed']
    # Among locations changed by exactly ONE alternative, which one did it?
    delta = target[:,0].float()-target[:,1].float()
    diff = scores[:,0]-scores[:,1]
    stats = dict(distinct=int((delta!=0).sum()),right=int((diff*delta>0).sum()),
                 ties=int(((diff==0)&(delta!=0)).sum()),forks=len(scores))
    for k,logits in [('action',scores),('swap',scores.flip(1)),('other_view',head(
            z.roll(1,0),old.roll(1,0),batch['buttons']))]:
        idx = logits.flatten(-2).argmax(-1,keepdim=True)
        valid = target.flatten(-2).any(-1)
        stats['nonempty'] = int(valid.sum())
        stats[k+'_peak'] = int(target.flatten(-2).gather(-1,idx).sum())
        stats[k+'_tp'] = int(((logits>0)&target).sum())
        stats[k+'_positive'] = int((logits>0).sum())
    stats['expected'] = int(target.sum())
    return stats


def evaluate(net,track,head,d):
    ids = d['ids']
    assert (ids[:,2]!=ids[:,0]).all() and (ids[:,2]!=ids[:,1]).all()
    assert (ids[:,2:].sort(1).values.diff(dim=1)>0).all()
    moving = ids[:,0]!=ids[:,1]
    stats = dict(raw=d['raw'],n=len(ids),continuous=int(moving.sum()),
                 velocity=int(motion(ids).sum()))
    for aug in [False,True]:
        prefix = 'aug_' if aug else 'clean_'
        for k,w in match(net,track,d['tiles'],aug).items():
            stats[prefix+k] = int(w.sum())
            stats[prefix+'continuous_'+k] = int(w[moving].sum())
    stats.update(attend(net,track,head,d))
    return stats


@torch.no_grad()
def audit(split):
    assert split in ('valid','held') and __debug__
    out = ROOT/'last'/(split+'.json')
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    net,track,head,signature = load_frozen()
    torch.manual_seed(67003)
    rows = {k:evaluate(net,track,head,d) for k,d in read(split)}
    totals = Counter()
    for r in rows.values():
        totals.update(r)
    assert len(rows)==(6 if split=='held' else 4)
    with out.open('x') as f:
        json.dump(dict(weights=signature,summary=totals,rows=rows),f,indent=2)
    print(split,dict(totals))


if __name__=='__main__':
    audit(sys.argv[1])
