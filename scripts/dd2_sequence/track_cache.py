"""Round 7. Mine *proxy* tracks from visible playfield only, never from NES object data."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from compare6 import D, digest, parent, raw_episode, pack, FORK

ROOT = D/'tracks'
SIDE = 16
Y,X = torch.meshgrid(torch.arange(21),torch.arange(29),indexing='ij')
CENTERS = torch.stack([Y.flatten(),X.flatten()],1)*4+8
DIST = (CENTERS[:,None]-CENTERS[None]).abs().amax(-1)
N = len(CENTERS)


def windows(x):
    # A view, not a materialized list of all candidate RGB crops.
    return x.unfold(-2,SIDE,4).unfold(-2,SIDE,4).permute(0,2,3,1,4,5)


def proxy(x):
    g = F.avg_pool2d(x.float().mean(1,keepdim=True),2)
    v = F.unfold(g,8,stride=2).transpose(1,2)
    return F.normalize(v-v.mean(-1,keepdim=True),dim=-1)


def mutual(u,v):
    sim = torch.bmm(u,v.transpose(1,2))
    sim.masked_fill_(DIST>12,-2.)
    val,j = sim.topk(2,dim=2)
    top = j[:,:,0]
    reverse = sim.argmax(1).gather(1,top)
    ok = (reverse==torch.arange(N)) & (val[:,:,0]>.52) & (val[:,:,0]-val[:,:,1]>.04)
    return top,ok


def tracks(frames):
    # Two consecutive forward/backward checks. No first-to-last score is used as a label.
    u,v,w = [proxy(f) for f in frames]
    mid,first = mutual(u,v)
    end,second = mutual(v,w)
    final = end.gather(1,mid)
    ok = first & second.gather(1,mid) & (mid!=final) & (final!=torch.arange(N))
    b,i = ok.nonzero(as_tuple=True)
    if not len(b):
        return None
    j,k = mid[b,i],final[b,i]
    # Eight candidates: target, old position and six local distractors. Shuffle before scoring.
    near = DIST[i].clone()
    near.scatter_(1,torch.stack([i,k],1),10000)
    decoys = near.topk(6,largest=False).indices
    dest = torch.cat([k[:,None],i[:,None],decoys],1)
    ids = torch.cat([i[:,None],j[:,None],dest],1)
    tiles = []
    for f,index in zip(frames,(ids[:,:1],ids[:,1:2],ids[:,2:])):
        tiles.append(windows(f)[b[:,None],index//29,index%29])
    return torch.cat(tiles,1),ids,b


def cache(row):
    folder = D/'clips'/row['key']
    x,_ = raw_episode(folder)
    forks = np.fromfile(folder/'forks.bin',dtype=FORK)
    steps = forks['step'].astype('int64')
    n = len(steps)
    assert np.array_equal(steps,np.arange(32,row['steps'],40))
    def rgb(idx):
        return torch.tensor(np.rint(x[idx,:,:96]/4.).astype('uint8'))
    pre,before = rgb(steps),rgb(steps-1)
    arms = torch.tensor(forks['arms']['button'].astype('int64'))
    assert not arms[:,0].any() and (arms[:,1]!=arms[:,2]).any(1).all()
    raw = np.fromfile(folder/'fork_rgb.u8','u1').reshape(n,3,6,3,120,128)
    a = torch.tensor(raw[:,:,:,:,:96])
    # Predict action-vs-wait differences at +8/+16/+32 from PRE-action information only.
    effects = (a[:,1:,[1,3,5]].float()-a[:,:1,[1,3,5]].float()).abs()
    changed = effects.reshape(n,2,3,3,12,8,16,8).mean((3,5,7))>=5
    clips = [pre[:,None].expand(-1,3,-1,-1,-1).flatten(0,1)]
    clips += [a[:,:,tick].flatten(0,1) for tick in [1,3,4,5]]
    all_tracks = []
    for start in (0,2):
        for offset in range(0,n*3,24):
            t = tracks([f[offset:offset+24] for f in clips[start:start+3]])
            if t is not None:
                tiles,ids,b = t
                origin = torch.stack([(b+offset)//3,(b+offset)%3,torch.full_like(b,start)],1)
                all_tracks.append((tiles,ids,origin))
    tiles,ids,origin = [torch.cat(z) for z in zip(*all_tracks)]
    assert len(tiles)>0 and not (ids[:,1]==ids[:,2]).any()
    return dict(tiles=tiles,ids=ids,origin=origin,pre=pre,before=before,
                buttons=pack(arms[:,1:]),changed=changed)


def manifest():
    info = json.loads((D/'clips.json').read_text())
    assert info['model']==digest(parent) and info['ticks']==[4,8,12,16,24,32]
    return info['rows']


def prepare(split):
    if split not in ('train','valid','held') or not __debug__:
        raise ValueError(split)
    torch.set_num_threads(4)
    out = ROOT/split
    out.mkdir(parents=True)
    counts = {}
    for row in manifest():
        if row['split']!=split:
            continue
        batch = cache(row)
        key = row['key']
        path = out/(key+'.pt')
        torch.save(batch,path)
        counts[key] = dict(tracks=len(batch['tiles']),forks=len(batch['pre']),sha256=digest(path))
        print(key,len(batch['tiles']),len(batch['pre']),flush=True)
    (out/'index.json').write_text(json.dumps(counts,indent=2))


if __name__=='__main__':
    for split in sys.argv[1:]:
        prepare(split)
