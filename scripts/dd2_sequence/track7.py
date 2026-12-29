"""Short-term correspondence and pre-action visual effect, offline CPU heads only."""
import json
import os
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from compare6 import D, Compare, Gate, digest, distort, parent
from track_cache import ROOT, manifest

SEED = 71237
EPOCHS = 14


def base():
    file = Path(os.getenv('DD2_COMPARE6',D.parent/'dd2-round6'/'comparison'/'last.pt'))
    assert digest(file)=='05d7ae7e9cd447b30f3607a5839d28baff6c8797826eafd8d351568b67f45d5a'
    net = Compare().eval().requires_grad_(False)
    net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
    return net


def read(split):
    index = json.loads((ROOT/split/'index.json').read_text())
    assert set(index)=={r['key'] for r in manifest() if r['split']==split}
    for key,meta in index.items():
        f = ROOT/split/(key+'.pt')
        assert digest(f)==meta['sha256']
        t = torch.load(f,map_location='cpu',weights_only=True)
        # Remove large synchronized pans (hundreds of correspondences at once).
        _,group,num = t['origin'].unique(dim=0,return_inverse=True,return_counts=True)
        use = num[group]<=32
        for name in ['tiles','origin','ids']:
            t[name] = t[name][use]
        t['raw'] = int(len(use))
        yield key,t


def appearance(net,tiles,aug):
    # No absolute/relative location, timestamps, actions or branch id in this representation.
    x = tiles.reshape(-1,3,16,16).float()/255
    if aug:
        x = distort(x.permute(0,2,1,3)).permute(0,2,1,3)
    blocks = x.reshape(-1,3,2,8,2,8).permute(0,2,4,1,3,5).reshape(-1,4,3,64)
    return net.encode(blocks).flatten(1)*.5


def shuffle(tiles):
    p = torch.rand(len(tiles),8).argsort(1)
    query = tiles[:,:2]
    return torch.cat([query,tiles[torch.arange(len(tiles))[:,None],2+p]],1),p.argmin(1)


class Track(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(128,96),Gate(),nn.Linear(96,128))
        self.join = nn.Sequential(nn.Linear(3*128,96),Gate(),nn.Linear(96,128))

    def code(self,x):
        return F.normalize(self.encode(x*6),dim=-1)

    def forward(self,x):
        h = self.code(x)
        before,mid = h[:,0],h[:,1]
        pair = torch.cat([before,mid,mid-before],-1)
        joint = F.normalize(self.join(pair*6),dim=-1)
        # Compare two observations vs. missing middle vs. last observation only.
        query = torch.stack([joint,before,mid],1)
        return torch.bmm(query,h[:,2:].transpose(1,2))


def ranking(scores,label):
    n = len(scores)
    mask = F.one_hot(label,8).bool()[:,None,:]
    true = scores.masked_fill(~mask,-2.).amax(2)
    hard = scores.masked_fill(mask,-2.).amax(2)
    return (F.relu(.25+hard-true).square()+.05*(1-true)).mean()


def grid(net,track,frame,aug=False):
    # One centered crop per 8x8 output cell, with reflected edges.
    image = F.pad(frame.float(),(4,4,4,4),mode='reflect')
    x = F.unfold(image,16,stride=8).transpose(1,2)
    return track.code(appearance(net,x,aug)).reshape(-1,12,16,128).permute(0,3,1,2)


class Effect(nn.Module):
    def __init__(self):
        super().__init__()
        self.look = nn.Sequential(nn.Conv2d(256,32,1),Gate(),nn.Conv2d(32,24,3,padding=1))
        self.head = nn.Sequential(nn.Conv2d(40,32,1),Gate(),nn.Conv2d(32,3,1))

    def forward(self,pre,last,buttons):
        z = self.look(4*torch.cat([pre,pre-last],1))
        z = z[:,None].expand(-1,2,-1,-1,-1)
        c = buttons[:,:,:,None,None].expand(-1,-1,-1,12,16)
        return self.head(torch.cat([z,c],2).flatten(0,1)).reshape(-1,2,3,12,16)


def state(net,track,pre,last,aug):
    with torch.no_grad():
        z = grid(net,track,torch.cat([pre,last]),aug)
        return z.chunk(2)


def shift(x,offset):
    return x.roll(offset,(-2,-1))


def effect_loss(head,z,old,buttons,changed,aug):
    if aug:
        offset = tuple(torch.randint(-3,4,(2,)).tolist())
        z,old,changed = [shift(v,offset) for v in (z,old,changed)]
    logits = head(z,old,buttons)
    target = changed.float()
    bce = F.binary_cross_entropy_with_logits(logits,target,pos_weight=torch.tensor(12.))
    delta = target[:,0]-target[:,1]
    pair = F.relu(.6-(logits[:,0]-logits[:,1])*delta).square()*delta.abs()
    return bce+.2*pair.sum()/delta.abs().sum().clamp_min(1)
