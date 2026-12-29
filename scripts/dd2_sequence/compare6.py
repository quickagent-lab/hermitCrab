"""Offline component comparison. No absolute positions, buttons or time enter the visual index."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from data import D, pack, parent, raw_episode
from round6 import digest
from sense import FORK

H, W = 12, 16
K = H*W
OFFSETS = [(y,x) for y in range(-2,3) for x in range(-2,3)]
# Table for undoing a candidate displacement. Only relative offsets are used.
GRID = torch.arange(K).view(H,W)
BACK = torch.stack([GRID.roll((-dy,-dx),(0,1)).flatten() for dy,dx in OFFSETS])
FWD = BACK.flip(0)


def episodes(split):
    manifest = json.loads((D/'clips.json').read_text())
    assert manifest['model']==digest(parent)
    for row in manifest['rows']:
        if row['split']!=split:
            continue
        f = D/'clips'/row['key']
        x,_ = raw_episode(f)
        forks = np.fromfile(f/'forks.bin',dtype=FORK)
        steps = forks['step'].astype('int64')
        assert np.array_equal(steps,np.arange(32,row['steps'],40))
        acts = torch.tensor(forks['arms']['button'].astype('int64'))
        assert not acts[:,0].any() and (acts[:,1]!=acts[:,2]).any(1).all()
        # Shared pre-action state and two independent actions at 16/56/128 frames.
        future = np.fromfile(f/'fork_rgb.u8',dtype='u1').reshape(len(steps),3,3,3,120,128)
        pre = np.rint(x[steps,: ,:96]/4.).astype('u1')
        before = np.rint(x[steps-1,:,:96]/4.).astype('u1')
        yield row['key'], (torch.from_numpy(pre),torch.from_numpy(before),
                           torch.from_numpy(future[:,:,:,:,:96].copy()),pack(acts[:,1:]))


def patches(x):
    return x.reshape(-1,3,H,8,W,8).permute(0,2,4,1,3,5).reshape(-1,K,3,64).float()/255


def distort(x):
    # Independent photometry per view, never a function of class or action.
    sign = torch.where(torch.rand(len(x),1,1,1)<.5,-1.,1.)
    x = (x-.5)*sign+.5
    x = x*(.7+.5*torch.rand(len(x),1,3,1))
    return (x+.12*torch.rand(len(x),1,3,1)-.06).clamp(0,1)


def move(x,index):
    return x[torch.arange(len(x))[:,None],index]


def align(z,q):
    # Consensus of local correspondences, not a supervised camera/level label.
    sim = torch.bmm(z,q.transpose(1,2))
    votes = sim.gather(2,BACK.T[None].expand(len(z),-1,-1))
    best = F.relu(votes-.60).square().sum(1).argmax(1)
    return best,move(q,BACK[best])


class Gate(nn.Module):
    def forward(self,x):
        return F.relu(x).square()


class Compare(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Sequential(nn.Linear(128,64),Gate(),nn.Linear(64,32))
        self.local = nn.Sequential(nn.Linear(96,64),Gate())
        self.scene = nn.Linear(64,128)
        self.diff = nn.Sequential(nn.Linear(64,32),Gate(),nn.Linear(32,1))
        self.effect = nn.Sequential(nn.Linear(128+64+16,64),Gate(),nn.Linear(64,3))

    def encode(self,x):
        # Inversion-invariant contrast, plus unsigned horizontal edge strength.
        c = x-x.mean(-1,keepdim=True)
        edge = c.reshape(*c.shape[:-1],8,8).diff(dim=-1,prepend=c.reshape(*c.shape[:-1],8,8)[...,:1])
        u = torch.cat([c.abs().mean(2),edge.flatten(-2).abs().mean(2)],-1)
        return F.normalize(self.patch(5*u),dim=-1)

    def history(self,z):
        g = z.reshape(-1,H,W,32)
        rel = torch.cat([g,g.roll(1,1),g.roll(1,2)],-1)
        h = self.local(rel).amax((1,2))
        return F.normalize(self.scene(h),dim=-1)

    def difference(self,z,q):
        return self.diff(torch.cat([(z-q).abs(),z*q],-1)).squeeze(-1)

    def predict(self,z,last,action):
        # Past and intended action only. The wait arm is never a predictor input.
        motion = torch.cat([F.relu(z-last),F.relu(last-z)],-1).amax(1)
        state = torch.cat([self.history(z),motion],1)
        return self.effect(torch.cat([state[:,None].expand(-1,2,-1),action],-1))


def target(wait,arms):
    # Original, unperturbed image evidence, before synthetic registration shifts.
    return torch.log1p((arms.float()-wait[:,None].float()).abs().mean((-1,-2,-3)))/np.log(256.)


def losses(net,pre,last,future,action):
    n = len(pre)
    a = torch.arange(n)
    horizon = torch.randint(3,(n,))
    x = patches(future[a,0,horizon])
    y = patches(future[a,1+torch.randint(2,(n,)),horizon])
    delta = (x-y).abs().mean((2,3))
    idx = torch.randint(len(OFFSETS),(n,))
    z = net.encode(distort(x))
    q = net.encode(move(distort(y),FWD[idx]))
    matched = move(q,BACK[idx])
    dot = (z*matched).sum(2)
    neg = (z*matched.roll(1,0)).sum(2)
    same = delta==0
    other = (x-y.roll(1,0)).abs().mean((2,3))>.07
    corr = ((1-dot)*same).mean() + (F.relu(neg-.30).square()*other).mean()
    logits = net.difference(z,matched)
    change = F.binary_cross_entropy_with_logits(logits,(delta>=5/255).float(),pos_weight=torch.tensor(9.))
    p = net.encode(distort(patches(pre)))
    last = net.encode(distort(patches(last)))
    h,g = net.history(p),net.history(q)
    sim = h@g.T
    hard = sim.masked_fill(torch.eye(n,dtype=torch.bool),-2.).amax(1)
    recall = F.relu(.15+hard-sim.diag()).mean()
    pred = net.predict(p,last,action)
    truth = target(future[:,0],future[:,1:])
    effect = F.mse_loss(pred,truth)
    loss = corr + change + 2*recall + 12*effect
    return loss,torch.stack([corr,change,recall,effect]).detach()
