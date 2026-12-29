"""Frozen visual brain + a trainable, pre-Act sensory slot (round 4)."""
import json
import hashlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from data import D, pack, load, parent
from train import credit_array
from workspace import resume

HORIZONS = (56,224,896)
ARM = np.dtype([('button','u1',(2,)), ('images','u1',(3,768))])
FORK = np.dtype([('step','<u4'), ('arms',ARM,(3,))])


def branches(folder,n):
    rows = np.fromfile(folder/'forks.bin',dtype=FORK)
    idx = rows['step'].astype(np.int64)
    assert np.array_equal(idx,np.arange(32,n,40))
    arms = rows['arms']
    acts = arms['button'].astype(np.int64)
    assert not acts[:,0].any() and (acts[:,1:] != 0).any(-1).all()
    assert (acts[:,1] != acts[:,2]).any(-1).all()
    # Intervention effect at 16, 56 and 128 frames, relative to doing nothing.
    images = arms['images'].astype(np.float32)
    effect = np.abs(images[:,1:]-images[:,:1]).mean(-1)
    target = np.log1p(effect)/np.log(256.)
    return torch.from_numpy(idx), pack(torch.from_numpy(acts[:,1:])), torch.tensor(target,dtype=torch.float32)


def recurrence(gray):
    # Only prior frames, no HUD. Same integer distances as the live Rust path.
    dist = np.full(len(gray),255*768)
    g = gray.astype(np.int16)
    for lag in range(4,min(25,len(g))):
        delta = np.abs(g[lag:]-g[:-lag]).sum(1)
        dist[lag:] = np.minimum(dist[lag:],delta)
    return (dist < .85*768).astype('f')


def ema(x,rate):
    # Independent episodes, exact causal prefix, no wraparound at chunk edges.
    a = np.zeros_like(x)
    val = np.zeros_like(x[0])
    for j in range(len(x)):
        val = (1-rate)*val + rate*x[j]
        a[j] = val
    return a


def targets(t,signals,repeat):
    # Labels only. For each real-time horizon predict score, harm, persistent
    # recurrence separately. Censor incomplete windows at visibility/life breaks.
    times = np.r_[0,t[:,82].cumsum()]
    stops = (t[:,86] == 0) | (signals[:,2] > 0)
    end = np.minimum.accumulate(np.where(stops,np.arange(len(t))+1,len(t))[::-1])[::-1]
    start = np.arange(len(t))
    seen = np.cumsum(np.r_[np.zeros((1,3)),np.c_[signals[:,0],signals[:,1:].sum(1),repeat[1:]]],0)
    ys, masks = [], []
    for span in HORIZONS:
        j = np.searchsorted(times,times[:-1]+span)
        last = np.minimum(j,end)
        z = seen[last]-seen[start]
        z[:,2] /= last-start
        ys.append(z.clip(0,1))
        valid = ((j <= end) & (t[last-1,86]>0)) | (signals[end-1,2] > 0)
        masks.append(valid & (t[:,86]>0) & (start>=32))
    return torch.tensor(np.stack(ys,1),dtype=torch.float32), torch.tensor(np.stack(masks,1))


def episode(name,mode='normal'):
    folder = D/'sample'/name
    t = np.fromfile(folder/'trace.f32',dtype='<f4').reshape(-1,88)
    gray = np.fromfile(folder/'gray.u8',dtype='u1').reshape(-1,768)
    assert len(gray) == len(t)+1 and np.isfinite(t).all()
    state,goal,slots = torch.load(D/'slots'/f'{name}-{mode}.pt',weights_only=True,map_location='cpu')
    a = torch.tensor(t[:,80:82],dtype=torch.long)
    r = recurrence(gray)
    _,sig = credit_array(t,folder)
    y,mask = targets(t,sig,r)
    return dict(name=name,state=state,goal=goal,slots=slots,action=pack(a),a=a,
                repeat=r[:-1],y=y,mask=mask,fork=branches(folder,len(t)))


class Sense(nn.Module):
    def __init__(self):
        super().__init__()
        # A shared representation for visual intervention effects and outcome risks.
        self.forecast = nn.Sequential(nn.Linear(80,48),nn.Tanh(),nn.Linear(48,12),nn.Sigmoid())
        self.project = nn.Sequential(nn.Linear(94,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        nn.init.zeros_(self.project[2].weight)
        nn.init.zeros_(self.project[2].bias)

    def predict(self,state,act):
        return self.forecast(torch.cat((4*state,act),-1))

    @torch.no_grad()
    def memory(self,state,action,repeat):
        prev = torch.cat((action,self.predict(state,action)),1).numpy()
        hist = ema(prev,.125)
        # Observation j is current; the most recent action is j-1, never j.
        past = np.vstack((np.zeros_like(hist[:1]),hist[:-1]))
        return torch.from_numpy(np.column_stack((past,ema(repeat,.25),ema(repeat,.0625))))

    def forward(self,h,mem):
        # Bounded intervention on the Act goal, not a button override. Return
        # exactly to the parent outside sustained visual recurrence.
        gate = (2*(mem[:,-1:]-.40)).clamp(0,1)
        return .055*gate*self.project(torch.cat((4*h,mem),1))

    def export(self):
        path = D/'sense.bin'
        with path.open('xb') as f:
            f.write(b'HSEN0001')
            for p in self.parameters():
                assert torch.isfinite(p).all()
                f.write(p.detach().numpy().astype('<f4').tobytes())
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def restore(cls):
        net = cls()
        raw = (D/'sense.bin').read_bytes()
        assert raw[:8] == b'HSEN0001'
        vals = torch.from_numpy(np.frombuffer(raw[8:],dtype='<f4').copy())
        assert vals.numel() == sum(p.numel() for p in net.parameters()) and torch.isfinite(vals).all()
        nn.utils.vector_to_parameters(vals,net.parameters())
        return net.eval()


def policy(brain,goal,slots,offset):
    x = brain.act_layer(goal+offset,slots)
    return torch.cat((brain.head_mv9(x),brain.head_sk7(x)),1)


def load_set(tag,mode='normal'):
    rows = json.loads((D/'sample.json').read_text())
    return [episode(row['key'],mode) for row in rows if row['key'].startswith(tag+'_')]
