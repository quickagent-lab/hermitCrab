"""Round 12: train a causal contradiction detector over frozen nested vision."""
import json
import os
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from event_cache import D, read, rows, build
from nested8 import Nested

OUT = Path(os.environ.get('DD2_R12_OUT', D.parent/'dd2-round12'))/'conflict'
WEIGHTS = '4b136563a7b98c146547e952dcb301ee659bac9b85b644d35420830d69ac099d'


def frozen():
    path = D.parent/'dd2-round8'/'events'/'last'/'nested.pt'
    net = Nested().eval().requires_grad_(False)
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return net


class Conflict(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64+2+1+1,32),nn.ReLU(),nn.Linear(32,1))

    def forward(self,x):
        return self.net(x).squeeze(-1)


def make(net, split):
    xs, ys = [], []
    source = read(split) if split != 'held' else ((r['key'], build(r)) for r in rows('held'))
    for _, parts in source:
        x, action, y, _ = parts
        with torch.no_grad():
            out, used, gates = net(x, action)
        # At t, only current visual and the previous prediction are used.
        # The label says whether the previous conclusion failed at t.
        delta = torch.zeros_like(x)
        delta[:,1:] = (x[:,1:]-x[:,:-1]).abs()
        prev = torch.zeros_like(out)
        prev[:,1:] = out[:,:-1]
        features = torch.cat((x, prev, delta.mean(-1,keepdim=True),
                              gates.unsqueeze(-1)), -1)
        target = torch.zeros_like(out[...,0])
        target[:,1:] = ((out[:,:-1,...,0]>=0) != y[:,1:]).float()
        xs.append(features.reshape(-1,68))
        ys.append(target.reshape(-1))
    return torch.cat(xs),torch.cat(ys)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(121212)
    OUT.mkdir(parents=True, exist_ok=True)
    net = frozen()
    train_x,train_y = make(net,'train')
    valid_x,valid_y = make(net,'valid')
    model = Conflict()
    initial = {k:v.clone() for k,v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    rows=[]
    for epoch in range(12):
        order=torch.randperm(len(train_x))
        total=0.
        for ids in order.split(2048):
            logits=model(train_x[ids])
            loss=F.binary_cross_entropy_with_logits(logits,train_y[ids],pos_weight=torch.tensor(3.))
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            total += float(loss.detach())*len(ids)
        with torch.no_grad():
            val=F.binary_cross_entropy_with_logits(model(valid_x),valid_y)
        rows.append(dict(train=total/len(train_x),valid=float(val)))
        print(epoch+1,rows[-1],flush=True)
    path=OUT/'conflict.pt';torch.save(model.state_dict(),path)
    check=torch.load(path,map_location='cpu',weights_only=True)
    assert all(torch.equal(v,check[k]) for k,v in model.state_dict().items())
    changed=sum(int((v!=initial[k]).sum()) for k,v in model.state_dict().items())
    report=dict(weights=WEIGHTS,epochs=rows,changed=changed,parameters=sum(v.numel() for v in model.parameters()),
                train=len(train_x),valid=len(valid_x))
    (OUT/'fit.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__': main()
