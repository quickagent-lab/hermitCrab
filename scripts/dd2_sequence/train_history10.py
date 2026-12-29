"""Frozen round-8 vision; train only the no-softmax boundary selector."""
import json
import torch
from torch.nn import functional as F
from history10 import Selector, training_examples
from factor10 import ROOT, read, frozen
from expression9 import WEIGHTS, digest
from nested8 import augment

EPOCHS = 12
SEED = 102103


@torch.no_grad()
def examples(net,split):
    groups = []
    for name,parts in read(split):
        # A single transform through an entire episode keeps motion continuous.
        if split=='train':
            flat = [v.flatten(0,1).unsqueeze(0) for v in parts]
            changed = augment(*flat)
            parts = tuple(v.reshape_as(old) for v,old in zip(changed,parts))
        groups.extend(training_examples(net,*parts))
    return tuple(torch.cat(batch) for batch in zip(*groups))


def train():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    if not __debug__:
        raise ValueError('Keep assertions on')
    target = ROOT/'selector.pt'
    if target.exists():
        raise FileExistsError(target)
    net = frozen()
    model = Selector()
    initial = {k:v.clone() for k,v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    train_data = examples(net,'train')
    valid_data = examples(net,'valid')
    history = []
    for epoch in range(EPOCHS):
        row = {}
        for split,(x,y) in [('train',train_data),('valid',valid_data)]:
            learning = split=='train'
            model.train(learning)
            order = torch.randperm(len(x)) if learning else torch.arange(len(x))
            total = 0.
            with torch.set_grad_enabled(learning):
                for idx in order.split(1024):
                    pred = model(x[idx])[:,1:]
                    loss = F.smooth_l1_loss(pred,y[idx],beta=.5)
                    if learning:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                        opt.step()
                    total += float(loss.detach())*len(idx)
            row[split] = total/len(x)
        print(epoch+1,row,flush=True)
        history.append(row)
    weights = model.state_dict()
    torch.save(weights,target)
    check = torch.load(target,weights_only=True,map_location='cpu')
    assert all(torch.equal(t,check[k]) for k,t in weights.items())
    changed = sum(int((v!=initial[k]).sum()) for k,v in weights.items())
    report = dict(parent=WEIGHTS,sha256=digest(target),seed=SEED,epochs=history,changed=changed,
                  parameters=sum(v.numel() for v in weights.values()),
                  train=len(train_data[0]),valid=len(valid_data[0]))
    (ROOT/'fit.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    train()
