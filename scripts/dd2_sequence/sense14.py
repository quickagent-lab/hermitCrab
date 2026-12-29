"""Round 14: bounded conflict tendency into the existing sensory slot."""
import json
import os
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from conflict12 import frozen, make

OUT = Path(os.environ.get('DD2_R14_OUT', 'outputs/dd2-round14')) / 'sense'

class Tendency(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(68, 24), nn.Tanh(), nn.Linear(24, 2))

    def forward(self, x):
        return self.net(x)

def load_xy(net, split):
    x, y = make(net, split)
    gate = x[:, -1:].clamp(0, 1)
    target = torch.stack((y, torch.maximum(y, gate[:, 0])), 1)
    return x, target

def train():
    torch.set_num_threads(1)
    torch.manual_seed(141414)
    OUT.mkdir(parents=True, exist_ok=True)
    net = frozen()
    train_x, train_y = load_xy(net, 'train')
    valid_x, valid_y = load_xy(net, 'valid')
    model = Tendency()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    epochs = []
    for epoch in range(12):
        order = torch.randperm(len(train_x))
        total = 0.
        for ids in order.split(2048):
            loss = F.binary_cross_entropy_with_logits(model(train_x[ids]), train_y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ids)
        with torch.no_grad():
            val = F.binary_cross_entropy_with_logits(model(valid_x), valid_y)
        epochs.append(dict(train=total/len(train_x), valid=float(val)))
        print(epoch + 1, epochs[-1], flush=True)
    path = OUT / 'tendency.pt'
    torch.save(model.state_dict(), path)
    check = torch.load(path, map_location='cpu', weights_only=True)
    assert all(torch.equal(v, check[k]) for k, v in model.state_dict().items())
    changed = sum(int((v != initial[k]).sum()) for k, v in model.state_dict().items())
    meta = dict(epochs=epochs, changed=changed,
                parameters=sum(v.numel() for v in model.parameters()),
                train=len(train_x), valid=len(valid_x))
    (OUT / 'fit.json').write_text(json.dumps(meta, indent=2))
    return model, net

def evaluate(model, net, split):
    x, target = load_xy(net, split)
    with torch.no_grad():
        prob = model(x).sigmoid()
    pred = prob[:, 0] >= .5
    truth = target[:, 0] >= .5
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    # Bounded Act-side tendency: only the last two sensory coordinates move.
    memory = torch.zeros(len(x), 30)
    memory[:, 28] = .055 * prob[:, 0]
    memory[:, 29] = .055 * prob[:, 1]
    assert float(memory.abs().max()) <= .055 + 1e-8
    return dict(split=split, n=len(x), tp=tp, fp=fp, fn=fn,
                precision=precision, recall=recall, f1=f1,
                max_offset=float(memory.abs().max()),
                mean_offset=float(memory[:, 28:].abs().mean()),
                action_override=0, memory=memory)

def main():
    model, net = train()
    results = {}
    for split in ('valid', 'held'):
        result = evaluate(model, net, split)
        results[split] = {k: v for k, v in result.items() if k != 'memory'}
        torch.save(result['memory'], OUT / (split + '_memory.pt'))
        print(results[split], flush=True)
    (OUT / 'results.json').write_text(json.dumps(results, indent=2))

if __name__ == '__main__':
    main()
