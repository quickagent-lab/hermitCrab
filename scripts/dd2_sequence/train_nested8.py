"""Train matched current-frame and recurrent heads. Freeze last epoch only."""
import copy
import json
import time
import torch
from event_cache import ROOT, digest, parent, read
from nested8 import Nested, augment, objective

SEED = 86051
EPOCHS = 10


def data(split):
    return tuple(torch.cat(v) for v in zip(*(p for _,p in read(split))))


def batches(d,training):
    order = torch.randperm(len(d[0])) if training else torch.arange(len(d[0]))
    for ids in order.split(64):
        group = tuple(v[ids] for v in d)
        yield augment(*group) if training else group


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    root = ROOT/'last'
    root.mkdir()
    train,valid = data('train'),data('valid')
    start = time.perf_counter()
    initial = Nested()
    models = [copy.deepcopy(initial) for _ in range(2)]
    optim = [torch.optim.AdamW(m.parameters(),lr=.002) for m in models]
    report = dict(parent=digest(parent),seed=SEED,epochs=[],train=len(train[0]),valid=len(valid[0]))
    for epoch in range(EPOCHS):
        metrics = {}
        for split,d in [('train',train),('valid',valid)]:
            training = split=='train'
            total = torch.zeros(2)
            with torch.set_grad_enabled(training):
                for batch in batches(d,training):
                    for i,(net,opt) in enumerate(zip(models,optim)):
                        net.train(training)
                        loss = objective(net,batch,i==0)
                        total[i] += loss.detach()*len(batch[0])
                        if training:
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                            opt.step()
            metrics[split] = (total/len(d[0])).tolist()
        report['epochs'].append(metrics)
        print(epoch+1,metrics,round(time.perf_counter()-start,2),flush=True)
    for name,net in zip(('single','nested'),models):
        file = root/(name+'.pt')
        weights = net.state_dict()
        torch.save(weights,file)
        check = torch.load(file,weights_only=True,map_location='cpu')
        assert all(torch.equal(t,check[k]) for k,t in weights.items())
        changed = sum(int((t!=initial.state_dict()[k]).sum()) for k,t in weights.items())
        report[name] = dict(sha256=digest(file),changed=changed,parameters=sum(t.numel() for t in weights.values()))
    assert digest(parent)==report['parent']
    (root/'fit.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
