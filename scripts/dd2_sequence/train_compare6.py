"""Fixed budget, last epoch only. Never open held-out images here."""
import json
import torch
from compare6 import Compare, D, digest, episodes, losses, parent


def batch(data):
    return [torch.cat(v) for v in zip(*(t for _,t in data))]


def epoch(net,data,opt=None):
    n = len(data[0])
    order = torch.randperm(n)
    total = torch.zeros(5)
    for i in order.split(32):
        loss,parts = losses(net,*(x[i] for x in data))
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        total += torch.cat([loss.detach()[None],parts])*len(i)
    return (total/n).tolist()


def main():
    torch.set_num_threads(4)
    torch.manual_seed(60173)
    torch.use_deterministic_algorithms(True)
    folder = D/'comparison'
    folder.mkdir()
    model = Compare()
    initial = {k:v.clone() for k,v in model.state_dict().items()}
    train, valid = batch(episodes('train')),batch(episodes('valid'))
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,24,eta_min=.0005)
    rows = []
    for step in range(24):
        fit = epoch(model.train(),train,opt)
        with torch.no_grad(),torch.random.fork_rng():
            torch.manual_seed(817)
            check = epoch(model.eval(),valid)
        rows.append(dict(epoch=step+1,train=fit,valid=check))
        schedule.step()
        print(step+1,'train',round(fit[0],5),'valid',*[round(v,5) for v in check],flush=True)
    path = folder/'last.pt'
    torch.save(model.state_dict(),path)
    fresh = Compare()
    fresh.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(),fresh.parameters()))
    count = sum(p.numel() for p in model.parameters())
    changed = sum((p!=initial[k]).sum().item() for k,p in model.state_dict().items())
    meta = dict(epochs=rows,columns=['total','correspondence','change','history','effect'],
                parent=digest(parent),manifest=digest(D/'clips.json'),parameters=count,
                changed=changed,sha256=digest(path),selection='last')
    (folder/'fit.json').write_text(json.dumps(meta,indent=2))
    print(count,changed,meta['sha256'])


if __name__=='__main__':
    main()
