"""Two fixed-budget stages: local re-identification, then action-conditioned localization."""
import json
import torch
from track7 import (D,ROOT,SEED,EPOCHS,Track,Effect,base,read,appearance,shuffle,
                    ranking,state,effect_loss,parent,digest)


def collect(split):
    rows = [d for _,d in read(split)]
    keys = ['tiles','pre','before','buttons','changed']
    return {k:torch.cat([x[k] for x in rows]) for k in keys}


def fit(module,training,valid,objective):
    opt = torch.optim.AdamW(module.parameters(),lr=.002)
    clock = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00025)
    rows = []
    for epoch in range(EPOCHS):
        pair = []
        for i,(data,n,batch) in enumerate((training,valid)):
            module.train(i==0)
            total = 0.
            with torch.set_grad_enabled(i==0),torch.random.fork_rng(enabled=i==1):
                if i:
                    torch.manual_seed(4563)
                for ids in torch.randperm(n).split(batch):
                    loss = objective(data,ids,i==0)
                    if not i:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(module.parameters(),1.,error_if_nonfinite=True)
                        opt.step()
                    total += loss.item()*len(ids)
            pair.append(total/n)
        rows.append(pair)
        clock.step()
        print(type(module).__name__,epoch+1,*[round(x,6) for x in pair],flush=True)
    return rows


def main():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    result = ROOT/'last'
    result.mkdir()
    net,track,head = base(),Track(),Effect()
    data = [collect(s) for s in ('train','valid')]
    stats = dict(model=digest(parent),manifest=digest(D/'clips.json'),selection='last',
                 tracks=[len(d['tiles']) for d in data],forks=[len(d['pre']) for d in data])
    start = [p.detach().clone() for m in (track,head) for p in m.parameters()]

    def identities(d,ids,training):
        tiles,label = shuffle(d['tiles'][ids])
        x = appearance(net,tiles,True).view(len(ids),10,128)
        return ranking(track(x),label)

    stats['identity'] = fit(track,*[(d,len(d['tiles']),128) for d in data],identities)
    track.eval().requires_grad_(False)

    def effects(d,ids,training):
        z,old = state(net,track,d['pre'][ids],d['before'][ids],training)
        return effect_loss(head,z,old,d['buttons'][ids],d['changed'][ids],training)

    stats['effect'] = fit(head,*[(d,len(d['pre']),32) for d in data],effects)
    weights = result/'track.pt'
    torch.save(dict(track=track.state_dict(),effect=head.state_dict()),weights)
    restored = torch.load(weights,weights_only=True,map_location='cpu')
    params = []
    for name,m,check in [('track',track,Track()),('effect',head,Effect())]:
        check.load_state_dict(restored[name])
        assert all(torch.equal(a,b) for a,b in zip(m.parameters(),check.parameters()))
        params.extend(m.parameters())
    stats.update(sha256=digest(weights),parameters=sum(p.numel() for p in params),
                 changed=sum(int((a!=b).sum()) for a,b in zip(start,params)))
    (result/'fit.json').write_text(json.dumps(stats,indent=2))
    print(stats['sha256'],stats['changed'])


if __name__=='__main__':
    main()
