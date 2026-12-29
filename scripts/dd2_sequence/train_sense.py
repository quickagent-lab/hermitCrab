"""Round 4. Fixed epochs; validation is diagnostic, held runs only after export."""
import hashlib
import json
import torch
import torch.nn.functional as F
from sense import D, Sense, policy, load_set, load, parent, resume


def join(items,key):
    return torch.cat([v[key] for v in items])


def forecast_batch(items):
    effects = []
    for item in items:
        j,a,y = item['fork']
        views = item['state'][j,None,:].expand(-1,2,-1)
        effects.append((views.flatten(0,1),a.flatten(0,1),y.flatten(0,1)))
    return [torch.cat(col) for col in zip(*effects)]


def step(opt,loss,params):
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()


def learn_forecast(net,items):
    opt = torch.optim.AdamW(net.forecast.parameters(),lr=.003)
    x,a,y,mask = [join(items,k) for k in ('state','action','y','mask')]
    hx,ha,hy = forecast_batch(items)
    logs = []
    for epoch in range(14):
        stats = []
        for i in torch.randperm(len(x)).split(768):
            # Match intervention vs neutral, independent of natural animation.
            b = torch.randint(len(hx),(96,))
            effect = F.mse_loss(net.predict(hx[b],ha[b])[:,:3],hy[b])
            pred = net.predict(x[i],a[i])[:,3:].reshape(-1,3,3)
            risk = F.mse_loss(pred[mask[i]],y[i][mask[i]])
            step(opt, risk+effect, net.forecast.parameters())
            stats.append([effect.item(),risk.item()])
        logs.append(torch.tensor(stats).mean(0).tolist())
    net.forecast.requires_grad_(False)
    return logs


def intent(y,mask):
    # No constant speed/novelty bonus. Within each horizon prefer safe
    # successes. Only penalize a loop if it persists without a score event.
    gain, harm, loop = y.unbind(-1)
    stuck = (loop-.50).relu()*2
    benefit = gain*(1-harm)
    cost = torch.maximum(harm,(1-gain)*stuck)
    return (benefit-cost)*mask


def adapt_batch(net,brain,items):
    mem = torch.cat([net.memory(t['state'],t['action'],t['repeat']) for t in items])
    y,mask = join(items,'y'),join(items,'mask')
    k = (mem[:,-1]>.40) & mask.any(1)
    h,g,s,a = [join(items,key)[k] for key in ('state','goal','slots','a')]
    ref = torch.cat([policy(brain,u,v,0) for u,v in zip(g.split(256),s.split(256))])
    return h,mem[k],g,s,a,ref,intent(y[k],mask[k])


def ranking(logits,actions,values):
    # Horizon-specific supervision; contradictory outcomes do not disappear by
    # summing into a scalar reward before the margin loss.
    loss = 0.
    for z,a in zip(logits.split([9,7],1),actions.unbind(1)):
        chosen = F.one_hot(a,z.size(1)).bool()
        gap = z[chosen]-z.masked_fill(chosen,-1e6).amax(1)
        miss = (.22-values.sign()*gap[:,None]).relu()
        loss = loss+(values.abs()*F.smooth_l1_loss(miss,torch.zeros_like(miss),reduction='none')).mean()
    return loss


def adapt(net,brain,items):
    h,m,g,s,a,ref,values = adapt_batch(net,brain,items)
    print('active states',len(h),'nonzero credit',int(values.any(1).sum()),flush=True)
    opt = torch.optim.AdamW(net.project.parameters(),lr=.002)
    logs = []
    for epoch in range(6):
        total = 0.
        for idx in torch.randperm(len(h)).split(192):
            delta = net(h[idx],m[idx])
            out = policy(brain,g[idx],s[idx],delta)
            anchor = F.mse_loss(out,ref[idx])
            loss = ranking(out,a[idx],values[idx])+.45*anchor
            step(opt,loss,net.project.parameters())
            total += loss.item()*len(idx)
        logs.append(total/len(h))
        print('act',epoch+1,logs[-1],flush=True)
    return dict(active=len(h),credit=int(values.any(1).sum()),loss=logs)


def signatures(item):
    import numpy as np
    g = np.fromfile(D/'sample'/item['name']/'gray.u8',dtype='u1').reshape(-1,768)
    return [hashlib.blake2b(g[max(0,j-1):j+1],digest_size=16).digest() for j in range(len(g)-1)]


@torch.no_grad()
def evaluate(net,items,seen):
    arms,actual,swap,outcome,null = [],[],[],[],[]
    count = 0
    for item in items:
        sig = signatures(item)
        keep = torch.tensor([i>=32 and v not in seen for i,v in enumerate(sig)])
        j,a,y = item['fork']
        j,a,y = [t[keep[j]] for t in (j,a,y)]
        h = item['state'][j,None,:].expand(-1,2,-1)
        z = net.predict(h,a)[:,:,:3]
        arms.append(y)
        actual.append(z)
        swap.append(z.flip(1))
        count += len(j)
        valid = item['mask'] & keep[:,None]
        for act,target in ((item['action'],outcome),(item['action'].roll(37,0),null)):
            p = net.predict(item['state'],act)[:,3:].reshape(-1,3,3)
            target.append((p-item['y']).square()[valid])
    y = torch.cat(arms)
    return dict(forks=count, effect_mse=F.mse_loss(torch.cat(actual),y).item(),
                swapped_mse=F.mse_loss(torch.cat(swap),y).item(),
                outcomes=torch.cat(outcome).mean(0).tolist(),
                shifted=torch.cat(null).mean(0).tolist())


def main():
    assert resume and not (D/'sense.bin').exists()
    torch.manual_seed(4711)
    torch.set_num_threads(3)
    net = Sense()
    brain = load().eval().requires_grad_(False)
    train = load_set('train')
    views = train+load_set('train','aug')
    fit = dict(parent=hashlib.sha256(parent.read_bytes()).hexdigest(),
               forecast=learn_forecast(net,views), act=adapt(net,brain,views))
    fit['sense_sha256'] = net.export()
    frozen = Sense.restore()
    assert all(torch.equal(x,y) for x,y in zip(net.parameters(),frozen.parameters()))
    seen = set().union(*(signatures(x) for x in train))
    valid = load_set('valid')
    fit['valid'] = evaluate(frozen,valid,seen)
    (D/'sense_fit.json').write_text(json.dumps(fit,indent=2))
    for item in valid:
        seen.update(signatures(item))
    held = evaluate(frozen,load_set('held'),seen)
    (D/'sense_held.json').write_text(json.dumps(held,indent=2))
    print('held',held)


if __name__ == '__main__':
    main()
