import hashlib, json
from train import D, load, pack, Forecast, read_cache, parent, torch, F, np
from data import raw_episode, features, tensors

torch.set_num_threads(2)
roles=['base','normal','zero','shuffle','nodiff']


def signatures(folder):
    x,_=raw_episode(folder)
    ids=[hashlib.blake2b(row,digest_size=16).digest() for row in x]
    return [hashlib.blake2b(a+b,digest_size=16).hexdigest() for a,b in zip(ids,ids[1:])]


@torch.no_grad()
def unroll(net,items,mode):
    # Teacher forcing on recorded *past* actions only. No future frames in this path.
    seqs=[]
    for x,y,t in items:
        a=pack(t[:,80:82].long())
        pa=torch.cat((pack(torch.zeros(1,2,dtype=torch.long)),a[:-1]))
        seqs.append((x,pa))
    q=torch.zeros(len(items),64)
    hs=[]
    acts=[]
    tape=[]
    for j in range(max(len(x) for x,_ in seqs)):
        xp=[(x[min(j,len(x)-1)],pa[min(j,len(x)-1)]) for x,pa in seqs]
        mem=q if mode!='zero' else None
        if mode=='shuffle' and j: mem=tape[(j*7919+17)%j]
        o=net(*[torch.stack(k) for k in zip(*xp)],mem)
        h=o['x_think']
        q=h if j==0 else .7*q+.3*h
        tape.append(q)
        hs.append(h)
        acts.append(torch.cat([o['mv9'],o['sk7']],1))
    return [(torch.stack(hs)[:len(x),i],torch.stack(acts)[:len(x),i]) for i,(x,_) in enumerate(seqs)]


@torch.no_grad()
def evaluate():
    meta=json.loads((D/'fit.json').read_text())
    path=D/'sequence.hvis'
    for f,key in [(path,'weights'),(parent,'parent'),(D/'probe.pt','probe')]:
        assert hashlib.sha256(f.read_bytes()).hexdigest()==meta[key]
    t0=tensors(parent.read_bytes()); t1=tensors(path.read_bytes())
    assert {k:int(np.count_nonzero(t1[k]!=v)) for k,v in t0.items() if not np.array_equal(t1[k],v)}==meta['changed']
    from workspace import prior_hashes
    seen = prior_hashes()
    for i in range(32):seen.update(signatures(D/'sample'/f'train_{i}'))
    keys=[f'held_{i}' for i in range(32,40)]
    held=[read_cache(k) for k in keys]
    masks=[]
    for k in keys:
        sig=signatures(D/'sample'/k)
        # Exclude intro, near-start and exact training transitions. Do not feed labels into history.
        masks.append(torch.tensor([j>=32 and s not in seen for j,s in enumerate(sig)]))
    target=torch.cat([(100*y).sqrt()[m] for (_,y,_),m in zip(held,masks)])
    action=torch.cat([pack(t[:,80:82].long())[m] for (_,_,t),m in zip(held,masks)])
    shuffled=torch.cat([pack(t[:,80:82].long())[m].roll(37,0) for (_,_,t),m in zip(held,masks)])
    pred=Forecast().eval()
    weights=torch.load(D/'probe.pt',weights_only=True)
    result={'count':len(target),'masks':[int(m.sum()) for m in masks],'comparisons':{}}
    net=load(path).eval()
    for tag in roles:
        model=load().eval() if tag=='base' else net
        pred.load_state_dict(weights['frozen' if tag=='base' else 'adapted'])
        inputs=held if tag!='nodiff' else [read_cache(k,'nodiff') for k in keys]
        seq=unroll(model,inputs,tag)
        if tag=='base':
            result['parent_error']=max(float((l-t[:,64:80]).abs().max()) for (_,l),(_,_,t) in zip(seq,inputs))
        state=torch.cat([h[m] for (h,_),m in zip(seq,masks)])
        z=pred(state,action)
        err=F.smooth_l1_loss(z,target,reduction='none').mean(1)
        stats={'loss':float(err.mean()),'per_episode':[float(v.mean()) for v in err.split(result['masks'])],
               'wrong_action':float(F.smooth_l1_loss(pred(state,shuffled),target)),
               'change_mae':float((z.square()/100-target.square()/100).abs().mean())}
        result['comparisons'][tag]=stats
        print(tag,stats,flush=True)
    # Paired linear readouts: identical features, target scale, sample count and ridge regularization.
    # Compare fixed training-only predictors independently of how long the auxiliary MLP was trained.
    records=[read_cache('train_'+str(i)) for i in range(32)]
    def design(seq,items,masks):
        v=torch.cat([h[m] for (h,_),m in zip(seq,masks)])
        a=torch.cat([pack(t[:,80:82].long())[m] for (_,_,t),m in zip(items,masks)])
        return torch.cat((v*4,a,torch.ones(len(v),1)),1).double()
    train_mask=[torch.arange(len(t))>=32 for _,_,t in records]
    truth=torch.cat([(100*y).sqrt()[m] for (_,y,_),m in zip(records,train_mask)]).double()
    for tag,model in [('base',load().eval()),('normal',net)]:
        train_x=design(unroll(model,records,'normal'),records,train_mask)
        hold_x=design(unroll(model,held,'normal'),held,masks)
        reg=torch.eye(train_x.size(1))*.5
        w=torch.linalg.solve(train_x.T@train_x+reg,train_x.T@truth)
        stat=result['comparisons'][tag]
        stat['ridge_held_mse']=float(F.mse_loss(hold_x@w,target.double()))
        if tag=='normal':
            for n,ix in [('action_only',slice(64,None)),('state_only',slice(None,64))]:
                a=train_x[:,ix]
                b=hold_x[:,ix]
                w=torch.linalg.solve(a.T@a+torch.eye(a.size(1))*.5,a.T@truth)
                result[n]=float(F.mse_loss(b@w,target.double()))
    print('ridge',result['comparisons']['normal']['ridge_held_mse'],result['comparisons']['base']['ridge_held_mse'],flush=True)
    return result


if __name__=='__main__':
    score=evaluate()
    (D/'held.json').write_text(json.dumps(score,indent=2))
