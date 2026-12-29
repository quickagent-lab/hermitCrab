"""A learned per-tile history decision at every eighth observation. No HUD input."""
import torch
from torch import nn
from compare6 import Gate
from factor10 import K, T, compose, predict, update, prepare

CLEAR, KEEP, REPLAY = range(3)
SPAN = 4


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        # Predict excess error cost of keep/replay vs clear. Zero is the anchor.
        self.route = nn.Sequential(nn.Linear(64*2+16+6,48),Gate(),nn.Linear(48,2))

    def forward(self,cues):
        gap = self.route(cues)
        return torch.cat((torch.zeros_like(gap[...,:1]),gap),-1)


def cues(x,a,ops):
    # Only the first observation and pending action of this window plus
    # observed past. No future cues or predicted outcomes enter the selector.
    mask,lv,_ = ops
    curr = x[1:,0]
    delta = (curr-x[:-1,-1]).abs()
    recent = x[:-1,-SPAN:]
    scale = torch.stack((delta.mean(-1)*10,delta.amax(-1),
                         recent.diff(dim=1).abs().mean((1,3))*10,
                         (curr-x[:-1,0]).abs().mean(-1)*10,
                         mask[:-1,-SPAN:].float().sum(1)/SPAN,
                         (curr-curr.mean(-1,keepdim=True)).abs().mean(-1)*5),-1)
    fresh = torch.tanh(lv[1:,0]*.45).flatten(-2)
    action = a[1:,0,None,:].expand(-1,K,-1)
    return torch.cat((fresh,action,scale),-1)


def rebuild(ops):
    # Recompose cached ordered subexpressions from an empty root, excluding
    # all evidence older than the previous four steps. No new pixel encoding.
    mask,lv,right = ops
    z = torch.zeros_like(lv[...,0,:,:,:])
    for t in range(T-SPAN,T):
        z = update(z,mask[...,t,:],lv[...,t,:,:,:],right[...,t,:,:,:])
    return z


def apply_window(ops,previous):
    mask,lv,right = ops
    state = previous
    result = []
    for t in range(T):
        state = update(state,mask[...,t,:],lv[...,t,:,:,:],right[...,t,:,:,:])
        result.append(state)
    return torch.stack(result,-4)


def sequential(net,selector,x,a,ops,mode='learned'):
    if mode not in ('learned','no_replay','no_keep','replay_only','shuffle','clear','keep'):
        raise ValueError(mode)
    hints = cues(x,a,ops)
    previous = torch.zeros_like(ops[1][0,0])
    states,chosen = [],[]
    for i in range(len(a)):
        choice = torch.zeros(K,dtype=torch.long)
        if i:
            if mode in ('clear','keep','replay_only'):
                choice.fill_({'clear':CLEAR,'keep':KEEP,'replay_only':REPLAY}[mode])
            else:
                # For the negative control, break spatial correspondence of history only.
                old = previous.roll(17,0) if mode=='shuffle' else previous
                feature = torch.cat((hints[i-1],old.flatten(-2)),-1)
                scores = selector(feature)
                if mode=='no_replay':
                    scores[:,REPLAY] = float('inf')
                if mode=='no_keep':
                    scores[:,KEEP] = float('inf')
                choice = scores.argmin(-1)
            if mode=='shuffle':
                previous = previous.roll(17,0)
            previous = torch.where((choice==KEEP)[:,None,None],previous,torch.zeros_like(previous))
            ids = (choice==REPLAY).nonzero().flatten()
            if len(ids):
                if mode=='shuffle':
                    source = (ids-17)%K
                else:
                    source = ids
                history = tuple(v[i-1].index_select(1,source) for v in ops)
                previous[ids] = rebuild(history)
            chosen.append(choice)
        block = apply_window(tuple(v[i] for v in ops),previous)
        states.append(block)
        previous = block[-1]
    return predict(net,torch.stack(states),a),torch.stack(chosen)


def training_examples(net,x,a,y,hud):
    # Round 11 keeps the same causal counterfactuals; urgency is applied by the trainer.
    # Counterfactual supervision under the same future actions. Vary the prior
    # conclusion (reset, long carry) to expose the selector to both contexts.
    ops = prepare(net,x,True)
    hint = cues(x,a,ops)
    prev_ops = tuple(v[:-1] for v in ops)
    this_ops = tuple(v[1:] for v in ops)
    zero = torch.zeros_like(ops[1][:-1,0])
    short = apply_window(prev_ops,zero)[:,-1]
    long = []
    h = torch.zeros_like(short[0])
    for i in range(len(short)):
        h = apply_window(tuple(v[i] for v in ops),h)[-1]
        long.append(h)
    rebuild_state = rebuild(prev_ops)
    def cost(history):
        out = predict(net,apply_window(this_ops,history),a[1:])
        # Penalize missed changes more than false alarms. HUD affects labels only.
        def risk(logit,target):
            return torch.where(target,1.35*(logit<0),.65*(logit>=0))
        loss = risk(out[...,0],y[1:])
        loss[:,1:] += .2*risk(out[:,1:,:,1],y[1:,1:]&~y[1:,:-1])
        loss *= 1.+hud[1:].any(-1,keepdim=True).float()
        return loss.sum(1)
    anchor = cost(zero)
    replay_gap = cost(rebuild_state)-anchor
    for previous in (short,torch.stack(long)):
        keep_gap = cost(previous)-anchor
        value = torch.stack((keep_gap,replay_gap),-1)
        features = torch.cat((hint,previous.flatten(-2)),-1)
        yield features.flatten(0,1),value.flatten(0,1)
