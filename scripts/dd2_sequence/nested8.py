"""Round 8: a tile-local 8x8 expression with causal, pre-encoder silence."""
import torch
from torch import nn
from torch.nn import functional as F
from event_cache import T, K
from compare6 import Gate


def neighbors(x):
    # No coordinates or wraparound at screen boundaries.
    return F.max_pool2d(x.reshape(-1,1,6,8),3,1,1).reshape_as(x)


def augment(x,a,y,hud):
    # Same geometric and photometric transform through a window. No absolute
    # position, hue or HUD features; whole-tile translations also move labels.
    offset = tuple(torch.randint(-2,3,(2,)).tolist())
    def move(v):
        return v.unflatten(2,(6,8)).roll(offset,(2,3)).flatten(2,3)
    contrast = torch.rand(len(x),1,1,1)*.4+.8
    sign = torch.randint(2,(len(x),1,1,1))*2-1
    x = (move(x)-.5)*sign*contrast+.5
    return x,a,move(y),hud


class Nested(nn.Module):
    def __init__(self):
        super().__init__()
        self.wake = nn.Sequential(nn.Linear(4,12),Gate(),nn.Linear(12,1))
        self.encode = nn.Sequential(nn.Linear(64,96),Gate(),nn.Linear(96,128))
        self.proposal = nn.Linear(128,64)
        self.left = nn.Linear(128,64)
        self.right = nn.Linear(128,64)
        self.readout = nn.Sequential(nn.Linear(64+16,32),Gate(),nn.Linear(32,2))

    def relation(self,patch,previous):
        # Unsigned local contrast is invariant to inversion. Bound the two
        # operators; the right operand is the completed inner expression.
        u = 6*(patch-patch.mean(-1,keepdim=True)).abs()
        z = F.normalize(self.encode(u),dim=-1)*6
        value = self.proposal(z).unflatten(-1,(8,8))
        left = self.left(z).tanh().unflatten(-1,(8,8))
        right = self.right(z).tanh().unflatten(-1,(8,8))
        old = previous.unflatten(-1,(8,8))
        return torch.tanh((left@value-old@right)*.45).flatten(-2)

    def forward(self,x,action,mode='sparse'):
        # No time pooling: at step t only observations up to t are available.
        # 'masked' uses the same hard decisions but computes all proposals.
        if mode not in ('sparse','masked','dense','single','periodic','ablate'):
            raise ValueError(mode)
        state = x.new_zeros(len(x),K,64)
        prior = x.new_zeros(len(x),K)
        outputs,used,gates = [],[],[]
        for t in range(x.shape[1]):
            now = x[:,t]
            if t and mode not in ('single','dense','periodic'):
                delta = (now-x[:,t-1]).abs()
                motion = (delta.mean(-1)*15).clamp_max(3)
                cues = torch.stack((motion,neighbors(motion),prior,delta.amax(-1)*2),-1)
                logit = self.wake(cues).squeeze(-1)
                prior = motion
                active = logit>=0
            else:
                logit = torch.zeros_like(prior)
                active = torch.full_like(prior,mode!='periodic' or t%3==0,dtype=torch.bool)
            if mode in ('single','ablate'):
                state = torch.zeros_like(state)
            if mode in ('sparse','periodic','ablate') and t:
                # Gather before encoding. Silent sites keep the exact old value.
                ids = active.flatten().nonzero().flatten()
                old = state.flatten(0,1)
                update = self.relation(now.flatten(0,1).index_select(0,ids),old.index_select(0,ids))
                state = old.index_copy(0,ids,update).view_as(state)
            else:
                prop = self.relation(now,state)
                if mode=='masked' and t:
                    # Straight-through wake estimator for the joint objective.
                    soft = logit.sigmoid()
                    mask = active.float()+(soft-soft.detach())
                    state = torch.lerp(state,prop,mask.unsqueeze(-1))
                else:
                    state = prop
            a = action[:,t,None,:].expand(-1,K,-1)
            outputs.append(self.readout(torch.cat((state,a),-1)))
            used.append(active)
            gates.append(logit)
        return torch.stack(outputs,1),torch.stack(used,1),torch.stack(gates,1)


def objective(net,batch,single):
    x,a,y,hud = batch
    mode = 'single' if single else 'masked'
    out,_,g = net(x,a,mode)
    # Predict next local change and the onset of a previously quiet region.
    onset = y[:,1:] & ~y[:,:-1]
    bce = F.binary_cross_entropy_with_logits
    error = bce(out[...,0],y.float(),pos_weight=x.new_tensor(3.))
    start = bce(out[:,1:,:,1],onset.float(),pos_weight=x.new_tensor(10.))
    loss = error+.4*start
    if not single:
        # Missed future change on a HUD event costs more. No HUD at inference.
        weight = 1.+3*onset.float()+3*hud[:,1:].any(-1,keepdim=True)*y[:,1:]
        wake = bce(g[:,1:],y[:,1:].float(),weight=weight,pos_weight=x.new_tensor(3.))
        rate = g[:,1:].sigmoid().mean()
        loss = loss+.32*wake+.16*rate
    return loss
