"""Round 9: exact, ordered expression sharing for the frozen round-8 predictor.

Node 0 is the empty conclusion. Every other node is apply(parent, leaf);
the leaf computes both L@V and R, never a whole context-free conclusion.
"""
from pathlib import Path
import json
import os
import torch
from torch.nn import functional as F
from event_cache import K, D, parent, digest
from nested8 import Nested, neighbors

WEIGHTS = '4b136563a7b98c146547e952dcb301ee659bac9b85b644d35420830d69ac099d'
ROOT = D/'graph'


def frozen():
    path = Path(os.getenv('DD2_NESTED8',D.parent/'dd2-round8'/'events'/'last'/'nested.pt'))
    if digest(path)!=WEIGHTS:
        raise ValueError('wrong expression weights')
    fit = json.loads((path.parent/'fit.json').read_text())
    assert fit['parent']==digest(parent)
    model = Nested().eval().requires_grad_(False)
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return model


def gates(net,x):
    # Vectorize the causal gate over consecutive observations, not across resets.
    delta = (x[1:]-x[:-1]).abs()
    motion = (delta.mean(-1)*15).clamp_max(3)
    prior = F.pad(motion,(0,0,1,0))[:-1]
    cue = torch.stack((motion,neighbors(motion),prior,delta.amax(-1)*2),-1)
    return F.pad(net.wake(cue).squeeze(-1)>=0,(0,0,1,0),value=True)


def operands(net,patch):
    # Reuse the model's actual patch projection; never pool similar keys.
    u = 6*(patch-patch.mean(-1,keepdim=True)).abs()
    z = F.normalize(net.encode(u),dim=-1)*6
    val = net.proposal(z).view(-1,8,8)
    left = net.left(z).tanh().view(-1,8,8)
    return left@val,net.right(z).tanh().view(-1,8,8)


def compose(old,lv,right):
    return torch.tanh((lv-old@right)*.45)


class Expressions:
    def __init__(self,x,mask,share=True):
        # All interning keys use actual bytes or exact child IDs, never distance.
        self.mask = mask
        raw = x[mask].contiguous()
        values,first,ids = {},[],[]
        for i,row in enumerate(raw.numpy()):
            key = row.tobytes()
            if not share or key not in values:
                values[key] = len(first)
                first.append(i)
            ids.append(values[key])
        self.leaves = raw[first]
        self.work = len(ids)
        self.roots = torch.empty_like(mask,dtype=torch.long)
        self.steps = []
        self.pairs = [(0,-1)]
        prev = [0]*K
        pairs = {}
        roots = self.roots.numpy()
        stream = iter(ids)
        for t,flags in enumerate(mask.tolist()):
            start = len(self.pairs)
            for col,used in enumerate(flags):
                if not used:
                    continue
                key = (prev[col],next(stream))
                if not share or key not in pairs:
                    pairs[key] = len(self.pairs)
                    self.pairs.append(key)
                prev[col] = pairs[key]
            roots[t] = prev
            if len(self.pairs)>start:
                self.steps.append((start,len(self.pairs)))
        self.links = torch.tensor(self.pairs,dtype=torch.long)

    def run(self,net,a):
        self.lv,self.right = operands(net,self.leaves)
        states = self.lv.new_zeros(len(self.pairs),8,8)
        for start,end in self.steps:
            p,j = self.links[start:end].T
            states[start:end] = compose(states[p],self.lv[j],self.right[j])
        self.states = states
        history = states[self.roots].flatten(-2)
        return net.readout(torch.cat((history,a[:,None,:].expand(-1,K,-1)),dim=-1))

    def path(self,node):
        # Iterative: real chains can exceed Python's recursion limit.
        result = []
        while node:
            result.append(node)
            node = self.pairs[node][0]
        return result[::-1]

    def revise(self,t,col,replacement):
        # Correct one post-gate observation in one version only, not every
        # use of its shared leaf. Only its active descendants need reevaluation.
        if not self.mask[t,col]:
            raise ValueError('not an active observation')
        branch = self.roots[:,col].clone()
        index = {key:i for i,key in enumerate(self.pairs)}
        extra = []
        links = []
        current = int(branch[t-1]) if t else 0
        new = int(replacement)
        if not 0<=new<len(self.leaves):
            raise ValueError('unknown leaf')
        base = len(self.states)
        cursor = t
        for j in self.mask[t:,col].nonzero().flatten().tolist():
            row = t+j
            leaf = new if not j else self.pairs[int(self.roots[row,col])][1]
            key = (current,leaf)
            if key not in index:
                parent_state = self.states[current] if current<base else extra[current-base]
                index[key] = base+len(extra)
                extra.append(compose(parent_state,self.lv[leaf],self.right[leaf]))
                links.append(key)
            branch[cursor:row] = current
            current = index[key]
            cursor = row
        branch[cursor:] = current
        states = torch.cat((self.states,torch.stack(extra))) if extra else self.states
        return branch,states[branch],links

    def checkpoint(self,x,a,path,episode):
        # The two trailing inputs carry the gate's motion context. Old graph
        # IDs remain available for provenance even without re-encoding them.
        if len(x)<2 or len(x)!=len(self.roots) or len(x)!=len(a):
            raise ValueError('checkpoint needs at least two aligned observations')
        self.save(path,x,a,episode)
        state = self.states[self.roots[-1]].clone()
        torch.save(dict(weights=WEIGHTS,source=digest(path),last=state),path.with_suffix('.state'))

    @staticmethod
    def resume(path,net,episode,x,a):
        # Freeze the prefix. Each local child ID extends the prefix namespace;
        # no cached final activation is transplanted into another context.
        state = torch.load(path.with_suffix('.state'),weights_only=True,map_location='cpu')
        if state['weights']!=WEIGHTS or state['source']!=digest(path):
            raise ValueError('checkpoint provenance mismatch')
        data = torch.load(path,weights_only=True,map_location='cpu')
        if data['episode']!=episode or data['version']!=1 or data['weights']!=WEIGHTS:
            raise ValueError('incompatible prefix')
        if not len(x) or len(x)!=len(a):
            raise ValueError('empty or misaligned suffix')
        mask = gates(net,torch.cat((data['x'][-2:],x)))[2:]
        current = state['last']
        roots = data['roots'][-1].clone()
        offset = len(data['links'])
        new_links,outputs = [],[]
        for patch,act,flags in zip(x,a,mask):
            idx = flags.nonzero().flatten()
            ids = roots[idx]
            first = len(new_links)
            for p in ids.tolist():
                new_links.append((p,len(data['leaves'])+len(new_links)))
            roots[idx] = torch.arange(offset+first,offset+len(new_links))
            current[idx] = net.relation(patch[idx],current[idx].flatten(1)).view(-1,8,8)
            outputs.append(net.readout(torch.cat((current.flatten(1),act.expand(K,-1)),1)))
        return torch.stack(outputs),roots,new_links,mask

    def save(self,path,x,a,episode):
        # Store the source, ordered dependencies and per-occurrence provenance.
        # Activations are deliberately disposable. Replay verifies structure.
        torch.save(dict(version=1,weights=WEIGHTS,episode=episode,x=x,action=a,
                        roots=self.roots,links=self.links,mask=self.mask,leaves=self.leaves),path)

    @classmethod
    def load(cls,path,net):
        data = torch.load(path,map_location='cpu',weights_only=True)
        if data['weights']!=WEIGHTS or data['version']!=1:
            raise ValueError('graph version mismatch')
        graph = cls(data['x'],gates(net,data['x']))
        for k in ('roots','links','mask','leaves'):
            if not torch.equal(getattr(graph,k),data[k]):
                raise ValueError('inconsistent graph: '+k)
        return graph,data
