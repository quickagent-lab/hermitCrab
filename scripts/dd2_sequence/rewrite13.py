"""Round 13: connect conflict locations to expression-graph local rewrite."""
import json
import os
from pathlib import Path
import torch
from event_cache import D, read, rows, build
from nested8 import Nested
from expression9 import Expressions, gates, digest
from conflict12 import Conflict

OUT=Path(os.environ.get('DD2_R13_OUT',D.parent/'dd2-round13'))/'rewrite'
WEIGHTS='4b1361363a7b98c146547e952dcb301ee659bac9b85b644d35420830d69ac099d'
# The actual frozen nested weight is checked from round 8 by expression9.
WEIGHTS='4b136563a7b98c146547e952dcb301ee659bac9b85b644d35420830d69d'


def net_and_conflict():
    net=Nested().eval().requires_grad_(False)
    path=D.parent/'dd2-round8'/'events'/'last'/'nested.pt'
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    model=Conflict().eval()
    model.load_state_dict(torch.load(D.parent/'dd2-round12'/'conflict'/'conflict.pt',map_location='cpu',weights_only=True))
    return net,model


def source(split):
    return read(split) if split!='held' else ((r['key'],build(r)) for r in rows('held'))


def episode(net,model,name,parts):
    x,a,y,_=parts
    x=x.flatten(0,1);a=a.flatten(0,1)
    mask=gates(net,x);graph=Expressions(x,mask);graph.run(net,a)
    with torch.no_grad():
        out,_,gate=net(x[None],a[None])
        delta=torch.zeros_like(x);delta[1:]=(x[1:]-x[:-1]).abs()
        prev=torch.zeros_like(out[0]);prev[1:]=out[0,:-1]
        feat=torch.cat((x,prev,delta.mean(-1,keepdim=True),gate[0].unsqueeze(-1)),-1)
        flags=model(feat)>=0
    candidates=[int(t) for t in flags.nonzero().flatten().tolist() if t>4 and t<len(x)-2 and bool(mask[t].any())]
    if not candidates:
        return dict(name=name,conflicts=0,skipped=True)
    t=candidates[len(candidates)//2];col=int(mask[t].nonzero()[0])
    old_leaf=graph.pairs[int(graph.roots[t,col])][1]
    replacement=(old_leaf+1)%len(graph.leaves)
    branch,states,links=graph.revise(t,col,replacement)
    edited=x.clone();edited[t,col]=graph.leaves[replacement]
    full=Expressions(edited,mask);full.run(net,a)
    expected=full.states[full.roots]
    revised=graph.states[graph.roots].clone();revised[:,col]=states
    error=float((expected-revised).abs().max())
    assert error<1e-4,error
    return dict(name=name,conflicts=len(candidates),t=t,col=col,added=len(links),
                full_nodes=len(full.pairs)-1,local_nodes=len(links),max_error=error,
                ratio=len(links)/max(1,len(full.pairs)-1))


def main(split):
    torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    net,model=net_and_conflict();rows_out=[]
    for name,parts in source(split):
        row=episode(net,model,name,parts);rows_out.append(row);print(row,flush=True)
    result=dict(split=split,weights=WEIGHTS,rows=rows_out,
                max_error=max((r.get('max_error',0) for r in rows_out),default=0),
                mean_ratio=sum(r.get('ratio',0) for r in rows_out)/max(1,len(rows_out)))
    (OUT/(split+'.json')).write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__': main(__import__('sys').argv[1])
