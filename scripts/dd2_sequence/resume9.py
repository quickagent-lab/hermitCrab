"""Run 'save' and 'resume' in separate processes, on a validation trajectory only."""
import json
import sys
import torch
from event_cache import read
from expression9 import ROOT, Expressions, frozen, gates


@torch.inference_mode()
def check(mode):
    torch.set_num_threads(1)
    name,parts = next(read('valid'))
    x,a = [v.flatten(0,1) for v in parts[:2]]
    n = len(x)//2+1
    net = frozen()
    path = ROOT/'prefix.pt'
    if mode=='save':
        g = Expressions(x[:n],gates(net,x[:n]))
        g.run(net,a[:n])
        g.checkpoint(x[:n],a[:n],path,name)
    elif mode=='resume':
        calls = []
        hook = net.encode.register_forward_pre_hook(lambda m,args: calls.append(len(args[0])))
        pred,roots,links,mask = Expressions.resume(path,net,name,x[n:],a[n:])
        hook.remove()
        assert len(calls)==len(x)-n and sum(calls)==int(mask.sum())==len(links)
        base,used,_ = net(x[None],a[None])
        assert torch.equal(mask,used[0,n:])
        error = float((pred-base[0,n:]).abs().max())
        flips = int(((pred>=0)!=(base[0,n:]>=0)).sum())
        assert error<1e-4 and not flips
        result = dict(name=name,prefix=n,continued=len(x)-n,updates=len(links),max_error=error,flips=flips)
        (ROOT/'continued.json').write_text(json.dumps(result,indent=2))
        print(result)
    else:
        raise ValueError(mode)


if __name__=='__main__':
    check(sys.argv[1])
