"""Cache frozen pre-Act goals and slots. No outcome labels enter this path."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import torch
from data import D, load, features, pack


def prior_memory(h):
    q = torch.zeros_like(h)
    for j in range(1, len(q)):
        q[j] = h[j-1] if j == 1 else .7*q[j-1] + .3*h[j-1]
    return q


@torch.no_grad()
def representation(net, f, mode, recompute=False):
    x, _, t = features(net, f, mode)
    a = t[:,80:82].long()
    past = pack(torch.cat([torch.zeros_like(a[:1]), a[:-1]]))
    h = torch.from_numpy(np.fromfile(f/'think.f32',dtype='<f4').reshape(-1,64))
    assert len(t) == len(h) and torch.isfinite(t).all() and torch.isfinite(h).all()
    q = prior_memory(h)
    chunks = []
    # Fresh histories for independent verification. During training paired
    # augmented views use the same frozen, collected history as the original.
    for i in range(0,len(x),128):
        sl = slice(i,i+128)
        z = net(x[sl],past[sl],q[sl])
        chunks.append((z['x_think'],z['act_goal'],z['slots']))
    state,goal,slots = [torch.cat(items) for items in zip(*chunks)]
    if mode == 'normal':
        assert float((state-h).abs().max()) < 1e-4
    if recompute:
        # Undo the recorded recurrent contribution; run from a clean initial state.
        g = .55*slots[:,:8].mean(1) + .20*slots[:,8] + .25*slots[:,9]
        g = net.w_goal(g)
        from model import soft_cap64
        chain = torch.zeros(1,64)
        mix = torch.relu(net.thk_mix_raw)
        mix = mix/(1+mix)
        for j in range(len(g)):
            x0 = soft_cap64(g[j:j+1] + .35*chain)
            now = net.think_layer(x0,slots[j:j+1])
            chain = now if not j else .7*chain+.3*now
            goal[j] = (1-mix)*x0 + mix*now
            state[j] = now[0]
        assert float((state-h).abs().max()) < 1e-4
    return state,goal,slots


def cache(row):
    f = D/'sample'/row['key']
    for mode in (('normal','aug') if f.name.startswith('train_') else ('normal',)):
        torch.save(representation(net,f,mode), D/'slots'/f'{f.name}-{mode}.pt')
    print(f.name,flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    net = load().eval().requires_grad_(False)
    (D/'slots').mkdir(exist_ok=False)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(cache,json.loads((D/'sample.json').read_text())))
