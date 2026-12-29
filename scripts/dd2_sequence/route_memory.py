"""Consolidate visual episodes into revisable, directed, task-scoped knowledge.
Only the compressed .routes sidecar is consulted during play. No replay, ROM
address, stage label or frame index is a retrieval key.
"""
from collections import defaultdict, Counter, deque
import json
import struct
import hashlib
import sys
import numpy as np
from audit import samples
from train import credit_array
from round5 import D, digest

RADIUS = .06  # squared distance on the unit sphere; fixed after first collection
LIMIT = 1024


def nearest(keys, centers):
    # Exact squared distances, including the small epsilon used by smooth_unit.
    ids = []
    squared = (centers**2).sum(1)
    for i in range(0,len(keys),256):
        x = keys[i:i+256]
        dist = (x**2).sum(1)[:,None] + squared - 2*x@centers.T
        ids.append(np.where(dist.min(1)<RADIUS,dist.argmin(1),-1))
    return np.concatenate(ids)


def extend(centers, episodes):
    # Preserve existing node identities. Unknown observations can add a node,
    # never force a match to a known scene. Only learning episodes enter here.
    bank = np.empty((LIMIT,128),dtype='<f4')
    n = len(centers)
    bank[:n] = centers
    for x in episodes:
        for v in x[36::5,:128]:
            if n==LIMIT:
                break
            if n==0 or np.max(bank[:n]@v)<1-RADIUS/2:
                bank[n] = v
                n += 1
    return bank[:n].copy()


def stable(ids):
    out = np.full_like(ids,-1)
    ok = (ids[2:]==ids[1:-1]) & (ids[2:]==ids[:-2])
    out[2:] = np.where(ok,ids[2:],-1)
    return out


def episode(folder, records, centers):
    trace,_,bad = samples(folder)
    sig = credit_array(trace,folder)[1]
    ids = stable(nearest(records[:,:128],centers))
    assert len(ids)==len(trace) and np.isfinite(records).all()
    votes = defaultdict(Counter)
    edges = set()
    goals = {}
    # Never label the final incomplete window, loading screens or a respawn
    # as a failed route. HUD events are offline proxies, not confirmed hits.
    for i in range(36,len(ids)-24):
        u = int(ids[i])
        if u<0 or not trace[i:i+24,86].all() or sig[i:i+24,2].any():
            continue
        a = int(trace[i,80]*7 + trace[i,81])
        key = (u,a)
        score = sig[i:i+24,0].sum()
        loss = sig[i:i+24,1].sum()
        low = not score and bad[i:i+12].mean() >= .4
        good = score>0 and not loss
        votes[key]['seen'] += 1
        votes[key]['bad'] += int(low)
        votes[key]['good'] += int(good)
        # A directed edge must be observed, not inferred by reversing another.
        v = next((int(k) for k in ids[i+1:i+25] if k>=0 and k!=u),-1)
        if v>=0:
            edges.add((u,a,v))
        # Random exploration and memory-altered actions cannot donate the
        # original neural goal as an exemplar of a different button.
        if int(records[i,193])==a and records[i,194]==0 and not low and not loss:
            rank = 2*int(good) + int(v>=0)
            if rank and (key not in goals or rank>goals[key][0]):
                goals[key] = (rank,records[i,128:192].copy(),v)
    return votes,edges,goals


def merge(stats,graph,prototypes,observation,source):
    # At most one vote per episode. A long local loop is not independent evidence.
    votes,edges,goals = observation
    for key,c in votes.items():
        row = stats.setdefault(key,dict(fail=[],useful=[],visits=0,neutral=0))
        row['visits'] += c['seen']
        if c['good']:
            row['useful'].append(source)
        elif c['bad'] and c['bad']*2>=c['seen']:
            row['fail'].append(source)
        else:
            row['neutral'] += 1
    for edge in edges:
        graph[edge] += 1
    for key,(quality,g,v) in goals.items():
        if key not in prototypes or quality>=prototypes[key][0]:
            prototypes[key] = (quality,g,v)


def avoid(row):
    # Positive counter-evidence can retire a warning; never ban a button.
    f,g = len(row['fail']),len(row['useful'])
    return f>=2 and f>2*g and f*2>=row['neutral']


def route_table(stats,graph,prototypes):
    avoid_at, gains, outward = defaultdict(set),defaultdict(list),defaultdict(set)
    for (u,a),r in stats.items():
        if avoid(r):
            avoid_at[u].add(a)
        elif r['useful'] and (u,a) in prototypes and prototypes[u,a][0]>=2:
            gains[u].append((len(r['useful']),a))
    incoming = defaultdict(list)
    for (u,a,v),n in sorted(graph.items()):
        if n<2 or a in avoid_at.get(u,()):
            continue
        outward[u].add(v)
        if (u,a) in prototypes and prototypes[u,a][2]==v:
            incoming[v].append((u,a))
    # Reverse BFS searches *observed forward* edges. Only an empirically
    # useful junction can be a return target. No assumed reversible controls.
    roots = sorted(u for u in gains if len(outward[u])>=2)
    queue = deque(roots)
    paths = {u:(u,0,-1) for u in roots}
    while queue:
        v = queue.popleft()
        target,depth,_ = paths[v]
        for u,a in incoming[v]:
            if u not in paths:
                paths[u] = (target,depth+1,a)
                queue.append(u)
    result = {}
    for u,bad in avoid_at.items():
        if gains[u]:
            a = max(gains[u])[1]
            target,depth = -1,0
        elif u in paths:
            target,depth,a = paths[u]
        else:
            continue  # Remember the failure, abstain without a supported alternative.
        result[u] = (sum(1<<i for i in bad),target,depth,a,prototypes[u,a][1])
    # Store the next hop as a separate continuation only. It is never
    # activated on an ordinary visit to an intermediate node.
    follow = {}
    for u,(target,depth,a) in paths.items():
        if depth:
            follow[u] = (target,depth,prototypes[u,a][1])
    return result,follow


def consolidate(number):
    assert 1<=number<=3
    scope = json.loads((D/'scope.json').read_text())
    if number==1:
        centers = np.empty((0,128),dtype='<f4')
        stats, graph, prototypes = {}, Counter(), {}
        prev = D/'empty.routes'
    else:
        prev = D/f'memory{number-1}.routes'
        info = json.loads(prev.with_suffix('.json').read_text())
        assert info['scope']==scope and digest(prev)==info['digest']
        centers = np.asarray(info['centers'],dtype='<f4')
        stats = {(u,a):row for u,a,row in info['evidence']}
        graph = Counter({(u,a,v):n for u,a,v,n in info['edges']})
        prototypes = {(u,a):(rank,np.asarray(g,dtype='<f4'),v) for u,a,rank,g,v in info['goals']}
    root = D/f'learn{number}'
    manifest = json.loads((root/'episodes.json').read_text())
    assert scope==manifest['scope'] and digest(prev)==manifest['source']
    folders = [root/r['key'] for r in manifest['rows']]
    assert len(folders)==len(set(folders))==8
    # An identical controller history under another boot delay is not a
    # second independent vote. Keep the raw episodes for reproducibility.
    seen = {}
    for i in range(1,number+1):
        base = D/f'learn{i}'
        for r in json.loads((base/'episodes.json').read_text())['rows']:
            masks = (base/r['key']/'actions.bin').read_bytes()[1172+r['delay']:]
            seen.setdefault(hashlib.sha256(masks).hexdigest(),r['key'])
    unique = set(seen.values())
    records = [np.fromfile(f/'route.f32',dtype='<f4').reshape(-1,197) for f in folders]
    fresh = [(f,x) for f,x in zip(folders,records) if f.name in unique]
    centers = extend(centers,[x for _,x in fresh])
    for f,x in fresh:
        merge(stats,graph,prototypes,episode(f,x,centers),f.name)
    routes,follow = route_table(stats,graph,prototypes)
    path = D/f'memory{number}.routes'
    with path.open('xb') as out:
        out.write(struct.pack('<8sIf',b'HROUTE02',len(centers),RADIUS))
        zero = np.zeros(64,'<f4')
        for i,key in enumerate(centers):
            mask,target,_,_,g = routes.get(i,(0,-1,0,-1,zero))
            via,depth,next_goal = follow.get(i,(-1,0,zero))
            out.write(key.tobytes()+struct.pack('<Qi',mask,target)+g.tobytes())
            out.write(struct.pack('<iI',via,depth)+next_goal.tobytes())
    summary = dict(unique=len(unique),fresh=len(fresh),nodes=len(centers),edges=len(graph),consolidated=sum(map(avoid,stats.values())),
                   recalled_nodes=len(routes),backtrack_nodes=sum(v[1]>=0 for v in routes.values()),
                   recall_steps=sum(int(x[:,194].sum()) for x in records),
                   steps=sum(map(len,records)),frames=sum(r['frames'] for r in manifest['rows']))
    archive = dict(scope=scope,digest=digest(path),summary=summary,centers=centers.tolist(),
                   evidence=[[u,a,r] for (u,a),r in stats.items()],
                   goals=[[u,a,q,g.tolist(),v] for (u,a),(q,g,v) in prototypes.items()],
                   edges=[[u,a,v,n] for (u,a,v),n in graph.items()],
                   routes={u:list(row[:4]) for u,row in routes.items()})
    path.with_suffix('.json').write_text(json.dumps(archive,separators=(',',':')))
    print(number,summary,flush=True)


if __name__=='__main__':
    consolidate(int(sys.argv[1]))
