"""Exact sequence macros and a separate, non-authoritative bilateral probe."""
from collections import Counter
import torch
from torch.nn import functional as F
from expression9 import ROOT, WEIGHTS, Expressions, gates, frozen
from event_cache import K, digest, read


def strings(graph):
    # Each expression spells ordered leaf applications, with a free input
    # state. Do not substitute the result of a different input history.
    return [[graph.pairs[n][1] for n in graph.path(root)]
            for root in graph.roots[-1].tolist()]


def reduce_once(seq,rules):
    out = []
    i = 0
    while i<len(seq):
        hit = rules.get((seq[i],seq[i+1])) if i+1<len(seq) else None
        out.append(seq[i] if hit is None else hit)
        i += 1 if hit is None else 2
    return out


def fit_dictionary(sequences):
    # Positive symbols refer to patch IDs, negative symbols to learned pairs.
    # Filter singletons and never form pairs across episode or tile boundaries.
    stages = []
    index = -1
    for _ in range(5):
        counts = Counter(pair for seq in sequences for pair in zip(seq,seq[1:]))
        stage = {}
        for pair,n in counts.most_common(64):
            if n<8:
                break
            stage[pair] = index
            index -= 1
        if not stage:
            break
        sequences = [reduce_once(seq,stage) for seq in sequences]
        stages.append(stage)
    return stages


def train():
    ROOT.mkdir()
    net = frozen()
    lexicon = {}
    allseq = []
    for name,parts in read('train'):
        x = parts[0].flatten(0,1)
        graph = Expressions(x,gates(net,x))
        ids = [lexicon.setdefault(row.tobytes(),len(lexicon)) for row in graph.leaves.numpy()]
        allseq.extend([[ids[i] for i in seq] for seq in strings(graph)])
    stages = fit_dictionary(allseq)
    needed = {j for rules in stages for pair in rules for j in pair if j>=0}
    symbols = {k:j for k,j in lexicon.items() if j in needed}
    data = dict(weights=WEIGHTS,symbols=symbols,stages=stages)
    torch.save(data,ROOT/'macros.pt')
    print('paths',len(allseq),'tokens',sum(map(len,allseq)),'rules',list(map(len,stages)),
          'anchors',len(symbols),'sha256',digest(ROOT/'macros.pt'))


def pack_paths(graph,book):
    if book['weights']!=WEIGHTS:
        raise ValueError('wrong macro version')
    # Unknown symbols cannot collide with learned terminals or other unknowns.
    offset = max(book['symbols'].values(),default=-1)+1
    ids = [book['symbols'].get(r.tobytes(),offset+i) for i,r in enumerate(graph.leaves.numpy())]
    inverse = {j:i for i,j in enumerate(ids)}
    expand = {j:pair for stage in book['stages'] for pair,j in stage.items()}
    out = []
    for path in strings(graph):
        seq = [ids[i] for i in path]
        for stage in book['stages']:
            seq = reduce_once(seq,stage)
        decoded,stack = [],seq[::-1]
        while stack:
            token = stack.pop()
            if token<0:
                stack.extend(reversed(expand[token]))
            else:
                decoded.append(inverse[token])
        assert decoded==path
        out.append(seq)
    return out


def bilateral(graph):
    # Compare older vs later internal operations from the same trajectory.
    # Two 64x64 directional tables: normalized product and historical action.
    # Only consistent reciprocal maxima across both operands survive. This
    # is a probe, NOT the HCOM1 relay, and cannot authorize substitution.
    roots = graph.roots[graph.mask]
    first,second = roots.chunk(2)
    result = Counter()
    for i in range(0,min(len(first),len(second))-63,64):
        past,now = first[i:i+64],second[i:i+64]
        _,a = graph.links[past].T
        p,b = graph.links[now].T
        allow = a[:,None]!=b[None,:]
        tables = []
        for feat in (graph.lv,graph.right):
            left = F.normalize(feat[a].flatten(1))
            right = F.normalize(feat[b].flatten(1))
            tables.append((left@right.T).masked_fill(~allow,-2))
        # Ties are not matches. A high joint score need not imply equality.
        keep = allow.clone()
        for s in tables:
            best = (s==s.amax(1,keepdim=True)) & (s==s.amax(0,keepdim=True))
            keep &= best & (s>.95) & (best.sum(0)==1) & (best.sum(1,keepdim=True)==1)
        u,v = keep.nonzero(as_tuple=True)
        candidate = torch.tanh((graph.lv[a[u]]-graph.states[p[v]]@graph.right[a[u]])*.45)
        difference = (candidate-graph.states[now[v]]).abs().flatten(1).amax(1)
        result.update(blocks=1,candidates=len(u),different=int((difference>1e-5).sum()))
    return result


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.inference_mode():
        train()
