"""Independent splits. Only RGB and the pending controller action enter the model."""
import json
import sys
import torch
import numpy as np
from data import raw_episode, pack
from round6 import digest
from train import credit_array
from workspace import D, parent

ROOT = D/'events'
T = 8
K = 48


def rows(split):
    meta = json.loads((D/'clips.json').read_text())
    assert meta['model']==digest(parent) and meta['ticks']==[]
    assert len({r['trajectory'] for r in meta['rows']})==30
    return [r for r in meta['rows'] if r['split']==split]


def build(row):
    folder = D/'clips'/row['key']
    rgb, trace = raw_episode(folder)
    assert len(trace)==row['steps']
    # Trim the last incomplete window, never join episodes. No HUD in features.
    n = len(trace)//T*T
    tiles = np.asarray(rgb[:n+1,:,:96],dtype='f').reshape(n+1,3,6,16,8,16)/1020
    diff = np.abs(np.diff(tiles,axis=0)).mean((1,3,5)).reshape(n,K)
    y = torch.from_numpy(diff>=5/255)
    hud = torch.from_numpy(credit_array(trace,folder)[1][:n]>0)
    # Channel order is immaterial. Keep raw level here for temporal differencing.
    gray = tiles[:-1].mean(1).reshape(n,6,8,2,8,8,2).mean((3,6))
    pixels = gray.transpose(0,1,3,2,4).reshape(n,K,64)
    action = pack(trace[:n,80:82].long())
    parts = [torch.from_numpy(pixels.copy()),action,y,hud]
    return tuple(p.reshape(-1,T,*p.shape[1:]) for p in parts)


def cache(split):
    folder = ROOT/split
    folder.mkdir(parents=True)
    index = {}
    for row in rows(split):
        parts = build(row)
        path = folder/(row['key']+'.pt')
        torch.save(parts,path)
        index[row['key']] = dict(hash=digest(path),windows=len(parts[0]),
                                 changes=int(parts[2].sum()),hud=parts[3].sum((0,1)).tolist())
    (folder/'index.json').write_text(json.dumps(index,indent=2))
    print(split,len(index),sum(r['windows'] for r in index.values()),flush=True)


def read(split):
    folder = ROOT/split
    index = json.loads((folder/'index.json').read_text())
    assert list(index)==[r['key'] for r in rows(split)]
    for name,meta in index.items():
        path = folder/(name+'.pt')
        assert digest(path)==meta['hash']
        yield name,torch.load(path,map_location='cpu',weights_only=True)


if __name__=='__main__':
    for split in sys.argv[1:]:
        if split not in ('train','valid','held') or not __debug__:
            raise ValueError(split)
        if split=='held' and not (ROOT/'last'/'fit.json').exists():
            raise RuntimeError('Freeze the model before preparing held labels')
        cache(split)
