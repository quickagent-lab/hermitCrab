from pathlib import Path
import hashlib, json, sys
import numpy as np
from workspace import D, parent, HERE, resume

import struct
def tensors(data):
    count, = struct.unpack_from('<I',data,8)
    off = 12
    result = {}
    for _ in range(count):
        length, = struct.unpack_from('<I',data,off)
        key = bytes(data[off+4:off+4+length]).decode()
        off += 4+length
        ndim, = struct.unpack_from('<I',data,off)
        shape = struct.unpack_from('<'+'I'*ndim,data,off+4)
        off += 4+ndim*4
        n, = struct.unpack_from('<I',data,off)
        result[key] = np.frombuffer(data,dtype='<f4',offset=off+4,count=n).reshape(shape)
        off += 4+4*n
    return result

def heads(data):
    t = tensors(data)
    return [np.c_[t[k+'.weight'],t[k+'.bias']].T.astype(float) for k in ('head_mv9','head_sk7')]





import torch
from torch.nn import functional as F
from model import HermitCrabVisualBrainV5

def load(path=parent):
    obj=HermitCrabVisualBrainV5()
    obj.load_state_dict({k:torch.tensor(a) for k,a in tensors(path.read_bytes()).items()},strict=True)
    return obj


def pack(y):
    return torch.cat([F.one_hot(y[...,0],9),F.one_hot(y[...,1],7)],-1).float()


def raw_episode(folder):
    x=np.memmap(folder/'frames.u16',dtype='<u2',mode='r').reshape(-1,3,120,128)
    t=np.fromfile(folder/'trace.f32',dtype='<f4').reshape(-1,88)
    assert len(x)==len(t)+1
    return x,torch.from_numpy(t)


def perturb(x,idx):
    # Same transformation on all frames of an episode, no flipping of movement labels.
    if idx%3==0: x=1-x
    if idx%3==1: x=x[:,[1,2,0]]
    x=x*(.83+.04*(idx%4))
    dy,dx=[(3,-4),(-2,4),(4,3),(-4,-3)][idx%4]
    return F.pad(x,(4,4,4,4),mode='replicate')[:,:,4+dy:124+dy,4+dx:132+dx]


@torch.no_grad()
def features(net,folder,mode='normal'):
    x,t=raw_episode(folder)
    v=net.vision
    yy,xx=torch.meshgrid(torch.arange(120)*2/119-1,torch.arange(128)*2/127-1,indexing='ij')
    coord=torch.stack((xx,yy))
    outs=[]
    targets=[]
    for start in range(0,len(t),48):
        end=min(len(t),start+48)
        block=torch.tensor(x[max(0,start-1):end+1],dtype=torch.float32)*(1/1020.)
        if start==0: block=torch.cat((block[:1],block))
        if mode=='aug': block=perturb(block,int(folder.name.split('_')[-1]))
        cur=block[1:-1]
        delta=2*(cur-block[:-2]) if mode!='nodiff' else torch.zeros_like(cur)
        inp=torch.cat((cur,delta,coord.expand(len(cur),2,120,128)),1)
        h=v.b4(v.b3(v.b2(v.b1(inp.contiguous(memory_format=torch.channels_last)))))
        outs.append(h.contiguous())
        # Next playfield change is a target only. Exclude HUD. Local RGB absolute differences.
        diff=(block[2:,:,:96]-cur[:,:,:96]).abs().mean(dim=1)
        targets.append(F.avg_pool2d(diff, (12,16)).flatten(1))
    return torch.cat(outs),torch.cat(targets),t


def save_weights(net):
    buf=bytearray(parent.read_bytes())
    state=tensors(buf)
    changed={}
    for k,p in net.named_parameters():
        if not p.requires_grad: continue
        val=p.detach().numpy()
        assert np.isfinite(val).all()
        changed[k]=int(np.count_nonzero(state[k]!=val))
        state[k][:]=val
    path=D/'sequence.hvis'
    path.write_bytes(buf)
    return changed,hashlib.sha256(buf).hexdigest()


if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    torch.set_num_threads(2)
    m=load().eval()
    cache=D/'cache'
    cache.mkdir(exist_ok=True)
    def write_pair(r):
        name=r['key']
        f=D/'sample'/name
        for mode in ['normal','aug' if name.startswith('train') else 'nodiff']:
            a,b,t=features(m,f,mode)
            torch.save((a,b,t),cache/(name+'-'+mode+'.pt'))
        print(name,len(t),flush=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(write_pair,json.loads((D/'sample.json').read_text())))
