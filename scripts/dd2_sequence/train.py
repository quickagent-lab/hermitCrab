from data import D, parent, load, save_weights, pack
from model import torch, nn, F
from workspace import resume
import hashlib, json, time
import numpy as np

torch.set_num_threads(2)
torch.manual_seed(337)


def read_cache(key,mode='normal'):
    return torch.load(D/'cache'/(key+'-'+mode+'.pt'),weights_only=True,map_location='cpu',mmap=True)


def reject_hud_flashes(sig, life):
    # Transition j compares frames j and j+1. A -> B -> A in consecutive
    # life events is a redraw, not two deaths. Drop the coincident HUD noise
    # on both edges, without delaying or moving credit for persistent changes.
    if len(life) != len(sig) + 1:
        raise ValueError('Expected one more observation than action')
    pairs = np.flatnonzero((sig[:-1, 2] > 0) & (sig[1:, 2] > 0))
    for j in pairs:
        if np.array_equal(life[j], life[j+2]) and not np.array_equal(life[j], life[j+1]):
            sig[j:j+2] = 0


def credit_array(trace, folder=None):
    # Reject transient HUD redraws, including game boot, independently of location or stage.
    t=trace.numpy() if isinstance(trace,torch.Tensor) else trace
    visible=t[:,86].astype(bool)
    valid=np.convolve(visible.astype(int),np.ones(9,dtype=int),'full')[:len(t)]==9
    sig=t[:,83:86]*valid[:,None]
    if resume and folder is not None and sig[:,2].any():
        # Offline only. The Rust HUD rectangle x=22:38, y=214:228 at half scale.
        frames=np.memmap(folder/'frames.u16',dtype='<u2',mode='r').reshape(-1,3,120,128)
        reject_hud_flashes(sig, frames[:,:,107:114,11:19])
    event=sig[:,0]-.8*sig[:,1]-2*sig[:,2]
    total=np.zeros(len(t),dtype=np.float32)
    for j in np.flatnonzero(event):
        time=0.
        for k in range(j,max(-1,j-12),-1):
            if not valid[k] or (k<j and sig[k,2]):break
            if k<j: time+=t[k+1,82]
            if time>=144: break
            total[k]+=event[j]*np.exp(-time/55.)
    return torch.from_numpy(total.clip(-1,1)),sig


def returns(trace,folder):
    return credit_array(trace,folder)[0]


class Forecast(nn.Module):
    # Training only; does not provide inputs or actions to the deployed policy.
    def __init__(self):
        super().__init__()
        self.map=nn.Sequential(nn.Linear(80,96),nn.SiLU(),nn.Linear(96,64),nn.Softplus())
    def forward(self,h,action):
        return self.map(torch.cat((h*4,action),dim=-1))


def stream(name,mode):
    x,y,t=read_cache(name,mode)
    a=t[:,80:82].long()
    past=pack(torch.cat((torch.zeros_like(a[:1]),a[:-1])))
    h=torch.from_numpy(np.fromfile(D/'sample'/name/'think.f32',dtype='<f4').reshape(-1,64))
    q=torch.zeros_like(h)
    for j in range(1,len(q)):
        q[j]=h[j-1] if j==1 else .7*q[j-1]+.3*h[j-1]
    return x,(100*y).sqrt(),t,a,past,q,returns(t,D/'sample'/name),pack(a),h


def loss_action(out,a,r,t):
    loss=0.
    for k,(key,col) in enumerate([('mv9',64),('sk7',73)]):
        logits=out[key]
        old=t[:,col:col+logits.size(1)]
        mask=F.one_hot(a[:,k],logits.size(1)).bool()
        margin=logits[mask]-logits.masked_fill(mask,-1e6).max(-1).values
        v=F.relu(.35-r.sign()*margin)
        loss=loss+(r.abs()*F.smooth_l1_loss(v,torch.zeros_like(v),reduction='none')).mean()
        loss=loss+.12*F.smooth_l1_loss(logits,old)
    return loss


def train():
    if any((D/name).exists() for name in ('sequence.hvis','probe.pt','fit.json')):
        raise FileExistsError('Use a fresh DD2_RUN for training')
    model=load()
    for k,p in model.named_parameters():
        p.requires_grad_(k.startswith(('vision.b5.', 'vision.tok_proj.', 'w_goal.', 'act_in_proj.',
                                      'think_layer.op_wo','head_mv9.', 'head_sk7.')))
    checkpoint=torch.load(parent.with_name('probe.pt'),weights_only=True,map_location='cpu')
    forecast=Forecast()
    forecast.load_state_dict(checkpoint['adapted'])
    reference=Forecast()
    reference.load_state_dict(forecast.state_dict())
    frozen_net=load().eval().requires_grad_(False)
    policy=[v for k,v in model.named_parameters() if v.requires_grad and k.startswith('head_')]
    body=[v for k,v in model.named_parameters() if v.requires_grad and not k.startswith('head_')]
    opt=torch.optim.Adam([{'params':policy,'lr':.00035},{'params':body,'lr':.000012},
                           {'params':forecast.parameters(),'lr':.0015}])
    refopt=torch.optim.Adam(reference.parameters(),lr=.0015)
    keys=['train_'+str(i) for i in range(32)]
    history=[]
    t0=time.monotonic()
    for epoch in range(6):
        aug=epoch in (1,4)
        data=[stream(k,'aug' if aug else 'normal') for k in keys]
        # Four contiguous streams per episode. Starting states from real collection, then carried
        # forward across chunks. Do not join episodes; truncate gradients every eight decisions.
        offsets=[]
        for i,s in enumerate(data):
            boundaries=np.linspace(0,len(s[0]),5,dtype=int).tolist()
            offsets.extend((i,l,r) for l,r in zip(boundaries,boundaries[1:]))
        q=torch.stack([data[i][5][l] for i,l,r in offsets])
        ref_q=q.clone()
        n=0
        sums=np.zeros(3)
        for start in range(0,max(r-l for i,l,r in offsets),8):
            losses=[]
            frozen=[]
            opt.zero_grad();refopt.zero_grad()
            for j in range(start,start+8):
                active=[(ii,i,l+j) for ii,(i,l,r) in enumerate(offsets) if l+j<r]
                if not active: break
                ids=torch.tensor([ii for ii,i,k in active])
                x,y,t,a,past,ret,act,h0=[torch.stack([data[i][u][k] for _,i,k in active]) for u in [0,1,2,3,4,6,7,8]]
                h=q[ids]
                out=model(x,past,h)
                new=out['x_think']
                state=.7*h+.3*new
                if j==0:
                    first=torch.tensor([k==0 for _,_,k in active])
                    state=torch.where(first[:,None],new,state)
                q=q.index_copy(0,ids,state)
                guess=forecast(new,act)
                error=F.smooth_l1_loss(guess,y)
                # Frozen auxiliary readout trains on the very same views and actions, including augmentation.
                with torch.no_grad():
                    old_out=frozen_net(x,past,ref_q[ids])
                    old_h=old_out['x_think']
                    old_state=.7*ref_q[ids]+.3*old_h
                    if j==0: old_state=torch.where(first[:,None],old_h,old_state)
                    ref_q=ref_q.index_copy(0,ids,old_state)
                    old_pred=torch.cat((old_out['mv9'],old_out['sk7']),1)
                action=loss_action(out,a,ret,torch.cat((t[:,:64],old_pred),1))
                anchor=F.mse_loss(new,old_h)
                frozen.append(F.smooth_l1_loss(reference(old_h,act),y))
                losses.append(error+.035*action+.08*anchor)
                sums+=len(ids)*np.array([error.item(),action.item(),anchor.item()])
                n+=len(ids)
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(body+policy,1.,error_if_nonfinite=True)
            opt.step()
            if frozen:
                torch.stack(frozen).mean().backward()
                refopt.step()
            q=q.detach()
        assert n==sum(len(s[0]) for s in data)
        rec=dict(epoch=epoch+1,aug=aug,steps=n,loss=(sums/n).tolist())
        history.append(rec)
        print(rec,round(time.monotonic()-t0,1),flush=True)
    changed,digest=save_weights(model)
    torch.save({'adapted':forecast.state_dict(),'frozen':reference.state_dict()},D/'probe.pt')
    details={'epochs':history,'changed':changed,'parent':hashlib.sha256(parent.read_bytes()).hexdigest(),
             'weights':digest,'probe':hashlib.sha256((D/'probe.pt').read_bytes()).hexdigest()}
    (D/'fit.json').write_text(json.dumps(details,indent=2))
    print(changed,digest,flush=True)


if __name__=='__main__':train()
