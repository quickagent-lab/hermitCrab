from train import D,stream,read_cache,credit_array,torch,np,reject_hud_flashes
stats=[]
for i in range(32):
    _,_,t=read_cache('train_'+str(i))
    r,s=credit_array(t,D/'sample'/f'train_{i}')
    assert len(t)==len(r) and not s[:8].any() and torch.isfinite(r).all()
    stats.append([*s.sum(0),int((r>0).sum()),int((r<0).sum())])
print('credit',np.sum(stats,axis=0))
x=np.zeros((40,88),dtype=np.float32)
x[:,86]=1
x[:,82]=9
x[12,86]=0
x[14,85]=1
x[32,84]=1
r,s=credit_array(x)
assert not s[14].any() and r[21]<0 and r[20]==0 and r[33]==0
# A one-observation redraw can also fake a hit and two score events.
sig=np.array([[1.,1.,1.],[1.,0.,1.],[0.,1.,0.],[0.,0.,1.]])
reject_hud_flashes(sig,np.array([3,9,3,3,2]))
assert not sig[:2].any() and sig[2,1] and sig[3,2]
# Do not erase consecutive genuine changes, or an unrelated score event.
sig=np.array([[0.,0.,1.],[0.,0.,1.],[1.,0.,0.]])
reject_hud_flashes(sig,np.array([3,2,1,1]))
assert sig[:,2].sum()==2 and sig[2,0]
print('boundary and HUD flash checks passed')
