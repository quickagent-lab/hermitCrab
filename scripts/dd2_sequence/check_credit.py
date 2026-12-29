from train import D,stream,read_cache,credit_array,torch,np
stats=[]
for i in range(32):
    _,_,t=read_cache('train_'+str(i))
    r,s=credit_array(t)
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
print('boundary checks passed')
