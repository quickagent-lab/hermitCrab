import hashlib,json,numpy as np
from pathlib import Path
from workspace import D, parent, HERE, resume
rows=json.loads((D/'sample.json').read_text())
assert len(rows)==40 and len(set(r['seed'] for r in rows))==40
all_seen=set()
for tag,count in [('train',32),('held',8)]:
    records=[r for r in rows if r['key'].startswith(tag+'_')]
    assert len(records)==count
    pos=neg=before=0
    for rec in records:
        f=D/'sample'/rec['key']
        a=(f/'actions.bin').read_bytes()
        idx=1172+int(f.name.split('_')[1])
        assert set(a[:idx])=={0,8}
        sig=hashlib.sha256(a[idx:]).hexdigest()
        assert sig not in all_seen
        all_seen.add(sig)
        t=np.fromfile(f/'trace.f32',dtype='<f4').reshape(-1,88)
        assert len(t)==rec['steps'] and int(t[:,82].sum())==len(a)-idx
        assert np.isfinite(t).all()
        for j in np.where(t[:,85])[0]:
            before+=int(j>=8 and t[j-8:j+1,86].all())
    print(tag,count, {k:sum(r[k] for r in records) for k in ('frames','steps','score_changes','hp_changes','life_changes')},'life_events_with_8_step_visible_history',before)
print('distinct',len(all_seen))
