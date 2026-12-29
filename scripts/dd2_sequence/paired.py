import numpy as np, json, hashlib
from train import D,credit_array

def replay(f,t,delay,schedule):
    # Verify per-step controller dwell matches the precommitted schedule, without changing an action.
    masks=(f/'actions.bin').read_bytes()[1172+delay:]
    step_lens=[8,9,9,23,35,42,56]
    state=831+delay
    offset=0
    for r in t:
        extra=0
        if schedule:
            state ^= (state<<13)&((1<<64)-1)
            state ^= state>>7
            state ^= (state<<17)&((1<<64)-1)
            extra=state%4
        duration=int(r[82])
        assert duration==step_lens[int(r[81])]+extra
        offset+=duration
        if extra:assert len(set(masks[offset-extra-1:offset]))==1
    assert offset==len(masks)
    return hashlib.sha256(masks).hexdigest()

if __name__ == '__main__':
    report=json.loads((D/'audit.json').read_text())
    answer={}
    for mode in ['plain','timing']:
        stats={}
        for tag in ['base','normal']:
            a=[]
            for item in report[tag]['rows']:
                j=int(item['key'].split('_')[-1]);timing=j>=150
                if timing!=(mode=='timing'):continue
                f=D/'arena'/item['key']
                t=np.fromfile(f/'trace.f32',dtype='<f4').reshape(-1,88)
                sig=credit_array(t,f)[1].sum(0).tolist()
                a.append(dict(delay=j,score=sig[0],hurt=sig[1],lives=sig[2],stall=item['loop_share'],
                              scene=item['end_scene'],frames=int(t[:,82].sum()),steps=len(t),digest=replay(f,t,j,timing)))
            stats[tag]=dict(count=len(a),distinct=len({x['digest'] for x in a}),rows=a,
                            **{k:float(np.mean([v[k] for v in a])) for k in ['score','hurt','lives','stall']})
        assert [x['delay'] for x in stats['normal']['rows']]==[x['delay'] for x in stats['base']['rows']]
        result={}
        for key in ['score','hurt','lives','stall']:
            diff=np.array([n[key]-b[key] for n,b in zip(stats['normal']['rows'],stats['base']['rows'])])
            result[key]=dict(positive=int((diff>0).sum()),negative=int((diff<0).sum()),tie=int((diff==0).sum()))
        answer[mode]=dict(**stats,paired=result)
    (D/'paired.json').write_text(json.dumps(answer,indent=2))
    print('Timing and action duration checks passed.')
