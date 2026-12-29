"""Blind causal audit for the contradiction detector."""
import json
import os
from pathlib import Path
import torch
from conflict12 import Conflict, frozen, make
from event_cache import D

OUT = Path(os.environ.get('DD2_R12_OUT', D.parent/'dd2-round12'))/'conflict'


def audit(split):
    fit = json.loads((OUT/'fit.json').read_text())
    model = Conflict().eval()
    model.load_state_dict(torch.load(OUT/'conflict.pt', weights_only=True, map_location='cpu'))
    net = frozen()
    x, y = make(net, split)
    with torch.no_grad():
        p = model(x) >= 0
    tp = int((p & y.bool()).sum())
    pos = int(p.sum())
    actual = int(y.sum())
    result = dict(split=split, tp=tp, pos=pos, actual=actual,
                  precision=tp/max(1,pos), recall=tp/max(1,actual),
                  f1=2*tp/max(1,pos+actual), weights=fit['weights'],
                  changed=fit['changed'])
    (OUT/(split+'.json')).write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == '__main__':
    audit(__import__('sys').argv[1])
