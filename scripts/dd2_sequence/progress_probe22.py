from pathlib import Path
import json
import numpy as np
from workspace import D


def shift_error(a, b, dy, dx):
    h, w = a.shape
    y0, y1 = max(0, dy), min(h, h + dy)
    x0, x1 = max(0, dx), min(w, w + dx)
    aa = a[y0:y1, x0:x1]
    bb = b[y0-dy:y1-dy, x0-dx:x1-dx]
    return float(np.abs(aa - bb).mean())


def episode(folder):
    frames = np.fromfile(folder/'frames.u16', dtype='<u2').reshape(-1, 3, 120, 128).astype('f4') / 1020.
    trace = np.fromfile(folder/'trace.f32', dtype='<f4').reshape(-1, 88)
    assert len(frames) == len(trace) + 1
    gray = frames.mean(1)
    rows = []
    for i in range(len(trace)):
        a = gray[i, 8:112, 8:120]
        b = gray[i+1, 8:112, 8:120]
        candidates = [(shift_error(a, b, dy, dx), dy, dx)
                      for dy in range(-5, 6) for dx in range(-7, 8)]
        err, dy, dx = min(candidates)
        raw = float(np.abs(a-b).mean())
        rows.append((dx, dy, err, raw, int(trace[i, 80]), int(trace[i, 81]),
                     float(trace[i, 83]), float(trace[i, 84]), float(trace[i, 85])))
    return np.asarray(rows, dtype='f4')


def run(split):
    rows = []
    for folder in sorted((D/'clips').glob(f'{split}_*')):
        x = episode(folder)
        rows.append(x)
    z = np.concatenate(rows)
    dx, dy, err, raw = z[:,0], z[:,1], z[:,2], z[:,3]
    motion = (np.abs(dx) + np.abs(dy)) > 0
    clean_motion = motion & (err < 0.08)
    hud = z[:,6:9].sum(1)
    result = dict(split=split, steps=len(z), motion=int(motion.sum()),
                  clean_motion=int(clean_motion.sum()),
                  raw_q=np.quantile(raw,[.5,.9,.99]).tolist(),
                  err_q=np.quantile(err,[.5,.9,.99]).tolist(),
                  dx_q=np.quantile(dx,[.1,.5,.9]).tolist(),
                  dy_q=np.quantile(dy,[.1,.5,.9]).tolist(),
                  motion_hud=int((clean_motion & (hud>0)).sum()),
                  still_hud=int((~motion & (hud>0)).sum()),
                  action_motion={str(k):int(clean_motion[z[:,4]==k].sum()) for k in range(9)})
    return result

if __name__ == '__main__':
    out = {s:run(s) for s in ('train','valid','held')}
    (D/'progress_probe22.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
