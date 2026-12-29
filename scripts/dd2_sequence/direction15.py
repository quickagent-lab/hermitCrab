"""Round 15: conservative direction-only gate from the frozen conflict tendency."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from conflict12 import frozen, Conflict
from event_cache import D, rows, build

OUT = Path(os.environ.get('DD2_R15_OUT', 'outputs/dd2-round15')) / 'direction'
MODEL = D.parent / 'dd2-round12' / 'conflict' / 'conflict.pt'
THRESHOLD = 0.90
DIRECTION_BITS = 16 | 32 | 64 | 128

def load_model():
    model = Conflict().eval()
    model.load_state_dict(torch.load(MODEL, map_location='cpu', weights_only=True))
    return frozen(), model

def episode(net, model, folder):
    row = next(r for r in rows('held') if r['key'] == folder.name)
    parts = build(row)
    x = parts[0]
    action = parts[1]
    trace = np.fromfile(folder / 'trace.f32', dtype='<f4').reshape(-1, 88)
    actions_path = folder / 'actions.bin'
    original = bytearray(actions_path.read_bytes())
    with torch.no_grad():
        out, _, gates = net(x, action)
        delta = torch.zeros_like(x)
        delta[:, 1:] = (x[:, 1:] - x[:, :-1]).abs()
        prev = torch.zeros_like(out)
        prev[:, 1:] = out[:, :-1]
        features = torch.cat((x, prev, delta.mean(-1, keepdim=True), gates.unsqueeze(-1)), -1)
        prob = model(features.reshape(-1, 68)).sigmoid().reshape(x.shape[0], x.shape[1], x.shape[2]).amax(2).reshape(-1).numpy()
    durations = trace[:len(prob), 82].astype(np.int64)
    frame_count = int(durations.sum())
    assert frame_count <= len(original), (frame_count, len(original))
    edited = bytearray(original)
    cursor = 0
    fired = []
    for step, duration in enumerate(durations):
        end = cursor + int(duration)
        if step >= 2 and prob[step] >= THRESHOLD:
            for i in range(cursor, end):
                edited[i] &= ~DIRECTION_BITS
            fired.append(step)
        cursor = end
    assert cursor == frame_count
    tail_frames = len(original) - cursor
    changed = [i for i, (a, b) in enumerate(zip(original, edited)) if a != b]
    assert all((original[i] ^ edited[i]) & ~DIRECTION_BITS == 0 for i in changed)
    out = OUT / folder.name
    out.mkdir(parents=True, exist_ok=True)
    (out / 'actions.bin').write_bytes(edited)
    meta = dict(name=folder.name, steps=len(prob), frames=len(original), threshold=THRESHOLD,
                fired=len(fired), fired_steps=fired, changed_frames=len(changed),
                direction_only=True, action_override=0, tail_frames=tail_frames,
                original=str(folder / 'actions.bin'))
    (out / 'gate.json').write_text(json.dumps(meta, indent=2))
    return meta

def main():
    torch.set_num_threads(1)
    net, model = load_model()
    source = D / 'clips' / 'held_24'
    result = episode(net, model, source)
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2))
    print(result)

if __name__ == '__main__':
    main()
