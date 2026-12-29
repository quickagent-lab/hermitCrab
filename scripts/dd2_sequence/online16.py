"""Round 16: causal, conservative direction gate over held-out rollouts."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from conflict12 import frozen, Conflict
from event_cache import D, rows, build

OUT = Path(os.environ.get('DD2_R16_OUT', 'outputs/dd2-round16')) / 'online'
MODEL = D.parent / 'dd2-round12' / 'conflict' / 'conflict.pt'
THRESHOLD = .90
DIRECTION_BITS = 16 | 32 | 64 | 128


def load_models():
    net = frozen().eval()
    detector = Conflict().eval()
    detector.load_state_dict(torch.load(MODEL, map_location='cpu', weights_only=True))
    return net, detector


def causal_prob(net, detector, parts):
    x, action, _, _ = parts
    with torch.no_grad():
        out, _, gates = net(x, action)
        delta = torch.zeros_like(x)
        delta[:, 1:] = (x[:, 1:] - x[:, :-1]).abs()
        prev = torch.zeros_like(out)
        prev[:, 1:] = out[:, :-1]
        features = torch.cat((x, prev, delta.mean(-1, keepdim=True), gates.unsqueeze(-1)), -1)
        prob = detector(features.reshape(-1, 68)).sigmoid()
        prob = prob.reshape(x.shape[0], x.shape[1], x.shape[2]).amax(2)
    # Nested.forward is causal in time; verify that future frames do not affect prefix scores.
    if x.shape[1] >= 4:
        cut = 3
        altered = x.clone()
        altered[:, cut + 1:] = 1.0 - altered[:, cut + 1:]
        with torch.no_grad():
            out2, _, gates2 = net(altered, action)
            delta2 = torch.zeros_like(altered)
            delta2[:, 1:] = (altered[:, 1:] - altered[:, :-1]).abs()
            prev2 = torch.zeros_like(out2)
            prev2[:, 1:] = out2[:, :-1]
            feat2 = torch.cat((altered, prev2, delta2.mean(-1, keepdim=True), gates2.unsqueeze(-1)), -1)
            prob2 = detector(feat2.reshape(-1, 68)).sigmoid()
            prob2 = prob2.reshape(x.shape[0], x.shape[1], x.shape[2]).amax(2)
        assert torch.equal((prob[:, :cut + 1] >= THRESHOLD),
                           (prob2[:, :cut + 1] >= THRESHOLD))
    return prob.reshape(-1).numpy()


def gate_episode(net, detector, row):
    folder = D / 'clips' / row['key']
    parts = build(row)
    prob = causal_prob(net, detector, parts)
    trace = np.fromfile(folder / 'trace.f32', dtype='<f4').reshape(-1, 88)
    original = bytearray((folder / 'actions.bin').read_bytes())
    durations = trace[:len(prob), 82].astype(np.int64)
    covered = int(durations.sum())
    assert covered <= len(original)
    edited = bytearray(original)
    cursor = 0
    streak = 0
    fired = []
    for step, duration in enumerate(durations):
        end = cursor + int(duration)
        conflict = prob[step] >= THRESHOLD
        no_progress = trace[step, 83] == 0
        no_danger = trace[step, 84] == 0 and trace[step, 85] == 0
        streak = streak + 1 if conflict else 0
        if step >= 2 and streak >= 2 and no_progress and no_danger:
            for i in range(cursor, end):
                edited[i] &= ~DIRECTION_BITS
            fired.append(step)
        cursor = end
    assert cursor == covered
    changed = [i for i, (a, b) in enumerate(zip(original, edited)) if a != b]
    assert all(((original[i] ^ edited[i]) & ~DIRECTION_BITS) == 0 for i in changed)
    out = OUT / row['key']
    out.mkdir(parents=True, exist_ok=True)
    (out / 'actions.bin').write_bytes(edited)
    meta = dict(name=row['key'], steps=len(prob), frames=len(original), covered=covered,
                tail_frames=len(original) - covered, threshold=THRESHOLD,
                fired=len(fired), changed_frames=len(changed), fired_steps=fired,
                direction_only=True, future_labels_used=False, action_override=0)
    (out / 'gate.json').write_text(json.dumps(meta, indent=2))
    return meta


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    net, detector = load_models()
    results = [gate_episode(net, detector, row) for row in rows('held')]
    summary = dict(episodes=results, episodes_count=len(results),
                   changed_frames=sum(x['changed_frames'] for x in results),
                   fired=sum(x['fired'] for x in results),
                   future_labels_used=False, direction_only=True)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == '__main__':
    main()
