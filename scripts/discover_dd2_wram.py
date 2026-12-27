#!/usr/bin/env python3
"""Discover Double Dragon II (NES) Stage-1 WRAM signals from double_dragon_full_02.qarec:
scroll progress, sub-area/rooftop/stage-clear flags, P1/enemy HP & coordinates!"""
import struct
from pathlib import Path

p = Path("data/nes_traces/double_dragon_full_02.qarec")
data = p.read_bytes()
off = 8
ver, = struct.unpack_from("<I", data, off); off += 4
sl, = struct.unpack_from("<I", data, off); off += 4 + sl
rl, = struct.unpack_from("<I", data, off); off += 4 + rl
w, h, ch, ram_len = struct.unpack_from("<IIBI", data, off); off += 13
fb = w * h * ch
rs = 16 + fb + ram_len
n = (len(data) - off) // rs
print(f"Loaded {n} frames ({n/60:.1f}s), ram_len={ram_len}")

# Sample every 30 frames (0.5s) across the full 182.5s Stage-1 clear!
step = 30
ts = list(range(0, n, step))
rams = []
masks = []
for i in ts:
    cur = off + i * rs
    _, m1, _, _, _ = struct.unpack_from("<QHHHH", data, cur)
    masks.append(m1 & 0xFF)
    rams.append(data[cur + 16 + fb : cur + 16 + fb + ram_len])

# 1. Print known/famous NES Double Dragon II RAM map probes across timeline checkpoints
# Reference classic DD2 NES RAM map:
#   0x0041: Current Mission/Stage?  0x0042/0x0043: Sub-stage/room?
#   0x0071/0x0072: Camera Scroll X? 0x0073/0x0074: Camera Scroll Y?
#   0x041E: P1 HP, 0x0420: E1 HP, 0x0421: E2 HP, 0x0432: Lives
# Let's scan ALL 2048 bytes for:
#   (A) Monotonic / stage-progress bytes (change 2..12 times, end != start)
#   (B) Camera scroll X (increases steadily while moving right, values 0..255 with wrap or 0..255 monotone per room)
#   (C) P1 X / Y coords (change smoothly when Rt/Lt/Up/Dn pressed!)

# Find gameplay start (first non-Start press) and stage clear moment
first_play = 0
for idx, i in enumerate(ts):
    if rams[idx][0x041E] >= 90 and rams[idx][0x0420] > 0:
        first_play = idx
        break
print(f"First combat checkpoint idx={first_play} (frame {ts[first_play]}, t={ts[first_play]/60:.1f}s)")

# Show HP & stage timeline every 10s
print("\n=== TIMELINE EVERY 10s ===")
for idx in range(0, len(ts), 20):
    r = rams[idx]
    print(f"t={ts[idx]/60:5.1f}s (f={ts[idx]:5d}) | P1_HP(041E)={r[0x041E]:3d} E1(0420)={r[0x0420]:2d} E2(0421)={r[0x0421]:2d} Lives(0432)={r[0x0432]} 0037={r[0x0037]:3d} 0041={r[0x0041]:3d} 0042={r[0x0042]:3d} 0043={r[0x0043]:3d}")

# Scan for room/scroll/progress bytes during combat [first_play .. end]
print("\n=== STAGE / AREA / SCROLL CANDIDATES ===")
# Bytes that step cleanly across the 3-minute clear (e.g. room ID, scroll hi/lo, enemy wave counter)
room_cands = []
scroll_cands = []
for addr in range(ram_len):
    col = [rams[k][addr] for k in range(first_play, len(ts))]
    uniq = sorted(set(col))
    if 2 <= len(uniq) <= 10 and col[0] != col[-1]:
        # Count transitions
        tr = sum(col[k+1] != col[k] for k in range(len(col)-1))
        if 1 <= tr <= 12:
            room_cands.append((addr, tr, col[0], col[-1], uniq))
    # Scroll X candidate: wide range (>80), mostly non-decreasing steps between 0..+24
    if max(col) - min(col) >= 100:
        diffs = [col[k+1] - col[k] for k in range(len(col)-1)]
        pos = sum(1 <= d <= 40 for d in diffs)
        neg = sum(-40 <= d <= -1 for d in diffs)
        if pos >= 8 and pos > neg * 2.5:
            scroll_cands.append((addr, pos, neg, min(col), max(col), col[0], col[-1]))

print(f"Room/Stage-phase candidates ({len(room_cands)}, showing first 25):")
for c in room_cands[:25]:
    print(f"  0x{c[0]:04X}: transitions={c[1]:2d} start={c[2]:3d} end={c[3]:3d} vals={c[4]}")

print(f"\nScroll/Progress X candidates ({len(scroll_cands)}, showing top 20):")
scroll_cands.sort(key=lambda x: -x[1])
for c in scroll_cands[:20]:
    print(f"  0x{c[0]:04X}: pos_steps={c[1]:3d} neg_steps={c[2]:2d} range=[{c[3]},{c[4]}] start={c[5]:3d} end={c[6]:3d}")

# Specifically check where scroll/room changes during the exact Stage-1 -> Stage-2 transition (last 30s)
print("\n=== LAST 35s TIMELINE (Boss -> Stage 2 Transition) ===")
for idx in range(max(0, len(ts)-70), len(ts), 4):
    r = rams[idx]
    print(f"t={ts[idx]/60:5.1f}s | P1_HP={r[0x041E]:3d} E1={r[0x0420]:2d} E2={r[0x0421]:2d} 0037={r[0x0037]:3d} 0041={r[0x0041]:3d} 0042={r[0x0042]:3d} 0043={r[0x0043]:3d} 0044={r[0x0044]:3d} 0045={r[0x0045]:3d}")
