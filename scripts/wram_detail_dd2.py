#!/usr/bin/env python3
"""Verify exact Double Dragon II Stage-1 progress, P1 X/Y, camera scroll, and ladder/rooftop flags in double_dragon_full_02.qarec."""
import struct
from pathlib import Path

p = Path("data/nes_traces/double_dragon_full_02.qarec")
data = p.read_bytes()
off = 8
off += 4
sl, = struct.unpack_from("<I", data, off); off += 4 + sl
rl, = struct.unpack_from("<I", data, off); off += 4 + rl
w, h, ch, ram_len = struct.unpack_from("<IIBI", data, off); off += 13
fb = w * h * ch
rs = 16 + fb + ram_len
n = (len(data) - off) // rs

def get_ram(i):
    cur = off + i * rs
    return data[cur + 16 + fb : cur + 16 + fb + ram_len]

def get_mask(i):
    cur = off + i * rs
    return struct.unpack_from("<QHHHH", data, cur)[1] & 0xFF

# Check 0x0486, 0x0071..0x0077, 0x00B0..0x00CA, 0x041E..0x0435, 0x045C every 10 seconds during Stage 1
print("=== DETAILED STAGE-1 PROGRESSION (t=20s..180s) ===")
for sec in range(20, 185, 10):
    i = min(n - 1, sec * 60)
    r = get_ram(i)
    # DD2 NES known entity coords are often around 0x0470..0x04A0 or 0x00B0..0x00D0
    print(f"t={sec:3d}s | 0486={r[0x0486]:3d} 048C={r[0x048C]:3d} | 0071={r[0x0071]:3d} 0072={r[0x0072]:3d} 0073={r[0x0073]:3d} | 00C7={r[0x00C7]:02X} Z(045C)={r[0x045C]:2d} | HP={r[0x041E]:3d} E1={r[0x0420]:2d} E2={r[0x0421]:2d} 0037={r[0x0037]:3d}")

# Find exact bytes that increase when pressing Rt (128) and decrease when pressing Lt (64) during gameplay [1200..9000]
rt_scores = []
up_scores = []
for addr in range(ram_len):
    rt_inc, rt_dec, lt_inc, lt_dec = 0, 0, 0, 0
    up_inc, up_dec, dn_inc, dn_dec = 0, 0, 0, 0
    prev = get_ram(1200)[addr]
    for i in range(1204, 8400, 4):
        cur = get_ram(i)[addr]
        m = get_mask(i - 2)
        d = cur - prev
        if -12 <= d <= 12 and d != 0:
            if (m & 128) and not (m & 64):
                if d > 0: rt_inc += 1
                else: rt_dec += 1
            elif (m & 64) and not (m & 128):
                if d > 0: lt_inc += 1
                else: lt_dec += 1
            if (m & 16) and not (m & 32):
                if d > 0: up_inc += 1
                else: up_dec += 1
            elif (m & 32) and not (m & 16):
                if d > 0: dn_inc += 1
                else: dn_dec += 1
        prev = cur
    if rt_inc + lt_dec >= 60 and rt_inc > rt_dec * 3 and lt_dec > lt_inc * 3:
        rt_scores.append((rt_inc + lt_dec, addr, rt_inc, rt_dec, lt_inc, lt_dec))
    if up_dec + dn_inc >= 15 and up_dec > up_inc * 2 and dn_inc > dn_dec * 2:
        up_scores.append((up_dec + dn_inc, addr, up_dec, up_inc, dn_inc, dn_dec))

rt_scores.sort(reverse=True)
up_scores.sort(reverse=True)
print("\nTOP P1_X / SCROLL_X BYTES (Rt+, Lt-):")
for s in rt_scores[:8]:
    print(f"  0x{s[1]:04X}: score={s[0]} (Rt+:{s[2]} Rt-:{s[3]} Lt+:{s[4]} Lt-:{s[5]})")
print("\nTOP P1_Y BYTES (Up-, Dn+):")
for s in up_scores[:8]:
    print(f"  0x{s[1]:04X}: score={s[0]} (Up-:{s[2]} Up+:{s[3]} Dn+:{s[4]} Dn-:{s[5]})")
