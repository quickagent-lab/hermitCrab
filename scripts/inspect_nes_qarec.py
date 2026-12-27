#!/usr/bin/env python3
"""Zero-dependency QAREC001 NES recording inspector (exact binary spec from qa-plugin-nes/training.rs)."""

import struct
import sys
from collections import Counter
from pathlib import Path

BTN_NAMES = ["A", "B", "Sel", "St", "Up", "Dn", "Lt", "Rt"]

def mask_str(m: int) -> str:
    s = [BTN_NAMES[i] for i in range(8) if m & (1 << i)]
    return "+".join(s) if s else "NOOP"

def parse_qarec(path: Path):
    data = path.read_bytes()
    assert data[:8] == b"QAREC001", f"bad magic: {data[:8]!r}"
    off = 8
    ver, = struct.unpack_from("<I", data, off); off += 4
    sys_len, = struct.unpack_from("<I", data, off); off += 4
    sys_name = data[off:off+sys_len].decode("utf-8", errors="replace"); off += sys_len
    rom_len, = struct.unpack_from("<I", data, off); off += 4
    rom_name = data[off:off+rom_len].decode("utf-8", errors="replace"); off += rom_len
    w, h, ch, ram_len = struct.unpack_from("<IIBI", data, off); off += 13
    frame_bytes = w * h * ch
    rec_size = 16 + frame_bytes + ram_len
    n_frames = (len(data) - off) // rec_size
    meta = dict(ver=ver, sys_name=sys_name, rom_name=rom_name, w=w, h=h, ch=ch, ram_len=ram_len, n_frames=n_frames, header_bytes=off, rec_size=rec_size)
    return data, meta

def main():
    p = Path(sys.argv[1] if len(sys.argv) > 1 else "data/nes_traces/double_dragon_01.qarec")
    data, meta = parse_qarec(p)
    w, h, ch, ram_len, n_frames = meta["w"], meta["h"], meta["ch"], meta["ram_len"], meta["n_frames"]
    frame_bytes = w * h * ch
    rec_size = meta["rec_size"]
    off = meta["header_bytes"]
    print(f"FILE: {p} ({len(data)/1048576:.2f} MB) | ver={meta['ver']} sys={meta['sys_name']} rom={meta['rom_name']}")
    print(f"SPEC: {w}x{h}x{ch} ram={ram_len} | n_records={n_frames} (rem_bytes={(len(data)-off)%rec_size})")

    fnums, p1_masks, p2_masks, rams = [], [], [], []
    cur = off
    for _ in range(n_frames):
        fnum, m1, m2, m3, m4 = struct.unpack_from("<QHHHH", data, cur)
        fnums.append(fnum)
        p1_masks.append(m1 & 0xFF)
        p2_masks.append(m2 & 0xFF)
        if ram_len > 0:
            rams.append(data[cur + 16 + frame_bytes : cur + 16 + frame_bytes + ram_len])
        cur += rec_size

    if len(fnums) >= 2:
        df = sorted(fnums[i+1] - fnums[i] for i in range(len(fnums)-1))
        print(f"FRAME_NUMS: {fnums[0]}..{fnums[-1]} (span={fnums[-1]-fnums[0]} frames = {(fnums[-1]-fnums[0])/60:.1f}s) | step_median={df[len(df)//2]} min={df[0]} max={df[-1]}")

    cnt = Counter(p1_masks)
    noop = cnt.get(0, 0)
    print(f"P1 ACTION RATIO: active={n_frames-noop}/{n_frames} ({100*(n_frames-noop)/max(1,n_frames):.1f}%) | unique_masks={len(cnt)}")
    for m, c in cnt.most_common(14):
        print(f"  mask={m:3d} ({mask_str(m):14s}): {c:5d} ({100*c/max(1,n_frames):5.1f}%)")

    if rams:
        known = [
            ("0x041E (DD2 P1 HP)", 0x041E),
            ("0x041F (DD2 P2 HP)", 0x041F),
            ("0x0420 (DD2 E1 HP)", 0x0420),
            ("0x0421 (DD2 E2 HP)", 0x0421),
            ("0x00B4 (DD2 P1 X)", 0x00B4),
            ("0x00C6 (DD2 P1 Y)", 0x00C6),
            ("0x0037 (DD2 Stage)", 0x0037),
            ("0x0432 (DD2 Lives)", 0x0432),
            ("0x0041 (DD2 P1 HP alt)", 0x0041),
            ("0x041A (DD2 HP alt2)", 0x041A),
            ("0x03B4 (DD2 P1 HP3)", 0x03B4),
            ("0x0418 (DD2 P1 HP4)", 0x0418),
        ]
        print("KNOWN DD2 RAM PROBES:")
        for label, addr in known:
            if addr < ram_len:
                col = [r[addr] for r in rams]
                diffs = [col[i+1] - col[i] for i in range(len(col)-1)]
                print(f"  {label:24s}: start={col[0]:3d} end={col[-1]:3d} min={min(col):3d} max={max(col):3d} chg={sum(d!=0 for d in diffs):4d} dec={sum(d<0 for d in diffs):3d}")

        cands = []
        for addr in range(ram_len):
            col = [r[addr] for r in rams]
            vmax, vmin = max(col), min(col)
            if vmax == vmin or vmax > 96 or col[0] == 0:
                continue
            diffs = [col[i+1] - col[i] for i in range(len(col)-1)]
            dec = sum(d < 0 for d in diffs)
            inc = sum(d > 0 for d in diffs)
            if 1 <= dec <= 30 and inc <= 10:
                neg = [d for d in diffs if d < 0]
                if neg and min(neg) >= -16:
                    cands.append((addr, col[0], col[-1], vmin, vmax, dec, inc, sorted(set(neg))[:5]))
        print(f"AUTO HP/PAIN CANDIDATES ({len(cands)} found, top 20):")
        for c in cands[:20]:
            print(f"  0x{c[0]:04X}: start={c[1]:2d} end={c[2]:2d} [{c[3]}..{c[4]}] dec={c[5]:2d} inc={c[6]:2d} neg={c[7]}")

if __name__ == "__main__":
    main()
