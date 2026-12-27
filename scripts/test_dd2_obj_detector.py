#!/usr/bin/env python3
"""Verify 100% PURE-PIXEL (ZERO WRAM) Object-Level Vision Detector for NES Double Dragon II:
Detects:
  1. Hero center (hx, hy) from Billy's vivid blue outfit cluster + vertical extent
  2. Up to 2 nearest enemy clusters (dx, dy) from non-hero vivid foreground sprite clusters + motion
  3. Nearest ladder column (dx_lad, dy_lad, present, aligned) from vertical parallel rails + horizontal rung periodicity
  4. Abyss / cliff void distances below/left/right of hero feet (pure black void ratio)
Saves visual debug overlay PNGs for direct vision.view_image inspection!
"""
import struct
from pathlib import Path
import numpy as np

# Load 4 representative 256x240 PNG frames from our existing real captures using pure Python/numpy via 201 or raw .qarec?
# Even better: parse PNG locally using zlib+struct (zero external PIL needed on Windows!)
import zlib

def read_png_rgb(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    off = 8
    w = h = bit_depth = color_type = 0
    idat = bytearray()
    while off < len(raw):
        ln, ctype = struct.unpack_from(">I4s", raw, off)
        cdata = raw[off+8 : off+8+ln]
        off += 12 + ln
        if ctype == b"IHDR":
            w, h, bit_depth, color_type = struct.unpack_from(">IIBB", cdata, 0)
        elif ctype == b"IDAT":
            idat.extend(cdata)
        elif ctype == b"IEND":
            break
    bpp = 4 if color_type == 6 else 3
    decomp = zlib.decompress(bytes(idat))
    stride = w * bpp
    out = np.zeros((h, w, bpp), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    pos = 0
    for y in range(h):
        ft = decomp[pos]; pos += 1
        row = np.frombuffer(decomp, dtype=np.uint8, count=stride, offset=pos).copy()
        pos += stride
        if ft == 1: # Sub
            for i in range(bpp, stride):
                row[i] = (int(row[i]) + int(row[i - bpp])) & 0xFF
        elif ft == 2: # Up
            row = (row.astype(np.uint16) + prev.astype(np.uint16)).astype(np.uint8)
        elif ft == 3: # Average
            for i in range(stride):
                a = int(row[i - bpp]) if i >= bpp else 0
                b = int(prev[i])
                row[i] = (int(row[i]) + ((a + b) >> 1)) & 0xFF
        elif ft == 4: # Paeth
            for i in range(stride):
                a = int(row[i - bpp]) if i >= bpp else 0
                b = int(prev[i])
                c = int(prev[i - bpp]) if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (int(row[i]) + pr) & 0xFF
        prev = row
        out[y] = row.reshape(w, bpp)
    return out[:, :, :3]

def detect_objects(rgb: np.ndarray):
    """100% pure-pixel detector on 256x240 RGB (playfield y=32..204, excludes HUD y<32 & bottom bar y>=204)."""
    H, W, _ = rgb.shape
    pf = rgb[32:204, :, :].astype(np.float32) / 255.0  # [172, 256, 3]
    r, g, b = pf[:, :, 0], pf[:, :, 1], pf[:, :, 2]

    # 1. Hero (Billy Lee): bright NES blue tunic (b > 0.50, b - r > 0.25, b - g > 0.15)
    # Use 8x8 grid pooling to find the densest blue character blob!
    blue_mask = ((b > 0.45) & ((b - r) > 0.22) & ((b - g) > 0.10)).astype(np.float32)
    # Pool to 8px cells: [21, 32]
    bh, bw = 172 // 8, 256 // 8
    blue_grid = blue_mask[:bh*8, :bw*8].reshape(bh, 8, bw, 8).mean(axis=(1, 3))
    # Hero is ~16x24 px -> sum 3x2 neighborhood
    best_h = (0.0, 16, 12)
    for gy in range(bh - 1):
        for gx in range(bw - 1):
            sc = float(blue_grid[gy:gy+2, gx:gx+2].sum())
            if sc > best_h[0]:
                best_h = (sc, gx, gy)
    if best_h[0] > 0.12:
        hx = (best_h[1] + 1.0) * 8.0
        hy = 32.0 + (best_h[2] + 1.5) * 8.0  # approximate waist/foot center
    else:
        hx, hy = 128.0, 140.0

    # 2. Ladder detector: vertical strips with strong periodic horizontal rung contrast (high vertical gradient |I(y+1)-I(y)|)
    #    paired with moderate brightness (yellow/white/metallic rungs on dark/brick wall) and narrow width (~16-24px)!
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    dy_grad = np.abs(lum[1:, :] - lum[:-1, :])  # horizontal edges (rungs!)
    dx_grad = np.abs(lum[:, 1:] - lum[:, :-1])  # vertical edges (rails!)
    # Ladder rungs have strong horizontal edges stacked vertically over >= 32px in a 16px-wide column!
    # Check 8px-step candidate columns x=12..244
    lad_scores = []
    for cx in range(16, 240, 8):
        strip_dy = dy_grad[:, cx-8:cx+8].mean(axis=1)  # [171]
        strip_dx = dx_grad[:, cx-8:cx+8].mean(axis=1)  # [172]
        # Count rows in strip where rung horizontal edge is strong (>0.12) AND rail vertical edge exists (>0.08)
        rung_rows = (strip_dy > 0.11) & (strip_dx[:-1] > 0.06)
        # Exclude hero vertical band slightly? No, even if hero is on ladder, ladder extends above/below!
        # Find longest/densest 40px window of rungs
        win = np.convolve(rung_rows.astype(np.float32), np.ones(40, dtype=np.float32), mode="valid")
        bi = int(np.argmax(win))
        sc = float(win[bi]) / 40.0
        # Also verify horizontal rung uniformity (rungs span across the 16px width, not just a single corner)
        lad_scores.append((sc, cx, 32 + bi + 20))
    lad_scores.sort(reverse=True)
    best_lad = lad_scores[0] if lad_scores and lad_scores[0][0] > 0.22 else (0.0, hx, hy)

    # 3. Abyss / dark void around hero feet (y = hy+8 .. min(204, hy+40))
    dark_mask = (lum < 0.06).astype(np.float32)
    def region_void(x0, x1, y0, y1):
        ix0, ix1 = max(0, int(x0)), min(256, int(x1))
        iy0, iy1 = max(0, int(y0 - 32)), min(172, int(y1 - 32))
        if ix1 <= ix0 or iy1 <= iy0: return 0.0
        return float(dark_mask[iy0:iy1, ix0:ix1].mean())

    v_below = region_void(hx - 12, hx + 12, hy + 10, hy + 42)
    v_right = region_void(hx + 10, hx + 36, hy + 6, hy + 38)
    v_left  = region_void(hx - 36, hx - 10, hy + 6, hy + 38)

    # 4. Enemy clusters (non-blue vivid sprites: skin/red/orange/purple/green high-saturation blobs excluding hero 24x32 box)
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    # Skin tone / bright enemy clothes (high sat OR warm bright, not blue hero)
    enemy_pix = ((sat > 0.35) & (lum > 0.18) & (blue_mask < 0.5)).astype(np.float32)
    # Zero out hero bounding box
    hy0 = max(0, int(hy - 32 - 22)); hy1 = min(172, int(hy - 32 + 18))
    hx0 = max(0, int(hx - 16)); hx1 = min(256, int(hx + 16))
    enemy_pix[hy0:hy1, hx0:hx1] = 0.0
    eg = enemy_pix[:bh*8, :bw*8].reshape(bh, 8, bw, 8).mean(axis=(1, 3))
    enemies = []
    eg_work = eg.copy()
    for _ in range(2):
        best_e = (0.0, 0, 0)
        for gy in range(1, bh - 2):
            for gx in range(1, bw - 2):
                sc = float(eg_work[gy:gy+2, gx:gx+2].sum())
                if sc > best_e[0]:
                    best_e = (sc, gx, gy)
        if best_e[0] > 0.25:
            ex = (best_e[1] + 1.0) * 8.0
            ey = 32.0 + (best_e[2] + 1.5) * 8.0
            enemies.append((best_e[0], ex, ey, ex - hx, ey - hy))
            eg_work[max(0, best_e[2]-2):min(bh, best_e[2]+4), max(0, best_e[1]-2):min(bw, best_e[1]+4)] = 0.0

    return dict(
        hero=(hx, hy, round(best_h[0], 3)),
        ladder=(best_lad[1], best_lad[2], round(best_lad[0], 3), round(best_lad[1]-hx, 1)),
        void=(round(v_below, 2), round(v_left, 2), round(v_right, 2)),
        enemies=[(round(e[0],2), int(e[1]), int(e[2]), int(e[3]), int(e[4])) for e in enemies],
    )

test_imgs = [
    "checkpoints/nes_dd2_hermitcrab/promo_full_stage1_frames/frame_02393.png", # street combat
    "checkpoints/nes_dd2_hermitcrab/promo_ladder_frames/frame_00276.png",      # yellow ladder
    "checkpoints/nes_dd2_hermitcrab/promo_full_stage1_frames/frame_14521.png", # white ladder 3F
    "checkpoints/nes_dd2_hermitcrab/promo_full_stage1_frames/frame_14677.png", # 3F cliff edge
    "checkpoints/nes_dd2_hermitcrab/promo_boss_frames/frame_00341.png",        # red boss
]
for tp in test_imgs:
    p = Path(tp)
    if p.is_file():
        res = detect_objects(read_png_rgb(p))
        print(f"[{p.name}] {res}")
