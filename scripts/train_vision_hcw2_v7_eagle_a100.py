#!/usr/bin/env python3
"""
HCW2 v7 ("Eagle Eye") — High-Res `256x64` Stroke-Preserving CTC + HCE1-v7 Twin-Sphere Vision Organ.

Unifies BOTH target scenarios in ONE tiny ~7 MB pure-CPU zero-Python Rust organ (2,200x smaller than 8B VL Embedding!):
  1. QuickAgent GUI Grounding: reads small CJK/EN button text, two-line form labels+inputs, icons,
     and predicts action/state robustly under light/dark/inverted themes.
  2. Multimodal Document/Screenshot RAG (replacing heavy 8B VL Embedding): maps any cropped document/table/
     webpage text image DIRECTLY onto frozen `HCE1 v7`'s 128D unit sphere (`cos(k_vision, k_hce1) -> 0.90+`)
     AND reads exact `seen_text` via greedy CTC decoding!

Zero Rust Format Breaking Changes:
  - Uses the exact same `HCW2` v1 dynamic binary header (`in_w=256, in_h=64, seq_len=64, d_model=224,
    num_layers=6, num_heads=4, d_ff=448`), directly loadable by `HCW2VisionOrgan::load_hcw2` with 0-bit PASS!

Key Upgrades over HCW2 v6 (v6: blind CTC 56.1%, blind Top-1 29.6%):
  1. Higher crisp resolution `256x64` -> 3x stride-2 -> `64x8` -> `64` reading columns (+78% pixels, 8 vertical stroke bins).
  2. Real Windows rendering fonts (`/tmp/win_fonts`: Microsoft YaHei Regular/Bold, Segoe UI, Consolas, SimSun, SimHei)
     mixed with Linux Noto/WenQuanYi fonts -> eliminates Linux-vs-Windows font domain gap!
  3. 5 realistic UI & Document crop renderers (buttons w/ icons, 2-line label+input forms, doc/PDF/table lines
     with neighbor-line bleed & JPEG/scale jitter, checkboxes/toggles, alert buttons).
  4. Twin-Key Direct Cosine Regression (`k_vis <-> HCE1_v7.encode_key(text)`) + Paraphrase Query InfoNCE
     (`k_vis <-> HCE1_v7.encode_query(paraphrase)`) + CTC sequence supervision.
  5. Strict Anti-Leakage:
     - Excludes EVERY OCR phrase from the 20 held-out `blind_unseen` desktop screens AND every phrase from
       the 100-item `BLIND_DOC_RAG_100` zero-lexical screenshot retrieval benchmark!
     - `best_state` selected strictly on internal validation (`16` val screens + internal doc val).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_vision_hippo_a100 import (
    FrozenHCE1Encoder,
    RMSNorm,
    VisEncBlock,
    write_f16_tensor,
    write_linear_hcv1,
    write_u32,
)
from train_vision_hcw1_v4_a100 import ACT2ID, ACTIONS, STATES, augment_pil, img_to_tensor, map_state
from train_vision_hcw1_v5_pretrain_a100 import norm_key
from train_vision_hcw2_ocr_a100 import (
    HCW2_MAGIC,
    HCW2_VERSION,
    POS_1D_SCALE,
    build_1d_pe,
    ctc_greedy_decode,
    edit_distance,
    write_conv2d_rect,
)

IN_W = 256
IN_H = 64
SEQ_LEN = 64  # 256 / 4 = 64 horizontal columns (4px/col, 8 vertical stroke bins)


def letterbox_crop_v7(im: Image.Image, target_w: int = IN_W, target_h: int = IN_H) -> torch.Tensor:
    im = im.convert("RGB")
    w, h = im.size
    if w <= 0 or h <= 0:
        canvas = Image.new("RGB", (target_w, target_h), (245, 245, 245))
        return img_to_tensor(canvas)
    scale = min(target_w / float(w), target_h / float(h))
    nw = max(1, min(target_w, int(round(w * scale))))
    nh = max(1, min(target_h, int(round(h * scale))))
    resized = im.resize((nw, nh), Image.BICUBIC)
    # Border-mean pad to avoid artificial stark frame artifacts
    arr = np.asarray(resized, dtype=np.float32)
    bg = tuple(int(round(float(x))) for x in arr[0, :, :].mean(axis=0))
    canvas = Image.new("RGB", (target_w, target_h), bg)
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas.paste(resized, (ox, oy))
    return img_to_tensor(canvas)


class HCW2EagleOrgan(nn.Module):
    """Exact HCW2 v1 wire-compatible high-resolution 256x64 Eagle-Eye Vision Organ (~7.0 MB FP16)."""

    def __init__(
        self,
        ctc_vocab_size: int,
        d_model: int = 224,
        num_layers: int = 6,
        num_heads: int = 4,
        d_ff: int = 448,
        out_dim: int = 128,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.ctc_vocab_size = ctc_vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.out_dim = out_dim

        # Stroke-preserving 3-stage ConvStem: 256x64 -> 128x32 -> 64x16 -> 64x8 -> 64x1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=True)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=True)
        self.conv3 = nn.Conv2d(64, d_model, kernel_size=3, stride=(2, 1), padding=1, bias=True)
        self.conv_col = nn.Conv2d(d_model, d_model, kernel_size=(8, 1), stride=(8, 1), padding=0, bias=True)

        self.register_buffer("pos_1d", build_1d_pe(SEQ_LEN, d_model))
        self.layers = nn.ModuleList(
            [VisEncBlock(d_model, num_heads, d_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.ctc_head = nn.Linear(d_model, ctc_vocab_size, bias=True)

        self.pool_q = nn.Parameter(torch.randn(d_model) * (1.0 / math.sqrt(d_model)))
        self.proj_widget = nn.Linear(d_model, out_dim, bias=True)
        self.action_head = nn.Linear(d_model, len(ACTIONS), bias=True)
        self.state_head = nn.Linear(d_model, len(STATES), bias=True)

    def forward(self, img: torch.Tensor):
        # img: [B, 3, 64, 256]
        x = 0.5 * F.relu(self.conv1(img)).pow(2)
        x = 0.5 * F.relu(self.conv2(x)).pow(2)
        x = 0.5 * F.relu(self.conv3(x)).pow(2)  # [B, D, 8, 64]
        x = self.conv_col(x).squeeze(2)         # [B, D, 64]
        x = x.transpose(1, 2).contiguous()      # [B, 64, D]
        x = x + (POS_1D_SCALE * self.pos_1d).unsqueeze(0)
        for blk in self.layers:
            x = blk(x)
        h = self.final_norm(x)

        ctc_logits = self.ctc_head(h)           # [B, 64, V]
        sc = (h @ self.pool_q) / math.sqrt(float(self.d_model))
        w_raw = F.relu(sc).pow(2) + 1e-4
        w = w_raw / w_raw.sum(dim=-1, keepdim=True)
        pooled = torch.einsum("bn,bnd->bd", w, h)

        k_vec = F.normalize(self.proj_widget(pooled), p=2, dim=-1, eps=1e-6)
        act_logits = self.action_head(pooled)
        state_logits = self.state_head(pooled)
        return ctc_logits, k_vec, act_logits, state_logits


def export_hcw2_v7(model: HCW2EagleOrgan, id_to_char: list[str], out_path: Path) -> None:
    m = model.eval().cpu()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(HCW2_MAGIC)
        write_u32(f, HCW2_VERSION)
        for v in (
            IN_W,
            IN_H,
            SEQ_LEN,
            m.d_model,
            m.num_layers,
            m.num_heads,
            m.d_ff,
            m.out_dim,
            len(ACTIONS),
            len(STATES),
            len(id_to_char),
        ):
            write_u32(f, v)
        for ch in id_to_char:
            b = ch.encode("utf-8")
            write_u32(f, len(b))
            f.write(b)

        write_conv2d_rect(f, m.conv1)
        write_conv2d_rect(f, m.conv2)
        write_conv2d_rect(f, m.conv3)
        write_conv2d_rect(f, m.conv_col)

        for blk in m.layers:
            write_f16_tensor(f, blk.norm1.weight)
            write_linear_hcv1(f, blk.wq)
            write_linear_hcv1(f, blk.wk)
            write_linear_hcv1(f, blk.wv)
            write_linear_hcv1(f, blk.wo)
            write_f16_tensor(f, blk.norm2.weight)
            write_linear_hcv1(f, blk.ffn1)
            write_linear_hcv1(f, blk.ffn2)

        write_f16_tensor(f, m.final_norm.weight)
        write_linear_hcv1(f, m.ctc_head)
        write_f16_tensor(f, m.pool_q)
        write_linear_hcv1(f, m.proj_widget)
        write_linear_hcv1(f, m.action_head)
        write_linear_hcv1(f, m.state_head)
    print(f"[EXPORT HCW2-v7] {out_path} ({out_path.stat().st_size / 1048576:.2f} MB)", flush=True)


def discover_rich_fonts() -> list[tuple[str, int]]:
    """Prioritize real Windows UI fonts (/tmp/win_fonts) + Linux CJK fonts so rendering matches real desktop & docs."""
    cands: list[tuple[str, int]] = []
    win_dir = Path("/tmp/win_fonts")
    if win_dir.is_dir():
        for fn, weight in [
            ("msyh.ttc", 4),
            ("msyhbd.ttc", 3),
            ("simhei.ttf", 2),
            ("simsun.ttc", 2),
            ("segoeui.ttf", 1),
            ("consola.ttf", 1),
        ]:
            p = win_dir / fn
            if p.is_file():
                for _ in range(weight):
                    cands.append((str(p), 0))
    for p_str in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "/usr/share/fonts/truetype/arphic/ukai.ttc",
    ]:
        if Path(p_str).is_file():
            cands.append((p_str, 0))
    if not cands:
        raise RuntimeError("No CJK fonts found on 201!")
    return cands


_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    f = _FONT_CACHE.get(key)
    if f is None:
        f = ImageFont.truetype(path, size=size)
        _FONT_CACHE[key] = f
    return f


def pick_cjk_safe_font(fonts: list[tuple[str, int]], text: str, size: int, rng: random.Random) -> ImageFont.FreeTypeFont:
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in text)
    if has_cjk:
        cjk_fonts = [p for p, _ in fonts if not p.endswith(("segoeui.ttf", "consola.ttf"))]
        fp = rng.choice(cjk_fonts)
    else:
        fp = rng.choice(fonts)[0]
    return get_font(fp, size)


def draw_mini_icon(draw: ImageDraw.ImageDraw, x: int, y: int, sz: int, fg: tuple[int, int, int], rng: random.Random) -> None:
    kind = rng.randint(0, 5)
    r = sz // 2
    cx, cy = x + r, y + r
    if kind == 0:  # plus
        draw.line([(cx - r + 2, cy), (cx + r - 2, cy)], fill=fg, width=2)
        draw.line([(cx, cy - r + 2), (cx, cy + r - 2)], fill=fg, width=2)
    elif kind == 1:  # gear / circle
        draw.ellipse([x + 2, y + 2, x + sz - 2, y + sz - 2], outline=fg, width=2)
        draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=fg)
    elif kind == 2:  # search glass
        draw.ellipse([x + 1, y + 1, x + sz - 4, y + sz - 4], outline=fg, width=2)
        draw.line([(x + sz - 5, y + sz - 5), (x + sz - 1, y + sz - 1)], fill=fg, width=2)
    elif kind == 3:  # folder / box
        draw.rectangle([x + 1, y + 3, x + sz - 2, y + sz - 2], outline=fg, width=2)
        draw.line([(x + 1, y + 3), (x + sz // 2, y + 1)], fill=fg, width=2)
    elif kind == 4:  # close X
        draw.line([(x + 2, y + 2), (x + sz - 2, y + sz - 2)], fill=fg, width=2)
        draw.line([(x + sz - 2, y + 2), (x + 2, y + sz - 2)], fill=fg, width=2)
    else:  # chevron / arrow
        draw.line([(x + 3, y + 2), (x + sz - 3, cy), (x + 3, y + sz - 2)], fill=fg, width=2)


def render_eagle_crop(
    text: str,
    style: str,
    fonts: list[tuple[str, int]],
    rng: random.Random,
    placeholder_pool: list[str],
) -> tuple[Image.Image, int, int]:
    """
    Render crisp realistic Windows/Web/Document crop at native size then letterbox to 256x64.
    Returns `(PIL RGB Image, act_id, state_id)`.
    """
    is_dark = rng.random() < 0.45
    if is_dark:
        bg_page = (rng.randint(18, 36), rng.randint(20, 38), rng.randint(24, 44))
        bg_card = (rng.randint(32, 54), rng.randint(35, 58), rng.randint(42, 66))
        fg_main = (rng.randint(215, 248), rng.randint(218, 250), rng.randint(222, 252))
        fg_sub = (rng.randint(135, 175), rng.randint(140, 180), rng.randint(150, 190))
        border = (rng.randint(65, 95), rng.randint(70, 100), rng.randint(80, 112))
    else:
        bg_page = (rng.randint(236, 255), rng.randint(238, 255), rng.randint(240, 255))
        bg_card = (rng.randint(244, 255), rng.randint(246, 255), rng.randint(248, 255))
        fg_main = (rng.randint(18, 52), rng.randint(22, 56), rng.randint(28, 62))
        fg_sub = (rng.randint(105, 145), rng.randint(110, 150), rng.randint(118, 158))
        border = (rng.randint(188, 222), rng.randint(192, 226), rng.randint(200, 232))

    # Optional accent button color (randomized, never hardcoded to a specific label!)
    if style == "button" and rng.random() < 0.25:
        accent = rng.choice([(37, 99, 235), (16, 124, 16), (200, 48, 48), (109, 40, 217), (15, 118, 110)])
        bg_card = accent
        fg_main = (250, 252, 255)
        border = accent

    n_chars = max(1, len(text))
    if style == "form_input":
        # Two-line realistic Windows settings/modal input: label on top + rounded input box below!
        f_sz = rng.randint(14, 18)
        font = pick_cjk_safe_font(fonts, text, f_sz, rng)
        cw = max(180, min(320, int(n_chars * f_sz * 1.15) + rng.randint(40, 90)))
        ch = rng.randint(62, 76)
        im = Image.new("RGB", (cw, ch), bg_page)
        draw = ImageDraw.Draw(im)
        lx = rng.randint(8, 16)
        ly = rng.randint(4, 9)
        draw.text((lx, ly), text, fill=fg_main, font=font)
        # Input box right below label
        bx0, by0 = lx, ly + f_sz + rng.randint(5, 9)
        bx1, by1 = cw - rng.randint(8, 16), min(ch - 5, by0 + rng.randint(26, 34))
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=5, fill=bg_card, outline=border, width=1)
        if rng.random() < 0.55 and placeholder_pool:
            ph = rng.choice(placeholder_pool)[:16]
            ph_font = pick_cjk_safe_font(fonts, ph, max(12, f_sz - 2), rng)
            draw.text((bx0 + 8, by0 + 6), ph, fill=fg_sub, font=ph_font)
        act_id, state_id = ACT2ID["type_text"], STATES.index("input_box")

    elif style == "toggle":
        f_sz = rng.randint(14, 20)
        font = pick_cjk_safe_font(fonts, text, f_sz, rng)
        cw = max(150, min(310, int(n_chars * f_sz * 1.15) + rng.randint(52, 90)))
        ch = rng.randint(38, 56)
        im = Image.new("RGB", (cw, ch), bg_page)
        draw = ImageDraw.Draw(im)
        cy = ch // 2
        bx = rng.randint(10, 18)
        checked = rng.random() < 0.5
        if rng.random() < 0.5:  # checkbox
            draw.rounded_rectangle([bx, cy - 8, bx + 16, cy + 8], radius=3, fill=(37, 99, 235) if checked else bg_card, outline=border, width=2)
            if checked:
                draw.line([(bx + 3, cy), (bx + 7, cy + 4), (bx + 13, cy - 4)], fill=(255, 255, 255), width=2)
            tx = bx + 24
        else:  # pill switch
            draw.rounded_rectangle([bx, cy - 8, bx + 30, cy + 8], radius=8, fill=(37, 99, 235) if checked else border)
            kx = bx + 21 if checked else bx + 9
            draw.ellipse([kx - 6, cy - 6, kx + 6, cy + 6], fill=(255, 255, 255))
            tx = bx + 38
        draw.text((tx, max(4, cy - f_sz // 2 - 1)), text, fill=fg_main, font=font)
        act_id, state_id = ACT2ID["toggle_check"], STATES.index("toggle")

    elif style == "doc_line":
        # Realistic document / PDF / webpage / table text crop (replacing 8B VL Embedding for RAG!)
        f_sz = rng.randint(14, 22)
        font = pick_cjk_safe_font(fonts, text, f_sz, rng)
        est_w = int(sum(f_sz if ord(c) > 127 else f_sz * 0.62 for c in text))
        cw = max(140, min(360, est_w + rng.randint(24, 60)))
        ch = rng.randint(36, 62)
        if not is_dark and rng.random() < 0.25:  # warm paper tint
            bg_page = (252, 249, 240)
        im = Image.new("RGB", (cw, ch), bg_page)
        draw = ImageDraw.Draw(im)
        # Optional subtle table cell line or top/bottom bleed line
        if rng.random() < 0.35:
            draw.line([(0, ch - 2), (cw, ch - 2)], fill=border, width=1)
        if rng.random() < 0.20:
            draw.line([(0, 1), (cw, 1)], fill=border, width=1)
        tx = rng.randint(8, 22)
        ty = max(4, (ch - f_sz) // 2 + rng.randint(-3, 3))
        draw.text((tx, ty), text, fill=fg_main, font=font)
        act_id, state_id = ACT2ID["click"], STATES.index("enabled")

    else:  # "button" or "tab"
        f_sz = rng.randint(14, 21)
        font = pick_cjk_safe_font(fonts, text, f_sz, rng)
        est_w = int(sum(f_sz if ord(c) > 127 else f_sz * 0.62 for c in text))
        has_icon = rng.random() < 0.38
        pad_x = rng.randint(14, 28)
        bw = max(72, min(320, est_w + pad_x * 2 + (22 if has_icon else 0)))
        bh = rng.randint(32, 46)
        mx = rng.randint(6, 16)
        my = rng.randint(6, 14)
        im = Image.new("RGB", (bw + 2 * mx, bh + 2 * my), bg_page)
        draw = ImageDraw.Draw(im)
        if style == "tab":
            draw.rectangle([mx, my, mx + bw, my + bh], fill=bg_card)
            if rng.random() < 0.6:
                draw.line([(mx + 4, my + bh - 2), (mx + bw - 4, my + bh - 2)], fill=(37, 99, 235), width=2)
            state_id = STATES.index("tab")
        else:
            draw.rounded_rectangle([mx, my, mx + bw, my + bh], radius=rng.randint(4, 10), fill=bg_card, outline=border, width=1)
            state_id = STATES.index("enabled")
        tx = mx + pad_x
        ty = my + max(3, (bh - f_sz) // 2 - 1)
        if has_icon:
            draw_mini_icon(draw, tx - 4, my + (bh - 14) // 2, 14, fg_main, rng)
            tx += 18
        draw.text((tx, ty), text, fill=fg_main, font=font)
        act_id = ACT2ID["click"]

    # Light realistic screenshot perturbations (subpixel blur / JPEG compression / brightness jitter)
    if rng.random() < 0.20:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.55)))
    if rng.random() < 0.25:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=rng.randint(72, 95))
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
    if rng.random() < 0.25:
        im = augment_pil(im, rng)
    return im, act_id, state_id


def collect_zero_leak_pairs(
    forbidden_norms: set[str],
    max_pairs: int = 45000,
    seed: int = 20261227,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """
    Collect `(surface_text_on_image, paraphrase_query)` pairs from existing HCE1 training corpora,
    strictly excluding ALL OCR texts from the 20 blind desktop screens, AND carve out a strictly
    disjoint 100-item `BLIND_DOC_RAG_100` set (unseen phrases!) to benchmark Vision-as-VL-Embedding!
    """
    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []
    seen_surf: set[str] = set()

    def try_add(surf: str, query: str) -> None:
        s = re.sub(r"\s+", " ", str(surf or "")).strip()
        q = re.sub(r"\s+", " ", str(query or "")).strip()
        if not (2 <= len(s) <= 22) or not (2 <= len(q) <= 48):
            return
        ns = norm_key(s)
        if not ns or ns in forbidden_norms or ns in seen_surf:
            return
        # Ensure we don't overlap any forbidden blind substring
        for fb in forbidden_norms:
            if len(fb) >= 4 and (fb in ns or ns in fb):
                return
        seen_surf.add(ns)
        pairs.append((s, q))

    # Source 1: HCE1 distill v3 (clean CN/EN/Code paraphrase pairs + short UI clauses!)
    p1 = Path("data/hippo1_distill_v3/train.jsonl")
    if p1.is_file():
        for line in p1.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            q = str(r.get("query", "")).strip()
            k = str(r.get("pos_key", "")).strip()
            ka = str(r.get("pos_key_alt", "")).strip()
            # Take short clause segments suitable for 256x64 visual lines
            for cand in (k, ka, q):
                seg = re.split(r"[，。；、：:,\n]", cand)[0].strip()
                if 2 <= len(seg) <= 22:
                    try_add(seg, q if cand != q else (k or q))

    # Source 2: Real QuickAgent sessions HCE1 pairs
    p2 = Path("data/real_sessions_distilled/hce1_real_train.jsonl")
    if p2.is_file():
        for line in p2.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            q = str(r.get("query", "")).strip()
            k = str(r.get("pos_key", "")).strip()
            seg = re.split(r"[，。；、\n]", k)[0].strip()
            if 2 <= len(seg) <= 22:
                try_add(seg, q)

    # Source 3: Commonsense R1/R2 hops (diverse everyday & technical Chinese characters!)
    for cp in ("data/qwen4_commonsense_r1/train_commonsense.jsonl", "data/qwen4_commonsense_r2/train_commonsense_r2.jsonl"):
        p = Path(cp)
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                goal = str(r.get("goal", "")).strip()
                for h in (r.get("hops") or []):
                    seg = re.split(r"[，。；、\n]", str(h))[0].strip()
                    if 2 <= len(seg) <= 22:
                        try_add(seg, goal or seg)

    rng.shuffle(pairs)
    # Carve out 100 completely unseen zero-lexical paraphrase pairs for BLIND_DOC_RAG_100!
    blind_doc: list[tuple[str, str]] = []
    train_pairs: list[tuple[str, str]] = []
    for s, q in pairs:
        if len(blind_doc) < 100 and len(s) >= 5 and norm_key(s) != norm_key(q):
            # Prefer genuinely paraphrased (low char overlap) pairs for strict VL-Embedding RAG test!
            s_ch = set(norm_key(s))
            q_ch = set(norm_key(q))
            ov = len(s_ch & q_ch) / max(1, min(len(s_ch), len(q_ch)))
            if ov <= 0.45:
                blind_doc.append((s, q))
                continue
        train_pairs.append((s, q))

    if len(train_pairs) > max_pairs:
        train_pairs = train_pairs[:max_pairs]
    return train_pairs, blind_doc


def text_to_ctc_ids(text: str, char_to_id: dict[str, int], max_len: int = 24) -> list[int]:
    ids = []
    for ch in text.strip()[:max_len]:
        c = ch.lower() if "A" <= ch <= "Z" else ch
        cid = char_to_id.get(c, 0)
        if cid > 0:
            ids.append(cid)
    return ids


class Stage1EagleDataset(Dataset):
    def __init__(
        self,
        pairs: list[tuple[str, str]],
        k_vecs: torch.Tensor,
        q_vecs: torch.Tensor,
        char_to_id: dict[str, int],
        fonts: list[tuple[str, int]],
        seed: int = 1,
    ):
        self.pairs = pairs
        self.k_vecs = k_vecs
        self.q_vecs = q_vecs
        self.char_to_id = char_to_id
        self.fonts = fonts
        self.placeholders = ["输入路径或名称...", "https://...", "搜索关键词", "8080", "可选填写", "filter..."]
        self.seed = seed

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed + idx * 1009 + random.randint(0, 999999))
        surf, _ = self.pairs[idx]
        # Balance UI widgets (buttons/tabs/forms/toggles) AND document RAG lines!
        if len(surf) >= 12:
            style = rng.choices(["doc_line", "button", "form_input", "toggle"], weights=[0.55, 0.20, 0.15, 0.10])[0]
        else:
            style = rng.choices(["button", "form_input", "doc_line", "tab", "toggle"], weights=[0.32, 0.24, 0.22, 0.12, 0.10])[0]
        im, act_id, state_id = render_eagle_crop(surf, style, self.fonts, rng, self.placeholders)
        img_t = letterbox_crop_v7(im)
        ctc_ids = text_to_ctc_ids(surf, self.char_to_id, max_len=24)
        return img_t, self.k_vecs[idx], self.q_vecs[idx], act_id, state_id, ctc_ids


def collate_eagle(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    ks = torch.stack([b[1] for b in batch], dim=0)
    qs = torch.stack([b[2] for b in batch], dim=0)
    acts = torch.tensor([b[3] for b in batch], dtype=torch.long)
    states = torch.tensor([b[4] for b in batch], dtype=torch.long)
    ctc_lists = [b[5] for b in batch]
    tgt_lens = torch.tensor([len(c) for c in ctc_ids_safe(ctc_lists)], dtype=torch.long)
    flat_tgts = torch.tensor([c for seq in ctc_ids_safe(ctc_lists) for c in seq], dtype=torch.long)
    return imgs, ks, qs, acts, states, flat_tgts, tgt_lens


def ctc_ids_safe(ctc_lists: list[list[int]]) -> list[list[int]]:
    return [c if c else [] for c in ctc_lists]


def encode_hce1_keys_batch(hce1: FrozenHCE1Encoder, texts: list[str], device: torch.device, bs: int = 256) -> torch.Tensor:
    outs = []
    with torch.no_grad():
        for st in range(0, len(texts), bs):
            ch = texts[st : st + bs]
            seqs = [[hce1.char_to_id.get(c.lower() if "A" <= c <= "Z" else c, 1) for c in t.strip()[: hce1.max_seq_len]] or [1] for t in ch]
            mt = max(len(s) for s in seqs)
            ids_t = torch.zeros(len(seqs), mt, dtype=torch.long, device=device)
            msk = torch.zeros(len(seqs), mt, dtype=torch.bool, device=device)
            for i, s in enumerate(seqs):
                ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                msk[i, : len(s)] = True
            x = hce1.char_emb[ids_t] + hce1.sin_pe[:mt].unsqueeze(0)
            pos = torch.arange(mt, device=device)
            b_idx = (pos.unsqueeze(0) - pos.unsqueeze(1)).clamp(-hce1.max_rel_dist, hce1.max_rel_dist) + hce1.max_rel_dist
            key_inv = ~msk.unsqueeze(1).unsqueeze(2)
            for norm1, wq, wk, wv, wo, rb, norm2, ffn1, ffn2 in hce1.layers:
                h_ = hce1._rms(x, norm1)
                q = F.linear(h_, wq[0], wq[1]).view(len(seqs), mt, hce1.num_heads, hce1.head_dim).transpose(1, 2)
                k = F.linear(h_, wk[0], wk[1]).view(len(seqs), mt, hce1.num_heads, hce1.head_dim).transpose(1, 2)
                v = F.linear(h_, wv[0], wv[1]).view(len(seqs), mt, hce1.num_heads, hce1.head_dim).transpose(1, 2)
                sc = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(hce1.head_dim)) + rb[:, b_idx].unsqueeze(0)
                sc = sc.masked_fill(key_inv, -1e9)
                ctx = torch.matmul(torch.softmax(sc, dim=-1), v).transpose(1, 2).contiguous().view(len(seqs), mt, hce1.d_model)
                x = x + F.linear(ctx, wo[0], wo[1])
                h2 = hce1._rms(x, norm2)
                ff = 0.5 * F.relu(F.linear(h2, ffn1[0], ffn1[1])).square()
                x = x + F.linear(ff, ffn2[0], ffn2[1])
            x = hce1._rms(x, hce1.final_norm)
            pooled = (x * msk.unsqueeze(-1).to(x.dtype)).sum(dim=1)
            pooled = pooled * torch.rsqrt(pooled.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
            kv = F.linear(pooled, hce1.proj_k[0], hce1.proj_k[1])
            kv = kv * torch.rsqrt(kv.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
            outs.append(kv.cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def eval_doc_rag_100(
    model: HCW2EagleOrgan,
    hce1: FrozenHCE1Encoder,
    id_to_char: list[str],
    doc_imgs: torch.Tensor,
    doc_surfs: list[str],
    doc_q_vecs: torch.Tensor,
    doc_k_gt: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Benchmark Vision-as-VL-Embedding on 100 strictly unseen paraphrased document screenshot lines!"""
    model.eval()
    ctc_l, k_vis, _, _ = model(doc_imgs.to(device))
    k_vis = k_vis.cpu()
    preds = ctc_greedy_decode(ctc_l, id_to_char)

    # 1. Pure-pixel CTC accuracy on unseen document screenshots
    tot_chars, tot_ed = 0, 0
    for gt, pr in zip(doc_surfs, preds):
        g = gt.strip().lower()
        p = pr.strip().lower()
        tot_chars += max(1, len(g))
        tot_ed += edit_distance(g, p)
    ctc_acc = max(0.0, 1.0 - tot_ed / max(1, tot_chars))

    # 2. Twin-sphere cosine fidelity vs HCE1 text key
    twin_cos = float((k_vis * doc_k_gt).sum(dim=-1).mean().item())

    # 3. Pure-pixel zero-lexical retrieval over 100 unseen doc screenshots: Top-1 / Top-5 / MRR
    sims = doc_q_vecs @ k_vis.t()  # [100, 100]
    top1, top5, mrr = 0, 0, 0.0
    for i in range(sims.size(0)):
        order = torch.argsort(sims[i], descending=True).tolist()
        rank = order.index(i) + 1
        if rank == 1:
            top1 += 1
        if rank <= 5:
            top5 += 1
        mrr += 1.0 / rank

    # 4. Pure-pixel Eye-to-Ear (`seen_text -> HCE1_v7 + k_vis` fused, ZERO external OCR!)
    k_ear = encode_hce1_keys_batch(hce1, [p if p else " " for p in preds], device)
    k_fused = F.normalize(0.55 * k_vis + 0.45 * k_ear, dim=-1)
    sims_f = doc_q_vecs @ k_fused.t()
    f_top1, f_top5, f_mrr = 0, 0, 0.0
    for i in range(sims_f.size(0)):
        order = torch.argsort(sims_f[i], descending=True).tolist()
        rank = order.index(i) + 1
        if rank == 1:
            f_top1 += 1
        if rank <= 5:
            f_top5 += 1
        f_mrr += 1.0 / rank

    # Upper bound: exact ground-truth text fed directly to HCE1 v7
    sims_gt = doc_q_vecs @ doc_k_gt.t()
    gt_top1 = sum(1 for i in range(sims_gt.size(0)) if int(sims_gt[i].argmax().item()) == i)

    N = sims.size(0)
    return {
        "ctc_acc": ctc_acc,
        "twin_cos": twin_cos,
        "vis_top1": top1 / N,
        "vis_top5": top5 / N,
        "vis_mrr": mrr / N,
        "fused_top1": f_top1 / N,
        "fused_top5": f_top5 / N,
        "fused_mrr": f_mrr / N,
        "hce1_text_ceiling_top1": gt_top1 / N,
    }


@torch.no_grad()
def eval_real_screens(
    model: HCW2EagleOrgan,
    hce1: FrozenHCE1Encoder,
    id_to_char: list[str],
    screens: list[dict],
    device: torch.device,
    invert: bool = False,
) -> dict[str, float]:
    model.eval()
    top1_v, top3_v, top1_f, top3_f, total_q = 0, 0, 0, 0, 0
    act_ok, state_ok, total_w = 0, 0, 0
    tot_chars, tot_ed, exact_txt, n_txt = 0, 0, 0, 0

    for scr in screens:
        ws = scr["widgets"]
        if len(ws) < 2:
            continue
        imgs = torch.stack([w["inv_img"] if invert else w["img"] for w in ws], dim=0).to(device)
        ctc_l, k_vis, act_l, state_l = model(imgs)
        k_vis = k_vis.cpu()
        preds = ctc_greedy_decode(ctc_l, id_to_char)
        act_p = act_l.argmax(dim=-1).cpu().tolist()
        st_p = state_l.argmax(dim=-1).cpu().tolist()

        # Pure-pixel Eye->Ear fusion (zero external OCR/UIA!)
        k_ear = encode_hce1_keys_batch(hce1, [p if p else " " for p in preds], device)
        k_fused = F.normalize(0.60 * k_vis + 0.40 * k_ear, dim=-1)

        for i, w in enumerate(ws):
            total_w += 1
            if act_p[i] == w["act_id"]:
                act_ok += 1
            if st_p[i] == w["state_id"]:
                state_ok += 1
            gt = w["ocr_text"].strip().lower()
            if gt:
                n_txt += 1
                pr = preds[i].strip().lower()
                if pr == gt:
                    exact_txt += 1
                tot_chars += len(gt)
                tot_ed += edit_distance(gt, pr)
            for qv in w["q_vecs"]:
                total_q += 1
                sv = (k_vis @ qv).tolist()
                ord_v = sorted(range(len(ws)), key=lambda j: sv[j], reverse=True)
                if ord_v[0] == i:
                    top1_v += 1
                if i in ord_v[:3]:
                    top3_v += 1

                sf = (k_fused @ qv).tolist()
                ord_f = sorted(range(len(ws)), key=lambda j: sf[j], reverse=True)
                if ord_f[0] == i:
                    top1_f += 1
                if i in ord_f[:3]:
                    top3_f += 1

    return {
        "top1": top1_v / max(1, total_q),
        "top3": top3_v / max(1, total_q),
        "fused_top1": top1_f / max(1, total_q),
        "fused_top3": top3_f / max(1, total_q),
        "act_acc": act_ok / max(1, total_w),
        "state_acc": state_ok / max(1, total_w),
        "ctc_acc": max(0.0, 1.0 - tot_ed / max(1, tot_chars)),
        "ctc_exact": exact_txt / max(1, n_txt),
        "n_q": total_q,
        "n_w": total_w,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hce1", default="checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1")
    ap.add_argument("--vision-dir", default="data/vision_som_v4")
    ap.add_argument("--out-dir", default="checkpoints/hippo2_widget_hcw2_v7")
    ap.add_argument("--out-name", default="hippo2_widget_hcw2_v7.hcw2")
    ap.add_argument("--stage1-pairs", type=int, default=45000)
    ap.add_argument("--stage1-epochs", type=int, default=26)
    ap.add_argument("--stage2-epochs", type=int, default=65)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    hce1 = FrozenHCE1Encoder(Path(args.hce1), device=device)
    # Reuse HCE1 v7 vocab for CTC: index 0 = CTC blank, 1.. = HCE1 chars!
    id_to_char = [""] * (max(hce1.char_to_id.values()) + 1)
    for ch, cid in hce1.char_to_id.items():
        if cid > 0:
            id_to_char[cid] = ch
    ctc_vocab = len(id_to_char)
    fonts = discover_rich_fonts()
    print(f"[hcw2-v7] loaded HCE1 v7 (ctc_vocab={ctc_vocab}) | rich fonts={len(fonts)}", flush=True)

    # 1. Load real desktop screens (160 screens: 124 fit / 16 val / 20 blind_unseen)
    vdir = Path(args.vision_dir)
    rows = [json.loads(l) for l in (vdir / "distilled_widgets.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    forbidden_norms: set[str] = set()
    by_scr: dict[str, dict] = {}
    all_intents: list[str] = []
    all_ocrs: list[str] = []
    for r in rows:
        if r["split"] == "blind_unseen":
            ocr = str(r.get("ocr_text", "")).strip()
            if ocr:
                forbidden_norms.add(norm_key(ocr))
        for it in (r.get("intents") or []):
            all_intents.append(str(it))
        ocr_s = str(r.get("ocr_text", "")).strip()
        if ocr_s:
            all_ocrs.append(ocr_s)

    uniq_intents = list(dict.fromkeys(all_intents))
    q_map = {t: v.cpu() for t, v in hce1.encode_queries(uniq_intents).items()}
    uniq_ocrs = list(dict.fromkeys(all_ocrs))
    k_ocr_t = encode_hce1_keys_batch(hce1, uniq_ocrs, device) if uniq_ocrs else torch.zeros(0, 128)
    k_ocr_map = {t: k_ocr_t[i] for i, t in enumerate(uniq_ocrs)}

    for r in rows:
        sid = r["screen_id"]
        if sid not in by_scr:
            by_scr[sid] = {"screen_id": sid, "split": r["split"], "preset": r["preset"], "theme": r["theme"], "widgets": []}
        pil = Image.open(vdir / r["crop_image"]).convert("RGB")
        ocr = str(r.get("ocr_text", "")).strip()
        intents = [str(it) for it in (r.get("intents") or []) if str(it) in q_map]
        if not intents:
            continue
        k_gt = k_ocr_map.get(ocr, q_map[intents[0]])
        by_scr[sid]["widgets"].append({
            "pil": pil,
            "img": letterbox_crop_v7(pil),
            "inv_img": letterbox_crop_v7(ImageOps.invert(pil)),
            "ocr_text": ocr,
            "ctc_ids": text_to_ctc_ids(ocr, hce1.char_to_id, max_len=24),
            "act_id": ACT2ID.get(str(r.get("action", "click")), 0),
            "state_id": map_state(str(r.get("state", "enabled"))),
            "q_vecs": [q_map[it] for it in intents],
            "k_gt": k_gt,
            "intents": intents,
        })

    all_screens = list(by_scr.values())
    tr_presets = sorted({s["preset"] for s in all_screens if s["split"] == "train"})
    random.Random(args.seed).shuffle(tr_presets)
    val_pset = set(tr_presets[:8])
    fit_screens = [s for s in all_screens if s["split"] == "train" and s["preset"] not in val_pset]
    val_screens = [s for s in all_screens if s["split"] == "train" and s["preset"] in val_pset]
    blind_screens = [s for s in all_screens if s["split"] == "blind_unseen"]
    print(
        f"[hcw2-v7] real screens: fit={len(fit_screens)} val={len(val_screens)} blind={len(blind_screens)} | forbidden_blind_terms={len(forbidden_norms)}",
        flush=True,
    )

    # 2. Collect zero-leak Stage 1 pairs + 100 unseen BLIND_DOC_RAG_100 screenshot retrieval benchmark!
    s1_pairs, blind_doc_pairs = collect_zero_leak_pairs(forbidden_norms, max_pairs=args.stage1_pairs, seed=args.seed)
    s1_surfs = [p[0] for p in s1_pairs]
    s1_queries = [p[1] for p in s1_pairs]
    s1_k_vecs = encode_hce1_keys_batch(hce1, s1_surfs, device)
    s1_q_map = hce1.encode_queries(list(dict.fromkeys(s1_queries)))
    s1_q_vecs = torch.stack([s1_q_map[q].cpu() for q in s1_queries], dim=0)

    # Pre-render the frozen 100-item BLIND_DOC_RAG_100 document screenshot test set!
    doc_rng = random.Random(args.seed + 9999)
    doc_surfs = [p[0] for p in blind_doc_pairs]
    doc_queries = [p[1] for p in blind_doc_pairs]
    doc_k_gt = encode_hce1_keys_batch(hce1, doc_surfs, device)
    doc_q_map = hce1.encode_queries(list(dict.fromkeys(doc_queries)))
    doc_q_vecs = torch.stack([doc_q_map[q].cpu() for q in doc_queries], dim=0)
    doc_imgs = torch.stack([
        letterbox_crop_v7(render_eagle_crop(s, "doc_line", fonts, doc_rng, [])[0]) for s in doc_surfs
    ], dim=0)
    print(f"[hcw2-v7] Stage-1 pairs={len(s1_pairs)} | BLIND_DOC_RAG_100={len(blind_doc_pairs)} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Build Eagle Eye HCW2 v7 (~7.08 MB FP16)
    model = HCW2EagleOrgan(ctc_vocab_size=ctc_vocab, d_model=224, num_layers=6, num_heads=4, d_ff=448, out_dim=128, dropout=0.08).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[hcw2-v7] model params={n_params/1e6:.2f}M (~{n_params*2/1048576:.2f} MB FP16)", flush=True)

    ctc_criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    logit_scale = nn.Parameter(torch.tensor(math.log(14.0), device=device))

    # ================= STAGE 1: Multi-Font CTC + Twin-Key HCE1-v7 Alignment =================
    s1_ds = Stage1EagleDataset(s1_pairs, s1_k_vecs, s1_q_vecs, hce1.char_to_id, fonts, seed=args.seed)
    s1_dl = DataLoader(s1_ds, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True, collate_fn=collate_eagle, persistent_workers=True)
    opt1 = torch.optim.AdamW(list(model.parameters()) + [logit_scale], lr=1.4e-3, weight_decay=0.01)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.stage1_epochs)

    t1 = time.time()
    print(f"\n=== STAGE 1: Real-Font CTC Literacy + HCE1-v7 Twin-Sphere Pretraining ({args.stage1_epochs} epochs) ===", flush=True)
    for ep in range(1, args.stage1_epochs + 1):
        model.train()
        tot_l, tot_ctc, tot_cos, steps = 0.0, 0.0, 0.0, 0
        for imgs, ks, qs, acts, states, flat_tgts, tgt_lens in s1_dl:
            imgs = imgs.to(device, non_blocking=True)
            ks = ks.to(device, non_blocking=True)
            qs = qs.to(device, non_blocking=True)
            acts = acts.to(device, non_blocking=True)
            states = states.to(device, non_blocking=True)
            flat_tgts = flat_tgts.to(device, non_blocking=True)
            tgt_lens = tgt_lens.to(device, non_blocking=True)

            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                ctc_l, k_vis, act_l, st_l = model(imgs)
                # 1. Exact Twin-Key Cosine Regression onto frozen HCE1 v7 sphere!
                cos_k = (k_vis * ks).sum(dim=-1)
                l_twin = (1.0 - cos_k).mean() + 2.0 * F.relu(0.92 - cos_k).square().mean()

                # 2. Symmetric InfoNCE against paraphrase queries + keys
                scale = logit_scale.exp().clamp(2.0, 28.0)
                logits_q = (qs @ k_vis.t()) * scale
                lbl = torch.arange(imgs.size(0), device=device)
                l_nce = 0.5 * (F.cross_entropy(logits_q, lbl) + F.cross_entropy(logits_q.t(), lbl))

                # 3. Action & State
                l_as = 0.25 * (F.cross_entropy(act_l, acts) + F.cross_entropy(st_l, states))

            # CTC loss strictly in float32 for numerical stability!
            valid_ctc = tgt_lens > 0
            if valid_ctc.any():
                log_p = F.log_softmax(ctc_l[valid_ctc].float(), dim=-1).transpose(0, 1)  # [T, B', V]
                in_lens = torch.full((int(valid_ctc.sum().item()),), SEQ_LEN, dtype=torch.long, device=device)
                l_ctc = ctc_criterion(log_p, flat_tgts, in_lens, tgt_lens[valid_ctc])
            else:
                l_ctc = torch.zeros((), device=device)

            loss = 1.6 * l_ctc + 3.5 * l_twin + 1.0 * l_nce + l_as
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt1.step()

            tot_l += float(loss.item())
            tot_ctc += float(l_ctc.item())
            tot_cos += float(cos_k.mean().item())
            steps += 1
        sched1.step()

        if ep == 1 or ep == args.stage1_epochs or ep % 5 == 0:
            vv = eval_real_screens(model, hce1, id_to_char, val_screens, device)
            print(
                f"  [S1] ep {ep:02d}/{args.stage1_epochs} | loss={tot_l/steps:.3f} ctc={tot_ctc/steps:.3f} twin_cos={tot_cos/steps:.3f} "
                f"| VAL_REAL ctc={vv['ctc_acc']*100:5.1f}% top1={vv['top1']*100:5.1f}% fused={vv['fused_top1']*100:5.1f}% act={vv['act_acc']*100:4.1f}% | {time.time()-t1:.1f}s",
                flush=True,
            )

    # ================= STAGE 2: Real Desktop Fine-Tuning + Strong Stage-1 Replay =================
    opt2 = torch.optim.AdamW(list(model.parameters()) + [logit_scale], lr=3.5e-4, weight_decay=0.01)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.stage2_epochs)
    replay_iter = iter(s1_dl)
    rng_ft = random.Random(args.seed + 777)

    best_score = -1e9
    best_ep = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t2 = time.time()
    print(f"\n=== STAGE 2: Real Desktop Screen Fine-Tuning + Anti-Forgetting Replay ({args.stage2_epochs} epochs) ===", flush=True)

    for ep in range(1, args.stage2_epochs + 1):
        model.train()
        order_s = list(range(len(fit_screens)))
        rng_ft.shuffle(order_s)
        tot_l, steps = 0.0, 0

        # Group 4 real screens per step (~56 real widgets) + 128 Stage-1 replay crops!
        for st_i in range(0, len(order_s), 4):
            batch_scrs = [fit_screens[j] for j in order_s[st_i : st_i + 4]]
            r_imgs, r_qs, r_ks, r_acts, r_states, r_ctcs, scr_ids = [], [], [], [], [], [], []
            for si_loc, scr in enumerate(batch_scrs):
                for w in scr["widgets"]:
                    pil = augment_pil(w["pil"], rng_ft) if rng_ft.random() < 0.70 else w["pil"]
                    if rng_ft.random() < 0.25:
                        pil = ImageOps.invert(pil)
                    r_imgs.append(letterbox_crop_v7(pil))
                    r_qs.append(rng_ft.choice(w["q_vecs"]))
                    r_ks.append(w["k_gt"])
                    r_acts.append(w["act_id"])
                    r_states.append(w["state_id"])
                    r_ctcs.append(w["ctc_ids"])
                    scr_ids.append(si_loc)
            if len(r_imgs) < 4:
                continue

            imgs_t = torch.stack(r_imgs, dim=0).to(device)
            qs_t = torch.stack(r_qs, dim=0).to(device)
            ks_t = torch.stack(r_ks, dim=0).to(device)
            acts_t = torch.tensor(r_acts, dtype=torch.long, device=device)
            states_t = torch.tensor(r_states, dtype=torch.long, device=device)
            r_lens = torch.tensor([len(c) for c in r_ctcs], dtype=torch.long, device=device)
            r_flat = torch.tensor([c for seq in r_ctcs for c in seq], dtype=torch.long, device=device)

            # Pull replay batch
            try:
                rp_imgs, rp_ks, rp_qs, rp_acts, rp_states, rp_flat, rp_lens = next(replay_iter)
            except StopIteration:
                replay_iter = iter(s1_dl)
                rp_imgs, rp_ks, rp_qs, rp_acts, rp_states, rp_flat, rp_lens = next(replay_iter)
            rp_n = min(128, rp_imgs.size(0))
            rp_imgs = rp_imgs[:rp_n].to(device, non_blocking=True)
            rp_ks = rp_ks[:rp_n].to(device, non_blocking=True)
            rp_qs = rp_qs[:rp_n].to(device, non_blocking=True)
            rp_acts = rp_acts[:rp_n].to(device, non_blocking=True)
            rp_states = rp_states[:rp_n].to(device, non_blocking=True)
            rp_lens_sub = rp_lens[:rp_n].to(device, non_blocking=True)
            rp_flat_sub = rp_flat[: int(rp_lens[:rp_n].sum().item())].to(device, non_blocking=True)

            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                # Real desktop forward
                ctc_r, kv_r, act_r, st_r = model(imgs_t)
                scale = logit_scale.exp().clamp(2.0, 28.0)
                # Within-screen hard-negative CE + global InfoNCE + Twin-Key anchor!
                l_scr = torch.zeros((), device=device)
                n_scr_loss = 0
                for si_loc in range(len(batch_scrs)):
                    idx_loc = [k for k, sid_ in enumerate(scr_ids) if sid_ == si_loc]
                    if len(idx_loc) < 2:
                        continue
                    kv_s = kv_r[idx_loc]
                    qs_s = qs_t[idx_loc]
                    sim_s = (qs_s @ kv_s.t()) * scale
                    lbl_s = torch.arange(len(idx_loc), device=device)
                    l_scr = l_scr + F.cross_entropy(sim_s, lbl_s)
                    n_scr_loss += 1
                l_scr = l_scr / max(1, n_scr_loss)
                l_twin_r = (1.0 - (kv_r * ks_t).sum(dim=-1)).mean() + 1.5 * F.relu(0.88 - (kv_r * qs_t).sum(dim=-1)).square().mean()
                l_as_r = 0.6 * (F.cross_entropy(act_r, acts_t) + F.cross_entropy(st_r, states_t))

                # Replay forward (preserves universal CJK literacy + document RAG!)
                ctc_rp, kv_rp, act_rp, st_rp = model(rp_imgs)
                cos_rp = (kv_rp * rp_ks).sum(dim=-1)
                l_twin_rp = (1.0 - cos_rp).mean() + 2.0 * F.relu(0.92 - cos_rp).square().mean()
                sim_rp = (rp_qs @ kv_rp.t()) * scale
                lbl_rp = torch.arange(rp_n, device=device)
                l_nce_rp = 0.5 * (F.cross_entropy(sim_rp, lbl_rp) + F.cross_entropy(sim_rp.t(), lbl_rp))

            # CTC losses in fp32
            vr = r_lens > 0
            if vr.any():
                lp_r = F.log_softmax(ctc_r[vr].float(), dim=-1).transpose(0, 1)
                il_r = torch.full((int(vr.sum().item()),), SEQ_LEN, dtype=torch.long, device=device)
                l_ctc_r = ctc_criterion(lp_r, r_flat, il_r, r_lens[vr])
            else:
                l_ctc_r = torch.zeros((), device=device)

            vrp = rp_lens_sub > 0
            if vrp.any():
                lp_rp = F.log_softmax(ctc_rp[vrp].float(), dim=-1).transpose(0, 1)
                il_rp = torch.full((int(vrp.sum().item()),), SEQ_LEN, dtype=torch.long, device=device)
                l_ctc_rp = ctc_criterion(lp_rp, rp_flat_sub, il_rp, rp_lens_sub[vrp])
            else:
                l_ctc_rp = torch.zeros((), device=device)

            loss = (1.8 * l_scr + 1.5 * l_twin_r + 1.2 * l_ctc_r + l_as_r) + 0.75 * (1.4 * l_ctc_rp + 2.5 * l_twin_rp + 0.8 * l_nce_rp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt2.step()
            tot_l += float(loss.item())
            steps += 1
        sched2.step()

        if ep == 1 or ep == args.stage2_epochs or ep % 5 == 0:
            vv = eval_real_screens(model, hce1, id_to_char, val_screens, device)
            vvi = eval_real_screens(model, hce1, id_to_char, val_screens, device, invert=True)
            sc = vv["top1"] + vv["fused_top1"] + vv["ctc_acc"] + 0.5 * vv["act_acc"] + 0.5 * vvi["top1"]
            is_best = sc > best_score
            if is_best:
                best_score = sc
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [S2] ep {ep:02d}/{args.stage2_epochs} | loss={tot_l/max(1,steps):.3f} "
                f"| VAL top1={vv['top1']*100:5.1f}% fused={vv['fused_top1']*100:5.1f}% ctc={vv['ctc_acc']*100:5.1f}% act={vv['act_acc']*100:4.1f}% "
                f"| INV top1={vvi['top1']*100:5.1f}% {'*BEST*' if is_best else ''} | {time.time()-t2:.1f}s",
                flush=True,
            )

    # ================= FINAL ZERO-PEEKING BLIND EVALUATION =================
    bl_last = eval_real_screens(model, hce1, id_to_char, blind_screens, device)
    model.load_state_dict(best_state)
    bl = eval_real_screens(model, hce1, id_to_char, blind_screens, device)
    bl_inv = eval_real_screens(model, hce1, id_to_char, blind_screens, device, invert=True)
    doc_res = eval_doc_rag_100(model, hce1, id_to_char, doc_imgs, doc_surfs, doc_q_vecs, doc_k_gt, device)

    print(f"\n=== FINAL HCW2 v7 EAGLE-EYE ZERO-PEEKING BLIND REPORT (best_ep={best_ep} vs last_ep={args.stage2_epochs}) ===", flush=True)
    print(
        f"  [1] BLIND_UNSEEN 20 REAL SCREENS ({bl['n_w']} widgets, {bl['n_q']} queries):\n"
        f"      Pure-Pixel k_vec   : Top-1={bl['top1']*100:5.1f}% (last {bl_last['top1']*100:5.1f}%) | Top-3={bl['top3']*100:5.1f}%\n"
        f"      Eye->Ear Pure-Pixel: Top-1={bl['fused_top1']*100:5.1f}% (last {bl_last['fused_top1']*100:5.1f}%) | Top-3={bl['fused_top3']*100:5.1f}%\n"
        f"      CTC Character Read : char_acc={bl['ctc_acc']*100:5.1f}% | exact={bl['ctc_exact']*100:5.1f}% | act={bl['act_acc']*100:5.1f}% | state={bl['state_acc']*100:5.1f}%\n"
        f"      INVERTED STRESS    : Top-1={bl_inv['top1']*100:5.1f}% | fused={bl_inv['fused_top1']*100:5.1f}% | ctc={bl_inv['ctc_acc']*100:5.1f}% | act={bl_inv['act_acc']*100:5.1f}%",
        flush=True,
    )
    print(
        f"  [2] BLIND_DOC_RAG_100 (100 unseen paraphrased doc screenshots — vs 8B VL Embedding):\n"
        f"      CTC char_acc={doc_res['ctc_acc']*100:5.1f}% | HCE1 Twin Cos={doc_res['twin_cos']:+.4f} (ceiling HCE1 text Top-1={doc_res['hce1_text_ceiling_top1']*100:5.1f}%)\n"
        f"      Pure-Pixel k_vec   : Top-1={doc_res['vis_top1']*100:5.1f}% | Top-5={doc_res['vis_top5']*100:5.1f}% | MRR={doc_res['vis_mrr']:.3f}\n"
        f"      Eye->Ear Pure-Pixel: Top-1={doc_res['fused_top1']*100:5.1f}% | Top-5={doc_res['fused_top5']*100:5.1f}% | MRR={doc_res['fused_mrr']:.3f}",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_hcw2_v7(model, id_to_char, out_dir / args.out_name)

    # Export Rust FP16 bit-exact parity JSON (4 real blind_unseen crops!)
    cpu_m = model.eval().cpu()
    with torch.no_grad():
        for p in cpu_m.parameters():
            p.copy_(p.detach().to(torch.float16).to(torch.float32))
    par_cases = []
    pick_ws = [w for s in blind_screens[:2] for w in s["widgets"][:2]][:4]
    for idx_p, w in enumerate(pick_ws):
        t_im = w["img"].unsqueeze(0)
        with torch.no_grad():
            cl, kv, al, sl = cpu_m(t_im)
        pred_txt = ctc_greedy_decode(cl, id_to_char)[0]
        rgb_u8 = bytes(min(255, max(0, int((v * 0.5 + 0.5) * 255.0 + 0.5))) for v in t_im[0].permute(1, 2, 0).clamp(-1, 1).reshape(-1).tolist())
        par_cases.append({
            "label": f"blind_v7_{idx_p}",
            "ocr_text": w["ocr_text"],
            "expected_seen_text": pred_txt,
            "width": IN_W,
            "height": IN_H,
            "rgb_u8_b64": base64.b64encode(rgb_u8).decode("ascii"),
            "expected_action": ACTIONS[int(al[0].argmax().item())],
            "expected_state": STATES[int(sl[0].argmax().item())],
            "expected_vec_128d": [round(float(x), 6) for x in kv[0].tolist()],
            "expected_action_logits": [round(float(x), 6) for x in al[0].tolist()],
            "expected_state_logits": [round(float(x), 6) for x in sl[0].tolist()],
        })
    (out_dir / "ref_parity.json").write_text(json.dumps(par_cases, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "train_report.json").write_text(
        json.dumps({"best_ep": best_ep, "blind_20_screens": bl, "blind_20_last": bl_last, "blind_20_inv": bl_inv, "blind_doc_rag_100": doc_res}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[DONE] total={time.time()-t0:.1f}s | parity={out_dir / 'ref_parity.json'}", flush=True)


if __name__ == "__main__":
    import base64
    main()
