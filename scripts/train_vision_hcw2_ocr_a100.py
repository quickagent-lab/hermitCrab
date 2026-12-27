#!/usr/bin/env python3
"""
HCW2 (v6) — Stroke-Preserving `stride=2` + CTC Character Reading + HCE1 v7 Aligned Vision Organ.

Philosophy ("One Brain, Multiple Organs"):
  - The Visual Organ (`HCW2`, ~4.0 MB FP16, pure CPU) focuses on what an EYE does best:
      1. Preserve 1px CJK strokes via 3x gentle stride-2 convolutions (`192x48 -> 48x6 -> 48 reading columns`).
      2. Read visible characters directly from pixels via CTC decoding (`seen_text`, reusing HCE1 v7's char vocab).
      3. Recognize widget archetype (`action`: click/type_text/toggle_check/...) & `state` (enabled/input_box/tab/toggle/danger).
      4. Project into the shared frozen `HCE1 v7` 128D unit sphere (`proj_widget`), AND allow the eye's own
         `seen_text` to flow into `HCE1 v7` / `HCOM1` Brain so the Brain can integrate vision + rules and tell
         the Mouth what it sees and decides!

Strict Anti-Leakage Discipline:
  - Stage 1 (Multi-Font CTC Literacy + Semantic Alignment): renders 30,000 zero-leak CN/EN/Code phrases
    (strictly excluding EVERY OCR text from the 20 held-out `blind_unseen` screens!).
  - Stage 2 (Real Desktop Fine-Tuning + CTC Replay): fine-tunes on the 124 real QuickAgent desktop screens
    (1,729 Qwen4-distilled widgets) with 64-sample Stage-1 CTC replay every step.
  - Selects `best_state` strictly on `internal_val` (16 screens); evaluates ONCE on the 20 `blind_unseen`
    real desktop screens reporting:
      * Pure-pixel CTC character accuracy (`1 - CER`) & exact-match on unseen real widgets
      * Pure-pixel `proj_widget` Top-1 / Top-3
      * Full Eye-to-Ear pure-pixel (`HCW2 seen_text -> HCE1 v7 + proj_widget`) Top-1 / Top-3 (ZERO external OCR/UIA!)
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import random
import re
import struct
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_vision_hippo_a100 import FrozenHCE1Encoder, RMSNorm, VisEncBlock, write_f16_tensor, write_linear_hcv1, write_u32
from train_vision_hcw1_v4_a100 import (
    ACT2ID,
    ACTIONS,
    STATES,
    augment_pil,
    img_to_tensor,
    letterbox_crop,
    map_state,
)
from train_vision_hcw1_v5_pretrain_a100 import collect_literacy_phrases, discover_fonts, norm_key

HCW2_MAGIC = b"HCW2"
HCW2_VERSION = 1
POS_1D_SCALE = 0.25

IN_W = 192
IN_H = 48
SEQ_LEN = 48  # 192 / 4 = 48 horizontal columns (4px per step — crisp for 14-20px CJK & narrow ASCII!)


def build_1d_pe(seq_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pos = torch.arange(0, seq_len, dtype=torch.float64).unsqueeze(1)
    idx = torch.arange(0, d_model // 2, dtype=torch.float64).unsqueeze(0)
    div = torch.exp(-(2.0 * idx) * math.log(10000.0) / float(d_model))
    ang = pos * div
    pe[:, 0::2] = torch.sin(ang).to(torch.float32)
    pe[:, 1::2] = torch.cos(ang).to(torch.float32)
    return pe


class HCW2VisionOrgan(nn.Module):
    def __init__(
        self,
        ctc_vocab_size: int,
        d_model: int = 192,
        num_layers: int = 4,
        num_heads: int = 4,
        d_ff: int = 384,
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

        # Stroke-preserving ConvStem: 192x48 -> 96x24 -> 48x12 -> 48x6 -> 48x1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=True)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=True)
        self.conv3 = nn.Conv2d(64, d_model, kernel_size=3, stride=(2, 1), padding=1, bias=True)
        self.conv_col = nn.Conv2d(d_model, d_model, kernel_size=(6, 1), stride=(6, 1), padding=0, bias=True)

        self.register_buffer("pos_1d", build_1d_pe(SEQ_LEN, d_model))
        self.layers = nn.ModuleList(
            [VisEncBlock(d_model, num_heads, d_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = RMSNorm(d_model)

        # Head 1: CTC sequence character reader (index 0 = blank, 1.. = HCE1 char vocab!)
        self.ctc_head = nn.Linear(d_model, ctc_vocab_size, bias=True)

        # Head 2: Zero-Softmax sparse ReLU^2 attention pooling -> HCE1 v7 128D sphere + action + state
        self.pool_q = nn.Parameter(torch.randn(d_model) * (1.0 / math.sqrt(d_model)))
        self.proj_widget = nn.Linear(d_model, out_dim, bias=True)
        self.action_head = nn.Linear(d_model, len(ACTIONS), bias=True)
        self.state_head = nn.Linear(d_model, len(STATES), bias=True)

    def forward(self, img: torch.Tensor):
        # img: [B, 3, 48, 192]
        x = 0.5 * F.relu(self.conv1(img)).pow(2)
        x = 0.5 * F.relu(self.conv2(x)).pow(2)
        x = 0.5 * F.relu(self.conv3(x)).pow(2)  # [B, 192, 6, 48]
        x = self.conv_col(x).squeeze(2)         # [B, 192, 48]
        x = x.transpose(1, 2).contiguous()      # [B, 48, 192]
        x = x + (POS_1D_SCALE * self.pos_1d).unsqueeze(0)
        for blk in self.layers:
            x = blk(x)
        h = self.final_norm(x)                  # [B, 48, 192]

        ctc_logits = self.ctc_head(h)           # [B, 48, V]

        # Zero-Softmax sparse ReLU^2 pooling
        sc = (h @ self.pool_q) / math.sqrt(float(self.d_model))
        w_raw = F.relu(sc).pow(2) + 1e-4
        w = w_raw / w_raw.sum(dim=-1, keepdim=True)
        pooled = torch.einsum("bn,bnd->bd", w, h)

        k_vec = F.normalize(self.proj_widget(pooled), p=2, dim=-1, eps=1e-6)
        act_logits = self.action_head(pooled)
        state_logits = self.state_head(pooled)
        return ctc_logits, k_vec, act_logits, state_logits


def ctc_greedy_decode(ctc_logits: torch.Tensor, id_to_char: list[str]) -> list[str]:
    """Decode [B, T, V] logits into strings (index 0 = CTC blank)."""
    ids = ctc_logits.argmax(dim=-1).cpu().tolist()
    out = []
    for seq in ids:
        chars = []
        prev = 0
        for idx in seq:
            if idx != 0 and idx != prev and idx < len(id_to_char):
                chars.append(id_to_char[idx])
            prev = idx
        out.append("".join(chars))
    return out


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    dp = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            cost = 0 if ca == cb else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[lb]


def write_conv2d_rect(f, conv: nn.Conv2d) -> None:
    oc, ic, kh, kw = conv.weight.shape
    sh, sw = conv.stride if isinstance(conv.stride, tuple) else (int(conv.stride), int(conv.stride))
    ph, pw = conv.padding if isinstance(conv.padding, tuple) else (int(conv.padding), int(conv.padding))
    for v in (oc, ic, kh, kw, sh, sw, ph, pw):
        write_u32(f, v)
    write_f16_tensor(f, conv.weight)
    write_f16_tensor(f, conv.bias)


def export_hcw2(model: HCW2VisionOrgan, id_to_char: list[str], out_path: Path) -> None:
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
        # Write CTC vocab table (index 0 = "" blank, 1.. = UTF-8 chars)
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


def quantize_fp16_inplace(model: HCW2VisionOrgan) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.float16).to(torch.float32))


class SyntheticCTCDataset(Dataset):
    """High-clarity 192x48 multi-font UI widget renderer returning (img, tgt_vec, ctc_ids, act_id, state_id)."""

    def __init__(
        self,
        items: list[tuple[str, list[int], torch.Tensor, torch.Tensor]],
        font_paths: list[str],
    ):
        self.items = items
        self.font_paths = font_paths
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def _get_font(self, path: str, size: int) -> ImageFont.FreeTypeFont:
        key = (path, size)
        f = self._font_cache.get(key)
        if f is None:
            f = ImageFont.truetype(path, size)
            self._font_cache[key] = f
        return f

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        text, char_ids, k_vec, q_vec = self.items[idx]
        rng = random.Random()
        dark = rng.random() < 0.50
        if dark:
            bg = (rng.randint(18, 46), rng.randint(20, 50), rng.randint(24, 56))
            fg = (rng.randint(205, 252), rng.randint(205, 252), rng.randint(210, 255))
            border = (rng.randint(65, 115), rng.randint(70, 120), rng.randint(80, 130))
            box_bg = (rng.randint(28, 60), rng.randint(30, 64), rng.randint(36, 72))
        else:
            bg = (rng.randint(230, 255), rng.randint(230, 255), rng.randint(234, 255))
            fg = (rng.randint(15, 65), rng.randint(15, 65), rng.randint(20, 75))
            border = (rng.randint(155, 215), rng.randint(160, 220), rng.randint(165, 225))
            box_bg = (rng.randint(242, 255), rng.randint(242, 255), rng.randint(244, 255))

        archetype = rng.choices(["button", "input_box", "toggle", "tab"], weights=[0.46, 0.22, 0.14, 0.18])[0]
        if archetype == "button" and rng.random() < 0.25:
            box_bg = (rng.randint(30, 215), rng.randint(40, 205), rng.randint(40, 225))
            lum = 0.299 * box_bg[0] + 0.587 * box_bg[1] + 0.114 * box_bg[2]
            fg = (248, 248, 250) if lum < 140 else (20, 24, 30)

        w, h = IN_W, IN_H
        im = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(im)
        fp = rng.choice(self.font_paths)

        # Pick font size dynamically so the full text fits cleanly inside 192px width!
        n_ch = max(1, len(text))
        max_sz = min(24, max(12, int((w - 28) / max(n_ch, 1.0))))
        min_sz = max(12, min(max_sz, 14))
        f_sz = rng.randint(min_sz, max(min_sz, max_sz))
        font = self._get_font(fp, f_sz)
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        while tw > w - 16 and f_sz > 11:
            f_sz -= 1
            font = self._get_font(fp, f_sz)
            tb = draw.textbbox((0, 0), text, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]

        if archetype == "input_box":
            f_lbl = self._get_font(fp, min(f_sz, 15))
            ox = rng.randint(6, 14)
            oy = rng.randint(2, 5)
            draw.text((ox, oy), text, fill=fg, font=f_lbl)
            y0 = oy + min(f_sz, 15) + 4
            y1 = min(h - 3, y0 + 20)
            draw.rounded_rectangle([ox, y0, w - rng.randint(6, 14), y1], radius=4, fill=box_bg, outline=border, width=1)
            act_id, state_id = ACT2ID["type_text"], 1
        elif archetype == "toggle":
            cy = h // 2
            cx0 = rng.randint(6, 14)
            checked = rng.random() < 0.5
            draw.rounded_rectangle([cx0, cy - 7, cx0 + 14, cy + 7], radius=3, fill=box_bg, outline=border, width=2)
            if checked:
                draw.rectangle([cx0 + 3, cy - 4, cx0 + 11, cy + 4], fill=fg)
            tx = cx0 + 20
            draw.text((tx, max(3, (h - th) // 2 - 1)), text, fill=fg, font=font)
            act_id, state_id = ACT2ID["toggle_check"], 3
        elif archetype == "tab":
            tx = max(6, (w - tw) // 2 + rng.randint(-6, 6))
            ty = max(4, (h - th) // 2 + rng.randint(-3, 3))
            draw.rounded_rectangle([4, 5, w - 4, h - 5], radius=6, fill=box_bg, outline=border, width=1)
            draw.text((tx, ty), text, fill=fg, font=font)
            if rng.random() < 0.5:
                draw.line([12, h - 6, w - 12, h - 6], fill=fg, width=2)
            act_id, state_id = ACT2ID["click"], 2
        else:
            tx = max(6, (w - tw) // 2 + rng.randint(-8, 8))
            ty = max(4, (h - th) // 2 + rng.randint(-3, 3))
            if rng.random() < 0.78:
                bx0, by0 = max(2, tx - rng.randint(6, 14)), max(2, ty - rng.randint(4, 9))
                bx1, by1 = min(w - 2, tx + tw + rng.randint(6, 14)), min(h - 2, ty + th + rng.randint(4, 9))
                draw.rounded_rectangle([bx0, by0, bx1, by1], radius=rng.randint(3, 8), fill=box_bg, outline=border, width=1)
            draw.text((tx, ty), text, fill=fg, font=font)
            act_id, state_id = ACT2ID["click"], 0

        if rng.random() < 0.20:
            im = ImageOps.invert(im)
        x = img_to_tensor(im)
        tgt_vec = k_vec if rng.random() < 0.80 else q_vec
        return x, tgt_vec, char_ids, act_id, state_id


def collate_ctc(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    tvs = torch.stack([b[1] for b in batch], dim=0)
    flat_ids = []
    lens = []
    for b in batch:
        cids = b[2]
        flat_ids.extend(cids)
        lens.append(len(cids))
    targets = torch.tensor(flat_ids, dtype=torch.long)
    target_lens = torch.tensor(lens, dtype=torch.long)
    acts = torch.tensor([b[3] for b in batch], dtype=torch.long)
    states = torch.tensor([b[4] for b in batch], dtype=torch.long)
    return xs, tvs, targets, target_lens, acts, states


@torch.no_grad()
def evaluate_hcw2_screens(
    model: HCW2VisionOrgan,
    screens: list[dict],
    id_to_char: list[str],
    hce1: FrozenHCE1Encoder,
    device: torch.device,
    invert_colors: bool = False,
) -> dict:
    model.eval()
    top1_vis = top3_vis = 0
    top1_eye_ear = top3_eye_ear = 0
    total_q = 0
    act_ok = st_ok = total_w = 0
    ocr_exact = ocr_total = 0
    cer_edit = cer_chars = 0
    ocr_samples = []

    for scr in screens:
        widgets = scr["widgets"]
        if len(widgets) < 2:
            continue
        imgs = [img_to_tensor(ImageOps.invert(w["pil"]) if invert_colors else w["pil"]) for w in widgets]
        batch_img = torch.stack(imgs, dim=0).to(device)
        ctc_l, k_vis, act_l, st_l = model(batch_img)  # [N, 128]
        decoded_texts = ctc_greedy_decode(ctc_l, id_to_char)

        # Eye-to-Ear: feed the eye's OWN pure-pixel CTC read text into frozen HCE1 v7! (ZERO external OCR/UIA!)
        non_empty = [t for t in decoded_texts if t.strip()]
        ear_map = hce1.encode_queries(list(set(non_empty))) if non_empty else {}
        k_fused_list = []
        for i, dec_t in enumerate(decoded_texts):
            kv = k_vis[i]
            if dec_t.strip() and dec_t in ear_map:
                ke = ear_map[dec_t].to(device)
                kf = F.normalize(0.45 * kv + 0.55 * ke, p=2, dim=-1, eps=1e-6)
                k_fused_list.append(kf)
            else:
                k_fused_list.append(kv)
        k_fused = torch.stack(k_fused_list, dim=0)

        act_pred = act_l.argmax(dim=-1).cpu().tolist()
        st_pred = st_l.argmax(dim=-1).cpu().tolist()
        for i, w in enumerate(widgets):
            total_w += 1
            if act_pred[i] == w["act_id"]:
                act_ok += 1
            if st_pred[i] == w["state_id"]:
                st_ok += 1
            gt_txt = (w["ocr_text"] or "").strip()
            if gt_txt and len(gt_txt) <= 16:
                ocr_total += 1
                pred_t = decoded_texts[i].strip()
                gt_n, pr_n = norm_key(gt_txt), norm_key(pred_t)
                if gt_n == pr_n:
                    ocr_exact += 1
                cer_edit += edit_distance(gt_n, pr_n)
                cer_chars += max(1, len(gt_n))
                if len(ocr_samples) < 12:
                    ocr_samples.append((gt_txt, pred_t))

        for wi, w in enumerate(widgets):
            q_mat = w["q_intents"].to(device)
            sims_v = q_mat @ k_vis.T
            sims_f = q_mat @ k_fused.T
            ranks_v = sims_v.argsort(dim=-1, descending=True)
            ranks_f = sims_f.argsort(dim=-1, descending=True)
            for mi in range(q_mat.shape[0]):
                total_q += 1
                rv = ranks_v[mi].cpu().tolist()
                rf = ranks_f[mi].cpu().tolist()
                if rv[0] == wi:
                    top1_vis += 1
                if wi in rv[:3]:
                    top3_vis += 1
                if rf[0] == wi:
                    top1_eye_ear += 1
                if wi in rf[:3]:
                    top3_eye_ear += 1

    char_acc = max(0.0, 1.0 - cer_edit / max(1, cer_chars))
    return {
        "screens": len(screens),
        "widgets": total_w,
        "queries": total_q,
        "pure_vis_top1": round(top1_vis / max(1, total_q), 4),
        "pure_vis_top3": round(top3_vis / max(1, total_q), 4),
        "eye_to_ear_top1": round(top1_eye_ear / max(1, total_q), 4),
        "eye_to_ear_top3": round(top3_eye_ear / max(1, total_q), 4),
        "ctc_char_acc": round(char_acc, 4),
        "ctc_exact_acc": round(ocr_exact / max(1, ocr_total), 4),
        "ocr_widgets_checked": ocr_total,
        "act_acc": round(act_ok / max(1, total_w), 4),
        "state_acc": round(st_ok / max(1, total_w), 4),
        "ocr_samples": ocr_samples[:8],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/vision_som_v4")
    ap.add_argument("--hce1", default="checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1")
    ap.add_argument("--out-dir", default="checkpoints/hippo2_widget_hcw2_v6")
    ap.add_argument("--max-phrases", type=int, default=30000)
    ap.add_argument("--pretrain-epochs", type=int, default=30)
    ap.add_argument("--finetune-epochs", type=int, default=55)
    ap.add_argument("--val-presets", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fonts = discover_fonts()

    # Load frozen HCE1 v7 and build CTC character table (index 0 = blank, 1.. = HCE1 chars!)
    hce1 = FrozenHCE1Encoder(Path(args.hce1), device=device)
    sorted_chars = sorted(hce1.char_to_id.keys())
    id_to_char = [""] + sorted_chars
    char_to_ctc = {ch: i + 1 for i, ch in enumerate(sorted_chars)}
    print(f"[VOCAB] CTC vocab_size={len(id_to_char)} (1 blank + {len(sorted_chars)} HCE1 chars) | fonts={len(fonts)}")

    def encode_ctc_str(s: str) -> list[int]:
        return [char_to_ctc[ch] for ch in s.strip() if ch in char_to_ctc][:18]

    # Load real desktop screens & build strict blind blacklist BEFORE Stage-1 corpus!
    data_dir = Path(args.data_dir)
    rows = [json.loads(l) for l in (data_dir / "distilled_widgets.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    blind_ocr_blacklist = {
        norm_key(r.get("ocr_text", ""))
        for r in rows
        if r.get("split") == "blind_unseen" and norm_key(r.get("ocr_text", ""))
    }
    print(f"[ANTI-LEAK] locked {len(blind_ocr_blacklist)} blind_unseen OCR tokens out of Stage-1 pretraining!")

    uniq_real_intents = sorted({intent for r in rows for intent in r["intents"]})
    with torch.no_grad():
        real_q_map = {k: v.detach().cpu() for k, v in hce1.encode_queries(uniq_real_intents).items()}

    by_screen = defaultdict(list)
    for r in rows:
        cp = data_dir / r["crop_image"]
        if not cp.is_file():
            continue
        pil = letterbox_crop(Image.open(cp), IN_W, IN_H)
        qs = [real_q_map[t] for t in r["intents"] if t in real_q_map]
        if not qs:
            continue
        ocr_txt = str(r.get("ocr_text") or "").strip()
        by_screen[r["screen_id"]].append({
            "screen_id": r["screen_id"],
            "split": r["split"],
            "preset": r["preset"],
            "theme": r["theme"],
            "mark_id": r["mark_id"],
            "ocr_text": ocr_txt,
            "ctc_ids": encode_ctc_str(ocr_txt),
            "pil": pil,
            "q_intents": torch.stack(qs, dim=0),
            "act_id": ACT2ID.get(r["action"], 0),
            "state_id": map_state(r["state"]),
        })

    train_preset_names = sorted({ws[0]["preset"] for ws in by_screen.values() if ws[0]["split"] == "train"})
    rng = random.Random(args.seed)
    rng.shuffle(train_preset_names)
    val_preset_set = set(train_preset_names[: args.val_presets])

    fit_screens, val_screens, blind_screens = [], [], []
    for sid, ws in sorted(by_screen.items()):
        if len(ws) < 2:
            continue
        rec = {"screen_id": sid, "preset": ws[0]["preset"], "theme": ws[0]["theme"], "widgets": ws}
        if ws[0]["split"] == "blind_unseen":
            blind_screens.append(rec)
        elif ws[0]["preset"] in val_preset_set:
            val_screens.append(rec)
        else:
            fit_screens.append(rec)

    print(
        f"[REAL SPLIT] fit={len(fit_screens)} ({sum(len(s['widgets']) for s in fit_screens)} w) | "
        f"val={len(val_screens)} ({sum(len(s['widgets']) for s in val_screens)} w) | "
        f"blind_unseen={len(blind_screens)} ({sum(len(s['widgets']) for s in blind_screens)} w — ZERO PEEKING!)"
    )

    t0 = time.perf_counter()
    lit_pairs = collect_literacy_phrases(blind_ocr_blacklist, max_phrases=args.max_phrases, seed=args.seed)
    uniq_all = sorted({d for d, _ in lit_pairs} | {q for _, q in lit_pairs})
    with torch.no_grad():
        all_q_map = {k: v.detach().cpu() for k, v in hce1.encode_queries(uniq_all).items()}
    lit_items = []
    for d, q in lit_pairs:
        cids = encode_ctc_str(d)
        if 1 <= len(cids) <= 16 and d in all_q_map and q in all_q_map:
            lit_items.append((d, cids, all_q_map[d], all_q_map[q]))
    print(f"[STAGE-1 CORPUS] {len(lit_items)} zero-leak CTC+HCE1 phrases ready in {time.perf_counter()-t0:.1f}s")

    lit_ds = SyntheticCTCDataset(lit_items, fonts)
    lit_loader = DataLoader(
        lit_ds, batch_size=192, shuffle=True, num_workers=8, pin_memory=True, drop_last=True, collate_fn=collate_ctc
    )

    model = HCW2VisionOrgan(ctc_vocab_size=len(id_to_char)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] HCW2 Vision Organ params={n_params:,} (~{n_params*2/1024/1024:.2f} MB FP16) on {device}")

    # ================= STAGE 1: STROKE-PRESERVING CTC LITERACY + SEMANTIC ALIGNMENT =================
    print(f"\n=== STAGE 1: CTC READING + HCE1 ALIGNMENT ({args.pretrain_epochs} epochs) ===")
    opt1 = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.015)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.pretrain_epochs, eta_min=5e-5)

    for ep in range(1, args.pretrain_epochs + 1):
        model.train()
        sum_ctc = sum_nce = 0.0
        steps = 0
        for xs, tvs, targets, target_lens, acts, states in lit_loader:
            xs = xs.to(device, non_blocking=True)
            tvs = tvs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lens = target_lens.to(device, non_blocking=True)
            acts = acts.to(device, non_blocking=True)
            states = states.to(device, non_blocking=True)

            ctc_logits, k_vec, act_l, st_l = model(xs)
            # CTC loss: [T, B, V] log_softmax
            log_p = F.log_softmax(ctc_logits.transpose(0, 1), dim=-1)
            in_lens = torch.full((xs.shape[0],), SEQ_LEN, dtype=torch.long, device=device)
            loss_ctc = F.ctc_loss(log_p, targets, in_lens, target_lens, blank=0, zero_infinity=True)

            # Sharp InfoNCE semantic alignment into frozen HCE1 v7
            sim = k_vec @ tvs.T
            lbl = torch.arange(xs.shape[0], device=device)
            loss_nce = 0.5 * (F.cross_entropy(sim / 0.06, lbl) + F.cross_entropy(sim.T / 0.06, lbl))

            loss = 1.5 * loss_ctc + 1.0 * loss_nce + 0.20 * F.cross_entropy(act_l, acts) + 0.15 * F.cross_entropy(st_l, states)
            opt1.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt1.step()

            sum_ctc += float(loss_ctc.item())
            sum_nce += float(loss_nce.item())
            steps += 1
        sched1.step()

        if ep % 5 == 0 or ep == args.pretrain_epochs:
            val_m = evaluate_hcw2_screens(model, val_screens, id_to_char, hce1, device, invert_colors=False)
            print(
                f"[S1] ep {ep:2d}/{args.pretrain_epochs} | ctc={sum_ctc/max(1,steps):.3f} nce={sum_nce/max(1,steps):.3f} | "
                f"ZERO-SHOT REAL VAL: char_acc={val_m['ctc_char_acc']*100:5.1f}% exact={val_m['ctc_exact_acc']*100:5.1f}% | "
                f"vis_top1={val_m['pure_vis_top1']*100:5.1f}% eye->ear_top1={val_m['eye_to_ear_top1']*100:5.1f}% (top3={val_m['eye_to_ear_top3']*100:5.1f}%)"
            )
            if ep in (15, args.pretrain_epochs):
                print(f"     OCR samples (gt -> pred): {val_m['ocr_samples'][:6]}")

    s1_blind = evaluate_hcw2_screens(model, blind_screens, id_to_char, hce1, device, invert_colors=False)
    print(f"[STAGE-1 ZERO-SHOT BLIND_UNSEEN] {json.dumps(s1_blind, ensure_ascii=False)}")

    # ================= STAGE 2: REAL DESKTOP FINE-TUNING + CTC LITERACY REPLAY =================
    print(f"\n=== STAGE 2: REAL DESKTOP FINE-TUNING ({args.finetune_epochs} epochs + CTC replay) ===")
    replay_loader = DataLoader(
        lit_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, collate_fn=collate_ctc
    )
    replay_iter = iter(replay_loader)

    opt2 = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.015)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.finetune_epochs, eta_min=1e-5)

    best_val_score = -1.0
    best_ep = 0
    best_state = None

    for ep in range(1, args.finetune_epochs + 1):
        model.train()
        order = list(range(len(fit_screens)))
        rng.shuffle(order)
        sum_loss = 0.0
        n_steps = 0

        for bi in range(0, len(order), 4):
            batch_scrs = [fit_screens[i] for i in order[bi : bi + 4]]
            imgs, q_vecs, act_tgts, st_tgts, scr_spans = [], [], [], [], []
            ctc_flat, ctc_lens, ctc_mask_idx = [], [], []
            cursor = 0
            for scr in batch_scrs:
                ws = scr["widgets"]
                for w in ws:
                    imgs.append(img_to_tensor(augment_pil(w["pil"], rng)))
                    mi = rng.randrange(w["q_intents"].shape[0])
                    q_vecs.append(w["q_intents"][mi])
                    act_tgts.append(w["act_id"])
                    st_tgts.append(w["state_id"])
                    if 1 <= len(w["ctc_ids"]) <= 16:
                        ctc_mask_idx.append(cursor)
                        ctc_flat.extend(w["ctc_ids"])
                        ctc_lens.append(len(w["ctc_ids"]))
                    cursor += 1
                scr_spans.append((cursor - len(ws), cursor))

            x_img = torch.stack(imgs, dim=0).to(device)
            q_t = torch.stack(q_vecs, dim=0).to(device)
            y_act = torch.tensor(act_tgts, dtype=torch.long, device=device)
            y_st = torch.tensor(st_tgts, dtype=torch.long, device=device)

            ctc_l, k_vec, act_l, st_l = model(x_img)

            # Real screen global + intra-screen hard contrastive loss
            logits_g = (q_t @ k_vec.T) / 0.07
            lbl_g = torch.arange(k_vec.shape[0], device=device)
            loss_g = 0.5 * (F.cross_entropy(logits_g, lbl_g) + F.cross_entropy(logits_g.T, lbl_g))

            loss_scr = torch.tensor(0.0, device=device)
            for s0, s1 in scr_spans:
                if s1 - s0 < 2:
                    continue
                qs, ks = q_t[s0:s1], k_vec[s0:s1]
                sim_s = qs @ ks.T
                lbl_s = torch.arange(s1 - s0, device=device)
                loss_scr = loss_scr + F.cross_entropy(sim_s / 0.06, lbl_s)
                pos_d = sim_s.diag()
                hard_n = (sim_s - torch.eye(s1 - s0, device=device) * 10.0).max(dim=-1).values
                loss_scr = loss_scr + F.relu(0.35 - (pos_d - hard_n)).pow(2).mean() * 2.0
            loss_scr = loss_scr / max(1, len(scr_spans))

            loss_ctc_real = torch.tensor(0.0, device=device)
            if ctc_mask_idx:
                sub_l = ctc_l[ctc_mask_idx]
                log_p = F.log_softmax(sub_l.transpose(0, 1), dim=-1)
                in_l = torch.full((len(ctc_mask_idx),), SEQ_LEN, dtype=torch.long, device=device)
                loss_ctc_real = F.ctc_loss(
                    log_p,
                    torch.tensor(ctc_flat, dtype=torch.long, device=device),
                    in_l,
                    torch.tensor(ctc_lens, dtype=torch.long, device=device),
                    blank=0,
                    zero_infinity=True,
                )

            loss_real = (
                loss_g
                + 1.5 * loss_scr
                + 0.6 * loss_ctc_real
                + 0.4 * F.cross_entropy(act_l, y_act)
                + 0.3 * F.cross_entropy(st_l, y_st)
            )

            # Anti-forgetting CTC + Semantic replay from Stage 1
            try:
                rx, rtv, rtgt, rlen, ract, rst = next(replay_iter)
            except StopIteration:
                replay_iter = iter(replay_loader)
                rx, rtv, rtgt, rlen, ract, rst = next(replay_iter)
            rx, rtv = rx.to(device, non_blocking=True), rtv.to(device, non_blocking=True)
            rtgt, rlen = rtgt.to(device, non_blocking=True), rlen.to(device, non_blocking=True)
            rc, rk, _, _ = model(rx)
            rlog = F.log_softmax(rc.transpose(0, 1), dim=-1)
            rin = torch.full((rx.shape[0],), SEQ_LEN, dtype=torch.long, device=device)
            loss_rep_ctc = F.ctc_loss(rlog, rtgt, rin, rlen, blank=0, zero_infinity=True)
            rsim = rk @ rtv.T
            rlbl = torch.arange(rx.shape[0], device=device)
            loss_rep_nce = 0.5 * (F.cross_entropy(rsim / 0.06, rlbl) + F.cross_entropy(rsim.T / 0.06, rlbl))

            loss = loss_real + 0.55 * (loss_rep_ctc + 0.6 * loss_rep_nce)
            opt2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt2.step()

            sum_loss += float(loss.item())
            n_steps += 1
        sched2.step()

        if ep % 5 == 0 or ep == args.finetune_epochs:
            val_m = evaluate_hcw2_screens(model, val_screens, id_to_char, hce1, device, invert_colors=False)
            val_inv = evaluate_hcw2_screens(model, val_screens, id_to_char, hce1, device, invert_colors=True)
            # Clean internal_val selection ONLY!
            vscore = (
                val_m["eye_to_ear_top1"]
                + 0.6 * val_m["pure_vis_top1"]
                + 0.4 * val_inv["eye_to_ear_top1"]
                + 0.4 * val_m["ctc_char_acc"]
                + 0.2 * val_m["act_acc"]
            )
            mark = ""
            if vscore > best_val_score:
                best_val_score = vscore
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = " *"
            print(
                f"[S2] ep {ep:2d}/{args.finetune_epochs} | loss={sum_loss/max(1,n_steps):.3f} | "
                f"VAL char={val_m['ctc_char_acc']*100:5.1f}% vis1={val_m['pure_vis_top1']*100:5.1f}% "
                f"eye->ear1={val_m['eye_to_ear_top1']*100:5.1f}% (top3={val_m['eye_to_ear_top3']*100:5.1f}%) "
                f"act={val_m['act_acc']*100:5.1f}% | INV={val_inv['eye_to_ear_top1']*100:5.1f}%{mark}"
            )

    # One-shot final zero-peeking blind evaluation
    last_blind = evaluate_hcw2_screens(model, blind_screens, id_to_char, hce1, device, invert_colors=False)
    model.load_state_dict(best_state)
    best_blind = evaluate_hcw2_screens(model, blind_screens, id_to_char, hce1, device, invert_colors=False)
    best_blind_inv = evaluate_hcw2_screens(model, blind_screens, id_to_char, hce1, device, invert_colors=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hcw2_path = out_dir / "hippo2_widget_hcw2_v6.hcw2"
    export_hcw2(model, id_to_char, hcw2_path)

    quantize_fp16_inplace(model)
    model.to(device)
    fp16_blind = evaluate_hcw2_screens(model, blind_screens, id_to_char, hce1, device, invert_colors=False)

    # Strict CPU FP32 reference parity JSON for Rust 0-bit PASS
    model_cpu = model.eval().cpu()
    parity_cases = []
    with torch.no_grad():
        for scr in blind_screens[:4]:
            # Pick a widget that has real visible OCR text so we verify CTC reading parity too!
            cand = next((w for w in scr["widgets"] if w["ocr_text"]), scr["widgets"][0])
            im = cand["pil"]
            t_in = img_to_tensor(im).unsqueeze(0)
            cl, kv, al, sl = model_cpu(t_in)
            dec = ctc_greedy_decode(cl, id_to_char)[0]
            parity_cases.append({
                "label": f"{scr['screen_id']}_m{cand['mark_id']}",
                "ocr_text": cand["ocr_text"],
                "expected_seen_text": dec,
                "width": IN_W,
                "height": IN_H,
                "rgb_u8_b64": base64.b64encode(im.tobytes()).decode("ascii"),
                "expected_vec_128d": [round(float(x), 7) for x in kv[0].tolist()],
                "expected_action_logits": [round(float(x), 7) for x in al[0].tolist()],
                "expected_state_logits": [round(float(x), 7) for x in sl[0].tolist()],
            })
    (out_dir / "ref_parity.json").write_text(json.dumps(parity_cases, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "best_epoch": best_ep,
        "hcw2_bytes": hcw2_path.stat().st_size,
        "params": n_params,
        "ctc_vocab_size": len(id_to_char),
        "stage1_phrases": len(lit_items),
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
        "stage1_zero_shot_blind_unseen": s1_blind,
        "best_blind_unseen": best_blind,
        "best_blind_unseen_inverted": best_blind_inv,
        "fp16_blind_unseen": fp16_blind,
        "last_epoch_blind_unseen": last_blind,
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== FINAL HCW2 V6 ZERO-PEEKING BLIND EVALUATION ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
