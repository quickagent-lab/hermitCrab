#!/usr/bin/env python3
"""
HCV1 v5 (`HCW1`, 2.51 MB FP16) — Two-Stage OCR-Semantic Pretraining + Real Qwen4-SoM Fine-Tuning.

Stage 1 (Multi-Font Visual Literacy Pretraining -> Frozen HCE1 v7 128D Sphere):
  - Extracts ~25,000 short CN/EN/Code phrases & paraphrase pairs from HCE1 training corpora
    (strictly excluding EVERY OCR text appearing in the 20 held-out `blind_unseen` screens!).
  - Renders diverse crisp `160x64` UI widget crops on-the-fly across 6 real CJK fonts,
    light/dark palettes, and 4 realistic widget archetypes (button, labeled input_box,
    toggle switch, tab pill).
  - Trains `WidgetVisionEncoder` (2.51 MB FP16) via 192-way InfoNCE + direct cosine alignment
    into frozen `HCE1 v7` so the visual eye learns to read 3,500+ unseen Chinese/English chars
    directly into the semantic sphere.

Stage 2 (Real Desktop Qwen4-Distilled SoM Fine-Tuning with Anti-Forgetting Replay):
  - Fine-tunes on the 124 real QuickAgent desktop screenshots (1,729 Qwen4-annotated widgets)
    while replaying 64-sample Stage-1 literacy batches every step (`0.35x`) so generic glyph
    reading never degrades.
  - Selects `best_state` strictly on `internal_val` (16 screens) — ZERO peeking at `blind_unseen`!
  - Evaluates ONCE on the exact same 20 `blind_unseen` screens (normal + color-inverted) for
    apples-to-apples comparison against `HCW1 v4` (20.9% -> ??%), exports FP16 `.hcw1`, and
    computes strict CPU FP32 `ref_parity.json` for Rust 0-bit PASS.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import random
import re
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
from train_vision_hippo_a100 import FrozenHCE1Encoder
from train_vision_hcw1_v4_a100 import (
    ACT2ID,
    ACTIONS,
    IN_H,
    IN_W,
    STATES,
    WidgetVisionEncoder,
    augment_pil,
    evaluate_screens,
    export_hcw1,
    img_to_tensor,
    letterbox_crop,
    map_state,
    quantize_model_fp16_inplace,
)

CJK_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
]

CLAUSE_SPLIT_RE = re.compile(r"[，。！？；：、,.!?;:\n\t|/()（）【】\[\]「」《》\"'—…]+")


def discover_fonts() -> list[str]:
    found = [p for p in CJK_FONT_CANDIDATES if Path(p).is_file()]
    if not found:
        raise RuntimeError("No CJK fonts found on server!")
    return found


def norm_key(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").strip().lower())


def collect_literacy_phrases(
    blind_ocr_blacklist: set[str],
    max_phrases: int = 24000,
    seed: int = 20261227,
) -> list[tuple[str, str]]:
    """Collect diverse short CN/EN/Code phrases + optional paraphrase from HCE1 training corpora,
    strictly excluding any text appearing in `blind_unseen` screens!"""
    rng = random.Random(seed)
    sources = [
        Path("data/hippo1_distill_v3/train.jsonl"),
        Path("data/real_sessions_distilled/hce1_real_train.jsonl"),
        Path("data/qwen4_commonsense_r2/hce1_commonsense_v6_train.jsonl"),
    ]
    seen = set()
    pairs: list[tuple[str, str]] = []

    def add_phrase(display: str, query_alt: str) -> None:
        d = display.strip()
        if len(d) < 2 or len(d) > 18:
            return
        nk = norm_key(d)
        if not nk or nk in seen or nk in blind_ocr_blacklist:
            return
        # Also block substring overlap with blind exact labels >= 3 chars
        for b in blind_ocr_blacklist:
            if len(b) >= 3 and (b == nk or (len(nk) >= 3 and b in nk)):
                return
        seen.add(nk)
        q = query_alt.strip() if query_alt and 2 <= len(query_alt.strip()) <= 36 else d
        pairs.append((d, q))

    for sp in sources:
        if not sp.is_file():
            continue
        lines = sp.read_text(encoding="utf-8", errors="ignore").splitlines()
        rng.shuffle(lines)
        for line in lines:
            if len(pairs) >= max_phrases * 2:
                break
            try:
                r = json.loads(line)
            except Exception:
                continue
            q_txt = str(r.get("query") or r.get("goal") or "").strip()
            k_txt = str(r.get("pos_key") or r.get("pos") or "").strip()
            # Short whole query/key
            if 2 <= len(q_txt) <= 16:
                add_phrase(q_txt, k_txt if 2 <= len(k_txt) <= 32 else q_txt)
            # Extract clean short UI-length clauses/sub-phrases from both query & pos_key
            for src_t, alt_t in ((q_txt, k_txt), (k_txt, q_txt)):
                for seg in CLAUSE_SPLIT_RE.split(src_t):
                    seg = seg.strip()
                    if 2 <= len(seg) <= 14:
                        add_phrase(seg, alt_t if 2 <= len(alt_t) <= 32 else seg)
                    elif len(seg) > 14:
                        # Take a clean 4..10 char window so single-word & short-button CJK chars get rich coverage
                        L = rng.randint(4, 10)
                        st = rng.randint(0, len(seg) - L)
                        sub = seg[st : st + L].strip()
                        if len(sub) >= 2:
                            add_phrase(sub, sub)

    rng.shuffle(pairs)
    return pairs[:max_phrases]


class SyntheticWidgetLiteracyDataset(Dataset):
    """On-the-fly multi-font realistic UI widget crop renderer aligned to frozen HCE1 v7."""

    def __init__(
        self,
        items: list[tuple[str, torch.Tensor, torch.Tensor]],  # (display_text, k_vec, q_vec)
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

    def _render_widget(self, text: str, rng: random.Random) -> tuple[Image.Image, int, int]:
        # Random light or dark background palette
        dark = rng.random() < 0.50
        if dark:
            bg = (rng.randint(18, 48), rng.randint(20, 52), rng.randint(24, 58))
            fg = (rng.randint(205, 250), rng.randint(205, 250), rng.randint(210, 255))
            border = (rng.randint(65, 115), rng.randint(70, 120), rng.randint(80, 135))
            box_bg = (rng.randint(28, 62), rng.randint(30, 66), rng.randint(36, 74))
        else:
            bg = (rng.randint(228, 255), rng.randint(228, 255), rng.randint(232, 255))
            fg = (rng.randint(15, 65), rng.randint(15, 65), rng.randint(20, 75))
            border = (rng.randint(155, 215), rng.randint(160, 220), rng.randint(165, 225))
            box_bg = (rng.randint(240, 255), rng.randint(240, 255), rng.randint(242, 255))

        # Occasional accent colored button (completely uncorrelated with text semantics!)
        archetype = rng.choices(["button", "input_box", "toggle", "tab"], weights=[0.42, 0.26, 0.14, 0.18])[0]
        if archetype == "button" and rng.random() < 0.25:
            box_bg = (rng.randint(30, 220), rng.randint(40, 210), rng.randint(40, 230))
            lum = 0.299 * box_bg[0] + 0.587 * box_bg[1] + 0.114 * box_bg[2]
            fg = (248, 248, 250) if lum < 140 else (20, 24, 30)

        w, h = IN_W, IN_H
        im = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(im)
        fp = rng.choice(self.font_paths)

        if archetype == "input_box":
            # Realistic 2-row form input: label on top + outlined input field below!
            f_lbl = self._get_font(fp, rng.randint(12, 16))
            lbl = text[:12]
            ox = rng.randint(6, 16)
            oy = rng.randint(4, 9)
            draw.text((ox, oy), lbl, fill=fg, font=f_lbl)
            y_box0 = oy + rng.randint(18, 24)
            y_box1 = min(h - 4, y_box0 + rng.randint(24, 30))
            draw.rounded_rectangle([ox, y_box0, w - rng.randint(6, 16), y_box1], radius=5, fill=box_bg, outline=border, width=1)
            if rng.random() < 0.55:
                f_ph = self._get_font(fp, rng.randint(11, 13))
                ph_col = tuple((fg[c] + box_bg[c]) // 2 for c in range(3))
                ph_txt = rng.choice(["请输入…", "搜索…", text[:8], "/path/to/file", "https://..."])
                draw.text((ox + 7, y_box0 + 5), ph_txt, fill=ph_col, font=f_ph)
            act_id = ACT2ID["type_text"]
            state_id = 1  # input_box
        elif archetype == "toggle":
            f_sz = rng.randint(14, 19)
            font = self._get_font(fp, f_sz)
            cy = h // 2
            cx0 = rng.randint(8, 16)
            checked = rng.random() < 0.5
            # Checkbox or pill switch
            if rng.random() < 0.5:
                draw.rounded_rectangle([cx0, cy - 8, cx0 + 16, cy + 8], radius=3, fill=box_bg, outline=border, width=2)
                if checked:
                    draw.rectangle([cx0 + 4, cy - 4, cx0 + 12, cy + 4], fill=fg)
                tx = cx0 + 24
            else:
                draw.rounded_rectangle([cx0, cy - 9, cx0 + 32, cy + 9], radius=9, fill=box_bg, outline=border, width=1)
                knob_x = cx0 + 22 if checked else cx0 + 10
                draw.ellipse([knob_x - 6, cy - 6, knob_x + 6, cy + 6], fill=fg)
                tx = cx0 + 40
            draw.text((tx, max(6, cy - f_sz // 2 - 2)), text[:10], fill=fg, font=font)
            act_id = ACT2ID["toggle_check"]
            state_id = 3  # toggle
        elif archetype == "tab":
            f_sz = rng.randint(14, 20)
            font = self._get_font(fp, f_sz)
            tb = draw.textbbox((0, 0), text[:12], font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            tx = max(6, (w - tw) // 2 + rng.randint(-6, 6))
            ty = max(6, (h - th) // 2 + rng.randint(-4, 4))
            draw.rounded_rectangle([6, 10, w - 6, h - 10], radius=6, fill=box_bg, outline=border, width=1)
            draw.text((tx, ty), text[:12], fill=fg, font=font)
            if rng.random() < 0.5:
                draw.line([14, h - 11, w - 14, h - 11], fill=fg, width=2)
            act_id = ACT2ID["click"]
            state_id = 2  # tab
        else:
            # Button / clickable menu label
            f_sz = rng.randint(14, 22)
            font = self._get_font(fp, f_sz)
            tb = draw.textbbox((0, 0), text[:12], font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            pad_x = rng.randint(8, 22)
            pad_y = rng.randint(6, 14)
            bx0 = max(2, (w - tw) // 2 - pad_x + rng.randint(-6, 6))
            by0 = max(2, (h - th) // 2 - pad_y + rng.randint(-4, 4))
            bx1 = min(w - 2, bx0 + tw + 2 * pad_x)
            by1 = min(h - 2, by0 + th + 2 * pad_y)
            if rng.random() < 0.78:
                draw.rounded_rectangle([bx0, by0, bx1, by1], radius=rng.randint(3, 10), fill=box_bg, outline=border, width=1)
            draw.text((bx0 + pad_x, by0 + pad_y - 2), text[:12], fill=fg, font=font)
            act_id = ACT2ID["click"]
            state_id = 0  # enabled

        # Mild clean augmentation in Stage-1 so small CJK strokes stay legible while breaking color shortcuts
        if rng.random() < 0.25:
            im = ImageOps.invert(im)
        if rng.random() < 0.50:
            dx = rng.randint(-3, 3)
            dy = rng.randint(-2, 2)
            if dx != 0 or dy != 0:
                canvas = Image.new("RGB", im.size, bg)
                canvas.paste(im, (dx, dy))
                im = canvas
        return im, act_id, state_id

    def __getitem__(self, idx: int):
        text, k_vec, q_vec = self.items[idx]
        rng = random.Random()
        im, act_id, state_id = self._render_widget(text, rng)
        x = img_to_tensor(im)
        # 80% align directly to exact displayed text's HCE1 vector (pure crisp glyph-to-HCE1 reading!),
        # 20% align to paraphrase query vector for cross-phrasing bridge.
        tgt_vec = k_vec if rng.random() < 0.80 else q_vec
        return x, tgt_vec, act_id, state_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/vision_som_v4")
    ap.add_argument("--hce1", default="checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1")
    ap.add_argument("--out-dir", default="checkpoints/hippo2_widget_hcw1_v5")
    ap.add_argument("--max-phrases", type=int, default=24000)
    ap.add_argument("--pretrain-epochs", type=int, default=25)
    ap.add_argument("--finetune-epochs", type=int, default=80)
    ap.add_argument("--val-presets", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fonts = discover_fonts()
    print(f"[FONTS] discovered {len(fonts)} CJK fonts: {[Path(f).name for f in fonts]}")

    # 1. Load real distilled desktop screens & build strict blind blacklist BEFORE loading Stage-1 phrases!
    data_dir = Path(args.data_dir)
    rows = [json.loads(l) for l in (data_dir / "distilled_widgets.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    blind_ocr_blacklist = {
        norm_key(r.get("ocr_text", ""))
        for r in rows
        if r.get("split") == "blind_unseen" and norm_key(r.get("ocr_text", ""))
    }
    print(f"[ANTI-LEAK] locked {len(blind_ocr_blacklist)} blind_unseen OCR tokens out of Stage-1 pretraining!")

    # Load frozen HCE1 v7
    hce1 = FrozenHCE1Encoder(Path(args.hce1), device=device)

    # Encode real distilled intents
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
        by_screen[r["screen_id"]].append({
            "screen_id": r["screen_id"],
            "split": r["split"],
            "preset": r["preset"],
            "theme": r["theme"],
            "mark_id": r["mark_id"],
            "ocr_text": r["ocr_text"],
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

    # 2. Prepare Stage-1 literacy corpus & pre-encode into frozen HCE1 v7
    t0 = time.perf_counter()
    lit_pairs = collect_literacy_phrases(blind_ocr_blacklist, max_phrases=args.max_phrases, seed=args.seed)
    print(f"[STAGE-1 CORPUS] collected {len(lit_pairs)} zero-leak CN/EN/Code UI phrases; encoding via HCE1 v7...")
    uniq_all = sorted({d for d, _ in lit_pairs} | {q for _, q in lit_pairs})
    with torch.no_grad():
        all_q_map = {k: v.detach().cpu() for k, v in hce1.encode_queries(uniq_all).items()}
    lit_items = [(d, all_q_map[d], all_q_map[q]) for d, q in lit_pairs if d in all_q_map and q in all_q_map]
    print(f"[STAGE-1 READY] {len(lit_items)} encoded literacy phrases in {time.perf_counter()-t0:.1f}s")

    lit_ds = SyntheticWidgetLiteracyDataset(lit_items, fonts)
    lit_loader = DataLoader(lit_ds, batch_size=192, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)

    model = WidgetVisionEncoder().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] HCW1 v5 WidgetVisionEncoder params={n_params:,} (~{n_params*2/1024/1024:.2f} MB FP16) on {device}")

    # ================= STAGE 1: VISUAL LITERACY PRETRAINING =================
    print(f"\n=== STAGE 1: VISUAL LITERACY PRETRAINING ({args.pretrain_epochs} epochs) ===")
    opt1 = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.02)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.pretrain_epochs, eta_min=3e-5)

    for ep in range(1, args.pretrain_epochs + 1):
        model.train()
        tot_loss = 0.0
        tot_cos = 0.0
        tot_neg = 0.0
        steps = 0
        for x_img, tgt_vec, y_act, y_st in lit_loader:
            x_img = x_img.to(device, non_blocking=True)
            tgt_vec = tgt_vec.to(device, non_blocking=True)
            y_act = y_act.to(device, non_blocking=True)
            y_st = y_st.to(device, non_blocking=True)

            k_vec, act_l, st_l = model(x_img)
            sim = k_vec @ tgt_vec.T  # [B, B]
            bsz = k_vec.shape[0]
            lbl = torch.arange(bsz, device=device)
            loss_nce = 0.5 * (F.cross_entropy(sim / 0.05, lbl) + F.cross_entropy(sim.T / 0.05, lbl))
            pos_cos = sim.diag()
            hard_neg = (sim - torch.eye(bsz, device=device) * 10.0).max(dim=-1).values
            loss_margin = F.relu(0.32 - (pos_cos - hard_neg)).pow(2).mean() * 2.5
            loss_act = F.cross_entropy(act_l, y_act)
            loss_st = F.cross_entropy(st_l, y_st)
            loss = loss_nce + loss_margin + 0.20 * loss_act + 0.15 * loss_st
            tot_neg += float(hard_neg.mean().item())

            opt1.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt1.step()

            tot_loss += float(loss.item())
            tot_cos += float(pos_cos.mean().item())
            steps += 1
        sched1.step()

        if ep % 5 == 0 or ep == args.pretrain_epochs:
            val_m = evaluate_screens(model, val_screens, device, invert_colors=False)
            print(
                f"[S1] ep {ep:2d}/{args.pretrain_epochs} | loss={tot_loss/max(1,steps):.4f} "
                f"pos={tot_cos/max(1,steps):+.3f}/hneg={tot_neg/max(1,steps):+.3f} | "
                f"ZERO-SHOT REAL VAL top1={val_m['top1']*100:5.1f}% top3={val_m['top3']*100:5.1f}% "
                f"(pos={val_m['avg_pos_cos']:+.2f}/neg={val_m['avg_hard_neg_cos']:+.2f})"
            )

    # Report Stage-1 ZERO-SHOT performance on blind_unseen (pure diagnostic, not used for selection!)
    s1_zero_shot_blind = evaluate_screens(model, blind_screens, device, invert_colors=False)
    print(f"[STAGE-1 ZERO-SHOT BLIND_UNSEEN] {json.dumps(s1_zero_shot_blind)}")

    # ================= STAGE 2: REAL DESKTOP FINE-TUNING + LITERACY REPLAY =================
    print(f"\n=== STAGE 2: REAL DESKTOP FINE-TUNING ({args.finetune_epochs} epochs + literacy replay) ===")
    replay_loader = DataLoader(lit_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    replay_iter = iter(replay_loader)

    opt2 = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.02)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.finetune_epochs, eta_min=1e-5)

    best_val_score = -1.0
    best_ep = 0
    best_state = None

    for ep in range(1, args.finetune_epochs + 1):
        model.train()
        order = list(range(len(fit_screens)))
        rng.shuffle(order)
        step_loss = 0.0
        n_steps = 0

        for bi in range(0, len(order), 4):
            batch_scrs = [fit_screens[i] for i in order[bi : bi + 4]]
            imgs, q_vecs, act_tgts, st_tgts, scr_spans = [], [], [], [], []
            cursor = 0
            for scr in batch_scrs:
                ws = scr["widgets"]
                for w in ws:
                    imgs.append(img_to_tensor(augment_pil(w["pil"], rng)))
                    mi = rng.randrange(w["q_intents"].shape[0])
                    q_vecs.append(w["q_intents"][mi])
                    act_tgts.append(w["act_id"])
                    st_tgts.append(w["state_id"])
                scr_spans.append((cursor, cursor + len(ws)))
                cursor += len(ws)

            x_img = torch.stack(imgs, dim=0).to(device)
            q_t = torch.stack(q_vecs, dim=0).to(device)
            y_act = torch.tensor(act_tgts, dtype=torch.long, device=device)
            y_st = torch.tensor(st_tgts, dtype=torch.long, device=device)

            k_vec, act_l, st_l = model(x_img)

            # Real desktop global + intra-screen hard-negative contrastive loss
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
                neg_m = sim_s - torch.eye(s1 - s0, device=device) * 10.0
                hard_n = neg_m.max(dim=-1).values
                loss_scr = (
                    loss_scr
                    + F.relu(0.62 - pos_d).pow(2).mean() * 2.5
                    + F.relu(0.40 - (pos_d - hard_n)).pow(2).mean() * 2.5
                )
            loss_scr = loss_scr / max(1, len(scr_spans))
            loss_real = loss_g + 1.5 * loss_scr + 0.4 * F.cross_entropy(act_l, y_act) + 0.3 * F.cross_entropy(st_l, y_st)

            # Anti-forgetting Stage-1 visual literacy replay batch!
            try:
                rx, rq, ra, rs = next(replay_iter)
            except StopIteration:
                replay_iter = iter(replay_loader)
                rx, rq, ra, rs = next(replay_iter)
            rx, rq = rx.to(device, non_blocking=True), rq.to(device, non_blocking=True)
            rk, _, _ = model(rx)
            rsim = rk @ rq.T
            rlbl = torch.arange(rk.shape[0], device=device)
            r_hneg = (rsim - torch.eye(rk.shape[0], device=device) * 10.0).max(dim=-1).values
            loss_rep = 0.5 * (F.cross_entropy(rsim / 0.05, rlbl) + F.cross_entropy(rsim.T / 0.05, rlbl)) + F.relu(0.30 - (rsim.diag() - r_hneg)).pow(2).mean() * 1.5

            loss = loss_real + 0.40 * loss_rep
            opt2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt2.step()

            step_loss += float(loss.item())
            n_steps += 1

        sched2.step()

        if ep % 5 == 0 or ep == args.finetune_epochs:
            val_m = evaluate_screens(model, val_screens, device, invert_colors=False)
            val_inv = evaluate_screens(model, val_screens, device, invert_colors=True)
            vscore = val_m["top1"] + 0.5 * val_inv["top1"] + 0.25 * val_m["act_acc"]
            mark = ""
            if vscore > best_val_score:
                best_val_score = vscore
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = " *"
            print(
                f"[S2] ep {ep:2d}/{args.finetune_epochs} | loss={step_loss/max(1,n_steps):.4f} | "
                f"VAL top1={val_m['top1']*100:5.1f}% top3={val_m['top3']*100:5.1f}% act={val_m['act_acc']*100:5.1f}% "
                f"(pos={val_m['avg_pos_cos']:+.2f}/neg={val_m['avg_hard_neg_cos']:+.2f}) | "
                f"VAL_INV={val_inv['top1']*100:5.1f}%{mark}"
            )

    # One-shot final blind evaluation (strictly zero peeking!)
    last_blind = evaluate_screens(model, blind_screens, device, invert_colors=False)
    last_blind_inv = evaluate_screens(model, blind_screens, device, invert_colors=True)

    model.load_state_dict(best_state)
    best_blind = evaluate_screens(model, blind_screens, device, invert_colors=False)
    best_blind_inv = evaluate_screens(model, blind_screens, device, invert_colors=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hcw1_path = out_dir / "hippo2_widget_hcw1_v5.hcw1"
    export_hcw1(model, hcw1_path)

    # Quantize FP16 in-place and evaluate + emit exact CPU FP32 parity JSON for Rust 0-bit PASS
    quantize_model_fp16_inplace(model)
    model.to(device)
    fp16_blind = evaluate_screens(model, blind_screens, device, invert_colors=False)

    model_cpu = model.eval().cpu()
    parity_cases = []
    with torch.no_grad():
        for scr in blind_screens[:3]:
            w = scr["widgets"][0]
            im = w["pil"]
            raw_rgb = im.tobytes()
            t_in = img_to_tensor(im).unsqueeze(0)
            kv, al, sl = model_cpu(t_in)
            parity_cases.append({
                "label": f"{scr['screen_id']}_m{w['mark_id']}",
                "ocr_text": w["ocr_text"],
                "width": IN_W,
                "height": IN_H,
                "rgb_u8_b64": base64.b64encode(raw_rgb).decode("ascii"),
                "expected_vec_128d": [round(float(x), 7) for x in kv[0].tolist()],
                "expected_action_logits": [round(float(x), 7) for x in al[0].tolist()],
                "expected_state_logits": [round(float(x), 7) for x in sl[0].tolist()],
            })
    (out_dir / "ref_parity.json").write_text(json.dumps(parity_cases, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "best_epoch": best_ep,
        "hcw1_bytes": hcw1_path.stat().st_size,
        "params": n_params,
        "stage1_phrases": len(lit_items),
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
        "stage1_zero_shot_blind_unseen": s1_zero_shot_blind,
        "best_blind_unseen": best_blind,
        "best_blind_unseen_inverted": best_blind_inv,
        "fp16_blind_unseen": fp16_blind,
        "last_epoch_blind_unseen": last_blind,
        "last_epoch_blind_unseen_inverted": last_blind_inv,
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== FINAL HCW1 V5 ZERO-PEEKING BLIND EVALUATION ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
