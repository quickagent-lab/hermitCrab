#!/usr/bin/env python3
"""
HCV1 v4 (`HCW1` — High-DPI Local Widget-Crop Vision Hippocampus) Trainer.

Aligned strictly into the FROZEN `HCE1 v7` 128D unit sphere (`S^{127}`, 0-bit untouched):
  - Input: Aspect-preserving letterboxed `160x64` RGB high-DPI widget crop (with context padding
    so form labels above input boxes remain crisp and legible!).
  - Backbone (~1.32M params, ~2.65 MB FP16, pure CPU < 1 ms/widget, 20 widgets/screen ~4 ms):
      * ConvStem:
          conv1: Conv2d(3 -> 32, k=5, s=4, pad=2) -> 0.5 * ReLU(x)^2   (160x64 -> 40x16)
          conv2: Conv2d(32 -> 192, k=4, s=4, pad=0)                    (40x16 -> 10x4 = 40 tokens)
      * Mild 0.25 * 2D sinusoidal PE (preserves glyph order without absolute-screen shortcut)
      * 4 x Pre-RMSNorm Transformer blocks (4 heads, d_ff=384, 0.5 * ReLU(x)^2 FFN)
      * Final RMSNorm + Zero-Softmax Sparse ReLU^2 Attention Pooling (`pool_q`)
      * Heads:
          - proj_widget: Linear(192 -> 128) + L2 normalize -> aligned to frozen HCE1 v7!
          - action_head: Linear(192 -> 6)
          - state_head:  Linear(192 -> 6)
  - Strict Anti-Leakage & Anti-Shortcut Discipline:
      * Train presets are split into `fit` (88%) and `internal_val` (12%) by preset name.
      * `best_state` is selected EXCLUSIVELY on `internal_val` (NEVER peeks at `blind_unseen`!).
      * Strong color/brightness/contrast/invert/jitter augmentation prevents color/theme shortcuts.
      * In-screen hard-negative contrastive loss forces Top-1 grounding among all sibling widgets
        on the exact same screenshot!
      * `blind_unseen` (10 completely unseen screens x light/dark) is evaluated ONCE at the end
        (both normal and color-inverted anti-shortcut stress test!), plus FP16 parity JSON export.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_vision_hippo_a100 import FrozenHCE1Encoder, RMSNorm, VisEncBlock, write_f16_tensor, write_linear_hcv1, write_u32

HCW1_MAGIC = b"HCW1"
HCW1_VERSION = 1
RMS_EPS = 1e-6
POS_2D_SCALE = 0.25

IN_W = 160
IN_H = 64
GRID_W = IN_W // 16  # 10
GRID_H = IN_H // 16  # 4
NUM_TOK = GRID_W * GRID_H  # 40

ACTIONS = ["click", "double_click", "type_text", "toggle_check", "scroll", "close_cancel"]
ACT2ID = {a: i for i, a in enumerate(ACTIONS)}
STATES = ["enabled", "input_box", "tab", "toggle", "selected", "danger"]
STATE2ID = {s: i for i, s in enumerate(STATES)}


def map_state(s: str) -> int:
    s = (s or "").strip().lower()
    if s in STATE2ID:
        return STATE2ID[s]
    if s == "link":
        return STATE2ID["enabled"]
    if s == "disabled":
        return STATE2ID["danger"]
    return STATE2ID["enabled"]


def letterbox_crop(im: Image.Image, target_w: int = IN_W, target_h: int = IN_H) -> Image.Image:
    im = im.convert("RGB")
    w, h = im.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (target_w, target_h), (128, 128, 128))
    scale = min(target_w / w, target_h / h)
    nw = max(1, min(target_w, int(round(w * scale))))
    nh = max(1, min(target_h, int(round(h * scale))))
    resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
    # Pad with border mean color so letterboxing blends naturally with both light & dark themes
    arr = np.asarray(resized, dtype=np.uint8)
    bg = tuple(int(x) for x in arr[0, :, :].mean(axis=0))
    canvas = Image.new("RGB", (target_w, target_h), bg)
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas.paste(resized, (ox, oy))
    return canvas


def img_to_tensor(im: Image.Image) -> torch.Tensor:
    w, h = im.size
    t = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).reshape(h, w, 3).to(torch.float32)
    t = (t / 255.0 - 0.5) * 2.0
    return t.permute(2, 0, 1).contiguous()


def augment_pil(im: Image.Image, rng: random.Random) -> Image.Image:
    # Random color inversion (20%) to crush light/dark & color shortcuts
    if rng.random() < 0.20:
        im = ImageOps.invert(im)
    # Random brightness/contrast/color jitter
    if rng.random() < 0.70:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.75, 1.25))
    if rng.random() < 0.70:
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.75, 1.30))
    if rng.random() < 0.50:
        im = ImageEnhance.Color(im).enhance(rng.uniform(0.4, 1.5))
    # Random slight channel permutation (15%) -> pure glyph/layout reliance
    if rng.random() < 0.15:
        r, g, b = im.split()
        ch = [r, g, b]
        rng.shuffle(ch)
        im = Image.merge("RGB", tuple(ch))
    # Slight random shift (+/- 4px x, +/- 2px y)
    if rng.random() < 0.65:
        dx = rng.randint(-4, 4)
        dy = rng.randint(-2, 2)
        if dx != 0 or dy != 0:
            arr = np.asarray(im, dtype=np.uint8)
            bg = tuple(int(x) for x in arr[0, :, :].mean(axis=0))
            canvas = Image.new("RGB", im.size, bg)
            canvas.paste(im, (dx, dy))
            im = canvas
    return im


def build_2d_pe_rect(grid_h: int, grid_w: int, d_model: int) -> torch.Tensor:
    assert d_model % 4 == 0
    half = d_model // 2
    quarter = half // 2
    div = torch.exp(torch.arange(quarter, dtype=torch.float32) * (-math.log(10000.0) / quarter))
    pe = torch.zeros(grid_h * grid_w, d_model, dtype=torch.float32)
    idx = 0
    for r in range(grid_h):
        for c in range(grid_w):
            pe[idx, 0:quarter] = torch.sin(r * div)
            pe[idx, quarter:half] = torch.cos(r * div)
            pe[idx, half : half + quarter] = torch.sin(c * div)
            pe[idx, half + quarter : d_model] = torch.cos(c * div)
            idx += 1
    return pe


class WidgetVisionEncoder(nn.Module):
    def __init__(
        self,
        c_mid: int = 32,
        d_model: int = 192,
        num_layers: int = 4,
        num_heads: int = 4,
        d_ff: int = 384,
        out_dim: int = 128,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.c_mid = c_mid
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.out_dim = out_dim

        self.conv1 = nn.Conv2d(3, c_mid, kernel_size=5, stride=4, padding=2, bias=True)
        self.conv2 = nn.Conv2d(c_mid, d_model, kernel_size=4, stride=4, padding=0, bias=True)
        self.register_buffer("pos_2d", build_2d_pe_rect(GRID_H, GRID_W, d_model))
        self.layers = nn.ModuleList(
            [VisEncBlock(d_model, num_heads, d_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        # Zero-Softmax sparse ReLU^2 attention pooling query vector
        self.pool_q = nn.Parameter(torch.randn(d_model) * (1.0 / math.sqrt(d_model)))
        self.proj_widget = nn.Linear(d_model, out_dim, bias=True)
        self.action_head = nn.Linear(d_model, len(ACTIONS), bias=True)
        self.state_head = nn.Linear(d_model, len(STATES), bias=True)

    def forward(self, img: torch.Tensor):
        # img: [B, 3, 64, 160]
        x = self.conv1(img)
        x = 0.5 * F.relu(x).pow(2)
        x = self.conv2(x)  # [B, d_model, 4, 10]
        b, dm, gh, gw = x.shape
        x = x.permute(0, 2, 3, 1).reshape(b, gh * gw, dm)
        x = x + (POS_2D_SCALE * self.pos_2d).unsqueeze(0)
        for blk in self.layers:
            x = blk(x)
        h = self.final_norm(x)  # [B, 40, d_model]

        # Zero-Softmax sparse ReLU^2 pooling (ignores blank letterbox padding!)
        sc = (h @ self.pool_q) / math.sqrt(float(self.d_model))  # [B, 40]
        w_raw = F.relu(sc).pow(2) + 1e-4
        w = w_raw / w_raw.sum(dim=-1, keepdim=True)
        pooled = torch.einsum("bn,bnd->bd", w, h)  # [B, d_model]

        k_vec = F.normalize(self.proj_widget(pooled), p=2, dim=-1, eps=1e-6)
        act_logits = self.action_head(pooled)
        state_logits = self.state_head(pooled)
        return k_vec, act_logits, state_logits


def write_conv2d_hcw1(f, conv: nn.Conv2d) -> None:
    out_c, in_c, kh, kw = conv.weight.shape
    stride = conv.stride[0] if isinstance(conv.stride, tuple) else int(conv.stride)
    pad = conv.padding[0] if isinstance(conv.padding, tuple) else int(conv.padding)
    for v in (out_c, in_c, kh, kw, stride, pad):
        write_u32(f, v)
    write_f16_tensor(f, conv.weight)
    write_f16_tensor(f, conv.bias)


def export_hcw1(model: WidgetVisionEncoder, out_path: Path) -> None:
    model_cpu = model.eval().cpu()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(HCW1_MAGIC)
        write_u32(f, HCW1_VERSION)
        write_u32(f, IN_W)
        write_u32(f, IN_H)
        write_u32(f, model_cpu.c_mid)
        write_u32(f, model_cpu.d_model)
        write_u32(f, model_cpu.num_layers)
        write_u32(f, model_cpu.num_heads)
        write_u32(f, model_cpu.d_ff)
        write_u32(f, model_cpu.out_dim)
        write_u32(f, len(ACTIONS))
        write_u32(f, len(STATES))

        write_conv2d_hcw1(f, model_cpu.conv1)
        write_conv2d_hcw1(f, model_cpu.conv2)

        for blk in model_cpu.layers:
            write_f16_tensor(f, blk.norm1.weight)
            write_linear_hcv1(f, blk.wq)
            write_linear_hcv1(f, blk.wk)
            write_linear_hcv1(f, blk.wv)
            write_linear_hcv1(f, blk.wo)
            write_f16_tensor(f, blk.norm2.weight)
            write_linear_hcv1(f, blk.ffn1)
            write_linear_hcv1(f, blk.ffn2)

        write_f16_tensor(f, model_cpu.final_norm.weight)
        write_f16_tensor(f, model_cpu.pool_q)
        write_linear_hcv1(f, model_cpu.proj_widget)
        write_linear_hcv1(f, model_cpu.action_head)
        write_linear_hcv1(f, model_cpu.state_head)


def quantize_model_fp16_inplace(model: WidgetVisionEncoder) -> None:
    """Round ALL FP16-stored tensors in-place so ref_parity.json matches Rust FP16 load bit-for-bit."""
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.float16).to(torch.float32))


@torch.no_grad()
def evaluate_screens(
    model: WidgetVisionEncoder,
    screens: list[dict],
    device: torch.device,
    invert_colors: bool = False,
) -> dict:
    model.eval()
    top1 = 0
    top3 = 0
    total_q = 0
    act_ok = 0
    st_ok = 0
    total_w = 0
    pos_cos_sum = 0.0
    neg_max_sum = 0.0

    for scr in screens:
        widgets = scr["widgets"]
        if len(widgets) < 2:
            continue
        imgs = []
        for w in widgets:
            im = ImageOps.invert(w["pil"]) if invert_colors else w["pil"]
            imgs.append(img_to_tensor(im))
        batch_img = torch.stack(imgs, dim=0).to(device)
        k_vecs, act_l, st_l = model(batch_img)  # [N, 128]

        act_pred = act_l.argmax(dim=-1).cpu().tolist()
        st_pred = st_l.argmax(dim=-1).cpu().tolist()
        for i, w in enumerate(widgets):
            total_w += 1
            if act_pred[i] == w["act_id"]:
                act_ok += 1
            if st_pred[i] == w["state_id"]:
                st_ok += 1

        # Evaluate EVERY intent of EVERY widget against ALL sibling widgets on the SAME screen!
        for wi, w in enumerate(widgets):
            q_mat = w["q_intents"].to(device)  # [M, 128]
            sims = q_mat @ k_vecs.T  # [M, N]
            ranks = sims.argsort(dim=-1, descending=True)
            for mi in range(q_mat.shape[0]):
                total_q += 1
                r_list = ranks[mi].cpu().tolist()
                if r_list[0] == wi:
                    top1 += 1
                if wi in r_list[:3]:
                    top3 += 1
                pos_c = float(sims[mi, wi].item())
                mask_s = sims[mi].clone()
                mask_s[wi] = -9.0
                neg_c = float(mask_s.max().item())
                pos_cos_sum += pos_c
                neg_max_sum += neg_c

    return {
        "screens": len(screens),
        "widgets": total_w,
        "queries": total_q,
        "top1": round(top1 / max(1, total_q), 4),
        "top3": round(top3 / max(1, total_q), 4),
        "act_acc": round(act_ok / max(1, total_w), 4),
        "state_acc": round(st_ok / max(1, total_w), 4),
        "avg_pos_cos": round(pos_cos_sum / max(1, total_q), 4),
        "avg_hard_neg_cos": round(neg_max_sum / max(1, total_q), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/vision_som_v4")
    ap.add_argument("--hce1", default="checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1")
    ap.add_argument("--out-dir", default="checkpoints/hippo2_widget_hcw1_v4")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--val-presets", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    rows = [json.loads(l) for l in (data_dir / "distilled_widgets.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[DATA] loaded {len(rows)} distilled widgets from {data_dir}")

    # Load frozen HCE1 v7 and pre-encode ALL intents once (0-bit untouched!)
    hce1 = FrozenHCE1Encoder(Path(args.hce1), device=device)
    uniq_intents = sorted({intent for r in rows for intent in r["intents"]})
    print(f"[HCE1 v7] encoding {len(uniq_intents)} unique widget intents...")
    with torch.no_grad():
        raw_map = hce1.encode_queries(uniq_intents)
    intent_vecs = {k: v.detach().cpu() for k, v in raw_map.items()}

    # Group widgets by screen_id and preload letterboxed crops into RAM (~15 MB total!)
    by_screen = defaultdict(list)
    for r in rows:
        crop_path = data_dir / r["crop_image"]
        if not crop_path.is_file():
            continue
        pil = letterbox_crop(Image.open(crop_path), IN_W, IN_H)
        q_list = [intent_vecs[t] for t in r["intents"] if t in intent_vecs]
        if not q_list:
            continue
        by_screen[r["screen_id"]].append({
            "screen_id": r["screen_id"],
            "split": r["split"],
            "preset": r["preset"],
            "theme": r["theme"],
            "mark_id": r["mark_id"],
            "ocr_text": r["ocr_text"],
            "crop_image": r["crop_image"],
            "pil": pil,
            "intents": r["intents"],
            "q_intents": torch.stack(q_list, dim=0),  # [M, 128]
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
        f"[SPLIT] fit={len(fit_screens)} screens ({sum(len(s['widgets']) for s in fit_screens)} widgets) | "
        f"internal_val={len(val_screens)} screens ({sum(len(s['widgets']) for s in val_screens)} widgets, presets={sorted(val_preset_set)}) | "
        f"blind_unseen={len(blind_screens)} screens ({sum(len(s['widgets']) for s in blind_screens)} widgets — ZERO PEEKING!)"
    )

    model = WidgetVisionEncoder().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] HCW1 WidgetVisionEncoder params={n_params:,} (~{n_params*2/1024/1024:.2f} MB FP16) on {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_val_score = -1.0
    best_ep = 0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(fit_screens)))
        rng.shuffle(order)

        # Group 4 screens per optimizer step (so each batch has ~60 widgets: intra-screen hard negs + cross-screen global negs!)
        step_loss = 0.0
        n_steps = 0
        for bi in range(0, len(order), 4):
            batch_scrs = [fit_screens[i] for i in order[bi : bi + 4]]
            imgs = []
            q_vecs = []
            act_tgts = []
            st_tgts = []
            scr_spans = []
            cursor = 0
            for scr in batch_scrs:
                ws = scr["widgets"]
                for w in ws:
                    im_aug = augment_pil(w["pil"], rng)
                    imgs.append(img_to_tensor(im_aug))
                    # Sample 1 intent vector per epoch + mild unit-sphere noise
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

            k_vec, act_l, st_l = model(x_img)  # [B, 128]

            # 1. Global symmetric InfoNCE across batch (tau = 0.07)
            logits_global = (q_t @ k_vec.T) / 0.07
            labels_global = torch.arange(k_vec.shape[0], device=device)
            loss_global = 0.5 * (F.cross_entropy(logits_global, labels_global) + F.cross_entropy(logits_global.T, labels_global))

            # 2. Intra-screen HARD contrastive loss + explicit margin (must beat every sibling widget on same screen!)
            loss_screen = torch.tensor(0.0, device=device)
            for s0, s1 in scr_spans:
                if s1 - s0 < 2:
                    continue
                qs = q_t[s0:s1]
                ks = k_vec[s0:s1]
                sim_s = qs @ ks.T  # [N, N]
                lbl_s = torch.arange(s1 - s0, device=device)
                loss_screen = loss_screen + F.cross_entropy(sim_s / 0.06, lbl_s)
                # Direct positive alignment into HCE1 v7 sphere + hard sibling margin
                pos_diag = sim_s.diag()
                neg_mask = sim_s - torch.eye(s1 - s0, device=device) * 10.0
                hard_neg = neg_mask.max(dim=-1).values
                loss_screen = (
                    loss_screen
                    + F.relu(0.58 - pos_diag).pow(2).mean() * 3.0
                    + F.relu(0.40 - (pos_diag - hard_neg)).pow(2).mean() * 2.5
                    + F.relu(hard_neg - 0.12).pow(2).mean() * 1.5
                )
            loss_screen = loss_screen / max(1, len(scr_spans))

            # 3. Action & state classification
            loss_act = F.cross_entropy(act_l, y_act)
            loss_st = F.cross_entropy(st_l, y_st)

            loss = loss_global + 1.5 * loss_screen + 0.4 * loss_act + 0.3 * loss_st
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()

            step_loss += float(loss.item())
            n_steps += 1

        sched.step()

        if ep % 5 == 0 or ep == args.epochs:
            val_m = evaluate_screens(model, val_screens, device, invert_colors=False)
            val_inv = evaluate_screens(model, val_screens, device, invert_colors=True)
            # Clean internal_val selection ONLY (NEVER touches blind_unseen!)
            vscore = val_m["top1"] + 0.5 * val_inv["top1"] + 0.25 * val_m["act_acc"]
            mark = ""
            if vscore > best_val_score:
                best_val_score = vscore
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = " *"
            print(
                f"ep {ep:2d}/{args.epochs} | loss={step_loss/max(1,n_steps):.4f} | "
                f"VAL top1={val_m['top1']*100:5.1f}% top3={val_m['top3']*100:5.1f}% act={val_m['act_acc']*100:5.1f}% "
                f"(pos={val_m['avg_pos_cos']:+.2f}/neg={val_m['avg_hard_neg_cos']:+.2f}) | "
                f"VAL_INV top1={val_inv['top1']*100:5.1f}%{mark}"
            )

    # One-shot final blind evaluation (strictly zero peeking!)
    last_blind = evaluate_screens(model, blind_screens, device, invert_colors=False)
    last_blind_inv = evaluate_screens(model, blind_screens, device, invert_colors=True)

    model.load_state_dict(best_state)
    best_blind = evaluate_screens(model, blind_screens, device, invert_colors=False)
    best_blind_inv = evaluate_screens(model, blind_screens, device, invert_colors=True)

    # Export FP16 HCW1 binary and exact FP16-quantized reference parity JSON for Rust 0-bit verification!
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hcw1_path = out_dir / "hippo2_widget_hcw1_v4.hcw1"
    export_hcw1(model, hcw1_path)

    # Move back to device after CPU export, quantize FP16 in-place, and verify parity!
    model.to(device)
    quantize_model_fp16_inplace(model)
    fp16_blind = evaluate_screens(model, blind_screens, device, invert_colors=False)

    parity_cases = []
    model_cpu_p = model.eval().cpu()
    with torch.no_grad():
        for scr in blind_screens[:3]:
            w = scr["widgets"][0]
            im = w["pil"]
            raw_rgb = np.asarray(im, dtype=np.uint8)  # [64, 160, 3]
            t_in = img_to_tensor(im).unsqueeze(0)
            kv, al, sl = model_cpu_p(t_in)
            parity_cases.append({
                "label": f"{scr['screen_id']}_m{w['mark_id']}",
                "ocr_text": w["ocr_text"],
                "width": IN_W,
                "height": IN_H,
                "rgb_u8_b64": __import__("base64").b64encode(raw_rgb.tobytes()).decode("ascii"),
                "expected_vec_128d": [round(float(x), 7) for x in kv[0].cpu().tolist()],
                "expected_action_logits": [round(float(x), 7) for x in al[0].cpu().tolist()],
                "expected_state_logits": [round(float(x), 7) for x in sl[0].cpu().tolist()],
            })
    (out_dir / "ref_parity.json").write_text(json.dumps(parity_cases, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "best_epoch": best_ep,
        "hcw1_bytes": hcw1_path.stat().st_size,
        "params": n_params,
        "train_elapsed_s": round(time.perf_counter() - t0, 1),
        "best_blind_unseen": best_blind,
        "best_blind_unseen_inverted": best_blind_inv,
        "fp16_blind_unseen": fp16_blind,
        "last_epoch_blind_unseen": last_blind,
        "last_epoch_blind_unseen_inverted": last_blind_inv,
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== FINAL ZERO-PEEKING BLIND EVALUATION (UNSEEN SCREENS) ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
