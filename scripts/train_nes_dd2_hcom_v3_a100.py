#!/usr/bin/env python3
"""Train a Pure-CPU HermitCrab NES Double Dragon II Cerebellum (`HCOM-Game v3`).

Architecture (100% HermitCrab lineage, zero Softmax, zero exp()):
- Input: 4-frame RGB stack (t-6, t-4, t-2, t) [12ch] + temporal motion diff (frame[t]-frame[t-4]) [3ch]
         at native 64x60 recorded resolution (NO WRAM cheat at inference time!).
- Visual Organ: 3-stage stride-2 stroke-preserving ConvStem (15->32->64->64) -> 8 spatial zone slots (2x4 grid, 64D each)
                + Goal/Context vector X_0 (global scene + previous action memory).
- Brain Core: HCOM1 v3 8x8 Non-Commutative Operator Layer + Ephemeral 64x64 Bilateral Clamped Relay
              with Low-Rank (rank=8) Dynamic Asymmetric Matrix Gate Surface T_k(X_0) -> 8x8 Crystallization -> Drop!
- Pain-Gated Imitation Learning (WRAM is ONLY used as training teacher, never as model input):
  * Enemy HP drop (0x0420) within next 20 frames -> 3.0x positive reward weight ("learn your combos!")
  * P1 HP drop (0x041E) within next 30 frames    -> 0.0x imitation weight + anti-imitation penalty + pain_head=1.0 ("don't copy getting hit!")
  * Horizontal mirror augmentation (flip X + swap Left<->Right) so the cerebellum generalizes both directions!

Exports a compact self-contained JSON/FP16 binary + pure-CPU numpy/torch-free or lightweight weight bundle for live NES play!
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_hcom1_8x8_a100 import D64, OperatorMatrixLayer8x8
from hcom1_clamped_v2 import EphemeralClampedRelay64x64, soft_cap_vec64

# NES button bit positions (same as qa-plugin-nes NesButton):
# 0:A, 1:B, 2:Select, 3:Start, 4:Up, 5:Down, 6:Left, 7:Right
BTN_NAMES = ["A", "B", "Sel", "St", "Up", "Dn", "Lt", "Rt"]

# Canonical discrete action palette for Double Dragon II (covers all recorded combos + mirrored Left combos)
ACTION_PALETTE = [
    0,              # 0: NOOP
    128,            # 1: Rt
    64,             # 2: Lt
    16,             # 3: Up
    32,             # 4: Dn
    1,              # 5: A (punch/kick)
    2,              # 6: B (kick/back-attack)
    3,              # 7: A+B (jump)
    144,            # 8: Up+Rt
    80,             # 9: Up+Lt
    160,            # 10: Dn+Rt
    96,             # 11: Dn+Lt
    129,            # 12: A+Rt
    65,             # 13: A+Lt
    130,            # 14: B+Rt
    66,             # 15: B+Lt
    131,            # 16: A+B+Rt (jump kick right)
    67,             # 17: A+B+Lt (jump kick left)
    147,            # 18: A+B+Up+Rt
    83,             # 19: A+B+Up+Lt
]
MASK_TO_ACTION = {m: i for i, m in enumerate(ACTION_PALETTE)}


def swap_lr_mask(m: int) -> int:
    lt = (m >> 6) & 1
    rt = (m >> 7) & 1
    m2 = m & ~(64 | 128)
    if lt:
        m2 |= 128
    if rt:
        m2 |= 64
    return m2


def map_mask_to_action_idx(m: int) -> int:
    m = m & 0xFF
    if m in MASK_TO_ACTION:
        return MASK_TO_ACTION[m]
    # Fallback: pick closest action by Hamming similarity on bits [A,B,Up,Dn,Lt,Rt]
    best_i, best_s = 0, -1
    for i, pm in enumerate(ACTION_PALETTE):
        x = (m ^ pm) & 0xF3
        score = 8 - bin(x).count("1")
        if score > best_s:
            best_s, best_i = score, i
    return best_i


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

    buf_raw = torch.frombuffer(bytearray(data[off : off + n_frames * rec_size]), dtype=torch.uint8).view(n_frames, rec_size)
    pix_all = buf_raw[:, 16 : 16 + frame_bytes].view(n_frames, h, w, ch)
    if ch >= 3:
        frames = pix_all[:, :, :, :3].permute(0, 3, 1, 2).contiguous()
    else:
        frames = pix_all[:, :, :, 0].unsqueeze(1).expand(n_frames, 3, h, w).contiguous()
    # Extract p1_mask (bytes 8..10 little-endian u16) & WRAM HP bytes vectorized!
    p1_masks = buf_raw[:, 8].tolist()
    if ram_len > 0x0421:
        r0 = 16 + frame_bytes
        p1_hp = buf_raw[:, r0 + 0x041E].tolist()
        e1_hp = buf_raw[:, r0 + 0x0420].tolist()
        e2_hp = buf_raw[:, r0 + 0x0421].tolist()
    else:
        p1_hp = [100] * n_frames; e1_hp = [0] * n_frames; e2_hp = [0] * n_frames
    return frames, p1_masks, p1_hp, e1_hp, e2_hp, dict(w=w, h=h, ch=ch, rom=rom_name, n=n_frames)


class HermitCrabNesCerebellum(nn.Module):
    """Pure-CPU HermitCrab NES Cerebellum (~750 KB FP16):
    3-stage Conv Visual Organ -> 8 Spatial Slots -> 8x8 Operator + Ephemeral 64x64 Dynamic-Gate Clamped Relay -> Action + Pain Heads.
    """

    def __init__(self, n_actions: int = len(ACTION_PALETTE), dropout: float = 0.08):
        super().__init__()
        self.n_actions = n_actions
        # Visual Organ: 15 channels (4 RGB frames + motion diff) @ 60x64 -> 8x8 spatial map (GroupNorm stabilizes ReLU^2!)
        self.conv1 = nn.Conv2d(15, 48, kernel_size=3, stride=2, padding=1)   # 30x32
        self.gn1 = nn.GroupNorm(6, 48)
        self.conv2 = nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1)   # 15x16
        self.gn2 = nn.GroupNorm(8, 96)
        self.conv3 = nn.Conv2d(96, 64, kernel_size=3, stride=2, padding=1)   # 8x8
        self.gn3 = nn.GroupNorm(8, 64)
        # Spatial zone positional bias for the 8 zones (2 rows x 4 cols)
        self.zone_pos = nn.Parameter(torch.randn(1, 8, D64) * 0.08)
        # Context / Goal projection (global pooled 64D + previous action one-hot 20D -> 64D)
        self.goal_proj = nn.Linear(D64 + n_actions, D64, bias=True)
        # HermitCrab Brain: 2x 8x8 Non-Commutative Operator Layers + Mid-Core Ephemeral 64x64 Dynamic-Gate Clamped Relay!
        self.op_layer0 = OperatorMatrixLayer8x8(d_model=D64, num_heads=4, dropout=dropout)
        self.clamped_relay = EphemeralClampedRelay64x64(
            d_model=D64, rel_decay=0.92, dropout=dropout, dynamic_gate=True, gate_rank=8
        )
        self.op_layer1 = OperatorMatrixLayer8x8(d_model=D64, num_heads=4, dropout=dropout)
        # Action + Pain-Risk Heads (reads final goal state + crystallized 8x8 state)
        self.action_head = nn.Linear(D64, n_actions, bias=True)
        self.bit_head = nn.Linear(D64, 8, bias=True)
        self.pain_head = nn.Linear(D64, 1, bias=True)

    def forward(self, x_img: torch.Tensor, prev_act_oh: torch.Tensor):
        # x_img: [B, 15, 60, 64], prev_act_oh: [B, n_actions]
        h = 0.5 * F.relu(self.gn1(self.conv1(x_img))).square()
        h = 0.5 * F.relu(self.gn2(self.conv2(h))).square()
        h = 0.5 * F.relu(self.gn3(self.conv3(h))).square()  # [B, 64, 8, 8]
        # Pool 8x8 into 2x4 = 8 spatial zone slots (exact fixed average over 4x2 cells per zone)
        zones = F.avg_pool2d(h, kernel_size=(4, 2), stride=(4, 2))  # [B, 64, 2, 4]
        slots = zones.flatten(2).transpose(1, 2) + self.zone_pos    # [B, 8, 64]
        g_feat = h.mean(dim=(2, 3))                                 # [B, 64]
        goal = soft_cap_vec64(self.goal_proj(torch.cat([g_feat, prev_act_oh], dim=-1)))  # [B, 64]

        B = x_img.size(0)
        seq = torch.cat([goal.unsqueeze(1), slots], dim=1)          # [B, 9, 64]
        x_init = seq
        valid = torch.ones((B, 9), dtype=torch.bool, device=x_img.device)

        seq = self.op_layer0(seq, x_init, valid)[0]
        seq = self.clamped_relay(seq, valid)
        seq = self.op_layer1(seq, x_init, valid)[0]

        x_out = seq[:, 0, :]                                        # [B, 64]
        act_logits = self.action_head(x_out)
        bit_logits = self.bit_head(x_out)
        pain_logit = self.pain_head(x_out).squeeze(-1)
        return act_logits, bit_logits, pain_logit


def build_samples_multi(traces_parsed):
    """Merge multiple recordings cleanly without bleeding temporal windows across file boundaries,
    skipping title screens, black transitions, and long idle cutscenes (>75 NOOP frames)."""
    all_frames = []
    all_masks = []
    all_pain = []
    all_hit = []
    tr_idx, va_idx = [], []
    pain_events, hit_events = 0, 0
    base_off = 0

    for frames_u8, p1_masks, p1_hp, e1_hp, e2_hp, meta in traces_parsed:
        n = len(p1_masks)
        pain_flags = [0.0] * n
        hit_flags = [0.0] * n
        for i in range(n - 1):
            if p1_hp[i + 1] < p1_hp[i] and 0 < (p1_hp[i] - p1_hp[i + 1]) <= 32:
                pain_events += 1
                for k in range(max(0, i - 30), i + 1):
                    pain_flags[k] = 1.0
            if (e1_hp[i + 1] < e1_hp[i] and e1_hp[i] > 0) or (e2_hp[i + 1] < e2_hp[i] and e2_hp[i] > 0):
                hit_events += 1
                for k in range(max(0, i - 18), i + 1):
                    hit_flags[k] = 1.0

        # Mark long idle/cutscene NOOP runs (>75 frames) and Start/Select menu presses as excluded
        keep = [True] * n
        noop_run = 0
        for i in range(n):
            m = p1_masks[i]
            if m & (4 | 8):  # Select or Start (menu/title)
                keep[i] = False
                for k in range(max(0, i - 20), min(n, i + 45)):
                    keep[k] = False
            if m == 0:
                noop_run += 1
            else:
                if noop_run > 75:
                    for k in range(i - noop_run, i - 10):
                        keep[k] = False
                noop_run = 0
        if noop_run > 75:
            for k in range(n - noop_run, n):
                keep[k] = False

        # Find first real gameplay press (non-Start/Select)
        play_ts = [i for i in range(n) if (p1_masks[i] & ~12) != 0 and keep[i]]
        start_t = max(6, (play_ts[0] - 6) if play_ts else 6)
        end_t = min(n, (play_ts[-1] + 24) if play_ts else n)

        all_frames.append(frames_u8.float() / 255.0)
        all_masks.extend(p1_masks)
        all_pain.extend(pain_flags)
        all_hit.extend(hit_flags)

        # Every 8th 24-frame combat chunk -> chronological val (12.5%), with 6-frame guard margin
        valid_ts = [t for t in range(start_t, end_t) if keep[t] and frames_u8[t].float().std().item() > 8.0]
        for t in valid_ts:
            blk = (t - start_t) // 24
            pos_in_blk = (t - start_t) % 24
            if blk % 8 == 5:
                va_idx.append(base_off + t)
            else:
                # 4-frame guard next to val chunk boundaries
                if (blk % 8 == 4 and pos_in_blk >= 20) or (blk % 8 == 6 and pos_in_blk < 4):
                    continue
                tr_idx.append(base_off + t)
        base_off += n

    frames_f32 = torch.cat(all_frames, dim=0)
    return frames_f32, all_masks, all_pain, all_hit, tr_idx, va_idx, pain_events, hit_events


class GpuBatchProvider:
    """Pre-stages all frames & labels on GPU VRAM (~550 MB) for 25x faster vectorized batching."""
    def __init__(self, frames_f32, p1_masks, pain_flags, hit_flags, device):
        self.device = device
        self.frames = frames_f32.to(device, non_blocking=True)  # [N, 3, 60, 64]
        n = len(p1_masks)
        act_orig = torch.tensor([map_mask_to_action_idx(m) for m in p1_masks], dtype=torch.long, device=device)
        act_flip = torch.tensor([map_mask_to_action_idx(swap_lr_mask(m)) for m in p1_masks], dtype=torch.long, device=device)
        bits_orig = torch.zeros((n, 8), dtype=torch.float32, device=device)
        bits_flip = torch.zeros((n, 8), dtype=torch.float32, device=device)
        w = torch.empty(n, dtype=torch.float32, device=device)
        for i, m in enumerate(p1_masks):
            mf = swap_lr_mask(m)
            for b in range(8):
                if m & (1 << b): bits_orig[i, b] = 1.0
                if mf & (1 << b): bits_flip[i, b] = 1.0
            if pain_flags[i] > 0.5:
                w[i] = 0.0
            elif hit_flags[i] > 0.5:
                w[i] = 3.2
            elif (m & 3) != 0:
                w[i] = 2.8
            elif m != 0:
                w[i] = 1.6
            else:
                w[i] = 0.65
        self.act_orig, self.act_flip = act_orig, act_flip
        self.bits_orig, self.bits_flip = bits_orig, bits_flip
        self.pain = torch.tensor(pain_flags, dtype=torch.float32, device=device)
        self.weights = w

    def get(self, idxs, augment: bool):
        t = torch.tensor(idxs, dtype=torch.long, device=self.device)
        B = t.numel()
        f0 = self.frames[t - 6]
        f1 = self.frames[t - 4]
        f2 = self.frames[t - 2]
        f3 = self.frames[t]
        diff = (f3 - f1) * 2.0
        x = torch.cat([f0, f1, f2, f3, diff], dim=1)  # [B, 15, 60, 64]
        prev_oh = torch.zeros((B, len(ACTION_PALETTE)), dtype=torch.float32, device=self.device)

        if augment:
            flip = (torch.rand(B, device=self.device) < 0.5)
            x = torch.where(flip.view(B, 1, 1, 1), torch.flip(x, dims=[3]), x)
            gain = (0.92 + 0.16 * torch.rand(B, 1, 1, 1, device=self.device))
            x = (x * gain).clamp(-1.0, 1.0)
            y_act = torch.where(flip, self.act_flip[t], self.act_orig[t])
            y_bit = torch.where(flip.unsqueeze(1), self.bits_flip[t], self.bits_orig[t])
        else:
            y_act = self.act_orig[t]
            y_bit = self.bits_orig[t]
        return x, prev_oh, y_act, y_bit, self.pain[t], self.weights[t]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=Path, nargs="+", default=[Path("data/nes_traces/double_dragon_01.qarec"), Path("data/nes_traces/double_dragon_full_02.qarec")])
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/nes_dd2_hermitcrab"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    parsed = [parse_qarec(p) for p in args.traces if p.is_file()]
    assert parsed, f"no trace files found in {args.traces}"
    meta = parsed[-1][5]
    frames_f32, p1_masks, pain_flags, hit_flags, tr_idx, va_idx, pain_ev, hit_ev = build_samples_multi(parsed)
    print(f"[nes-dd2] merged {len(parsed)} traces ({meta['rom']}) | total_frames={len(p1_masks)} | combat train={len(tr_idx)} val={len(va_idx)} | pain_events={pain_ev} ({int(sum(pain_flags))}f) | hit_events={hit_ev} ({int(sum(hit_flags))}f)", flush=True)

    model = HermitCrabNesCerebellum(n_actions=len(ACTION_PALETTE), dropout=0.03).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[nes-dd2] HermitCrabNesCerebellum params={n_params:,} (~{n_params*2/1024:.1f} KB FP16) | device={device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    prov = GpuBatchProvider(frames_f32, p1_masks, pain_flags, hit_flags, device)
    best_score = -1.0
    best_state = None
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_idx)).tolist()
        tr_loss_sum, steps = 0.0, 0
        for s in range(0, len(perm), args.batch_size):
            batch_ids = [tr_idx[j] for j in perm[s:s+args.batch_size]]
            x_img, prev_oh, y_act, y_bit, y_pain, w = prov.get(batch_ids, augment=True)
            act_logits, bit_logits, pain_logit = model(x_img, prev_oh)

            # 1. Weighted action imitation loss (pain frames have w=0 -> never imitate getting hit!)
            ce_vec = F.cross_entropy(act_logits, y_act, reduction="none", label_smoothing=0.03)
            loss_act = (ce_vec * w).sum() / (w.sum() + 1e-6)

            # 2. Anti-imitation pain taboo penalty (BLOCK_CONFLICT on the button pressed right before getting hit!)
            pain_mask = (y_pain > 0.5)
            if pain_mask.any():
                probs_pain = F.softmax(act_logits[pain_mask], dim=-1)
                p_bad = probs_pain.gather(1, y_act[pain_mask].unsqueeze(1)).squeeze(1)
                loss_taboo = (-torch.log((1.0 - p_bad).clamp(min=1e-4))).mean()
            else:
                loss_taboo = act_logits.new_tensor(0.0)

            # 3. Auxiliary bit-level button loss (weighted, non-pain only)
            bce_bit = F.binary_cross_entropy_with_logits(bit_logits, y_bit, reduction="none").mean(dim=-1)
            loss_bit = (bce_bit * w).sum() / (w.sum() + 1e-6)

            # 4. Pain predictor head
            pos_w = torch.tensor([6.0], device=device)
            loss_pain = F.binary_cross_entropy_with_logits(pain_logit, y_pain, pos_weight=pos_w)

            loss = loss_act + 0.4 * loss_bit + 0.35 * loss_taboo + 0.3 * loss_pain
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            steps += 1
        sched.step()

        if ep in (1, 10, 20, 35, 50, 65, 80, args.epochs):
            model.eval()
            with torch.no_grad():
                xv, pv, yv, bv, pyv, _ = prov.get(va_idx, augment=False)
                al, bl, pl = model(xv, pv)
                pred_a = al.argmax(dim=-1)
                acc_all = float((pred_a == yv).float().mean().item())
                act_m = (yv != 0)
                acc_active = float((pred_a[act_m] == yv[act_m]).float().mean().item()) if act_m.any() else 0.0
                # Check subset training accuracy
                xt, pt, yt, _, _, _ = prov.get(tr_idx[::6], augment=False)
                alt, _, _ = model(xt, pt)
                tr_acc = float((alt.argmax(dim=-1) == yt).float().mean().item())
                cr = model.clamped_relay
                score = 0.55 * acc_active + 0.45 * acc_all
                if score > best_score:
                    best_score = score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"ep {ep:2d}/{args.epochs} ({time.time()-t0:4.1f}s) | loss={tr_loss_sum/max(1,steps):.4f} "
                    f"| tr_acc={tr_acc*100:.1f}% | val_all={acc_all*100:.1f}% val_act={acc_active*100:.1f}% "
                    f"| clamp(z1={cr.last_z1_sparsity*100:.1f}%,z2={cr.last_z2_sparsity*100:.1f}%,t2={cr.last_t2_mean:.4f})",
                    flush=True,
                )

    if best_state is not None:
        model.load_state_dict(best_state)
    # Export compact FP16 checkpoint AND pure-Rust zero-dep binary (`HNES0001`, ~650 KB!)
    cpu_sd = {k: (v.detach().cpu().half() if v.ndim >= 2 else v.detach().cpu().float()) for k, v in model.state_dict().items()}
    ckpt_path = args.out_dir / "dd2_hcom_v3.pt"
    torch.save({
        "state_dict": cpu_sd,
        "action_palette": ACTION_PALETTE,
        "meta": meta,
        "best_score": best_score,
    }, ckpt_path)

    # Also export flat raw FP16 binary + JSON manifest so pure Rust can load & run <1ms/frame!
    # Merge low-rank gate U@V cleanly into 64x64 A_k, B_k for ultra-simple inference
    bin_path = args.out_dir / "dd2_hcom_v3.hnes"
    manifest = {"magic": "HNES0001", "action_palette": ACTION_PALETTE, "tensors": []}
    model_cpu = model.to("cpu").eval()
    raw_chunks = []
    byte_off = 0
    with torch.no_grad():
        ga1, gb1, ga2, gb2 = model_cpu.clamped_relay.gate_matrices()
        extra_merged = {
            "clamped_relay.gate_a1": ga1,
            "clamped_relay.gate_b1": gb1,
            "clamped_relay.gate_a2": ga2,
            "clamped_relay.gate_b2": gb2,
        }
        for name, p in model_cpu.named_parameters():
            if "_u" in name or "_v" in name:
                continue
            t = p.detach().cpu().contiguous()
            if name in ("clamped_relay.tau1", "clamped_relay.tau2", "clamped_relay.gate_base1", "clamped_relay.gate_base2"):
                arr = t.float().numpy().tobytes() if False else struct.pack(f"<{t.numel()}f", *t.float().flatten().tolist())
                dtype = "f32"
            else:
                vals = t.half().view(torch.int16).flatten().tolist()
                arr = struct.pack(f"<{len(vals)}h", *vals)
                dtype = "f16" 
            manifest["tensors"].append({"name": name, "shape": list(t.shape), "dtype": dtype, "offset": byte_off, "bytes": len(arr)})
            raw_chunks.append(arr)
            byte_off += len(arr)
        for name, t in extra_merged.items():
            t = t.detach().cpu().contiguous()
            vals = t.half().view(torch.int16).flatten().tolist()
            arr = struct.pack(f"<{len(vals)}h", *vals)
            manifest["tensors"].append({"name": name, "shape": list(t.shape), "dtype": "f16", "offset": byte_off, "bytes": len(arr)})
            raw_chunks.append(arr)
            byte_off += len(arr)
    hdr_bytes = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
    with bin_path.open("wb") as f:
        f.write(b"HNES0001")
        f.write(struct.pack("<I", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in raw_chunks:
            f.write(c)

    sz_kb = bin_path.stat().st_size / 1024.0
    print(f"[DONE] saved {bin_path} ({sz_kb:.1f} KB FP16) & {ckpt_path} | best_score={best_score*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
