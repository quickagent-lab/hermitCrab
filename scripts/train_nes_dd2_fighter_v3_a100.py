#!/usr/bin/env python3
"""Train Pure-CPU HermitCrab NES Double Dragon II Fighter (`HCOM-Game v3 Decoupled`).

Key Upgrades over v1:
1. Decoupled Orthogonal Action Heads:
   - `move_head (9)`: NOOP / Up / Dn / Lt / Rt / Up+Lt / Up+Rt / Dn+Lt / Dn+Rt
   - `atk_head  (4)`: NONE / A (attack right) / B (attack left) / A+B (jump / hurricane kick)
   - `pain_head (1)`: Pain-risk predictor (BLOCK_CONFLICT reflex when about to be hit)
2. Exact Double Dragon II Symmetry Mirroring:
   - Horizontal flip swaps BOTH `Left <-> Right` AND `A <-> B` (since DD2 uses directional attacks: A=right, B=left)!
3. Inverse-frequency class balance on `atk_head` + Hit-boost (3.2x) + Pain-taboo (0x imitation + anti-imitation penalty).
"""

from __future__ import annotations

import argparse
import json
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

# 9 movement masks (bits 4:Up=16, 5:Dn=32, 6:Lt=64, 7:Rt=128)
MOVE_MASKS = [0, 16, 32, 64, 128, 16 | 64, 16 | 128, 32 | 64, 32 | 128]
MOVE_NAMES = ["IDLE", "Up", "Dn", "Lt", "Rt", "Up+Lt", "Up+Rt", "Dn+Lt", "Dn+Rt"]
MOVE_TO_IDX = {m: i for i, m in enumerate(MOVE_MASKS)}

# 4 combat masks (bits 0:A=1, 1:B=2)
ATK_MASKS = [0, 1, 2, 3]
ATK_NAMES = ["NONE", "A(RtAtk)", "B(LtAtk)", "A+B(Jump)"]


def split_mask(m: int) -> tuple[int, int]:
    mv = m & 0xF0
    # Resolve opposing dirs safely
    if (mv & 16) and (mv & 32):
        mv &= ~(16 | 32)
    if (mv & 64) and (mv & 128):
        mv &= ~(64 | 128)
    atk = m & 0x03
    return MOVE_TO_IDX.get(mv, 0), atk


def mirror_dd2_mask(m: int) -> int:
    """Exact Double Dragon II horizontal mirror: swap Left<->Right AND A<->B!"""
    lt, rt = (m >> 6) & 1, (m >> 7) & 1
    a, b = m & 1, (m >> 1) & 1
    m2 = m & ~(1 | 2 | 64 | 128)
    if lt: m2 |= 128
    if rt: m2 |= 64
    if a:  m2 |= 2
    if b:  m2 |= 1
    return m2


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
    p1_masks = buf_raw[:, 8].tolist()
    if ram_len > 0x0421:
        r0 = 16 + frame_bytes
        p1_hp = buf_raw[:, r0 + 0x041E].tolist()
        e1_hp = buf_raw[:, r0 + 0x0420].tolist()
        e2_hp = buf_raw[:, r0 + 0x0421].tolist()
    else:
        p1_hp = [100] * n_frames; e1_hp = [0] * n_frames; e2_hp = [0] * n_frames
    return frames, p1_masks, p1_hp, e1_hp, e2_hp, dict(w=w, h=h, ch=ch, rom=rom_name, n=n_frames)


class HermitCrabNesFighter(nn.Module):
    """Decoupled Move(9) + Attack(4) + Pain(1) Pure-CPU HermitCrab Fighter (~530 KB FP16)."""

    def __init__(self, dropout: float = 0.04):
        super().__init__()
        self.conv1 = nn.Conv2d(15, 48, kernel_size=3, stride=2, padding=1)  # 30x32
        self.gn1 = nn.GroupNorm(6, 48)
        self.conv2 = nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1)  # 15x16
        self.gn2 = nn.GroupNorm(8, 96)
        self.conv3 = nn.Conv2d(96, 64, kernel_size=3, stride=2, padding=1)  # 8x8
        self.gn3 = nn.GroupNorm(8, 64)
        self.zone_pos = nn.Parameter(torch.randn(1, 8, D64) * 0.08)
        self.goal_proj = nn.Linear(D64 * 2, D64, bias=True)  # avg + max global pool -> 64D
        # HermitCrab Core: 8x8 Non-Commutative Operator + Ephemeral 64x64 Dynamic Matrix Gate Clamped Relay
        self.op_layer0 = OperatorMatrixLayer8x8(d_model=D64, num_heads=4, dropout=dropout)
        self.clamped_relay = EphemeralClampedRelay64x64(
            d_model=D64, rel_decay=0.92, dropout=dropout, dynamic_gate=True, gate_rank=8
        )
        self.op_layer1 = OperatorMatrixLayer8x8(d_model=D64, num_heads=4, dropout=dropout)
        # Orthogonal decoupled heads
        self.move_head = nn.Linear(D64, len(MOVE_MASKS), bias=True)
        self.atk_head = nn.Linear(D64, len(ATK_MASKS), bias=True)
        self.pain_head = nn.Linear(D64, 1, bias=True)

    def forward(self, x_img: torch.Tensor):
        h = 0.5 * F.relu(self.gn1(self.conv1(x_img))).square()
        h = 0.5 * F.relu(self.gn2(self.conv2(h))).square()
        h = 0.5 * F.relu(self.gn3(self.conv3(h))).square()  # [B, 64, 8, 8]
        zones = F.avg_pool2d(h, kernel_size=(4, 2), stride=(4, 2))  # [B, 64, 2, 4]
        slots = zones.flatten(2).transpose(1, 2) + self.zone_pos    # [B, 8, 64]
        g_avg = h.mean(dim=(2, 3))
        g_max = h.amax(dim=(2, 3))
        goal = soft_cap_vec64(self.goal_proj(torch.cat([g_avg, g_max], dim=-1)))

        B = x_img.size(0)
        seq = torch.cat([goal.unsqueeze(1), slots], dim=1)  # [B, 9, 64]
        x_init = seq
        valid = torch.ones((B, 9), dtype=torch.bool, device=x_img.device)
        seq = self.op_layer0(seq, x_init, valid)[0]
        seq = self.clamped_relay(seq, valid)
        seq = self.op_layer1(seq, x_init, valid)[0]

        x_out = seq[:, 0, :]
        return self.move_head(x_out), self.atk_head(x_out), self.pain_head(x_out).squeeze(-1)


def build_samples_multi(traces_parsed):
    all_frames, all_masks, all_pain, all_hit = [], [], [], []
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
                for k in range(max(0, i - 16), i + 1):
                    hit_flags[k] = 1.0

        # Also dilate attack labels by +/- 1 frame (human tap lasts 2-4 frames; +1 pre-frame teaches earlier punch trigger!)
        masks_clean = list(p1_masks)
        keep = [True] * n
        noop_run = 0
        for i in range(n):
            m = masks_clean[i]
            if m & (4 | 8):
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

        play_ts = [i for i in range(n) if (masks_clean[i] & ~12) != 0 and keep[i]]
        start_t = max(6, (play_ts[0] - 6) if play_ts else 6)
        end_t = min(n, (play_ts[-1] + 24) if play_ts else n)

        all_frames.append(frames_u8.float() / 255.0)
        all_masks.extend(masks_clean)
        all_pain.extend(pain_flags)
        all_hit.extend(hit_flags)

        valid_ts = [t for t in range(start_t, end_t) if keep[t] and frames_u8[t].float().std().item() > 8.0]
        for t in valid_ts:
            blk = (t - start_t) // 24
            pos_in_blk = (t - start_t) % 24
            if blk % 8 == 5:
                va_idx.append(base_off + t)
            else:
                if (blk % 8 == 4 and pos_in_blk >= 20) or (blk % 8 == 6 and pos_in_blk < 4):
                    continue
                tr_idx.append(base_off + t)
        base_off += n

    frames_f32 = torch.cat(all_frames, dim=0)
    return frames_f32, all_masks, all_pain, all_hit, tr_idx, va_idx, pain_events, hit_events


class GpuFighterProvider:
    def __init__(self, frames_f32, p1_masks, pain_flags, hit_flags, device):
        self.device = device
        self.frames = frames_f32.to(device, non_blocking=True)
        n = len(p1_masks)
        mv_o, atk_o, mv_f, atk_f = [], [], [], []
        w = torch.empty(n, dtype=torch.float32, device=device)
        for i, m in enumerate(p1_masks):
            mo, ao = split_mask(m)
            mf, af = split_mask(mirror_dd2_mask(m))
            mv_o.append(mo); atk_o.append(ao)
            mv_f.append(mf); atk_f.append(af)
            if pain_flags[i] > 0.5:
                w[i] = 0.0
            elif hit_flags[i] > 0.5:
                w[i] = 3.0
            else:
                w[i] = 1.0
        self.mv_o = torch.tensor(mv_o, dtype=torch.long, device=device)
        self.atk_o = torch.tensor(atk_o, dtype=torch.long, device=device)
        self.mv_f = torch.tensor(mv_f, dtype=torch.long, device=device)
        self.atk_f = torch.tensor(atk_f, dtype=torch.long, device=device)
        self.pain = torch.tensor(pain_flags, dtype=torch.float32, device=device)
        self.weights = w

    def get(self, idxs, augment: bool):
        t = torch.tensor(idxs, dtype=torch.long, device=self.device)
        B = t.numel()
        f0, f1, f2, f3 = self.frames[t - 6], self.frames[t - 4], self.frames[t - 2], self.frames[t]
        diff = (f3 - f1) * 2.0
        x = torch.cat([f0, f1, f2, f3, diff], dim=1)
        if augment:
            flip = (torch.rand(B, device=self.device) < 0.5)
            x = torch.where(flip.view(B, 1, 1, 1), torch.flip(x, dims=[3]), x)
            gain = 0.92 + 0.16 * torch.rand(B, 1, 1, 1, device=self.device)
            x = (x * gain).clamp(-1.0, 1.0)
            y_mv = torch.where(flip, self.mv_f[t], self.mv_o[t])
            y_atk = torch.where(flip, self.atk_f[t], self.atk_o[t])
        else:
            y_mv = self.mv_o[t]
            y_atk = self.atk_o[t]
        return x, y_mv, y_atk, self.pain[t], self.weights[t]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=Path, nargs="+", default=[Path("data/nes_traces/double_dragon_01.qarec"), Path("data/nes_traces/double_dragon_full_02.qarec")])
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/nes_dd2_hermitcrab"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    parsed = [parse_qarec(p) for p in args.traces if p.is_file()]
    meta = parsed[-1][5]
    frames_f32, p1_masks, pain_flags, hit_flags, tr_idx, va_idx, pain_ev, hit_ev = build_samples_multi(parsed)
    prov = GpuFighterProvider(frames_f32, p1_masks, pain_flags, hit_flags, device)

    # Count attack class balance on train set
    atk_tr = prov.atk_o[torch.tensor(tr_idx, device=device)]
    atk_cnts = [(atk_tr == c).sum().item() for c in range(4)]
    print(f"[dd2-fighter] merged={len(parsed)} | combat train={len(tr_idx)} val={len(va_idx)} | pain={pain_ev} hits={hit_ev} | atk_counts(NONE/A/B/AB)={atk_cnts}", flush=True)

    model = HermitCrabNesFighter(dropout=0.04).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[dd2-fighter] HermitCrabNesFighter params={n_params:,} (~{n_params*2/1024:.1f} KB FP16) | device={device}", flush=True)

    # Balanced class weights so rare punch/kick/jump-kick frames are NEVER drowned out by walking!
    mv_cls_w = torch.tensor([0.55, 1.35, 1.80, 1.00, 1.00, 1.50, 1.50, 1.80, 1.80], device=device)
    atk_cls_w = torch.tensor([0.35, 2.40, 2.40, 2.80], device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    best_score = -1.0
    best_state = None
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_idx)).tolist()
        tr_loss_sum, steps = 0.0, 0
        for s in range(0, len(perm), args.batch_size):
            batch_ids = [tr_idx[j] for j in perm[s:s+args.batch_size]]
            x_img, y_mv, y_atk, y_pain, w = prov.get(batch_ids, augment=True)
            mv_log, atk_log, pain_log = model(x_img)

            ce_mv = F.cross_entropy(mv_log, y_mv, weight=mv_cls_w, reduction="none", label_smoothing=0.02)
            ce_atk = F.cross_entropy(atk_log, y_atk, weight=atk_cls_w, reduction="none", label_smoothing=0.02)
            loss_mv = (ce_mv * w).sum() / (w.sum() + 1e-6)
            loss_atk = (ce_atk * w).sum() / (w.sum() + 1e-6)

            # Anti-imitation pain taboo on the movement/attack right before getting hit
            pm = (y_pain > 0.5)
            if pm.any():
                p_bad_mv = F.softmax(mv_log[pm], dim=-1).gather(1, y_mv[pm].unsqueeze(1)).squeeze(1)
                loss_taboo = (-torch.log((1.0 - p_bad_mv).clamp(min=1e-4))).mean()
            else:
                loss_taboo = mv_log.new_tensor(0.0)

            loss_pain = F.binary_cross_entropy_with_logits(pain_log, y_pain, pos_weight=torch.tensor([6.0], device=device))
            loss = loss_mv + 1.35 * loss_atk + 0.30 * loss_taboo + 0.35 * loss_pain
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            steps += 1
        sched.step()

        if ep in (1, 10, 20, 35, 50, 65, args.epochs):
            model.eval()
            with torch.no_grad():
                xv, ymv, yatk, ypv, _ = prov.get(va_idx, augment=False)
                ml, al, pl = model(xv)
                pmv = ml.argmax(dim=-1)
                patk = al.argmax(dim=-1)
                mv_acc = float((pmv == ymv).float().mean().item())
                atk_all = float((patk == yatk).float().mean().item())
                atk_pos = (yatk > 0)
                atk_rec = float((patk[atk_pos] == yatk[atk_pos]).float().mean().item()) if atk_pos.any() else 0.0
                atk_any_rec = float((patk[atk_pos] > 0).float().mean().item()) if atk_pos.any() else 0.0
                cr = model.clamped_relay
                score = 0.45 * mv_acc + 0.35 * atk_rec + 0.20 * atk_all
                if score > best_score:
                    best_score = score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"ep {ep:2d}/{args.epochs} ({time.time()-t0:5.1f}s) | loss={tr_loss_sum/max(1,steps):.4f} "
                    f"| mv_acc={mv_acc*100:.1f}% | atk_all={atk_all*100:.1f}% atk_exact={atk_rec*100:.1f}% atk_fire={atk_any_rec*100:.1f}% "
                    f"| clamp(z1={cr.last_z1_sparsity*100:.1f}%,z2={cr.last_z2_sparsity*100:.1f}%,t2={cr.last_t2_mean:.4f})",
                    flush=True,
                )

    if best_state is not None:
        model.load_state_dict(best_state)
    cpu_sd = {k: (v.detach().cpu().half() if v.ndim >= 2 else v.detach().cpu().float()) for k, v in model.state_dict().items()}
    ckpt_path = args.out_dir / "dd2_fighter_v3.pt"
    torch.save({
        "state_dict": cpu_sd,
        "move_masks": MOVE_MASKS,
        "atk_masks": ATK_MASKS,
        "meta": meta,
        "best_score": best_score,
    }, ckpt_path)
    print(f"[DONE] saved {ckpt_path} ({ckpt_path.stat().st_size/1024:.1f} KB) | best_score={best_score*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
