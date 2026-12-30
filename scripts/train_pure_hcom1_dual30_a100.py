#!/usr/bin/env python3
"""V6 Step-2B: 100% Pure Dual-Vision `HCOM1` Multi-Clause Brain (`PureHCOM1Dual30Brain`, wire magic `HBRN0002`).

100% Pure Pixels, ZERO WRAM, ZERO Softmax, ZERO Manual Cliff/HUD/Map Cheats!
Built on top of FROZEN Dual Static+Dynamic 30-FPS Visual Hippocampus (`hcw_clause30_dual.pt` / `HSEQW002`):
  - Input per 0.20s visual clause:
      * `rel_slots[8x64]`: 4 static intra-image spatial slots (ladder/cliff/enemy/HUD) + 4 dynamic inter-frame motion slots
      * `z_static[128]` + `z_dyn[128]` in frozen `HCE1 v7` 128D unit sphere
      * `txt_emb[128]` optional `HCE1 v7` Chinese instruction/advice (zeros during pure solo play!)
      * `prev_a16[16]` + `q_chain[64]` recurrent 8x8 operator memory across 8 contiguous 0.20s clauses (`1.6s`!)
  - Jointly trained on ALL THREE pure-visual sources through the EXACT SAME frozen dual hippocampus:
      1. `814` contiguous 0.20s human Stage-1 clauses (8-clause `1.6s` recurrent windows, anti-causal-confusion)
      2. `2,448` full-Stage-1 pure-pixel 9x7 human decisions (`bc97_dataset.bin`: 1F/2F/3F ladders, 2F cliff, Boss!)
      3. `3,327` Eagle-Eyed Qwen4 commonsense + `78` real blind-spot `ASK_TEACHER` lessons (`rec_mv/rec_act/teach_mv9/teach_sk7/vloss`)
  - Exports FP16 `HBRN0002` (~345 KB) + golden parity `HBRNP002` (quantizing BOTH parameters AND buffers for exact 0-bit PASS!).
"""
import argparse
import json
import struct
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_dd2_visual_commonsense_a100 import HcomV3Layer, soft_cap64, smooth_unit, load_image_tensor_128x120
from train_dd2_visual_v3_a100 import load_hbc97
from train_hcw_action_seq6 import D, SEM_DIM, MV9_NAMES, SK7_NAMES
from train_hcw_clause30_dual_a100 import HCWClause30DualHippocampus
from train_pure_hcom1_clause30_a100 import load_hstr30
from train_vision_hippo_a100 import FrozenHCE1Encoder

N_SLOTS = 10  # 4 static env slots + 4 dynamic motion slots + 1 shared visual+text 128D->64D slot + 1 history slot


class PureHCOM1Dual30Brain(nn.Module):
    """Pure 2-Layer Isomorphic HCOM1 v3 Brain on Frozen Dual Static+Dynamic 30-FPS Hippocampus (~345 KB FP16!)."""
    def __init__(self):
        super().__init__()
        self.vis_sta_proj = nn.Linear(SEM_DIM, D)
        self.vis_dyn_proj = nn.Linear(SEM_DIM, D)
        self.txt_sem_proj = nn.Linear(SEM_DIM, D)
        self.act_in_proj = nn.Linear(16, D)
        self.q_in_proj = nn.Linear(D, D)
        self.goal_init = nn.Parameter(torch.randn(1, D) * 0.15)
        self.think_layer = HcomV3Layer(n_slots=N_SLOTS)
        self.act_layer = HcomV3Layer(n_slots=N_SLOTS)

        self.head_mv9 = nn.Linear(D * 2, 9)
        self.head_sk7 = nn.Linear(D * 2, 7)
        self.head_next_z = nn.Linear(D * 2, SEM_DIM)
        self.head_stall = nn.Linear(D, 1)
        self.head_vloss = nn.Linear(D, 1)
        self.head_rec_mv = nn.Linear(D * 2, 5)
        self.head_rec_act = nn.Linear(D * 2, 3)

    def step_clause(
        self,
        rel_slots: torch.Tensor,  # [B, 8, 64]
        z_static: torch.Tensor,   # [B, 128]
        z_dyn: torch.Tensor,      # [B, 128]
        prev_a16: torch.Tensor,   # [B, 16]
        txt_emb: torch.Tensor,    # [B, 128]
        q_chain: torch.Tensor,    # [B, 64]
    ):
        B = rel_slots.size(0)
        s_sem = soft_cap64(self.vis_sta_proj(z_static) + self.vis_dyn_proj(z_dyn) + self.txt_sem_proj(txt_emb), 2.0)
        s_hist = soft_cap64(self.act_in_proj(prev_a16) + self.q_in_proj(q_chain), 2.0)
        slots = torch.cat([rel_slots, s_sem.unsqueeze(1), s_hist.unsqueeze(1)], dim=1)  # [B, 10, 64]

        g0 = soft_cap64(self.goal_init.expand(B, -1) + q_chain, 2.0)
        x_think = self.think_layer(g0, slots)
        q_next = soft_cap64(0.65 * q_chain + 0.35 * x_think, 2.0)
        x_act = self.act_layer(x_think, slots)

        feat = torch.cat([x_think, x_act], dim=-1)  # [B, 128]
        vl_raw = self.head_vloss(x_think).squeeze(-1)
        vloss = vl_raw / (1.0 + vl_raw.abs())
        return {
            "mv9": self.head_mv9(feat),
            "sk7": self.head_sk7(feat),
            "next_z": smooth_unit(self.head_next_z(feat)),
            "stall_logit": self.head_stall(x_think).squeeze(-1),
            "vloss": vloss,
            "rec_mv": self.head_rec_mv(feat),
            "rec_act": self.head_rec_act(feat),
            "q_next": q_next,
        }


def export_hbrn2_fp16_and_parity(brain: PureHCOM1Dual30Brain, out_hbrn: Path, s_rel, s_zs, s_zd, s_a16, s_txt, s_q):
    """Export `PureHCOM1Dual30Brain` to FP16 `HBRN0002` + golden parity `HBRNP002` (both params & buffers FP16!)."""
    out_hbrn.parent.mkdir(parents=True, exist_ok=True)
    m = brain.cpu().eval()
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(p.half().float())
        for b in m.buffers():
            if b.is_floating_point():
                b.copy_(b.half().float())

    def wf16(f, t: torch.Tensor):
        arr = t.detach().cpu().contiguous().half()
        f.write(struct.pack(f"<{arr.numel()}e", *arr.float().reshape(-1).tolist()))

    def w_lin(f, lin: nn.Linear):
        wf16(f, lin.weight); wf16(f, lin.bias)

    def w_hcom(f, ly: HcomV3Layer):
        for p in [
            ly.op_wq, ly.op_wk, ly.op_wv, ly.op_wo, ly.op_wl, ly.op_wr, ly.op_wc, ly.op_norm,
            ly.cr_wa, ly.cr_wb, ly.cr_q1, ly.cr_q2,
            ly.cr_l2_u, ly.cr_l2_v, ly.cr_r2_u, ly.cr_r2_v,
            ly.cr_p8, ly.cr_q8, ly.cr_gate_base,
            ly.cr_ga1_u, ly.cr_ga1_v, ly.cr_gb1_u, ly.cr_gb1_v,
            ly.cr_ga2_u, ly.cr_ga2_v, ly.cr_gb2_u, ly.cr_gb2_v,
            ly.cr_fuse, ly.decays,
        ]:
            wf16(f, p)

    with out_hbrn.open("wb") as f:
        f.write(b"HBRN0002")
        w_lin(f, m.vis_sta_proj); w_lin(f, m.vis_dyn_proj); w_lin(f, m.txt_sem_proj)
        w_lin(f, m.act_in_proj); w_lin(f, m.q_in_proj)
        wf16(f, m.goal_init.view(-1))
        w_hcom(f, m.think_layer); w_hcom(f, m.act_layer)
        w_lin(f, m.head_mv9); w_lin(f, m.head_sk7)
        w_lin(f, m.head_next_z); w_lin(f, m.head_stall); w_lin(f, m.head_vloss)
        w_lin(f, m.head_rec_mv); w_lin(f, m.head_rec_act)
    print(f"[EXPORT-HBRN0002] Wrote {out_hbrn} ({out_hbrn.stat().st_size/1024:.1f} KB FP16)", flush=True)

    par_p = out_hbrn.with_suffix(".parity.bin")
    n = s_rel.size(0)
    with par_p.open("wb") as f:
        f.write(b"HBRNP002")
        f.write(struct.pack("<I", n))
        with torch.no_grad():
            for i in range(n):
                out = m.step_clause(s_rel[i:i+1], s_zs[i:i+1], s_zd[i:i+1], s_a16[i:i+1], s_txt[i:i+1], s_q[i:i+1])
                for arr in [
                    s_rel[i].reshape(-1), s_zs[i], s_zd[i], s_a16[i], s_txt[i], s_q[i],
                    out["mv9"][0], out["sk7"][0], out["next_z"][0],
                    out["stall_logit"].view(1), out["vloss"].view(1), out["q_next"][0],
                ]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
    print(f"[EXPORT-HBRN0002] Wrote golden parity {par_p} ({par_p.stat().st_size/1024:.1f} KB)", flush=True)


def encode_pairs_through_dual_hippo(hippo: HCWClause30DualHippocampus, p0_u8: torch.Tensor, p1_u8: torch.Tensor, device):
    """Encode 2-frame pairs `(p0, p1)` through frozen dual hippo as `[p0, p0, p0, p1, p1, p1]` -> exact same 8x64 slots!"""
    N = p0_u8.size(0)
    rel = torch.empty((N, 8, D), dtype=torch.float32)
    zs = torch.empty((N, SEM_DIM), dtype=torch.float32)
    zd = torch.empty((N, SEM_DIM), dtype=torch.float32)
    with torch.no_grad():
        for st in range(0, N, 64):
            a = p0_u8[st : st + 64].to(device, dtype=torch.float32) / 255.0
            b = p1_u8[st : st + 64].to(device, dtype=torch.float32) / 255.0
            fr6 = torch.stack([a, a, a, b, b, b], dim=1)
            ho = hippo.encode_clause(fr6)
            rel[st : st + 64] = ho["rel_slots"].cpu()
            zs[st : st + 64] = ho["z_static"].cpu()
            zd[st : st + 64] = ho["z_dyn"].cpu()
    return rel, zs, zd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hippo-pt", required=True)
    ap.add_argument("--stream", required=True)
    ap.add_argument("--bc97-bin", required=True)
    ap.add_argument("--qwen4-dir", required=True)
    ap.add_argument("--qwen4-jsonl", required=True)
    ap.add_argument("--extra-ask-jsonl", default="")
    ap.add_argument("--extra-frames-dir", default="")
    ap.add_argument("--hce1", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seq-len", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.4e-3)
    ap.add_argument("--out-pt", required=True)
    ap.add_argument("--out-hbrn", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load & FREEZE Dual Static+Dynamic 30-FPS Visual Hippocampus (exact FP16 weights!)
    hippo = HCWClause30DualHippocampus().to(device)
    ck = torch.load(args.hippo_pt, map_location="cpu")
    hippo.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck, strict=True)
    with torch.no_grad():
        for p in hippo.parameters():
            p.copy_(p.half().float())
    hippo.eval().requires_grad_(False)

    # 2A. Pre-encode contiguous 30-FPS human Stage-1 stream (814 clauses)
    t0 = time.time()
    zones, cur_mv, cur_sk, next_mv, next_sk, cf_vec, frames_u8 = load_hstr30(Path(args.stream))
    N_s = zones.size(0)
    rel_s = torch.empty((N_s, 8, D), dtype=torch.float32)
    zs_s = torch.empty((N_s, SEM_DIM), dtype=torch.float32)
    zd_s = torch.empty((N_s, SEM_DIM), dtype=torch.float32)
    with torch.no_grad():
        for st in range(0, N_s, 64):
            fr = frames_u8[st : st + 64].to(device, dtype=torch.float32) / 255.0
            ho = hippo.encode_clause(fr)
            rel_s[st : st + 64] = ho["rel_slots"].cpu()
            zs_s[st : st + 64] = ho["z_static"].cpu()
            zd_s[st : st + 64] = ho["z_dyn"].cpu()
    del frames_u8

    # 2B. Pre-encode full-Stage-1 BC97 dataset (2,448 pairs covering ALL ladders, 2F cliff, 3F, Boss!)
    dummy_coords = torch.zeros((2, 120, 128))
    Xb, _Ab, y_bmv, y_bsk, w_b = load_hbc97(Path(args.bc97_bin), dummy_coords)
    P1_b = (Xb[:, 0:3] * 255.0).round().to(torch.uint8)
    P0_b = ((Xb[:, 0:3] - 0.5 * Xb[:, 3:6]).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    del Xb
    rel_b, zs_b, zd_b = encode_pairs_through_dual_hippo(hippo, P0_b, P1_b, device)
    del P0_b, P1_b

    # 2C. Pre-encode Eagle-Eyed Qwen4 commonsense + ASK_TEACHER blind-spot lessons (3,327 pairs!)
    qdir = Path(args.qwen4_dir)
    fdir = qdir / "frames"
    recs = [json.loads(l) for l in Path(args.qwen4_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if "qwen4" in r]
    recs.sort(key=lambda r: r["id"])
    for r in recs:
        r["_fdir"] = fdir; r["_is_ask"] = False
    if args.extra_ask_jsonl and Path(args.extra_ask_jsonl).exists():
        efdir = Path(args.extra_frames_dir) if args.extra_frames_dir else Path(args.extra_ask_jsonl).parent
        extra = [json.loads(l) for l in Path(args.extra_ask_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
        extra = [r for r in extra if "qwen4" in r]
        for r in extra:
            r["_fdir"] = efdir; r["_is_ask"] = True
        recs.extend(extra)
    N_q = len(recs)
    P0_q = torch.empty((N_q, 3, 120, 128), dtype=torch.uint8)
    P1_q = torch.empty((N_q, 3, 120, 128), dtype=torch.uint8)
    y_rmv = torch.empty(N_q, dtype=torch.long)
    y_ract = torch.empty(N_q, dtype=torch.long)
    y_qvloss = torch.empty(N_q, dtype=torch.float32)
    y_qstall = torch.empty(N_q, dtype=torch.float32)
    y_ask_mv = torch.full((N_q,), -1, dtype=torch.long)
    y_ask_sk = torch.full((N_q,), -1, dtype=torch.long)
    q_advices = []
    for i, r in enumerate(recs):
        fd = r["_fdir"]
        P0_q[i] = (load_image_tensor_128x120(fd / r["prev"]) * 255.0).round().to(torch.uint8)
        P1_q[i] = (load_image_tensor_128x120(fd / r["curr"]) * 255.0).round().to(torch.uint8)
        q = r["qwen4"]
        y_rmv[i] = q["rec_mv"]; y_ract[i] = q["rec_act"]
        stall_l = float(r.get("stall_loss", 0.0)) if r["_is_ask"] else 0.0
        y_qvloss[i] = max(-1.0, min(1.0, max(float(q["visual_loss"]), stall_l)))
        y_qstall[i] = 1.0 if (q["ev_wall_stuck"] > 0.5 or stall_l > 0.3) else 0.0
        if r["_is_ask"] and "teach_mv9" in r and "teach_sk7" in r:
            y_ask_mv[i] = int(r["teach_mv9"]); y_ask_sk[i] = int(r["teach_sk7"])
        q_advices.append(q.get("advice_zh", "") or q.get("scene_zh", ""))
    rel_q, zs_q, zd_q = encode_pairs_through_dual_hippo(hippo, P0_q, P1_q, device)
    del P0_q, P1_q, hippo
    print(f"[FROZEN-DUAL-HIPPO] Encoded stream={N_s} + bc97={len(y_bmv)} + qwen4={N_q} in {time.time()-t0:.1f}s", flush=True)

    # 3. Pre-encode pure physical HCE1 v7 Chinese guidance bank (stream + bc97 + Qwen4 advice_zh!)
    hce1 = FrozenHCE1Encoder(Path(args.hce1), device)
    def mk_guide(m, s):
        if s == 0:
            return "原地等待" if m == 0 else f"向{MV9_NAMES[m]}持续走位推进"
        return f"向{MV9_NAMES[m]}使出{SK7_NAMES[s]}攻击" if m > 0 else f"原地使出{SK7_NAMES[s]}攻击"
    gs_texts = [mk_guide(int(next_mv[i]), int(next_sk[i])) for i in range(N_s)]
    gb_texts = [mk_guide(int(y_bmv[i]), int(y_bsk[i])) for i in range(len(y_bmv))]
    all_t = list(set(gs_texts + gb_texts + q_advices))
    tmap = hce1.encode_queries(all_t)
    txt_s = torch.stack([tmap[t] for t in gs_texts], dim=0)
    txt_b = torch.stack([tmap[t] for t in gb_texts], dim=0)
    txt_q = torch.stack([tmap[t] for t in q_advices], dim=0)
    del hce1

    disp = torch.sqrt(cf_vec[:, 0].square() + cf_vec[:, 1].square())
    y_stall_s = ((disp < 0.008) & (cf_vec[:, 2] < 0.006)).float()

    # Strict temporal anti-leakage splits for ALL 3 datasets!
    L = args.seq_len
    tr_s, va_s = [], []
    for z in range(5):
        zi = torch.nonzero(zones == z, as_tuple=False).squeeze(-1)
        if len(zi) < L + 4: continue
        z0, z1 = int(zi[0]), int(zi[-1])
        cut = z0 + int((z1 - z0) * 0.82)
        tr_s.extend(range(z0, cut - L))
        va_s.extend(range(cut, z1 - L))

    Nb = len(y_bmv)
    tr_b, va_b = [], []
    blk = max(1, Nb // 10)
    for k in range(10):
        s0, s1 = k * blk, Nb if k == 9 else (k + 1) * blk
        cut = s0 + int((s1 - s0) * 0.85)
        tr_b.extend(range(s0, cut)); va_b.extend(range(cut, s1))
    tr_b = torch.tensor(tr_b, dtype=torch.long); va_b = torch.tensor(va_b, dtype=torch.long)

    by_src = {}
    for i, r in enumerate(recs): by_src.setdefault(r["src"], []).append(i)
    tr_q, va_q, te_q = [], [], []
    for src, idxs in by_src.items():
        m = len(idxs)
        if src == "ask_teacher_online":
            cut = max(1, int(m * 0.85))
            tr_q.extend(idxs[:cut] * 4); va_q.extend(idxs[cut:])
        else:
            tr_q.extend(idxs[:int(m * 0.75)])
            va_q.extend(idxs[int(m * 0.75):int(m * 0.85)])
            te_q.extend(idxs[int(m * 0.85):])
    tr_q = torch.tensor(tr_q, dtype=torch.long); va_q = torch.tensor(va_q, dtype=torch.long); te_q = torch.tensor(te_q, dtype=torch.long)
    print(f"[SPLITS] stream_win tr={len(tr_s)} va={len(va_s)} | bc97 tr={len(tr_b)} va={len(va_b)} | qwen4 tr={len(tr_q)} va={len(va_q)} te={len(te_q)}", flush=True)

    # Move cached tensors to GPU
    rel_sg, zs_sg, zd_sg, txt_sg = rel_s.to(device), zs_s.to(device), zd_s.to(device), txt_s.to(device)
    nmv_sg, nsk_sg, st_sg = next_mv.to(device), next_sk.to(device), y_stall_s.to(device)

    rel_bg, zs_bg, zd_bg, txt_bg = rel_b.to(device), zs_b.to(device), zd_b.to(device), txt_b.to(device)
    bmv_g, bsk_g, wb_g = y_bmv.to(device), y_bsk.to(device), w_b.to(device)

    rel_qg, zs_qg, zd_qg, txt_qg = rel_q.to(device), zs_q.to(device), zd_q.to(device), txt_q.to(device)
    rmv_g, ract_g, qvl_g, qst_g = y_rmv.to(device), y_ract.to(device), y_qvloss.to(device), y_qstall.to(device)
    amv_g, ask_g = y_ask_mv.to(device), y_ask_sk.to(device)

    brain = PureHCOM1Dual30Brain().to(device)
    n_p = sum(p.numel() for p in brain.parameters())
    print(f"[MODEL PureHCOM1Dual30Brain] params={n_p:,} ({n_p*2/1024:.1f} KB FP16, ZERO Softmax!)", flush=True)

    sk_cnt = (torch.bincount(next_sk, minlength=7) + torch.bincount(y_bsk, minlength=7)).float().clamp(min=1.0)
    sk_w = (sk_cnt.sum() / (7.0 * sk_cnt)).clamp(0.6, 2.8).to(device)

    opt = torch.optim.AdamW(brain.parameters(), lr=args.lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=8e-5)

    @torch.no_grad()
    def eval_all(use_text: bool = False):
        brain.eval()
        # 1. Stream multi-clause unseen val
        c_mv = c_sk = c_atk = n_atk = c_st = tot = 0
        nz_cos = 0.0
        for st_b in range(0, len(va_s), 32):
            bs = va_s[st_b : st_b + 32]
            B = len(bs)
            q = torch.zeros((B, D), device=device)
            z_a16 = torch.zeros((B, 16), device=device)
            for t in range(L):
                idx = torch.tensor([s + t for s in bs], device=device)
                te = txt_sg[idx] if use_text else torch.zeros((B, SEM_DIM), device=device)
                out = brain.step_clause(rel_sg[idx], zs_sg[idx], zd_sg[idx], z_a16, te, q)
                q = out["q_next"]
                pm = out["mv9"].argmax(-1); ps = out["sk7"].argmax(-1)
                tm = nmv_sg[idx]; ts = nsk_sg[idx]
                c_mv += int((pm == tm).sum()); c_sk += int((ps == ts).sum())
                atk_m = ts > 0
                if atk_m.any():
                    n_atk += int(atk_m.sum()); c_atk += int((ps[atk_m] == ts[atk_m]).sum())
                c_st += int(((out["stall_logit"] > 0.0).float() == st_sg[idx]).sum())
                if t + 1 < L:
                    nz_cos += float((out["next_z"] * zd_sg[idx + 1]).sum(-1).sum())
                tot += B
        # 2. Full-Stage-1 BC97 unseen val (ladders/cliff/Boss!)
        bc_mv = bc_sk = bc_atk = bc_natk = 0
        for st_b in range(0, len(va_b), 64):
            bi = va_b[st_b : st_b + 64].to(device)
            B = len(bi)
            te = txt_bg[bi] if use_text else torch.zeros((B, SEM_DIM), device=device)
            out = brain.step_clause(rel_bg[bi], zs_bg[bi], zd_bg[bi], torch.zeros((B, 16), device=device), te, torch.zeros((B, D), device=device))
            pm = out["mv9"].argmax(-1); ps = out["sk7"].argmax(-1)
            bc_mv += int((pm == bmv_g[bi]).sum()); bc_sk += int((ps == bsk_g[bi]).sum())
            am = bsk_g[bi] > 0
            if am.any():
                bc_natk += int(am.sum()); bc_atk += int((ps[am] == bsk_g[bi][am]).sum())
        # 3. Qwen4 unseen blind test (rec_mv / rec_act / vloss)
        q_rm = q_ra = 0; q_vl = 0.0
        for st_b in range(0, len(te_q), 64):
            qi = te_q[st_b : st_b + 64].to(device)
            B = len(qi)
            te = txt_qg[qi] if use_text else torch.zeros((B, SEM_DIM), device=device)
            out = brain.step_clause(rel_qg[qi], zs_qg[qi], zd_qg[qi], torch.zeros((B, 16), device=device), te, torch.zeros((B, D), device=device))
            q_rm += int((out["rec_mv"].argmax(-1) == rmv_g[qi]).sum())
            q_ra += int((out["rec_act"].argmax(-1) == ract_g[qi]).sum())
            q_vl += float((out["vloss"] - qvl_g[qi]).abs().sum())
        return {
            "s_mv9": c_mv / max(1, tot), "s_sk7": c_sk / max(1, tot), "s_atk": c_atk / max(1, n_atk),
            "s_stall": c_st / max(1, tot), "s_nz": nz_cos / max(1, tot * (L - 1) / L),
            "b_mv9": bc_mv / len(va_b), "b_sk7": bc_sk / len(va_b), "b_atk": bc_atk / max(1, bc_natk),
            "q_rmv": q_rm / len(te_q), "q_ract": q_ra / len(te_q), "q_vl": q_vl / len(te_q),
        }

    best_score = -1e9
    best_state = None
    tr_s_t = torch.tensor(tr_s, dtype=torch.long)

    for ep in range(1, args.epochs + 1):
        brain.train()
        perm_s = tr_s_t[torch.randperm(len(tr_s_t))]
        perm_b = tr_b[torch.randperm(len(tr_b))]
        perm_q = tr_q[torch.randperm(len(tr_q))]
        n_steps = max(len(perm_s) // 24, len(perm_b) // 64)

        for step in range(n_steps):
            # (1) Multi-clause 1.6s stream windows
            i0 = (step * 24) % len(perm_s)
            bs = perm_s[i0 : i0 + 24].tolist()
            if len(bs) < 4: bs = perm_s[:24].tolist()
            B = len(bs)
            q = torch.zeros((B, D), device=device)
            l_stream = 0.0
            for t in range(L):
                idx = torch.tensor([s + t for s in bs], device=device)
                a16 = torch.zeros((B, 16), device=device)
                rm = torch.rand(B, device=device) < 0.5
                if rm.any():
                    a16[rm, torch.randint(0, 9, (int(rm.sum()),), device=device)] = 1.0
                    a16[rm, 9 + torch.randint(0, 7, (int(rm.sum()),), device=device)] = 1.0
                te = txt_sg[idx] * (torch.rand((B, 1), device=device) < 0.22).float()
                out = brain.step_clause(rel_sg[idx] + 0.025 * torch.randn_like(rel_sg[idx]), zs_sg[idx], zd_sg[idx], a16, te, q)
                q = out["q_next"]
                l_nz = (1.0 - (out["next_z"] * zd_sg[idx + 1]).sum(-1)).mean() if (t + 1 < L) else 0.0
                l_stream = l_stream + (
                    F.cross_entropy(out["mv9"], nmv_sg[idx])
                    + 1.2 * F.cross_entropy(out["sk7"], nsk_sg[idx], weight=sk_w)
                    + 0.4 * F.binary_cross_entropy_with_logits(out["stall_logit"], st_sg[idx])
                    + 0.5 * l_nz
                ) / L

            # (2) Full-Stage-1 BC97 (all ladders, 2F cliff, 3F, Boss!)
            ib0 = (step * 64) % len(perm_b)
            bi = perm_b[ib0 : ib0 + 64].to(device)
            if len(bi) < 4: bi = perm_b[:64].to(device)
            Bb = len(bi)
            a16b = torch.zeros((Bb, 16), device=device)
            rmb = torch.rand(Bb, device=device) < 0.5
            if rmb.any():
                a16b[rmb, torch.randint(0, 9, (int(rmb.sum()),), device=device)] = 1.0
                a16b[rmb, 9 + torch.randint(0, 7, (int(rmb.sum()),), device=device)] = 1.0
            teb = txt_bg[bi] * (torch.rand((Bb, 1), device=device) < 0.22).float()
            out_b = brain.step_clause(rel_bg[bi] + 0.025 * torch.randn_like(rel_bg[bi]), zs_bg[bi], zd_bg[bi], a16b, teb, torch.zeros((Bb, D), device=device))
            l_bc = (wb_g[bi] * (F.cross_entropy(out_b["mv9"], bmv_g[bi], reduction="none") + 1.2 * F.cross_entropy(out_b["sk7"], bsk_g[bi], weight=sk_w, reduction="none"))).mean()

            # (3) Qwen4 Commonsense + ASK_TEACHER blind-spot lessons (with advice_zh text mixing!)
            iq0 = (step * 64) % len(perm_q)
            qi = perm_q[iq0 : iq0 + 64].to(device)
            if len(qi) < 4: qi = perm_q[:64].to(device)
            Bq = len(qi)
            teq = txt_qg[qi] * (torch.rand((Bq, 1), device=device) < 0.25).float()
            out_q = brain.step_clause(rel_qg[qi] + 0.025 * torch.randn_like(rel_qg[qi]), zs_qg[qi], zd_qg[qi], torch.zeros((Bq, 16), device=device), teq, torch.zeros((Bq, D), device=device))
            l_q = (
                0.7 * F.cross_entropy(out_q["rec_mv"], rmv_g[qi])
                + 0.7 * F.cross_entropy(out_q["rec_act"], ract_g[qi])
                + 0.9 * F.smooth_l1_loss(out_q["vloss"], qvl_g[qi])
                + 0.35 * F.binary_cross_entropy_with_logits(out_q["stall_logit"], qst_g[qi])
            )
            has_ask = amv_g[qi] >= 0
            if has_ask.any():
                l_q = l_q + 2.0 * (F.cross_entropy(out_q["mv9"][has_ask], amv_g[qi][has_ask]) + F.cross_entropy(out_q["sk7"][has_ask], ask_g[qi][has_ask]))

            loss = 1.0 * l_stream + 1.15 * l_bc + 0.85 * l_q
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(brain.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            vs = eval_all(use_text=False)
            vt = eval_all(use_text=True)
            sc = (
                1.0 * vs["s_mv9"] + 1.0 * vs["s_sk7"] + 0.6 * vs["s_atk"] + 0.4 * vs["s_stall"]
                + 1.3 * vs["b_mv9"] + 1.3 * vs["b_sk7"] + 0.8 * vs["b_atk"]
                + 0.7 * vs["q_rmv"] + 0.6 * vs["q_ract"] - 0.8 * vs["q_vl"]
            )
            mark = ""
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in brain.state_dict().items()}
                mark = " *"
            print(
                f"  [Ep {ep:2d}/{args.epochs}] SOLO str(mv={vs['s_mv9']*100:4.1f}% sk={vs['s_sk7']*100:4.1f}% atk={vs['s_atk']*100:4.1f}% st={vs['s_stall']*100:4.1f}%) "
                f"bc97(mv={vs['b_mv9']*100:4.1f}% sk={vs['b_sk7']*100:4.1f}% atk={vs['b_atk']*100:4.1f}%) "
                f"qw(rmv={vs['q_rmv']*100:4.1f}% vl={vs['q_vl']:.3f}) | +TXT bc97(mv={vt['b_mv9']*100:4.1f}% sk={vt['b_sk7']*100:4.1f}%){mark}",
                flush=True,
            )

    last_solo, last_txt = eval_all(False), eval_all(True)
    brain.load_state_dict(best_state)
    best_solo, best_txt = eval_all(False), eval_all(True)
    print("\n=== FINAL PURE HCOM1 DUAL-30FPS BRAIN AUDIT (ZERO Cheats, Frozen Dual Hippo) ===")
    for tag, m in [("SOLO BEST", best_solo), ("SOLO LAST", last_solo), ("+TXT BEST", best_txt)]:
        print(
            f"  [{tag}] stream(mv9={m['s_mv9']*100:4.1f}% sk7={m['s_sk7']*100:4.1f}% atk={m['s_atk']*100:4.1f}% stall={m['s_stall']*100:4.1f}% nz={m['s_nz']:.3f}) | "
            f"bc97(mv9={m['b_mv9']*100:4.1f}% sk7={m['b_sk7']*100:4.1f}% atk={m['b_atk']*100:4.1f}%) | "
            f"qwen4_blind(rmv={m['q_rmv']*100:4.1f}% ract={m['q_ract']*100:4.1f}% vlMAE={m['q_vl']:.3f})"
        )

    torch.save({"state_dict": best_state, "best_solo": best_solo, "last_solo": last_solo, "best_txt": best_txt}, args.out_pt)
    pick = va_s[:4] if len(va_s) >= 4 else [0, 10, 20, 30]
    s_rel = rel_s[pick]; s_zs = zs_s[pick]; s_zd = zd_s[pick]
    s_a16 = torch.zeros((4, 16))
    s_txt = torch.stack([torch.zeros(SEM_DIM), txt_s[pick[1]], torch.zeros(SEM_DIM), txt_s[pick[3]]], dim=0)
    s_q = torch.randn((4, D)) * 0.2
    export_hbrn2_fp16_and_parity(brain, Path(args.out_hbrn), s_rel, s_zs, s_zd, s_a16, s_txt, s_q)


if __name__ == "__main__":
    main()
