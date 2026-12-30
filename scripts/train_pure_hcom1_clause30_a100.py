#!/usr/bin/env python3
"""Stage-2B: 100% Pure `HCOM1` Multi-Clause Reasoning Brain on Frozen `30-FPS` Visual Hippocampus (`HBRN0001`).

Architecture (100% Pure, ZERO WRAM, ZERO Softmax, ZERO Manual Cliff/HUD/Map Cheats!):
  1. Frozen `HCW-Clause30` (`400 KB` FP16): encodes every 0.20s (12 NES frames @ 30 FPS = 6 crisp frames)
     into `6x64D` basic spatiotemporal relation slots (`rel_slots`) + `128D` shared `HCE1 v7` visual clause (`z_seq`).
  2. Pure Dual-Layer `HCOM1 v3` Reasoning Brain (~220 KB FP16, < 1 ms pure CPU):
     - Chains 8 contiguous 0.20s visual clauses (`96` NES frames = `1.6s`, spanning full 60-frame long actions!)
       via recurrent `64D` non-commutative `8x8` operator memory `q_chain`.
     - Anti-causal-confusion: 50% random + 50% zero `prev_act` during training so HCOM1 MUST read visual clauses!
     - Native Multimodal Mixing: 20% of training steps supply a pure physical `HCE1 v7` Chinese action-direction
       text clause in the shared `128D` sphere so HCOM1 natively follows mixed text+vision clauses (80% solo = zero text!).
     - Multi-Clause Foresight: predicts NEXT 0.20s visual clause `z_seq_{t+1}` + self-stall/blocked awareness!
  3. Exports clean FP16 binary `HBRN0001` (`hcom1_clause30_pure.hbrn`) + golden parity (`HBRNP001`) for Rust `0-BIT PASS`!
"""
import argparse
import gzip
import math
import struct
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_dd2_visual_commonsense_a100 import HcomV3Layer, soft_cap64, smooth_unit
from train_hcw_action_seq6 import HCWActionSeqV5Hippocampus, D, SEM_DIM, MV9_NAMES, SK7_NAMES
from train_vision_hippo_a100 import FrozenHCE1Encoder

N_SLOTS = 8  # 6 visual-clause slots + 1 shared (visual+text) 128D->64D slot + 1 (prev_act+q_chain) history slot


class PureHCOM1ClauseBrain(nn.Module):
    """Pure 2-Layer Isomorphic HCOM1 v3 Multi-Clause Brain (~220 KB FP16, ZERO Softmax!)."""
    def __init__(self):
        super().__init__()
        self.vis_sem_proj = nn.Linear(SEM_DIM, D)
        self.txt_sem_proj = nn.Linear(SEM_DIM, D)
        self.act_in_proj = nn.Linear(16, D)
        self.q_in_proj = nn.Linear(D, D)
        self.goal_init = nn.Parameter(torch.randn(1, D) * 0.15)
        self.think_layer = HcomV3Layer(n_slots=N_SLOTS)
        self.act_layer = HcomV3Layer(n_slots=N_SLOTS)

        self.head_mv9 = nn.Linear(D * 2, 9)
        self.head_sk7 = nn.Linear(D * 2, 7)
        self.head_next_z = nn.Linear(D * 2, SEM_DIM)   # Predicts next 0.20s visual clause in 128D HCE1 sphere!
        self.head_stall = nn.Linear(D, 1)              # Pure self-awareness: blocked/stalling probability!

    def step_clause(
        self,
        rel_slots: torch.Tensor,   # [B, 6, 64] from frozen 30-FPS HCW-ActionSeq
        z_seq: torch.Tensor,       # [B, 128]   from frozen 30-FPS HCW-ActionSeq
        prev_a16: torch.Tensor,    # [B, 16]
        txt_emb: torch.Tensor,     # [B, 128]   optional HCE1 v7 text guidance (zeros in solo play!)
        q_chain: torch.Tensor,     # [B, 64]    multi-clause recurrent 8x8 operator memory
    ):
        B = rel_slots.size(0)
        s_sem = soft_cap64(self.vis_sem_proj(z_seq) + self.txt_sem_proj(txt_emb), 2.0)
        s_hist = soft_cap64(self.act_in_proj(prev_a16) + self.q_in_proj(q_chain), 2.0)
        slots = torch.cat([rel_slots, s_sem.unsqueeze(1), s_hist.unsqueeze(1)], dim=1)  # [B, 8, 64]

        g0 = soft_cap64(self.goal_init.expand(B, -1) + q_chain, 2.0)
        x_think = self.think_layer(g0, slots)
        q_next = soft_cap64(0.65 * q_chain + 0.35 * x_think, 2.0)
        x_act = self.act_layer(x_think, slots)

        feat = torch.cat([x_think, x_act], dim=-1)  # [B, 128]
        return {
            "mv9": self.head_mv9(feat),
            "sk7": self.head_sk7(feat),
            "next_z": smooth_unit(self.head_next_z(feat)),
            "stall_logit": self.head_stall(x_think).squeeze(-1),
            "q_next": q_next,
            "x_think": x_think,
            "x_act": x_act,
        }


def load_hstr30(path: Path):
    raw = gzip.open(path, "rb").read() if str(path).endswith(".gz") else path.read_bytes()
    assert raw[:8] == b"HSTR3001", f"Bad magic: {raw[:8]}"
    n = struct.unpack_from("<I", raw, 8)[0]
    f_bytes = 6 * 120 * 128 * 3
    rec_bytes = 8 + 16 + f_bytes
    print(f"[HSTR30] Loading {n} contiguous 0.20s (30-FPS) human Stage-1 clauses ({len(raw)/(1024*1024):.1f} MB)...", flush=True)
    zones = torch.empty(n, dtype=torch.long)
    cur_mv = torch.empty(n, dtype=torch.long)
    cur_sk = torch.empty(n, dtype=torch.long)
    next_mv = torch.empty(n, dtype=torch.long)
    next_sk = torch.empty(n, dtype=torch.long)
    cf_vec = torch.empty((n, 4), dtype=torch.float32)
    frames_u8 = torch.empty((n, 6, 120, 128, 3), dtype=torch.uint8)
    mv = memoryview(raw)
    off = 12
    for i in range(n):
        zn, cm, cs, nm, ns, _, _, _ = struct.unpack_from("<8B", mv, off)
        dx, dy, mag, mid = struct.unpack_from("<4f", mv, off + 8)
        zones[i] = zn; cur_mv[i] = cm; cur_sk[i] = cs; next_mv[i] = nm; next_sk[i] = ns
        cf_vec[i, 0] = dx; cf_vec[i, 1] = dy; cf_vec[i, 2] = mag; cf_vec[i, 3] = mid
        frames_u8[i] = torch.frombuffer(bytearray(mv[off + 24 : off + 24 + f_bytes]), dtype=torch.uint8).view(6, 120, 128, 3)
        off += rec_bytes
    frames_u8 = frames_u8.permute(0, 1, 4, 2, 3).contiguous()
    return zones, cur_mv, cur_sk, next_mv, next_sk, cf_vec, frames_u8


def export_hbrn_fp16_and_parity(brain: PureHCOM1ClauseBrain, out_hbrn: Path, sample_rel, sample_z, sample_a16, sample_txt, sample_q):
    """Export PureHCOM1ClauseBrain to FP16 wire format `HBRN0001` + golden parity `HBRNP001`."""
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
        wf16(f, lin.weight)
        wf16(f, lin.bias)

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
        f.write(b"HBRN0001")
        w_lin(f, m.vis_sem_proj); w_lin(f, m.txt_sem_proj)
        w_lin(f, m.act_in_proj); w_lin(f, m.q_in_proj)
        wf16(f, m.goal_init.view(-1))
        w_hcom(f, m.think_layer); w_hcom(f, m.act_layer)
        w_lin(f, m.head_mv9); w_lin(f, m.head_sk7)
        w_lin(f, m.head_next_z); w_lin(f, m.head_stall)
    print(f"[EXPORT-HBRN] Wrote {out_hbrn} ({out_hbrn.stat().st_size/1024:.1f} KB FP16)", flush=True)

    par_p = out_hbrn.with_suffix(".parity.bin")
    n = sample_rel.size(0)
    with par_p.open("wb") as f:
        f.write(b"HBRNP001")
        f.write(struct.pack("<I", n))
        with torch.no_grad():
            for i in range(n):
                out = m.step_clause(
                    sample_rel[i:i+1], sample_z[i:i+1], sample_a16[i:i+1], sample_txt[i:i+1], sample_q[i:i+1]
                )
                for arr in [
                    sample_rel[i].reshape(-1), sample_z[i], sample_a16[i], sample_txt[i], sample_q[i],
                    out["mv9"][0], out["sk7"][0], out["next_z"][0], out["stall_logit"].view(1), out["q_next"][0],
                ]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
    print(f"[EXPORT-HBRN] Wrote golden parity {par_p} ({par_p.stat().st_size/1024:.1f} KB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hippo-pt", required=True, help="Frozen 30-FPS HCW-ActionSeq checkpoint (.pt)")
    ap.add_argument("--stream", required=True, help="Contiguous 30-FPS human Stage-1 stream (dd2_human_stream30.bin.gz)")
    ap.add_argument("--hce1", required=True, help="Frozen HCE1 v7 text organ (.hce1)")
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--seq-len", type=int, default=8, help="Contiguous multi-clause rollout window (8 x 0.2s = 1.6s!)")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--out-pt", required=True)
    ap.add_argument("--out-hbrn", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load & FREEZE 30-FPS Visual Hippocampus (exact FP16-quantized weights to match Rust 0-bit!)
    hippo = HCWActionSeqV5Hippocampus().to(device)
    ck = torch.load(args.hippo_pt, map_location="cpu")
    hippo.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck, strict=True)
    with torch.no_grad():
        for p in hippo.parameters():
            p.copy_(p.half().float())
    hippo.eval().requires_grad_(False)

    zones, cur_mv, cur_sk, next_mv, next_sk, cf_vec, frames_u8 = load_hstr30(Path(args.stream))
    N = zones.size(0)

    # Pre-encode all N contiguous 0.20s visual clauses through the FROZEN 30-FPS Visual Hippocampus!
    t0 = time.time()
    rel_all = torch.empty((N, 6, D), dtype=torch.float32)
    z_all = torch.empty((N, SEM_DIM), dtype=torch.float32)
    with torch.no_grad():
        for st in range(0, N, 64):
            fr = frames_u8[st : st + 64].to(device, dtype=torch.float32) / 255.0
            ho = hippo.encode_sequence(fr, mode="seq6")
            rel_all[st : st + 64] = ho["rel_slots"].cpu()
            z_all[st : st + 64] = ho["z_seq"].cpu()
    del hippo
    print(f"[FROZEN-HIPPO] Encoded {N} contiguous 0.20s clauses in {time.time()-t0:.1f}s", flush=True)

    # Pure physical HCE1 v7 text guidance bank (ONLY action instructions, ZERO stage spoilers!)
    hce1 = FrozenHCE1Encoder(Path(args.hce1), device)
    guide_texts = []
    for i in range(N):
        m = int(next_mv[i]); s = int(next_sk[i])
        if s == 0:
            guide_texts.append("原地等待" if m == 0 else f"向{MV9_NAMES[m]}持续走位推进")
        else:
            guide_texts.append(f"向{MV9_NAMES[m]}使出{SK7_NAMES[s]}攻击" if m > 0 else f"原地使出{SK7_NAMES[s]}攻击")
    gmap = hce1.encode_queries(guide_texts)
    txt_all = torch.stack([gmap[t] for t in guide_texts], dim=0)  # [N, 128]
    del hce1

    # Pure physical stall indicator (was the current 0.20s clause low-effect/stalling?)
    disp = torch.sqrt(cf_vec[:, 0].square() + cf_vec[:, 1].square())
    y_stall = ((disp < 0.008) & (cf_vec[:, 2] < 0.006)).float()

    # Contiguous temporal split per zone (last 18% of each zone held out as unseen validation windows!)
    L = args.seq_len
    tr_starts, va_starts = [], []
    for z in range(5):
        z_idxs = torch.nonzero(zones == z, as_tuple=False).squeeze(-1)
        if len(z_idxs) < L + 4:
            continue
        z0 = int(z_idxs[0]); z1 = int(z_idxs[-1])
        cut = z0 + int((z1 - z0) * 0.82)
        for s in range(z0, cut - L):
            tr_starts.append(s)
        for s in range(cut, z1 - L):
            va_starts.append(s)
    print(f"[HCOM1-SPLITS] L={L} ({L*0.2:.1f}s window) | train_windows={len(tr_starts)} val_windows={len(va_starts)}", flush=True)

    rel_g = rel_all.to(device); z_g = z_all.to(device); txt_g = txt_all.to(device)
    cmv_g = cur_mv.to(device); csk_g = cur_sk.to(device)
    nmv_g = next_mv.to(device); nsk_g = next_sk.to(device); st_g = y_stall.to(device)

    brain = PureHCOM1ClauseBrain().to(device)
    n_params = sum(p.numel() for p in brain.parameters())
    print(f"[MODEL PureHCOM1ClauseBrain] params={n_params:,} ({n_params*2/1024:.1f} KB FP16, ZERO Softmax!)", flush=True)

    # Class balance weights for sk7 (attacks are rarer than walks in full Stage-1 walkthrough!)
    sk_cnt = torch.bincount(next_sk, minlength=7).float().clamp(min=1.0)
    sk_w = (sk_cnt.sum() / (7.0 * sk_cnt)).clamp(0.6, 3.0).to(device)

    opt = torch.optim.AdamW(brain.parameters(), lr=args.lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    @torch.no_grad()
    def eval_windows(starts: list[int], use_text: bool = False):
        brain.eval()
        c_mv = c_sk = c_atk = n_atk = c_st = tot = 0
        nz_cos = 0.0
        for st_b in range(0, len(starts), 32):
            bs = starts[st_b : st_b + 32]
            B = len(bs)
            q = torch.zeros((B, D), device=device)
            for t in range(L):
                idx = torch.tensor([s + t for s in bs], dtype=torch.long, device=device)
                # ZERO prev_act shortcut at eval (pure visual clauses + multi-clause Q chain!)
                a16 = torch.zeros((B, 16), device=device)
                te = txt_g[idx] if use_text else torch.zeros((B, SEM_DIM), device=device)
                out = brain.step_clause(rel_g[idx], z_g[idx], a16, te, q)
                q = out["q_next"]
                if t >= 2:  # evaluate once multi-clause context has warmed up (0.4s..1.6s)
                    pm = out["mv9"].argmax(-1); ps = out["sk7"].argmax(-1)
                    ym = nmv_g[idx]; ys = nsk_g[idx]
                    c_mv += int((pm == ym).sum()); c_sk += int((ps == ys).sum())
                    am = ys > 0
                    if am.any():
                        n_atk += int(am.sum()); c_atk += int((ps[am] == ys[am]).sum())
                    c_st += int(((out["stall_logit"] > 0).float() == st_g[idx]).sum())
                    if t + 1 < L:
                        nz_cos += float((out["next_z"] * z_g[idx + 1]).sum(-1).sum())
                    tot += B
        return {
            "mv9": c_mv / max(1, tot), "sk7": c_sk / max(1, tot),
            "atk": c_atk / max(1, n_atk), "stall": c_st / max(1, tot),
            "next_z_cos": nz_cos / max(1, tot * (L - 3) / max(1, L - 2)),
        }

    best_score = -1e9
    best_state = None
    for ep in range(1, args.epochs + 1):
        brain.train()
        perm = torch.randperm(len(tr_starts)).tolist()
        for st_b in range(0, len(perm), 32):
            bs = [tr_starts[i] for i in perm[st_b : st_b + 32]]
            B = len(bs)
            q = torch.zeros((B, D), device=device)
            loss = torch.tensor(0.0, device=device)
            for t in range(L):
                idx = torch.tensor([s + t for s in bs], dtype=torch.long, device=device)
                # Anti-causal-confusion: 50% zero, 50% random prev_act (NEVER copies prev action!)
                a16 = torch.zeros((B, 16), device=device)
                rm = torch.rand(B, device=device) < 0.5
                if rm.any():
                    rmv = torch.randint(0, 9, (int(rm.sum()),), device=device)
                    rsk = torch.randint(0, 7, (int(rm.sum()),), device=device)
                    a16[rm, rmv] = 1.0
                    a16[rm, 9 + rsk] = 1.0
                # Multimodal text-vision mixing: 20% steps receive HCE1 v7 text guidance, 80% pure solo!
                tm = (torch.rand((B, 1), device=device) < 0.20).float()
                te = txt_g[idx] * tm
                # Light Gaussian noise on frozen visual slots for robustness
                rel_in = rel_g[idx] + 0.03 * torch.randn_like(rel_g[idx])
                out = brain.step_clause(rel_in, z_g[idx], a16, te, q)
                q = out["q_next"]

                l_mv = F.cross_entropy(out["mv9"], nmv_g[idx])
                l_sk = F.cross_entropy(out["sk7"], nsk_g[idx], weight=sk_w)
                l_st = F.binary_cross_entropy_with_logits(out["stall_logit"], st_g[idx])
                l_nz = (1.0 - (out["next_z"] * z_g[idx + 1]).sum(-1)).mean() if (t + 1 < L) else 0.0
                loss = loss + (l_mv + 1.2 * l_sk + 0.4 * l_st + 0.6 * l_nz) / L
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(brain.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            vs = eval_windows(va_starts, use_text=False)
            vt = eval_windows(va_starts, use_text=True)
            sc = vs["mv9"] + 1.1 * vs["sk7"] + 0.8 * vs["atk"] + 0.4 * vs["stall"]
            mark = ""
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in brain.state_dict().items()}
                mark = " *"
            print(
                f"  [Ep {ep:2d}/{args.epochs}] VAL-SOLO mv9={vs['mv9']*100:5.1f}% sk7={vs['sk7']*100:5.1f}% atk={vs['atk']*100:5.1f}% "
                f"stall={vs['stall']*100:5.1f}% nextZ={vs['next_z_cos']:.3f} | "
                f"VAL+HCE1_TEXT mv9={vt['mv9']*100:5.1f}% sk7={vt['sk7']*100:5.1f}%{mark}",
                flush=True,
            )

    last_solo = eval_windows(va_starts, use_text=False)
    last_txt = eval_windows(va_starts, use_text=True)
    brain.load_state_dict(best_state)
    best_solo = eval_windows(va_starts, use_text=False)
    best_txt = eval_windows(va_starts, use_text=True)
    print(f"\n=== FINAL PURE HCOM1 MULTI-CLAUSE AUDIT (ZERO Cheats, Frozen 30-FPS Hippo) ===")
    print(f"  [VAL-SOLO BEST] mv9={best_solo['mv9']*100:5.1f}% sk7={best_solo['sk7']*100:5.1f}% atk={best_solo['atk']*100:5.1f}% stall={best_solo['stall']*100:5.1f}% nextZ={best_solo['next_z_cos']:.3f}")
    print(f"  [VAL-SOLO LAST] mv9={last_solo['mv9']*100:5.1f}% sk7={last_solo['sk7']*100:5.1f}% atk={last_solo['atk']*100:5.1f}% stall={last_solo['stall']*100:5.1f}% nextZ={last_solo['next_z_cos']:.3f}")
    print(f"  [VAL+TEXT BEST] mv9={best_txt['mv9']*100:5.1f}% sk7={best_txt['sk7']*100:5.1f}% atk={best_txt['atk']*100:5.1f}% (obeys HCE1 v7 text clauses natively!)")

    torch.save({"state_dict": best_state, "best_solo": best_solo, "best_txt": best_txt}, args.out_pt)
    # Export FP16 `.hbrn` + 4-sample golden parity!
    pick = va_starts[:4] if len(va_starts) >= 4 else [0, 10, 20, 30]
    s_rel = rel_all[pick]
    s_z = z_all[pick]
    s_a16 = torch.zeros((4, 16))
    s_txt = torch.stack([torch.zeros(SEM_DIM), txt_all[pick[1]], torch.zeros(SEM_DIM), txt_all[pick[3]]], dim=0)
    s_q = torch.randn((4, D)) * 0.2
    export_hbrn_fp16_and_parity(brain, Path(args.out_hbrn), s_rel, s_z, s_a16, s_txt, s_q)


if __name__ == "__main__":
    main()
