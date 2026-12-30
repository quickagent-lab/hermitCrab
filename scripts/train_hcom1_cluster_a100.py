#!/usr/bin/env python3
"""HCOM1-Cluster (`PureHCOM1ClusterBrain`, wire magic `HBRN0003`, ~417 KB FP16):
Emergent Sparse ReLU^2 Weight Clusters + Pre-Act Visual-Slot Attention Re-Focusing!

100% Pure Pixels, ZERO Softmax, ZERO WRAM, ZERO Hardcoded Scene/Boss Labels!
Architecture:
  1. Shared HCOM1 trunk (`think_layer`, `act_layer`, `head_*`, 358 KB FP16)
  2. Emergent Sparse ReLU^2 Router (K=4 weight clusters, ZERO Softmax!):
       q_ctx = smooth_unit(router_q(x_think))
       a_c   = ReLU(dot(q_ctx, smooth_unit(cluster_keys[c])) + cluster_bias[c])^2
       w_c   = a_c / (sum_j a_j + 1e-4)   # exact 0.0 for inactive clusters -> ZERO dilution & ZERO destructive grad!
  3. Stage A — Pre-Act 8-Slot Visual Attention Re-Focusing:
       delta_s = sum_c w_c * cluster_slot_focus[c, s]
       g_s     = 1.0 + delta_s / (1.0 + |delta_s|) in (0, 2)
       slots_focused[0..8] = slots[0..8] * g_s  -> act_layer focuses eyes on Boss/combat OR terrain/ladder!
  4. Stage B — Post-Act Low-Rank Sparse ReLU^2 Expert FFN & Policy Delta (`rank=24`, +60 KB total for all 4 clusters):
       h_c      = 0.5 * ReLU(W1_c @ feat + b1_c)^2
       feat_out = feat + sum_c w_c * (W2_c @ h_c)
       mv9/sk7 += sum_c w_c * (W_mv_c/W_sk_c @ h_c)

Supports BOTH:
  - `--mode warmup`: Self-organized end-to-end cluster emergence on pure-pixel trajectories (ZERO zone labels to router!)
  - `--mode ppo`:    Balanced pure-visual PPO updating trunk + emergent weight clusters with KL anchor & exact old_logp check!
"""
import argparse
import copy
import math
import struct
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_dd2_visual_commonsense_a100 import HcomV3Layer, soft_cap64, smooth_unit
from train_hcw_action_seq6 import D, SEM_DIM
from ppo_hcom1_dual30_a100 import load_hrld30, compute_returns_adv

N_SLOTS = 10
K_CLUSTERS = 4
CLUSTER_RANK = 24


class PureHCOM1ClusterBrain(nn.Module):
    """Pure Dual-Layer HCOM1 + K=4 Emergent Sparse ReLU^2 Weight Clusters & 8-Slot Focus (~417 KB FP16!)."""
    def __init__(self, k_clusters: int = K_CLUSTERS, rank: int = CLUSTER_RANK):
        super().__init__()
        self.k_clusters = k_clusters
        self.rank = rank

        # Shared HCOM1 trunk (exact same parameter names as PureHCOM1Dual30Brain for clean warm-start!)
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

        # Emergent Sparse ReLU^2 Cluster Router (ZERO Softmax!)
        self.router_q = nn.Linear(D, D)
        # Initialize cluster keys near-orthogonal so all K=4 clusters start distinct!
        keys = torch.randn(k_clusters, D)
        q_orth, _ = torch.linalg.qr(keys.t())
        self.cluster_keys = nn.Parameter(q_orth.t()[:k_clusters].contiguous())
        self.cluster_bias = nn.Parameter(torch.full((k_clusters,), 0.25, dtype=torch.float32))

        # Stage A: Pre-Act 8-Slot Visual Attention Re-Focusing (starts at 0 -> 1.0x identity!)
        self.cluster_slot_focus = nn.Parameter(torch.zeros(k_clusters, 8, dtype=torch.float32))

        # Stage B: Post-Act Low-Rank Sparse ReLU^2 Expert FFN + Policy Residuals
        s1 = 0.5 / math.sqrt(D * 2)
        self.cl_w1 = nn.Parameter(torch.randn(k_clusters, rank, D * 2) * s1)
        self.cl_b1 = nn.Parameter(torch.zeros(k_clusters, rank))
        # Zero-init output projections so at step 0 the warm-started IT8 policy is 100% preserved!
        self.cl_w2 = nn.Parameter(torch.zeros(k_clusters, D * 2, rank))
        self.cl_mv = nn.Parameter(torch.zeros(k_clusters, 9, rank))
        self.cl_sk = nn.Parameter(torch.zeros(k_clusters, 7, rank))

        # Stage C: Pure Biological Synaptic Fatigue / Diagonal Self-Inhibition Operator (HBRN0004, +0.5 KB FP16)
        # Strictly non-positive diagonal (`W_eff[a,a] = -relu(-W[a,a]) <= 0`, off-diag = 0):
        # Repeating action `a` with zero visual subtraction ONLY fatigues channel `a` so the brain's own visual policy
        # naturally selects its runner-up action (cannot inject cross-channel bias like pushing DOWN off a ladder!).
        self.hab_mv = nn.Linear(16, 9, bias=False)
        self.hab_sk = nn.Linear(16, 7, bias=False)
        nn.init.zeros_(self.hab_mv.weight)
        nn.init.zeros_(self.hab_sk.weight)
        hm_m = torch.zeros(9, 16)
        for _i in range(9): hm_m[_i, _i] = 1.0
        self.register_buffer("hab_mv_mask", hm_m, persistent=False)
        hs_m = torch.zeros(7, 16)
        for _i in range(7): hs_m[_i, 9 + _i] = 1.0
        self.register_buffer("hab_sk_mask", hs_m, persistent=False)

    def eff_hab_weights(self):
        w_hm = -F.relu(-self.hab_mv.weight) * self.hab_mv_mask
        w_hs = -F.relu(-self.hab_sk.weight) * self.hab_sk_mask
        return w_hm, w_hs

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
        a16_oh = prev_a16.clamp(0.0, 1.0)
        hab16 = F.relu(prev_a16 - 1.0)
        s_sem = soft_cap64(self.vis_sta_proj(z_static) + self.vis_dyn_proj(z_dyn) + self.txt_sem_proj(txt_emb), 2.0)
        s_hist = soft_cap64(self.act_in_proj(a16_oh) + self.q_in_proj(q_chain), 2.0)
        slots = torch.cat([rel_slots, s_sem.unsqueeze(1), s_hist.unsqueeze(1)], dim=1)  # [B, 10, 64]

        g0 = soft_cap64(self.goal_init.expand(B, -1) + q_chain, 2.0)
        x_think = self.think_layer(g0, slots)
        q_next = soft_cap64(0.65 * q_chain + 0.35 * x_think, 2.0)

        # --- Emergent Sparse ReLU^2 Cluster Routing (ZERO Softmax!) ---
        q_ctx = smooth_unit(self.router_q(x_think))             # [B, 64]
        k_norm = smooth_unit(self.cluster_keys)                 # [K, 64]
        scores = torch.matmul(q_ctx, k_norm.t()) + self.cluster_bias.unsqueeze(0)  # [B, K]
        acts = F.relu(scores).square()                          # [B, K] exact 0.0 when score <= 0!
        w_cl = acts / (acts.sum(dim=-1, keepdim=True) + 1e-4)   # [B, K]

        # --- Stage A: Pre-Act Visual-Slot Attention Re-Focusing (8 visual slots!) ---
        delta_s = torch.matmul(w_cl, self.cluster_slot_focus)   # [B, 8]
        g_slot = 1.0 + delta_s / (1.0 + delta_s.abs())          # [B, 8] in (0, 2)
        slots_vis_foc = rel_slots * g_slot.unsqueeze(-1)        # [B, 8, 64]
        slots_foc = torch.cat([slots_vis_foc, s_sem.unsqueeze(1), s_hist.unsqueeze(1)], dim=1)  # [B, 10, 64]

        x_act = self.act_layer(x_think, slots_foc)
        feat = torch.cat([x_think, x_act], dim=-1)              # [B, 128]

        # --- Stage B: Post-Act Low-Rank Sparse ReLU^2 Weight Clusters ---
        # h_cl: [B, K, R]
        h_raw = torch.einsum("bd,krd->bkr", feat, self.cl_w1) + self.cl_b1.unsqueeze(0)
        h_cl = 0.5 * F.relu(h_raw).square()
        h_weighted = h_cl * w_cl.unsqueeze(-1)                  # [B, K, R] exact 0 for inactive clusters!

        dfeat = torch.einsum("bkr,kdr->bd", h_weighted, self.cl_w2)
        feat_out = feat + dfeat

        w_hm, w_hs = self.eff_hab_weights()
        mv9 = self.head_mv9(feat_out) + torch.einsum("bkr,kor->bo", h_weighted, self.cl_mv) + F.linear(hab16, w_hm)
        sk7 = self.head_sk7(feat_out) + torch.einsum("bkr,kor->bo", h_weighted, self.cl_sk) + F.linear(hab16, w_hs)
        next_z = smooth_unit(self.head_next_z(feat_out))
        vl_raw = self.head_vloss(x_think).squeeze(-1)
        vloss = vl_raw / (1.0 + vl_raw.abs())

        return {
            "mv9": mv9,
            "sk7": sk7,
            "next_z": next_z,
            "stall_logit": self.head_stall(x_think).squeeze(-1),
            "vloss": vloss,
            "q_next": q_next,
            "cluster_w": w_cl,
            "cluster_scores": scores,
            "slot_focus": g_slot,
            "k_norm": k_norm,
        }


def router_self_org_loss(w_cl: torch.Tensor, k_norm: torch.Tensor, scores: torch.Tensor = None):
    """100% Unsupervised, Task-Agnostic Self-Organization Regularizer (ZERO scene labels!):
      1. Load-balance: keeps all K clusters utilized across diverse states (anti-collapse!)
      2. Key orthogonality: pushes cluster prototype keys apart in 64D space
      3. Per-sample sharpness: encourages sparse specialization (1-2 active clusters per state, not uniform 0.25)
      4. Anti-dead-zone: keeps max_c(score_c) >= 0.18 so all-zero [0,0,0,0] cluster dropout never occurs!
    """
    K = w_cl.size(-1)
    mean_w = w_cl.mean(dim=0)
    l_bal = ((mean_w - 1.0 / K).square()).sum()
    gram = torch.matmul(k_norm, k_norm.t())
    eye = torch.eye(K, device=k_norm.device)
    off = gram * (1.0 - eye)
    l_orth = F.relu(off - 0.12).square().mean()
    # Sharpen: maximize sum(w^2) per sample (1.0 = pure 1 cluster, 1/K = uniform blur)
    l_sharp = (1.0 - w_cl.square().sum(dim=-1)).mean()
    l_alive = F.relu(0.18 - scores.max(dim=-1).values).square().mean() if scores is not None else 0.0
    return 1.8 * l_bal + 0.8 * l_orth + 0.10 * l_sharp + 0.60 * l_alive


def export_hbrn3_fp16_and_parity(brain: PureHCOM1ClusterBrain, out_hbrn: Path, s_rel, s_zs, s_zd, s_a16, s_txt, s_q):
    """Export `PureHCOM1ClusterBrain` to FP16 `HBRN0003` + golden parity `HBRNP003` (both params & buffers FP16!)."""
    out_hbrn.parent.mkdir(parents=True, exist_ok=True)
    m = brain.cpu().eval()
    with torch.no_grad():
        w_hm, w_hs = m.eff_hab_weights()
        m.hab_mv.weight.copy_(w_hm)
        m.hab_sk.weight.copy_(w_hs)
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
        f.write(b"HBRN0004")
        f.write(struct.pack("<II", m.k_clusters, m.rank))
        # Shared trunk (identical to HBRN0002)
        w_lin(f, m.vis_sta_proj); w_lin(f, m.vis_dyn_proj); w_lin(f, m.txt_sem_proj)
        w_lin(f, m.act_in_proj); w_lin(f, m.q_in_proj)
        wf16(f, m.goal_init.view(-1))
        w_hcom(f, m.think_layer); w_hcom(f, m.act_layer)
        w_lin(f, m.head_mv9); w_lin(f, m.head_sk7)
        w_lin(f, m.head_next_z); w_lin(f, m.head_stall); w_lin(f, m.head_vloss)
        w_lin(f, m.head_rec_mv); w_lin(f, m.head_rec_act)
        # Cluster router + pre-act slot focus + post-act low-rank experts
        w_lin(f, m.router_q)
        wf16(f, m.cluster_keys); wf16(f, m.cluster_bias)
        wf16(f, m.cluster_slot_focus)
        wf16(f, m.cl_w1); wf16(f, m.cl_b1); wf16(f, m.cl_w2)
        wf16(f, m.cl_mv); wf16(f, m.cl_sk)
        # Stage C: Direct habituation operator (HBRN0004)
        wf16(f, m.hab_mv.weight); wf16(f, m.hab_sk.weight)
    print(f"[EXPORT-HBRN0004] Wrote {out_hbrn} ({out_hbrn.stat().st_size/1024:.1f} KB FP16)", flush=True)

    par_p = out_hbrn.with_suffix(".parity.bin")
    n = s_rel.size(0)
    s_a16_p = s_a16.clone()
    if n >= 4:
        s_a16_p[2, 4] = 3.5; s_a16_p[2, 9] = 3.5
        s_a16_p[3, 3] = 2.8; s_a16_p[3, 15] = 2.8
    with par_p.open("wb") as f:
        f.write(b"HBRNP003")
        f.write(struct.pack("<III", n, m.k_clusters, m.rank))
        with torch.no_grad():
            for i in range(n):
                out = m.step_clause(s_rel[i:i+1], s_zs[i:i+1], s_zd[i:i+1], s_a16_p[i:i+1], s_txt[i:i+1], s_q[i:i+1])
                for arr in [
                    s_rel[i].reshape(-1), s_zs[i], s_zd[i], s_a16_p[i], s_txt[i], s_q[i],
                    out["mv9"][0], out["sk7"][0], out["next_z"][0],
                    out["stall_logit"].view(1), out["vloss"].view(1), out["q_next"][0],
                    out["cluster_w"][0], out["slot_focus"][0],
                ]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
    print(f"[EXPORT-HBRN0004] Wrote golden parity {par_p} ({par_p.stat().st_size/1024:.1f} KB)", flush=True)


def print_emergent_cluster_heatmap(brain: PureHCOM1ClusterBrain, rel_g, zs_g, zd_g, a16_g, qin_g, zone_t, device):
    """Audit (read-only!) which emergent weight cluster(s) auto-trigger across the 5 zones (ZERO labels used in training!)."""
    brain.eval()
    N = rel_g.size(0)
    ws, focs, dead = [], [], 0
    with torch.no_grad():
        for st in range(0, N, 256):
            sl = slice(st, st + 256)
            B = rel_g[sl].size(0)
            o = brain.step_clause(rel_g[sl], zs_g[sl], zd_g[sl], a16_g[sl], torch.zeros(B, SEM_DIM, device=device), qin_g[sl])
            ws.append(o["cluster_w"].cpu()); focs.append(o["slot_focus"].cpu())
            dead += int((o["cluster_w"].sum(dim=-1) < 0.05).sum())
    W = torch.cat(ws); F_s = torch.cat(focs)
    znames = ["start", "1f   ", "2f   ", "3f   ", "boss "]
    sf_max = float(brain.cluster_slot_focus.detach().abs().max())
    print(f"\n  [EMERGENT CLUSTER ACTIVATION HEATMAP (ZERO router labels! dead={dead}/{N} ({dead/max(1,N)*100:.1f}%), |slot_focus|_max={sf_max:.2f})]", flush=True)
    for z in range(5):
        m = zone_t == z
        if not m.any(): continue
        wz = W[m].mean(0).tolist()
        fz = F_s[m].mean(0).tolist()
        sta_m = sum(fz[:4]) / 4.0; dyn_m = sum(fz[4:]) / 4.0
        w_str = " ".join(f"C{c}={v*100:4.1f}%" for c, v in enumerate(wz))
        print(f"    {znames[z]} (n={int(m.sum()):4d}): {w_str} | slot_focus(static={sta_m:.2f}x, dyn={dyn_m:.2f}x)", flush=True)


def load_parity_inputs(par_ref: Path):
    raw = par_ref.read_bytes()
    magic = raw[:8]
    pos = [8]
    if magic == b"HBRNP002":
        (np_n,) = struct.unpack_from("<I", raw, pos[0]); pos[0] += 4
        tail_f = 9 + 7 + SEM_DIM + 1 + 1 + D
    else:
        np_n, k_c, _r = struct.unpack_from("<III", raw, pos[0]); pos[0] += 12
        tail_f = 9 + 7 + SEM_DIM + 1 + 1 + D + k_c + 8
    def rf(k):
        v = torch.tensor(struct.unpack_from(f"<{k}f", raw, pos[0]), dtype=torch.float32); pos[0] += 4*k; return v
    rels, zss, zds, a16s, txts, qs = [], [], [], [], [], []
    for _ in range(np_n):
        rels.append(rf(8*D).view(8, D)); zss.append(rf(SEM_DIM)); zds.append(rf(SEM_DIM))
        a16s.append(rf(16)); txts.append(rf(SEM_DIM)); qs.append(rf(D))
        pos[0] += 4 * tail_f
    return torch.stack(rels), torch.stack(zss), torch.stack(zds), torch.stack(a16s), torch.stack(txts), torch.stack(qs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["warmup", "ppo"], required=True)
    ap.add_argument("--init-pt", required=True)
    ap.add_argument("--ref-pt", required=True)
    ap.add_argument("--traj", nargs="+", required=True)
    ap.add_argument("--temp", type=float, default=0.65)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--clip", type=float, default=0.16)
    ap.add_argument("--kl-coef", type=float, default=0.10)
    ap.add_argument("--ent-coef", type=float, default=0.015)
    ap.add_argument("--gamma", type=float, default=0.96)
    ap.add_argument("--cs-traj", default="", help="Optional pure-pixel ladder/floor-transition common-sense HRLD3001/2 replay bin")
    ap.add_argument("--cs-weight", type=float, default=0.0, help="Auxiliary CE anchor weight on pure-pixel common-sense pack")
    ap.add_argument("--soft-rescale-focus", type=float, default=0.0, help="If >0 and |cluster_slot_focus|_max > val, rescale smoothly to [-val, val] on load")
    ap.add_argument("--ref-uses-a16", action="store_true", help="Pass real prev_a16 to ref_brain (use when ref_pt is CL37+ trained with HRLD3002)")
    ap.add_argument("--parity-ref", default="checkpoints/nes_dd2_hermitcrab/hcom1_dual30_pure.parity.bin")
    ap.add_argument("--out-pt", required=True)
    ap.add_argument("--out-hbrn", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    data = load_hrld30([Path(p) for p in args.traj])
    N = data["mv"].size(0)
    ret, adv = compute_returns_adv(data["rew"], data["done"], data["ep"], data["zone"], gamma=args.gamma)

    brain = PureHCOM1ClusterBrain().to(device)
    ck = torch.load(args.init_pt, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    miss, unexp = brain.load_state_dict(sd, strict=False)
    if args.soft_rescale_focus > 0.0:
        with torch.no_grad():
            mx = float(brain.cluster_slot_focus.abs().max())
            if mx > args.soft_rescale_focus:
                brain.cluster_slot_focus.mul_(args.soft_rescale_focus / mx)
                print(f"[SLOT-FOCUS RESCALE] Rescaled exploded cluster_slot_focus max {mx:.2f} -> {args.soft_rescale_focus:.2f}", flush=True)
    n_p = sum(p.numel() for p in brain.parameters())
    print(f"[HCOM1-CLUSTER mode={args.mode}] N={N} params={n_p:,} ({n_p*2/1024:.1f} KB FP16) | new_cluster_keys={len(miss)} unexp={len(unexp)}", flush=True)

    rel_g = data["rel"].to(device); zs_g = data["zs"].to(device); zd_g = data["zd"].to(device)
    qin_g = data["qin"].to(device); a16_g = data["a16"].to(device)
    mv_g = data["mv"].to(device); sk_g = data["sk"].to(device)
    olp_g = data["old_lp"].to(device); adv_g = adv.to(device)
    z_a16 = torch.zeros((N, 16), device=device)
    z_txt = torch.zeros((N, SEM_DIM), device=device)

    if args.mode == "warmup":
        # Phase 1: Emergent Self-Organized Cluster Discovery (ZERO scene labels to router!)
        aw = torch.exp((adv_g * 0.7).clamp(-1.5, 1.8))
        aw = aw / aw.mean()

        cl_prefixes = ("router_", "cluster_", "cl_", "act_in_proj")
        trunk_p = [p for n, p in brain.named_parameters() if not n.startswith(cl_prefixes)]
        cl_p = [p for n, p in brain.named_parameters() if n.startswith(cl_prefixes)]
        opt = torch.optim.AdamW([
            {"params": trunk_p, "lr": args.lr * 0.12},
            {"params": cl_p, "lr": args.lr},
        ], weight_decay=2e-4)

        for ep in range(1, args.epochs + 1):
            brain.train()
            perm = torch.randperm(N, device=device)
            l_act_s = l_reg_s = 0.0; nb = 0
            for st in range(0, N, args.batch_size):
                bi = perm[st : st + args.batch_size]
                if len(bi) < 16: continue
                o = brain.step_clause(rel_g[bi], zs_g[bi], zd_g[bi], a16_g[bi], z_txt[bi], qin_g[bi])
                la = (aw[bi] * (F.cross_entropy(o["mv9"], mv_g[bi], reduction="none") + F.cross_entropy(o["sk7"], sk_g[bi], reduction="none"))).mean()
                lr_org = router_self_org_loss(o["cluster_w"], o["k_norm"], o["cluster_scores"])
                loss = la + 0.55 * lr_org
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.5)
                opt.step()
                l_act_s += float(la.detach()); l_reg_s += float(lr_org.detach()); nb += 1
            if ep == 1 or ep % 4 == 0 or ep == args.epochs:
                print(f"  [WARMUP Ep {ep:2d}/{args.epochs}] act_loss={l_act_s/max(1,nb):.3f} self_org={l_reg_s/max(1,nb):.3f}", flush=True)
        print_emergent_cluster_heatmap(brain, rel_g, zs_g, zd_g, a16_g, qin_g, data["zone"], device)

    else:
        # Phase 2: Pure-Visual Balanced PPO on Emergent Weight Clusters!
        ref_brain = PureHCOM1ClusterBrain().to(device)
        rck = torch.load(args.ref_pt, map_location="cpu", weights_only=False)
        ref_brain.load_state_dict(rck["state_dict"] if "state_dict" in rck else rck, strict=False)
        ref_brain.eval().requires_grad_(False)

        with torch.no_grad():
            be = copy.deepcopy(brain).eval()
            for p in be.parameters(): p.copy_(p.half().float())
            for b in be.buffers():
                if b.is_floating_point(): b.copy_(b.half().float())
            lps, ref_pm_l, ref_ps_l = [], [], []
            for st in range(0, N, 256):
                sl = slice(st, st + 256)
                o = be.step_clause(rel_g[sl], zs_g[sl], zd_g[sl], a16_g[sl], z_txt[sl], qin_g[sl])
                lps.append(F.log_softmax(o["mv9"] / args.temp, -1).gather(1, mv_g[sl].unsqueeze(1)).squeeze(1)
                           + F.log_softmax(o["sk7"] / args.temp, -1).gather(1, sk_g[sl].unsqueeze(1)).squeeze(1))
                ref_a16 = a16_g[sl] if args.ref_uses_a16 else z_a16[sl]
                ro = ref_brain.step_clause(rel_g[sl], zs_g[sl], zd_g[sl], ref_a16, z_txt[sl], qin_g[sl])
                ref_pm_l.append(F.softmax(ro["mv9"] / args.temp, -1))
                ref_ps_l.append(F.softmax(ro["sk7"] / args.temp, -1))
            lp_diff = (torch.cat(lps) - olp_g).abs()
            ref_pm, ref_ps = torch.cat(ref_pm_l), torch.cat(ref_ps_l)
            a16_nz = float((a16_g.abs().sum(dim=-1) > 0).float().mean()) * 100.0
            print(f"[PPO-CLUSTER] zones={torch.bincount(data['zone'], minlength=5).tolist()} rew_sum={data['rew'].sum():+.1f} a16_nz={a16_nz:.1f}% | old_logp diff: mean={lp_diff.mean():.2e} max={lp_diff.max():.2e}", flush=True)
            del be

        # Optional pure-pixel Ladder Common-Sense + Self-Play Anchor Replay (ZERO WRAM/cheats!)
        cs_pack = None
        if args.cs_traj and args.cs_weight > 0.0 and Path(args.cs_traj).exists():
            csd = load_hrld30([Path(args.cs_traj)])
            cs_n = csd["mv"].size(0)
            cs_pack = (
                csd["rel"].to(device), csd["zs"].to(device), csd["zd"].to(device),
                csd["qin"].to(device), csd["mv"].to(device), csd["sk"].to(device),
                csd["a16"].to(device), torch.zeros((cs_n, SEM_DIM), device=device),
            )
            print(f"[PPO-CLUSTER] Loaded pure-pixel common-sense+selfplay pack: N={cs_n} weight={args.cs_weight:.3f}", flush=True)

        # Trunk moves gently (0.30x LR), clusters + act_in_proj adapt (1.0x LR), slot_focus (2.0x LR), hab_mv/hab_sk (10.0x LR)!
        cl_prefixes = ("router_", "cluster_", "cl_", "act_in_proj")
        hab_prefixes = ("hab_mv", "hab_sk")
        trunk_p = [p for n, p in brain.named_parameters() if not n.startswith(cl_prefixes) and not n.startswith(hab_prefixes)]
        focus_p = [p for n, p in brain.named_parameters() if n == "cluster_slot_focus"]
        hab_p = [p for n, p in brain.named_parameters() if n.startswith(hab_prefixes)]
        cl_p = [p for n, p in brain.named_parameters() if n.startswith(cl_prefixes) and n != "cluster_slot_focus"]
        opt = torch.optim.AdamW([
            {"params": trunk_p, "lr": args.lr * 0.30},
            {"params": cl_p, "lr": args.lr},
            {"params": focus_p, "lr": args.lr * 2.0},
            {"params": hab_p, "lr": args.lr * 15.0, "weight_decay": 0.0},
        ], weight_decay=2e-4)

        # If warm-starting from HBRN0003 (zero hab weights), nudge diagonal to -0.02 so -relu(-w) gradient is live at batch 1!
        with torch.no_grad():
            if float(brain.hab_mv.weight.abs().max()) < 1e-6:
                brain.hab_mv.weight.copy_(-0.02 * brain.hab_mv_mask)
            if float(brain.hab_sk.weight.abs().max()) < 1e-6:
                brain.hab_sk.weight.copy_(-0.02 * brain.hab_sk_mask)

        for ep in range(1, args.epochs + 1):
            brain.train()
            perm = torch.randperm(N, device=device)
            kl_s = ent_s = cf_s = cs_s = 0.0; nb = 0
            for st in range(0, N, args.batch_size):
                bi = perm[st : st + args.batch_size]
                if len(bi) < 16: continue
                o = brain.step_clause(rel_g[bi], zs_g[bi], zd_g[bi], a16_g[bi], z_txt[bi], qin_g[bi])
                lm = F.log_softmax(o["mv9"] / args.temp, -1); ls = F.log_softmax(o["sk7"] / args.temp, -1)
                pm, ps = lm.exp(), ls.exp()
                new_lp = lm.gather(1, mv_g[bi].unsqueeze(1)).squeeze(1) + ls.gather(1, sk_g[bi].unsqueeze(1)).squeeze(1)
                ratio = torch.exp((new_lp - olp_g[bi]).clamp(-5.0, 5.0))
                l_ppo = -torch.min(ratio * adv_g[bi], ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * adv_g[bi]).mean()
                # Relax KL anchor smoothly ONLY on genuine stasis steps (hab16 > 0) so habituation can override stuck ref actions!
                hab_mag = F.relu(a16_g[bi] - 1.0).max(dim=-1).values
                kl_w = 1.0 / (1.0 + 2.0 * hab_mag)
                kl_vec = (ref_pm[bi] * (torch.log(ref_pm[bi] + 1e-8) - lm)).sum(-1) + (ref_ps[bi] * (torch.log(ref_ps[bi] + 1e-8) - ls)).sum(-1)
                kl = (kl_w * kl_vec).mean()
                ent = -(pm * lm).sum(-1).mean() - (ps * ls).sum(-1).mean()
                l_org = router_self_org_loss(o["cluster_w"], o["k_norm"], o["cluster_scores"])
                # FIXED bounded slot-focus regularizer: diversity on bounded g_sf in (0,2) + strong restoring barrier!
                sf_w = brain.cluster_slot_focus
                g_sf = 1.0 + sf_w / (1.0 + sf_w.abs())
                l_foc_div = (
                    -0.06 * g_sf.var(dim=0, unbiased=False).mean()
                    + 0.15 * F.relu(sf_w.abs() - 1.2).square().mean()
                    + 0.005 * sf_w.square().mean()
                )
                loss = l_ppo + args.kl_coef * kl - args.ent_coef * ent + 0.18 * l_org + l_foc_div
                if cs_pack is not None:
                    cr, czs, czd, cq, cmv, csk, ca16, ctxt = cs_pack
                    ci = torch.randint(0, cmv.size(0), (min(96, cmv.size(0)),), device=device)
                    co = brain.step_clause(cr[ci], czs[ci], czd[ci], ca16[ci], ctxt[ci], cq[ci])
                    # Mild 1.25x boost on pure UP+walk (instead of 2.0x which caused premature ladder-grabbing!)
                    w_up = torch.where((cmv[ci] == 1) & (csk[ci] == 0), 1.25, 1.0)
                    l_cs = (w_up * (F.cross_entropy(co["mv9"], cmv[ci], reduction="none") + F.cross_entropy(co["sk7"], csk[ci], reduction="none"))).mean()
                    loss = loss + args.cs_weight * l_cs
                    cs_s += float(l_cs.detach())
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.2)
                opt.step()
                with torch.no_grad():
                    # Keep diagonal strictly self-inhibitory in [-1.5, -0.01] and off-diagonal exact 0.0
                    brain.hab_mv.weight.copy_(brain.hab_mv.weight.clamp(-1.5, -0.01) * brain.hab_mv_mask)
                    brain.hab_sk.weight.copy_(brain.hab_sk.weight.clamp(-1.5, -0.01) * brain.hab_sk_mask)
                kl_s += float(kl.detach()); ent_s += float(ent.detach()); cf_s += float(((ratio - 1.0).abs() > args.clip).float().mean()); nb += 1
            hm_d = float(torch.diagonal(brain.hab_mv.weight[:, :9]).mean().detach())
            hs_d = float(torch.diagonal(brain.hab_sk.weight[:, 9:16]).mean().detach())
            print(f"  [PPO-CL Ep {ep}/{args.epochs}] kl={kl_s/max(1,nb):.4f} ent={ent_s/max(1,nb):.3f} clip={cf_s/max(1,nb)*100:.1f}% cs={cs_s/max(1,nb):.3f} |sf|_max={float(brain.cluster_slot_focus.detach().abs().max()):.2f} hab_diag=({hm_d:+.3f},{hs_d:+.3f})", flush=True)
        print_emergent_cluster_heatmap(brain, rel_g, zs_g, zd_g, a16_g, qin_g, data["zone"], device)

    out_pt = Path(args.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in brain.state_dict().items()}}, out_pt)
    s_rel, s_zs, s_zd, s_a16, s_txt, s_q = load_parity_inputs(Path(args.parity_ref))
    export_hbrn3_fp16_and_parity(brain, Path(args.out_hbrn), s_rel, s_zs, s_zd, s_a16, s_txt, s_q)
    print(f"[HCOM1-CLUSTER DONE] Total time={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
