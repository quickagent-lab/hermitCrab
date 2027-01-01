#!/usr/bin/env python3
"""HBRN0012: Pure Predictive World-Operator & Causal Reasoning Trainer (ZERO PPO! ZERO Hand-Crafted Rewards!).

Philosophy ("一切皆推理"):
  - Every game observation, action, and feedback event (visual motion, enemy hit, HP drop, life drop, Game Over,
    zero-work stasis, breakthrough) is treated uniformly as a SENTENCE in a causal stream.
  - The loss returns 100% to two fundamental questions:
      1) Did the 8x8 Non-Commutative World Operator PREDICT the next state & future consequences accurately?
      2) Given the SAME situation S_0 and different action sentences A^(1) vs A^(2), can the brain REASON
         which action causes life-drop / Game Over / damage / zero-work and which action survives & advances?
  - ZERO Softmax, ZERO PPO policy-gradient / clipped rewards, ZERO hardcoded NES coordinates or rules.
  - Strict anti-leakage: internal val split selects `best_state`; frozen blind trajectory (`it241`) AND
    held-out unseen Same-S0 counterfactual groups are evaluated ONLY after training completes!
"""
import argparse
import copy
import math
import random
import struct
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_hcom1_cluster_a100 import (
    PureHCOM1ClusterBrain,
    D,
    SEM_DIM,
    KV_RAW_DIM,
    SPAN_L0_WIN,
    SPAN_L1_LEN,
    SPAN_L1_MAX,
    SPAN_L2_LEN,
    SPAN_L2_MAX,
    load_compat_sd,
    load_parity_inputs,
    export_hbrn12_fp16_and_parity,
    build_causal_kv_tensors,
)
from ppo_hcom1_dual30_a100 import load_hrld30


OUT_NAMES = ["life_drop", "term_urg", "hp_drop", "multi_hit", "score_hit", "goal_prog", "zero_work", "breakthrough"]


def auroc_t(y_true: torch.Tensor, y_score: torch.Tensor) -> float:
    yt = y_true.detach().cpu().float().tolist()
    ys = y_score.detach().cpu().float().tolist()
    pairs = sorted(zip(ys, yt), key=lambda x: x[0])
    n = len(pairs)
    n_pos = sum(1 for _, y in pairs if y >= 0.5)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum_pos = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] >= 0.5:
                rank_sum_pos += avg_r
        i = j
    return float((rank_sum_pos - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def extract_dataset_features(
    paths: list[Path],
    brain: PureHCOM1ClusterBrain,
    device: torch.device,
    is_cf_pack: bool = False,
    tag: str = "traj",
):
    """Run frozen HBRN0011 trunk ONCE to extract (sit_in[N,256], gx_gap[N,64], a16[N,16], dxa[N,64], xd_next[N,64],
    y_out8[N,8], m_out8[N,8], valid_next[N], group_ids[N], step_in_br[N], is_post_fork[N])."""
    all_sit_in, all_gap, all_a16, all_dxa, all_xdn = [], [], [], [], []
    all_y8, all_m8, all_vnext = [], [], []
    all_gid, all_tbr, all_post, all_ep = [], [], [], []
    gid_offset = 0
    ep_offset = 0

    for p in paths:
        d = load_hrld30([p])
        raw_bytes = p.read_bytes() if is_cf_pack else None
        N = d["mv"].size(0)
        if N < 4:
            continue
        ev5 = d["ev5"]  # [N, 5]: [sc_chg, flash, hp_drop_bars/4, lv_drop, ...]
        has_ev5 = bool((ev5[:, 0] > 0).any() or (ev5[:, 2] > 0).any() or (ev5[:, 3] > 0).any())
        tok_all, meta_all, _, _, _, _, _, xa_all, xd_all, _ = build_causal_kv_tensors(d, brain, device)

        # Build Span-RAG L0+L1+L2 lookup and run frozen HBRN0011 trunk to get exact (x_think, x_act, ctx_raw, gx_a, gx_gap)
        ep_l = d["ep"].tolist()
        st_l = d["step"].tolist()
        done_l = d["done"].tolist()
        rew_l = d["rew"].tolist()
        mv_l = d["mv"].tolist()
        sk_l = d["sk"].tolist()

        spans = []
        s0 = 0
        for i in range(1, N):
            if ep_l[i] != ep_l[i - 1] or st_l[i] <= st_l[i - 1]:
                spans.append((s0, i))
                s0 = i
        spans.append((s0, N))

        # Precompute Span-RAG L1/L2 tokens per span identically to train_hcom1_cluster_a100.py / Rust
        sit_in_buf = torch.zeros((N, D * 4), dtype=torch.float32)
        gap_buf = torch.zeros((N, D), dtype=torch.float32)
        a16_buf = torch.zeros((N, 16), dtype=torch.float32)
        dxa_buf = torch.zeros((N, D), dtype=torch.float32)
        xdn_buf = torch.zeros((N, D), dtype=torch.float32)
        y8_buf = torch.zeros((N, 8), dtype=torch.float32)
        m8_buf = torch.zeros((N, 8), dtype=torch.float32)
        vnext_buf = torch.zeros(N, dtype=torch.float32)
        gid_buf = torch.full((N,), -1, dtype=torch.long)
        tbr_buf = torch.zeros(N, dtype=torch.long)
        post_buf = torch.zeros(N, dtype=torch.bool)
        ep_buf = torch.zeros(N, dtype=torch.long)

        # Build L0+L1+L2 KV windows in batches per span using frozen HBRN0011 encoder
        brain.eval()
        with torch.no_grad():
            # Precompute gx_b for Goal-Aligned Progress computation
            gb_l = []
            for st in range(0, N, 512):
                gb_l.append(brain.goal_step_op(xa_all[st : min(st + 512, N)].to(device)).cpu())
            gb_all = torch.cat(gb_l, dim=0)
            ggap_all = gb_all - xa_all

            # Encode L0 atomic (K, V) once for speed
            K0_l, V0_l = [], []
            for st in range(0, N, 1024):
                k0, v0 = brain.kv_encode_tok(tok_all[st : min(st + 1024, N)].to(device))
                K0_l.append(k0.cpu()); V0_l.append(v0.cpu())
            K0_all = torch.cat(K0_l, dim=0)
            V0_all = torch.cat(V0_l, dim=0)

            rel_all = d["rel"]
            zs_all = d["zs"]
            zd_all = d["zd"]
            a16_in_all = d["a16"]
            qin_all = d["qin"]
            txt_zero = torch.zeros((512, SEM_DIM), device=device)

            # Build per-span Span-RAG summary tokens (L1=16, L2=64) identically to Rust `SpanCondenserAcc`
            eye8_c = torch.eye(8)
            for sp_idx, (a, b) in enumerate(spans):
                L = b - a
                if L < 2:
                    continue
                # Construct L1 & L2 span tokens for this span
                l1_list = []  # (end_local_step, K[64], V[64])
                l2_list = []
                for span_len, out_list in ((SPAN_L1_LEN, l1_list), (SPAN_L2_LEN, l2_list)):
                    n_chunks = (L - 1) // span_len
                    if n_chunks <= 0:
                        continue
                    stoks = torch.zeros((n_chunks, KV_RAW_DIM), dtype=torch.float32)
                    ends = []
                    for ci in range(n_chunks):
                        c0 = a + ci * span_len
                        c1 = c0 + span_len  # end_xa is at c1
                        xa_s = xa_all[c0]
                        xa_e = xa_all[c1]
                        # Peak dynamic delta step inside chunk
                        best_d2 = -1.0
                        best_xd = xd_all[c0 + 1]
                        a16_sum = torch.zeros(16)
                        for kk in range(c0, c1):
                            dd = xd_all[kk + 1] - xd_all[kk]
                            d2 = float((dd * dd).sum())
                            if d2 > best_d2:
                                best_d2 = d2
                                best_xd = xd_all[kk + 1]
                            a16_sum[min(8, mv_l[kk])] += 1.0
                            a16_sum[9 + min(6, sk_l[kk])] += 1.0
                        # Non-Commutative 8x8 Lie Commutator: 2*(X_e X_s^T - X_s X_e^T)
                        Xs = xa_s.view(8, 8); Xe = xa_e.view(8, 8)
                        comm = 2.0 * (Xe @ Xs.t() - Xs @ Xe.t()).reshape(D)
                        r_c = math.sqrt(float((comm * comm).sum()) + 1e-8)
                        comm = comm * (2.0 / (r_c + 2.0))
                        stoks[ci, 0:D] = xa_s
                        stoks[ci, D:2*D] = xa_e - xa_s
                        stoks[ci, 2*D:3*D] = best_xd
                        stoks[ci, 3*D:4*D] = comm
                        stoks[ci, 4*D:4*D+16] = a16_sum / float(span_len)
                        ends.append(ci * span_len + span_len - 1)
                    ks, vs = brain.span_encode_tok(stoks.to(device))
                    ks = ks.cpu(); vs = vs.cpu()
                    for ci, end_loc in enumerate(ends):
                        out_list.append((end_loc, ks[ci], vs[ci]))

                # Forward frozen HBRN0011 in chunks of 128 across this span with exact L0+L1+L2 Span-RAG!
                # First compute x_think & gx_a for all steps in span
                rel_s = rel_all[a:b].to(device)
                zs_s = zs_all[a:b].to(device)
                zd_s = zd_all[a:b].to(device)
                a16_s = a16_in_all[a:b].to(device)
                qin_s = qin_all[a:b].to(device)
                # Compute ctx_raw per step cleanly on GPU using pre-encoded K0, V0, L1, L2
                s_sem = (brain.vis_sta_proj(zs_s) + brain.vis_dyn_proj(zd_s))
                r_sm = torch.sqrt((s_sem * s_sem).sum(dim=-1, keepdim=True) + 1e-8)
                s_sem = s_sem * (2.0 / (r_sm + 2.0))
                s_hist = brain.act_in_proj(a16_s.clamp(0.0, 1.0)) + brain.q_in_proj(qin_s)
                r_sh = torch.sqrt((s_hist * s_hist).sum(dim=-1, keepdim=True) + 1e-8)
                s_hist = s_hist * (2.0 / (r_sh + 2.0))
                slots10 = torch.cat([rel_s, s_sem.unsqueeze(1), s_hist.unsqueeze(1)], dim=1)
                g0 = brain.goal_init.expand(L, -1) + qin_s
                r_g0 = torch.sqrt((g0 * g0).sum(dim=-1, keepdim=True) + 1e-8)
                g0 = g0 * (2.0 / (r_g0 + 2.0))
                x_think = brain.think_layer(g0, slots10)  # [L, 64]
                gx_a_s = xa_all[a:b].to(device)           # [L, 64]
                gx_b_s = gb_all[a:b].to(device)
                gx_gap_s = ggap_all[a:b].to(device)

                # Compute Q once for all L steps in span!
                Q_all = brain.ctx_q_proj(torch.cat([x_think, gx_a_s], dim=-1))
                Q_all = Q_all / torch.sqrt((Q_all * Q_all).sum(dim=-1, keepdim=True) + 1e-6)
                Q_all = Q_all.view(L, 4, 16)  # [L, 4, 16]

                # Build unified KV pool for this span: all L0 + L1 + L2 tokens!
                # L0 token at local idx k was pushed at step k+1 (available to step t iff k < t and t - k <= 32)
                K0_sp = K0_all[a:b].to(device)  # [L, 64]
                V0_sp = V0_all[a:b].to(device)
                n_l1 = len(l1_list); n_l2 = len(l2_list)
                K1_sp = torch.stack([x[1] for x in l1_list], dim=0).to(device) if n_l1 > 0 else torch.zeros((0, D), device=device)
                V1_sp = torch.stack([x[2] for x in l1_list], dim=0).to(device) if n_l1 > 0 else torch.zeros((0, D), device=device)
                e1_t = torch.tensor([x[0] for x in l1_list], dtype=torch.long, device=device) if n_l1 > 0 else torch.zeros(0, dtype=torch.long, device=device)
                K2_sp = torch.stack([x[1] for x in l2_list], dim=0).to(device) if n_l2 > 0 else torch.zeros((0, D), device=device)
                V2_sp = torch.stack([x[2] for x in l2_list], dim=0).to(device) if n_l2 > 0 else torch.zeros((0, D), device=device)
                e2_t = torch.tensor([x[0] for x in l2_list], dtype=torch.long, device=device) if n_l2 > 0 else torch.zeros(0, dtype=torch.long, device=device)

                K_pool = torch.cat([K0_sp, K1_sp, K2_sp], dim=0).view(-1, 4, 16)  # [P, 4, 16]
                V_pool = torch.cat([V0_sp, V1_sp, V2_sp], dim=0).view(-1, 4, 16)  # [P, 4, 16]
                # Entry step index for age calculation & causality mask
                t_steps = torch.arange(L, device=device)
                p_step = torch.cat([t_steps, e1_t, e2_t], dim=0)  # [P]
                p_lvl = torch.cat([
                    torch.zeros(L, dtype=torch.long, device=device),
                    torch.ones(n_l1, dtype=torch.long, device=device),
                    torch.full((n_l2,), 2, dtype=torch.long, device=device),
                ], dim=0)  # [P]

                # Causal Span-RAG attention over all L steps in parallel (fast on A100!)
                # Mask: entry m visible at query t iff:
                #   lvl==0: 1 <= t - p_step[m] <= SPAN_L0_WIN
                #   lvl==1: p_step[m] < t  (and keep at most SPAN_L1_MAX most recent)
                #   lvl==2: p_step[m] < t  (and keep at most SPAN_L2_MAX most recent)
                dt = t_steps.unsqueeze(1) - p_step.unsqueeze(0)  # [L, P]
                is_l0 = (p_lvl == 0).unsqueeze(0)
                is_l1 = (p_lvl == 1).unsqueeze(0)
                is_l2 = (p_lvl == 2).unsqueeze(0)
                vis = (
                    (is_l0 & (dt >= 1) & (dt <= SPAN_L0_WIN))
                    | (is_l1 & (dt >= 1) & (dt <= SPAN_L1_MAX * SPAN_L1_LEN))
                    | (is_l2 & (dt >= 1) & (dt <= SPAN_L2_MAX * SPAN_L2_LEN))
                ).float()  # [L, P]
                age = torch.log1p(dt.clamp(min=0).float()) / 6.0  # [L, P]
                # Q_all: [L, 4, 16], K_pool: [P, 4, 16] -> dots: [L, P, 4]
                dots = torch.einsum("lhd,phd->lph", Q_all, K_pool)
                lb = brain.span_level_bias[p_lvl].unsqueeze(0)  # [1, P, 4]
                sc = F.relu(
                    dots
                    + brain.ctx_age_slope.view(1, 1, 4) * age.unsqueeze(-1)
                    + brain.ctx_head_bias.view(1, 1, 4)
                    + lb
                ).square() * vis.unsqueeze(-1)
                w_att = sc / (sc.sum(dim=1, keepdim=True) + 1e-4)  # [L, P, 4]
                pooled = torch.einsum("lph,phd->lhd", w_att, V_pool).reshape(L, D)
                ctx_raw = brain.ctx_o_proj(pooled)
                rc = torch.sqrt((ctx_raw * ctx_raw).sum(dim=-1, keepdim=True) + 1e-8)
                ctx_raw = ctx_raw * (2.0 / (rc + 2.0))

                # Complete frozen HBRN0011 act_layer forward to get exact x_act
                q_ctx = brain.router_q(x_think)
                q_ctx = q_ctx / torch.sqrt((q_ctx * q_ctx).sum(dim=-1, keepdim=True) + 1e-6)
                kn = brain.cluster_keys / torch.sqrt((brain.cluster_keys * brain.cluster_keys).sum(dim=-1, keepdim=True) + 1e-6)
                c_acts = F.relu(q_ctx @ kn.t() + brain.cluster_bias.unsqueeze(0)).square()
                w_cl = c_acts / (c_acts.sum(dim=-1, keepdim=True) + 1e-4)
                ds = w_cl @ brain.cluster_slot_focus
                g_slot = 1.0 + ds / (1.0 + ds.abs())
                slots_vis_foc = rel_s * g_slot.unsqueeze(-1)

                z_v = brain.v_basis_in(slots_vis_foc)
                zu_v = z_v / torch.sqrt((z_v * z_v).sum(dim=-1, keepdim=True) + 1e-6)
                gram = torch.matmul(zu_v, zu_v.transpose(1, 2))
                pair_g = F.relu(gram[:, brain.v_pair_i, brain.v_pair_j]).square()
                qk_v = F.relu((brain.v_k_gate(slots_vis_foc) * brain.v_q_gate(x_think).unsqueeze(1)).sum(-1) / math.sqrt(D))
                pw_raw = pair_g * (0.25 + qk_v[:, brain.v_pair_i] * qk_v[:, brain.v_pair_j])
                pw = pw_raw / (pw_raw.sum(dim=-1, keepdim=True) + 1e-6)
                zi = z_v[:, brain.v_pair_i, :]; zj = z_v[:, brain.v_pair_j, :]
                ap, an = F.relu(zi), F.relu(-zi); cp, cn = F.relu(zj), F.relu(-zj)
                ip = (2.0 * ap * cp) / (ap + cp + 1e-4); in_ = (2.0 * an * cn) / (an + cn + 1e-4)
                z_inter = ip - in_
                z_diff = (F.relu(ap - ip) + F.relu(cp - ip)) - (F.relu(an - in_) + F.relu(cn - in_))
                z_b = (z_inter * pw.unsqueeze(-1)).sum(dim=1)
                z_d = ((z_diff - F.relu(brain.v_repel_b) * z_inter) * pw.unsqueeze(-1)).sum(dim=1)
                z_all_b = z_inter.max(dim=1).values
                z_pur = (F.relu(F.relu(z_v) - F.relu(z_all_b).unsqueeze(1)) - F.relu(F.relu(-z_v) - F.relu(-z_all_b).unsqueeze(1))).sum(dim=1)
                def sc64(t):
                    r = torch.sqrt((t * t).sum(dim=-1, keepdim=True) + 1e-8)
                    return t * (2.0 / (r + 2.0))
                e_b = sc64(brain.v_basis_out(z_b)); e_d = sc64(brain.v_basis_out(z_d)); e_pur = sc64(brain.v_basis_out(z_pur))
                g_sub = brain.v_sub_gate / (1.0 + brain.v_sub_gate.abs())
                sub_slots = torch.stack([g_sub[0] * e_b, g_sub[1] * e_d, g_sub[2] * e_pur], dim=1)
                g_ltm = brain.ltm_ctx_gate / (1.0 + brain.ltm_ctx_gate.abs())
                s_ltm = g_ltm * sc64(brain.ltm_slot_proj(torch.zeros((L, 32), device=device)))
                g_goal = brain.goal_slot_gate / (1.0 + brain.goal_slot_gate.abs())
                s_goal_b = g_goal[0] * sc64(brain.goal_b_proj(gx_b_s))
                s_goal_gap = g_goal[1] * sc64(brain.goal_gap_proj(gx_gap_s))
                g_kv = brain.ctx_kv_gate / (1.0 + brain.ctx_kv_gate.abs())
                s_ctx_kv = g_kv * ctx_raw
                slots_foc = torch.cat([
                    slots_vis_foc, s_sem.unsqueeze(1), s_hist.unsqueeze(1), sub_slots,
                    s_ltm.unsqueeze(1), s_goal_b.unsqueeze(1), s_goal_gap.unsqueeze(1), s_ctx_kv.unsqueeze(1),
                ], dim=1)
                x_act = brain.act_layer(x_think, slots_foc)

                sit_in_buf[a:b] = torch.cat([x_think, x_act, ctx_raw, gx_a_s], dim=-1).cpu()
                gap_buf[a:b] = ggap_all[a:b]

                # Action one-hot & multi-scale physical targets: 4-step static Δxa + 1-step dynamic xd_next!
                for i in range(a, b):
                    a16_buf[i, min(8, mv_l[i])] = 1.0
                    a16_buf[i, 9 + min(6, sk_l[i])] = 1.0
                    if i + 1 < b:
                        dxa_buf[i] = xa_all[min(b - 1, i + 4)] - xa_all[i]
                        xdn_buf[i] = xd_all[i + 1]
                        vnext_buf[i] = 1.0

                # Objective Future Consequence Sentences (pure world facts!)
                ev_sp = ev5[a:b]
                end_is_go = (done_l[b - 1] > 0.5) and (rew_l[b - 1] < 0.0)
                end_is_s2 = (done_l[b - 1] > 0.5) and (rew_l[b - 1] > 50.0)
                xa_sp = xa_all[a:b]
                gap_sp = ggap_all[a:b]
                gap_norm_sp = gap_sp / (gap_sp.norm(dim=-1, keepdim=True) + 1e-6)

                lv_ev = (ev_sp[:, 3] > 0.5).float()
                if end_is_go:
                    lv_ev[-1] = 1.0  # Final life lost = Game Over!
                hp_ev = (ev_sp[:, 2] > 0.05).float()
                sc_ev = (ev_sp[:, 0] > 0.5).float()

                fork_st = int(round(struct.unpack_from("<f", raw_bytes, 12 + a * 3568 + 3556)[0])) if (is_cf_pack and raw_bytes is not None and 12 + a * 3568 + 3560 <= len(raw_bytes)) else 0
                raw_gid = (ep_l[a] >> 8) if is_cf_pack else -1
                cur_ep = ep_offset + sp_idx

                for loc in range(L):
                    gi = a + loc
                    ep_buf[gi] = cur_ep
                    if is_cf_pack:
                        gid_buf[gi] = gid_offset + raw_gid
                        tbr_buf[gi] = loc - fork_st
                        post_buf[gi] = (loc >= fork_st)

                    # [0] life_drop within next 14 clauses
                    h_lv = min(L, loc + 14)
                    has_lv_fut = float(lv_ev[loc:h_lv].max()) > 0.5
                    y8_buf[gi, 0] = 1.0 if has_lv_fut else 0.0
                    m8_buf[gi, 0] = 1.0 if (has_ev5 or end_is_go) else 0.0

                    # [1] term_urg (causal time-to-GameOver proximity: exp(-(t_go - t) / 18.0))
                    if end_is_go:
                        y8_buf[gi, 1] = math.exp(-float((L - 1) - loc) / 18.0)
                    else:
                        y8_buf[gi, 1] = 0.0
                    m8_buf[gi, 1] = 1.0

                    # [2] hp_drop within next 10 clauses
                    h_hp = min(L, loc + 10)
                    y8_buf[gi, 2] = 1.0 if float(hp_ev[loc:h_hp].max()) > 0.5 else 0.0
                    m8_buf[gi, 2] = 1.0 if has_ev5 else 0.0

                    # [3] multi_hit (>=2 hp drops within next 16 clauses)
                    h_mh = min(L, loc + 16)
                    y8_buf[gi, 3] = 1.0 if float(hp_ev[loc:h_mh].sum()) >= 2.0 else 0.0
                    m8_buf[gi, 3] = 1.0 if has_ev5 else 0.0

                    # [4] score_hit within next 8 clauses
                    h_sc = min(L, loc + 8)
                    y8_buf[gi, 4] = 1.0 if float(sc_ev[loc:h_sc].max()) > 0.5 else 0.0
                    m8_buf[gi, 4] = 1.0 if has_ev5 else 0.0

                    # [5] goal_prog: multi-horizon goal-aligned forward visual progress (6..24 clauses, zero if dying!)
                    best_help = -1.0
                    for hh in (6, 14, 24):
                        if loc + hh < L:
                            dv = xa_sp[loc + hh] - xa_sp[loc]
                            h_val = float((dv * gap_norm_sp[loc]).sum())
                            if h_val > best_help:
                                best_help = h_val
                    if best_help > -0.5:
                        y_pg = max(0.0, min(1.0, best_help / 0.35))
                        if has_lv_fut:
                            y_pg = 0.0
                        y8_buf[gi, 5] = y_pg
                        m8_buf[gi, 5] = 1.0

                    # [6] zero_work: 10-clause stasis with ZERO combat
                    if loc + 10 < L:
                        no_combat = (not has_ev5) or (
                            float(sc_ev[loc : loc + 10].sum()) == 0.0
                            and float(hp_ev[loc : loc + 10].sum()) == 0.0
                            and float(lv_ev[loc : loc + 10].sum()) == 0.0
                        )
                        diffs = (xa_sp[loc + 1 : loc + 11] - xa_sp[loc : loc + 1]).norm(dim=-1)
                        d_max = float(diffs.max())
                        d_end = float(diffs[-1])
                        is_zw = no_combat and (d_max < 0.34) and (d_end < 0.24)
                        y8_buf[gi, 6] = 1.0 if is_zw else 0.0
                        m8_buf[gi, 6] = 1.0

                    # [7] breakthrough: Stage-2 clear within 36 clauses OR large goal-aligned breakthrough without death
                    is_s2_near = end_is_s2 and ((L - 1 - loc) <= 36)
                    is_big_prog = (best_help >= 0.26) and (not has_lv_fut)
                    y8_buf[gi, 7] = 1.0 if (is_s2_near or is_big_prog) else 0.0
                    m8_buf[gi, 7] = 1.0 if (loc + 14 < L or end_is_s2) else 0.0

        all_sit_in.append(sit_in_buf)
        all_gap.append(gap_buf)
        all_a16.append(a16_buf)
        all_dxa.append(dxa_buf)
        all_xdn.append(xdn_buf)
        all_y8.append(y8_buf)
        all_m8.append(m8_buf)
        all_vnext.append(vnext_buf)
        all_gid.append(gid_buf)
        all_tbr.append(tbr_buf)
        all_post.append(post_buf)
        all_ep.append(ep_buf)
        if is_cf_pack:
            gid_offset = int(gid_buf.max().item()) + 1
        ep_offset += len(spans)
        pos_str = " ".join(f"{OUT_NAMES[k][:4]}={int((y8_buf[:,k]*m8_buf[:,k]>0.5).sum())}" for k in range(8))
        print(f"  [LOAD {tag}] {p.name}: N={N} spans={len(spans)} ev5={int(has_ev5)} | {pos_str}", flush=True)

    return {
        "sit_in": torch.cat(all_sit_in, dim=0),
        "gap": torch.cat(all_gap, dim=0),
        "a16": torch.cat(all_a16, dim=0),
        "dxa": torch.cat(all_dxa, dim=0),
        "xdn": torch.cat(all_xdn, dim=0),
        "y8": torch.cat(all_y8, dim=0),
        "m8": torch.cat(all_m8, dim=0),
        "vnext": torch.cat(all_vnext, dim=0),
        "gid": torch.cat(all_gid, dim=0),
        "tbr": torch.cat(all_tbr, dim=0),
        "post": torch.cat(all_post, dim=0),
        "ep": torch.cat(all_ep, dim=0),
    }


def build_cf_pairs(ds: dict, allowed_gids: set[int], max_t_off: int = 12, max_pairs_per_gid_head: int = 400):
    """Build Same-S0 Counterfactual Action-Reasoning Pairs (idx_pos, idx_neg, head_k) where BOTH samples share
    identical/near-identical S0 fork state (`gid`, same `tbr < max_t_off`), took DIFFERENT actions, and produced
    DIFFERENT real objective consequences!"""
    gid = ds["gid"].tolist()
    tbr = ds["tbr"].tolist()
    post = ds["post"].tolist()
    a16 = ds["a16"].tolist()
    y8 = ds["y8"].tolist()
    m8 = ds["m8"].tolist()

    buckets: dict[tuple[int, int], list[int]] = {}
    for i in range(len(gid)):
        g = int(gid[i])
        if g < 0 or g not in allowed_gids or not post[i]:
            continue
        t = int(tbr[i])
        if 0 <= t < max_t_off:
            buckets.setdefault((g, t), []).append(i)

    head_specs = [(0, 0.5), (1, 0.15), (2, 0.5), (3, 0.5), (4, 0.5), (5, 0.22), (6, 0.5), (7, 0.5)]
    pairs_i, pairs_j, pairs_k = [], [], []
    per_head_cnt = [0] * 8
    rng = random.Random(20270102)

    for g in sorted(allowed_gids):
        for k, min_d in head_specs:
            g_pairs = []
            for t in range(max_t_off):
                idxs = buckets.get((g, t))
                if not idxs or len(idxs) < 2:
                    continue
                valid = [idx for idx in idxs if m8[idx][k] > 0.5]
                if len(valid) < 2:
                    continue
                for a_pos in range(len(valid)):
                    ia = valid[a_pos]
                    ya = y8[ia][k]
                    for b_pos in range(a_pos + 1, len(valid)):
                        ib = valid[b_pos]
                        yb = y8[ib][k]
                        if abs(ya - yb) < min_d:
                            continue
                        if a16[ia] == a16[ib]:
                            continue
                        if ya > yb:
                            g_pairs.append((ia, ib))
                        else:
                            g_pairs.append((ib, ia))
            if len(g_pairs) > max_pairs_per_gid_head:
                g_pairs = rng.sample(g_pairs, max_pairs_per_gid_head)
            for ia, ib in g_pairs:
                pairs_i.append(ia); pairs_j.append(ib); pairs_k.append(k)
                per_head_cnt[k] += 1

    return (
        torch.tensor(pairs_i, dtype=torch.long),
        torch.tensor(pairs_j, dtype=torch.long),
        torch.tensor(pairs_k, dtype=torch.long),
        per_head_cnt,
    )


def wm_forward_from_sitin(brain: PureHCOM1ClusterBrain, sit_in: torch.Tensor, gap: torch.Tensor, a16: torch.Tensor):
    h_sit = brain.wm_sit_proj(sit_in)
    h_sit = h_sit / torch.sqrt((h_sit * h_sit).sum(dim=-1, keepdim=True) + 1e-6)
    return brain.world_predict(h_sit, gap, a16)


@torch.no_grad()
def evaluate_world_reasoner(
    brain: PureHCOM1ClusterBrain,
    ds: dict,
    idxs: torch.Tensor,
    cf_pairs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    cf_ds: dict | None,
    device: torch.device,
    label: str,
):
    brain.eval()
    N = idxs.numel()
    preds_p8 = []
    dxa_cos_l = []
    dxa_fake_gap_l = []
    for st in range(0, N, 1024):
        bi = idxs[st : st + 1024]
        si = ds["sit_in"][bi].to(device)
        gp = ds["gap"][bi].to(device)
        a16 = ds["a16"][bi].to(device)
        dxa_t = ds["dxa"][bi].to(device)
        vn = ds["vnext"][bi].to(device) > 0.5
        dxa_p, xdn_p, p8, _ = wm_forward_from_sitin(brain, si, gp, a16)
        preds_p8.append(p8.cpu())
        if vn.any():
            xdn_t = ds["xdn"][bi].to(device)
            e_real = (dxa_p[vn] - dxa_t[vn]).square().mean(dim=-1) + (xdn_p[vn] - xdn_t[vn]).square().mean(dim=-1)
            perm = torch.roll(a16, shifts=17, dims=0)
            dxa_f, xdn_f, _, _ = wm_forward_from_sitin(brain, si, gp, perm)
            e_fake = (dxa_f[vn] - dxa_t[vn]).square().mean(dim=-1) + (xdn_f[vn] - xdn_t[vn]).square().mean(dim=-1)
            dxa_fake_gap_l.append((e_fake > e_real).float().cpu())
            c = F.cosine_similarity(dxa_p[vn], dxa_t[vn], dim=-1)
            dxa_cos_l.append(c.cpu())

    P8 = torch.cat(preds_p8, dim=0)
    Y8 = ds["y8"][idxs]
    M8 = ds["m8"][idxs]
    aucs = []
    valid_aucs_sel = []
    for k in range(8):
        m = M8[:, k] > 0.5
        n_pos_k = int((Y8[m, k] >= 0.5).sum()) if m.any() else 0
        auc = auroc_t(Y8[m, k], P8[m, k]) if m.any() else float("nan")
        aucs.append(auc)
        if not math.isnan(auc) and n_pos_k >= 20:
            valid_aucs_sel.append(auc)
    act_sens_acc = float(torch.cat(dxa_fake_gap_l).mean()) if dxa_fake_gap_l else float("nan")
    dxa_cos = float(torch.cat(dxa_cos_l).mean()) if dxa_cos_l else float("nan")

    cf_accs = [float("nan")] * 8
    cf_overall = float("nan")
    if cf_pairs is not None and cf_ds is not None and cf_pairs[0].numel() > 0:
        pi, pj, pk = cf_pairs
        M = pi.numel()
        wins = []
        for st in range(0, M, 2048):
            bi = pi[st : st + 2048]; bj = pj[st : st + 2048]; bk = pk[st : st + 2048].to(device)
            _, _, p8i, _ = wm_forward_from_sitin(brain, cf_ds["sit_in"][bi].to(device), cf_ds["gap"][bi].to(device), cf_ds["a16"][bi].to(device))
            _, _, p8j, _ = wm_forward_from_sitin(brain, cf_ds["sit_in"][bj].to(device), cf_ds["gap"][bj].to(device), cf_ds["a16"][bj].to(device))
            vi = p8i.gather(1, bk.unsqueeze(1)).squeeze(1)
            vj = p8j.gather(1, bk.unsqueeze(1)).squeeze(1)
            wins.append((vi > vj).float().cpu())
        W = torch.cat(wins, dim=0)
        cf_overall = float(W.mean())
        for k in range(8):
            mk = pk == k
            if mk.any():
                cf_accs[k] = float(W[mk].mean())

    auc_str = " ".join(f"{OUT_NAMES[k][:4]}={aucs[k]:.3f}" if not math.isnan(aucs[k]) else f"{OUT_NAMES[k][:4]}=nan" for k in range(8))
    cf_str = " ".join(f"{OUT_NAMES[k][:4]}={cf_accs[k]*100:.1f}%" for k in range(8) if not math.isnan(cf_accs[k]))
    print(f"  [{label}] AUROC: {auc_str} | dxa_cos={dxa_cos:.3f} act_sens={act_sens_acc*100:.1f}%", flush=True)
    if not math.isnan(cf_overall):
        print(f"  [{label}] Same-S0 CF-Rank ({cf_overall*100:.1f}%): {cf_str}", flush=True)
    # Composite internal-val score (pure prediction + counterfactual reasoning accuracy, ignoring tiny n_pos<20 noise!)
    mean_auc = sum(valid_aucs_sel) / max(1, len(valid_aucs_sel))
    score = mean_auc + (0.65 * cf_overall if not math.isnan(cf_overall) else 0.0)
    return score, aucs, cf_accs, cf_overall, act_sens_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pt", type=Path, required=True)
    ap.add_argument("--traj", type=Path, nargs="+", required=True)
    ap.add_argument("--cf-pack", type=Path, nargs="+", default=[])
    ap.add_argument("--blind-traj", type=Path, nargs="+", required=True)
    ap.add_argument("--parity-ref", type=Path, required=True)
    ap.add_argument("--out-pt", type=Path, required=True)
    ap.add_argument("--out-hbrn", type=Path, required=True)
    ap.add_argument("--k-clusters", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20270102)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[HBRN0012-WORLD-REASON] device={device} init={args.init_pt} epochs={args.epochs} lr={args.lr}", flush=True)

    brain = PureHCOM1ClusterBrain(k_clusters=args.k_clusters).to(device)
    sd = torch.load(args.init_pt, map_location="cpu", weights_only=True)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    elif "model" in sd:
        sd = sd["model"]
    res = load_compat_sd(brain, sd)
    non_wm_missing = [k for k in res.missing_keys if not k.startswith("wm_")]
    print(f"  [LOAD-INIT] loaded={len(sd)} missing_wm={len(res.missing_keys)-len(non_wm_missing)} missing_non_wm={non_wm_missing}", flush=True)
    assert len(non_wm_missing) == 0, f"CRITICAL: HBRN0011 trunk failed to load! missing={non_wm_missing}"
    brain.to(device)

    # Freeze HBRN0011 trunk cleanly so Action Hippocampus has ZERO forgetting and World-Operator trains purely on prediction+reasoning!
    wm_names = ("wm_sit_proj", "wm_act_ml", "wm_act_mr", "wm_fuse", "wm_fc1", "wm_dxa", "wm_xd_next", "wm_out8")
    wm_params = []
    for n, p in brain.named_parameters():
        if any(n.startswith(w + ".") for w in wm_names):
            p.requires_grad_(True)
            wm_params.append(p)
        else:
            p.requires_grad_(False)
    print(f"  [STAGE-W] Trainable World-Operator params: {sum(p.numel() for p in wm_params):,} ({sum(p.numel() for p in wm_params)*2/1024:.1f} KB FP16)", flush=True)

    t0 = time.time()
    ds_traj = extract_dataset_features(args.traj, brain, device, is_cf_pack=False, tag="TRAJ")
    ds_cf = extract_dataset_features(args.cf_pack, brain, device, is_cf_pack=True, tag="CF") if args.cf_pack else None
    ds_blind = extract_dataset_features(args.blind_traj, brain, device, is_cf_pack=False, tag="BLIND")
    print(f"  [FEATURES READY in {time.time()-t0:.1f}s]", flush=True)

    # Strict Train / Internal-Val / Blind-Unseen-S0 split (ZERO leakage!)
    eps_u = torch.unique(ds_traj["ep"]).tolist()
    rng_sp = random.Random(args.seed)
    rng_sp.shuffle(eps_u)
    n_val_ep = max(2, int(round(0.15 * len(eps_u))))
    val_eps = set(eps_u[:n_val_ep])
    tr_traj_idx = torch.tensor([i for i, e in enumerate(ds_traj["ep"].tolist()) if e not in val_eps], dtype=torch.long)
    va_traj_idx = torch.tensor([i for i, e in enumerate(ds_traj["ep"].tolist()) if e in val_eps], dtype=torch.long)

    # Split CF groups into 65% Train / 15% Internal-Val / 20% FROZEN BLIND UNSEEN-S0!
    if ds_cf is not None:
        gids_u = [g for g in torch.unique(ds_cf["gid"]).tolist() if g >= 0]
        rng_sp.shuffle(gids_u)
        n_g = len(gids_u)
        n_blind_g = max(2, int(round(0.20 * n_g)))
        n_val_g = max(2, int(round(0.15 * n_g)))
        blind_gids = set(gids_u[:n_blind_g])
        val_gids = set(gids_u[n_blind_g : n_blind_g + n_val_g])
        tr_gids = set(gids_u[n_blind_g + n_val_g :])
        print(f"  [CF-GROUP SPLIT] total={n_g} -> train={len(tr_gids)} internal_val={len(val_gids)} FROZEN_BLIND_UNSEEN_S0={len(blind_gids)}", flush=True)

        tr_cf_pairs_i, tr_cf_pairs_j, tr_cf_pairs_k, tr_cnt = build_cf_pairs(ds_cf, tr_gids)
        va_cf_pairs_i, va_cf_pairs_j, va_cf_pairs_k, va_cnt = build_cf_pairs(ds_cf, val_gids)
        bl_cf_pairs_i, bl_cf_pairs_j, bl_cf_pairs_k, bl_cnt = build_cf_pairs(ds_cf, blind_gids)
        print(f"  [CF-PAIRS] train={tr_cf_pairs_i.numel()} {tr_cnt} | val={va_cf_pairs_i.numel()} {va_cnt} | BLIND={bl_cf_pairs_i.numel()} {bl_cnt}", flush=True)

        # Combine training trajectory + training CF steps into unified training dataset (only from tr_gids!)
        tr_cf_step_idx = torch.tensor([i for i, g in enumerate(ds_cf["gid"].tolist()) if g in tr_gids], dtype=torch.long)
        va_cf_step_idx = torch.tensor([i for i, g in enumerate(ds_cf["gid"].tolist()) if g in val_gids], dtype=torch.long)
        tr_ds = {k: torch.cat([ds_traj[k][tr_traj_idx], ds_cf[k][tr_cf_step_idx]], dim=0) for k in ("sit_in", "gap", "a16", "dxa", "xdn", "y8", "m8", "vnext")}
        va_ds = {k: torch.cat([ds_traj[k][va_traj_idx], ds_cf[k][va_cf_step_idx]], dim=0) for k in ("sit_in", "gap", "a16", "dxa", "xdn", "y8", "m8", "vnext")}
    else:
        tr_cf_pairs_i = tr_cf_pairs_j = tr_cf_pairs_k = None
        va_cf_pairs_i = va_cf_pairs_j = va_cf_pairs_k = None
        bl_cf_pairs_i = bl_cf_pairs_j = bl_cf_pairs_k = None
        tr_ds = {k: ds_traj[k][tr_traj_idx] for k in ("sit_in", "gap", "a16", "dxa", "xdn", "y8", "m8", "vnext")}
        va_ds = {k: ds_traj[k][va_traj_idx] for k in ("sit_in", "gap", "a16", "dxa", "xdn", "y8", "m8", "vnext")}

    # Compute exact class-balance positive weights purely from training split (standard calibrated rare-event prediction!)
    pos_w = torch.ones(8, device=device)
    for k in range(8):
        mk = tr_ds["m8"][:, k] > 0.5
        if mk.any():
            p_rate = float(tr_ds["y8"][mk, k].mean().clamp(0.01, 0.99))
            pos_w[k] = min(12.0, math.sqrt((1.0 - p_rate) / p_rate))
    print("  [TRAIN POS-BALANCE WEIGHTS]", " ".join(f"{OUT_NAMES[k][:4]}={pos_w[k].item():.2f}" for k in range(8)), flush=True)

    # Move training tensors to GPU for ultra-fast A100 training!
    tr_gpu = {k: v.to(device) for k, v in tr_ds.items()}
    N_tr = tr_gpu["sit_in"].size(0)
    if ds_cf is not None and tr_cf_pairs_i.numel() > 0:
        cf_gpu = {k: ds_cf[k].to(device) for k in ("sit_in", "gap", "a16")}
        tr_pi_g = tr_cf_pairs_i.to(device); tr_pj_g = tr_cf_pairs_j.to(device); tr_pk_g = tr_cf_pairs_k.to(device)
        N_cfp = tr_pi_g.numel()
    else:
        cf_gpu = None; N_cfp = 0

    opt = torch.optim.AdamW(wm_params, lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    # Per-head margin for Same-S0 Counterfactual Action-Reasoning Squeeze
    cf_margins = torch.tensor([0.28, 0.22, 0.22, 0.25, 0.22, 0.20, 0.22, 0.24], device=device)

    best_val = -1e9
    best_sd = None
    va_all_idx = torch.arange(va_ds["sit_in"].size(0), dtype=torch.long)
    va_cf_tuple = (va_cf_pairs_i, va_cf_pairs_j, va_cf_pairs_k) if va_cf_pairs_i is not None else None

    for ep in range(1, args.epochs + 1):
        brain.train()
        perm = torch.randperm(N_tr, device=device)
        sum_phys = sum_sens = sum_out = sum_cf = 0.0
        n_steps = 0
        for st in range(0, N_tr, args.batch_size):
            bi = perm[st : st + args.batch_size]
            if bi.numel() < 32:
                continue
            si = tr_gpu["sit_in"][bi]
            gp = tr_gpu["gap"][bi]
            a16 = tr_gpu["a16"][bi]
            dxa_t = tr_gpu["dxa"][bi]
            xdn_t = tr_gpu["xdn"][bi]
            y8 = tr_gpu["y8"][bi]
            m8 = tr_gpu["m8"][bi]
            vn = tr_gpu["vnext"][bi] > 0.5

            dxa_p, xdn_p, p8, _ = wm_forward_from_sitin(brain, si, gp, a16)

            # 1) Next-Sentence Physical Prediction Loss (4-step static Δxa & 1-step dynamic xd_next!)
            if vn.any():
                l_dxa = F.mse_loss(dxa_p[vn], dxa_t[vn])
                l_xdn = F.mse_loss(xdn_p[vn], xdn_t[vn])
                l_phys = l_dxa + 1.0 * l_xdn
                # Action-Sensitivity Contrastive Margin on BOTH static & dynamic motion: mathematically prevents Action-Collapse!
                a16_fake = torch.roll(a16, shifts=1 + (n_steps % 29), dims=0)
                diff_act = (a16_fake != a16).any(dim=-1) & vn
                if diff_act.any():
                    dxa_f, xdn_f, _, _ = wm_forward_from_sitin(brain, si[diff_act], gp[diff_act], a16_fake[diff_act])
                    e_r = (dxa_p[diff_act] - dxa_t[diff_act]).square().mean(dim=-1) + (xdn_p[diff_act] - xdn_t[diff_act]).square().mean(dim=-1)
                    e_f = (dxa_f - dxa_t[diff_act]).square().mean(dim=-1) + (xdn_f - xdn_t[diff_act]).square().mean(dim=-1)
                    l_sens = F.relu(0.012 - (e_f - e_r)).mean() * 35.0
                else:
                    l_sens = torch.tensor(0.0, device=device)
            else:
                l_phys = torch.tensor(0.0, device=device)
                l_sens = torch.tensor(0.0, device=device)

            # 2) Objective Future Consequence Sentence Prediction Loss (calibrated rational cross-entropy + Brier)
            p_c = p8.clamp(1e-4, 1.0 - 1e-4)
            w_bal = torch.where(y8 >= 0.5, pos_w.unsqueeze(0), torch.ones_like(y8))
            # Hard-negative calibration for empty-air attacks (`sk > 0` with `y_hit == 0`):
            # Teaches WorldOp the exact causal precondition — punching ONLY predicts a hit when an enemy is present!
            is_atk = a16[:, 10:16].sum(dim=-1) > 0.5
            wh = w_bal.clone()
            wh[:, 4] = torch.where(is_atk & (y8[:, 4] < 0.5), torch.full_like(wh[:, 4], 3.5), wh[:, 4])
            bce = -(y8 * torch.log(p_c) + (1.0 - y8) * torch.log(1.0 - p_c))
            brier = (p8 - y8).square()
            l_out = ((bce + 0.5 * brier) * wh * m8).sum() / (m8.sum() + 1e-4)

            # 3) Same-S0 Counterfactual Action-Reasoning Squeeze (同局面不同动作「去成分找不同」夹逼!)
            if N_cfp > 0:
                ci = torch.randint(0, N_cfp, (min(512, N_cfp),), device=device)
                ia = tr_pi_g[ci]; ib = tr_pj_g[ci]; hk = tr_pk_g[ci]
                _, _, p8a, _ = wm_forward_from_sitin(brain, cf_gpu["sit_in"][ia], cf_gpu["gap"][ia], cf_gpu["a16"][ia])
                _, _, p8b, _ = wm_forward_from_sitin(brain, cf_gpu["sit_in"][ib], cf_gpu["gap"][ib], cf_gpu["a16"][ib])
                va = p8a.gather(1, hk.unsqueeze(1)).squeeze(1)
                vb = p8b.gather(1, hk.unsqueeze(1)).squeeze(1)
                marg = cf_margins[hk]
                # Extra sharpness on survival-critical life_drop & term_urg counterfactuals
                hw = torch.where(hk <= 1, torch.full_like(marg, 2.0), torch.ones_like(marg))
                l_cf = (hw * F.relu(marg - (va - vb)).square()).mean() * 4.0
            else:
                l_cf = torch.tensor(0.0, device=device)

            loss = 1.5 * l_phys + 1.0 * l_sens + 1.0 * l_out + 1.2 * l_cf
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm_params, 1.5)
            opt.step()

            sum_phys += float(l_phys); sum_sens += float(l_sens)
            sum_out += float(l_out); sum_cf += float(l_cf)
            n_steps += 1
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(f"[EP {ep:02d}/{args.epochs}] phys={sum_phys/n_steps:.4f} sens={sum_sens/n_steps:.4f} out={sum_out/n_steps:.4f} cf_reason={sum_cf/n_steps:.4f}", flush=True)
            val_score, _, _, _, _ = evaluate_world_reasoner(brain, va_ds, va_all_idx, va_cf_tuple, ds_cf, device, f"VAL ep{ep:02d}")
            if val_score > best_val:
                best_val = val_score
                best_sd = {k: v.detach().cpu().clone() for k, v in brain.state_dict().items()}

    # Final-epoch zero-selection control on STRICT FROZEN BLIND SET!
    print("\n================ STRICT FROZEN BLIND AUDIT (NEVER SEEN IN TRAINING OR SELECTION!) ================", flush=True)
    bl_traj_idx = torch.arange(ds_blind["sit_in"].size(0), dtype=torch.long)
    bl_cf_tuple = (bl_cf_pairs_i, bl_cf_pairs_j, bl_cf_pairs_k) if bl_cf_pairs_i is not None else None
    evaluate_world_reasoner(brain, ds_blind, bl_traj_idx, bl_cf_tuple, ds_cf, device, "BLIND-LAST-EPOCH (zero selection)")

    if best_sd is not None:
        brain.load_state_dict(best_sd)
        brain.to(device)
    evaluate_world_reasoner(brain, ds_blind, bl_traj_idx, bl_cf_tuple, ds_cf, device, "BLIND-BEST-VAL   (internal-val selected)")

    # Save .pt and export FP16 HBRN0012 + HBRNP010 golden parity!
    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in brain.state_dict().items()}, "k_clusters": args.k_clusters}, args.out_pt)
    s_rel, s_zs, s_zd, s_a16, s_txt, s_q = load_parity_inputs(args.parity_ref)
    export_hbrn12_fp16_and_parity(brain, args.out_hbrn, s_rel, s_zs, s_zd, s_a16, s_txt, s_q)
    print(f"[DONE] Saved {args.out_pt} & {args.out_hbrn}", flush=True)


if __name__ == "__main__":
    main()
