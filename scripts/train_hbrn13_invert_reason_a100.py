#!/usr/bin/env python3
"""HBRN0013: Self-Stacking Invertible Nested Condensation + World-Operator Reasoning + Pure Self-Distillation!

Zero fixed 3-tier L0/L1/L2! Zero PPO reward shaping! Zero Softmax!
  Phase A — Recursive Invertible Self-Distillation (把嵌套式凝结成一个向量，且可反推回内部信息!):
    - Single 64D = 8x8 non-commutative condensation operator C(X_a, X_b) -> Z (stacks recursively to ANY depth!)
    - Invertible unbinding operators U(Z) -> (X_a_hat, X_b_hat) trained at Depth-1 (2->1->2), Depth-2 (4->1->4),
      and Depth-3 (8->1->8) so condensed vectors provably retain constituent information!
    - Context Self-Distillation Equivalence: attending to the compact O(log T) self-stacked pool matches
      attending to the full uncondensed token sequence!
  Phase B — Pure World-Operator Predictive & Counterfactual Reasoning (一切皆句子，只问预测对不对、推理对不对!):
    - Trained on full corpus including high-hazard life_drop / sandwich Same-S0 counterfactual pairs.
  Phase C — Pure-Reasoning Slow-to-Fast Self-Distillation (可选):
    - Compiles WorldOp's verified survival-first optimal actions directly into the fast O(1) Action Hippocampus
      (ZERO PPO policy-gradient / clipped rewards!).
"""
import argparse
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
    load_compat_sd,
    load_parity_inputs,
    export_hbrn13_fp16_and_parity,
    build_causal_kv_tensors,
)
from train_hbrn12_world_reason_a100 import (
    OUT_NAMES,
    auroc_t,
    build_cf_pairs,
    wm_forward_from_sitin,
    evaluate_world_reasoner,
)
from ppo_hcom1_dual30_a100 import load_hrld30

NEST_TAIL = 8  # Crisp uncondensed atomic tail; everything older recursively self-stacks via carry-cascade (NO fixed 3 tiers!)


def build_self_stacked_context_for_span(
    brain: PureHCOM1ClusterBrain,
    tok_sp: torch.Tensor,     # [L, 272] on device
    x_think: torch.Tensor,    # [L, 64] on device
    gx_a: torch.Tensor,       # [L, 64] on device
):
    """Exact bit-identical simulation of Rust `RecursiveNestedStack` (TAIL=8 + binary carry-cascade) for a span [0..L)!
    Computes:
      - All latent tokens `lat[L, 64]`
      - Exact self-stacked pool context `ctx_raw[L, 64]` via O(log L) self-stacked vectors (NO fixed 3-tier cap!)
      - Note: executes cleanly in O(L) condensations (each power-of-2 tree node condensed ONCE per span!).
    """
    L = tok_sp.size(0)
    device = tok_sp.device
    lat = brain.nest_encode_tok(tok_sp)  # [L, 64]

    # Build complete binary carry-cascade tree nodes in O(L) batched calls per emergent depth!
    # At depth d >= 0, node k covers [k * 2^d, (k+1) * 2^d), completes at step_end = (k+1)*2^d - 1, mass = 2^d.
    # For step t (querying tokens 0..t-1), the older prefix [0 .. t - NEST_TAIL) decomposes uniquely into the
    # binary representation of `n_old = max(0, t - NEST_TAIL)` — EXACTLY identical to the carry-cascade stack!
    levels: list[torch.Tensor] = [lat]  # levels[d] has shape [L // 2^d, 64]
    cur = lat
    while cur.size(0) >= 2:
        n_pairs = cur.size(0) // 2
        xa = cur[0 : 2 * n_pairs : 2]
        xb = cur[1 : 2 * n_pairs : 2]
        cur = brain.nest_condense(xa, xb)
        levels.append(cur)

    # Pre-project ALL tree nodes' K & V once (single unified nest_k_proj / nest_v_proj across ALL depths!)
    all_nodes = torch.cat(levels, dim=0)  # [<= 2*L, 64]
    K_all = brain.nest_k_proj(all_nodes)
    K_all = K_all / torch.sqrt((K_all * K_all).sum(dim=-1, keepdim=True) + 1e-6)
    V_all = brain.nest_v_proj(all_nodes)
    rv = torch.sqrt((V_all * V_all).sum(dim=-1, keepdim=True) + 1e-8)
    V_all = V_all * (2.0 / (rv + 2.0))
    K_all = K_all.view(-1, 4, 16)
    V_all = V_all.view(-1, 4, 16)

    # Compute level offsets in all_nodes
    lvl_off = []
    acc = 0
    for lv in levels:
        lvl_off.append(acc)
        acc += lv.size(0)

    # Build sparse index list of active pool entries per step t in [0..L) (each step has <= 8 + ceil(log2(L)) <= 20 entries!)
    max_m = NEST_TAIL + len(levels)
    idx_mat = torch.zeros((L, max_m), dtype=torch.long, device=device)
    age_mat = torch.zeros((L, max_m), dtype=torch.float32, device=device)
    lm_mat = torch.zeros((L, max_m), dtype=torch.float32, device=device)
    val_mat = torch.zeros((L, max_m), dtype=torch.float32, device=device)

    for t in range(1, L):
        col = 0
        n_old = max(0, t - NEST_TAIL)
        # Binary decomposition of n_old from MSB to LSB = exact bottom-to-top carry-cascade stack!
        pos = 0
        for d in range(len(levels) - 1, -1, -1):
            bit = 1 << d
            if (n_old & bit) != 0:
                k_node = pos >> d
                node_idx = lvl_off[d] + k_node
                end_step = pos + bit - 1
                idx_mat[t, col] = node_idx
                age_mat[t, col] = math.log1p(t - end_step) / 6.0
                lm_mat[t, col] = float(d) / 6.0
                val_mat[t, col] = 1.0
                col += 1
                pos += bit
        # Crisp uncondensed tail [n_old .. t)
        for s in range(n_old, t):
            idx_mat[t, col] = s  # level 0 offset is 0
            age_mat[t, col] = math.log1p(t - s) / 6.0
            lm_mat[t, col] = 0.0
            val_mat[t, col] = 1.0
            col += 1

    # Gather & run unified 4-head ZERO-Softmax Sparse ReLU^2 attention in ONE batched GPU kernel!
    Q = brain.ctx_q_proj(torch.cat([x_think, gx_a], dim=-1))
    Q = Q / torch.sqrt((Q * Q).sum(dim=-1, keepdim=True) + 1e-6)
    Q = Q.view(L, 1, 4, 16)
    K_g = K_all[idx_mat]  # [L, max_m, 4, 16]
    V_g = V_all[idx_mat]  # [L, max_m, 4, 16]
    dots = (Q * K_g).sum(dim=-1)  # [L, max_m, 4]
    sc = F.relu(
        dots
        + brain.ctx_age_slope.view(1, 1, 4) * age_mat.unsqueeze(-1)
        + brain.nest_mass_slope.view(1, 1, 4) * lm_mat.unsqueeze(-1)
        + brain.ctx_head_bias.view(1, 1, 4)
    ).square() * val_mat.unsqueeze(-1)
    w = sc / (sc.sum(dim=1, keepdim=True) + 1e-4)
    pooled = (w.unsqueeze(-1) * V_g).sum(dim=1).reshape(L, D)
    ctx_raw = brain.ctx_o_proj(pooled)
    rc = torch.sqrt((ctx_raw * ctx_raw).sum(dim=-1, keepdim=True) + 1e-8)
    ctx_raw = ctx_raw * (2.0 / (rc + 2.0))
    return ctx_raw, lat, levels


@torch.no_grad()
def audit_invertibility(brain: PureHCOM1ClusterBrain, tok_list: list[torch.Tensor], device: torch.device, label: str):
    """Audit Depth-1 (2->1->2), Depth-2 (4->1->4), and Depth-3 (8->1->8) Recursive Unbinding Cosine on unseen data!"""
    brain.eval()
    c1, c2, c3 = [], [], []
    for tok in tok_list:
        L = tok.size(0)
        n8 = L // 8
        if n8 < 1:
            continue
        x = brain.nest_encode_tok(tok[: n8 * 8].to(device)).view(n8, 8, D)
        # Depth 1: (2 -> 1 -> 2)
        z1 = brain.nest_condense(x[:, 0::2], x[:, 1::2])  # [n8, 4, D]
        a1, b1 = brain.nest_unbind(z1)
        c1.append(0.5 * (F.cosine_similarity(a1, x[:, 0::2], dim=-1) + F.cosine_similarity(b1, x[:, 1::2], dim=-1)).mean().item())
        # Depth 2: (4 -> 1 -> 4)
        z2 = brain.nest_condense(z1[:, 0::2], z1[:, 1::2])  # [n8, 2, D]
        z1a, z1b = brain.nest_unbind(z2)
        x0h, x1h = brain.nest_unbind(z1a); x2h, x3h = brain.nest_unbind(z1b)
        rec2 = torch.stack([x0h, x1h, x2h, x3h], dim=2).reshape(n8, 8, D)
        c2.append(F.cosine_similarity(rec2, x, dim=-1).mean().item())
        # Depth 3: (8 -> 1 -> 8)
        z3 = brain.nest_condense(z2[:, 0], z2[:, 1])  # [n8, D]
        u2a, u2b = brain.nest_unbind(z3)
        u1a, u1b = brain.nest_unbind(u2a); u1c, u1d = brain.nest_unbind(u2b)
        r0, r1 = brain.nest_unbind(u1a); r2, r3 = brain.nest_unbind(u1b)
        r4, r5 = brain.nest_unbind(u1c); r6, r7 = brain.nest_unbind(u1d)
        rec3 = torch.stack([r0, r1, r2, r3, r4, r5, r6, r7], dim=1)
        c3.append(F.cosine_similarity(rec3, x, dim=-1).mean().item())
    m1 = sum(c1) / max(1, len(c1)); m2 = sum(c2) / max(1, len(c2)); m3 = sum(c3) / max(1, len(c3))
    print(f"  [{label} INVERTIBILITY] Depth1(2->1->2)={m1:.4f} | Depth2(4->1->4)={m2:.4f} | Depth3(8->1->8)={m3:.4f}", flush=True)
    return m1, m2, m3


def train_phase_a_invertible_nesting(
    brain: PureHCOM1ClusterBrain,
    traj_paths: list[Path],
    blind_paths: list[Path],
    device: torch.device,
    epochs: int = 30,
    lr: float = 2.0e-3,
):
    """Phase A: Train Self-Stacking Invertible Condensation (C, U) + Unified Single-Space Attention (K, V)
    so 2->1, 4->1, 8->1 recursive condensation is cleanly invertible AND context-equivalent to full uncondensed history!"""
    print("\n================ PHASE A: RECURSIVE INVERTIBLE SELF-DISTILLATION (NO FIXED 3 TIERS!) ================", flush=True)
    # Warm-start nest_tok_in from existing ctx_v_proj so atomic 272D -> 64D starts rich!
    with torch.no_grad():
        brain.nest_tok_in.weight.copy_(brain.ctx_v_proj.weight)
        nn.init.eye_(brain.nest_k_proj.weight)
        nn.init.eye_(brain.nest_v_proj.weight)

    # Pre-extract 272D raw tokens + frozen HBRN0011 teacher context (full uncondensed KV readout) for self-distillation!
    tr_spans = []  # (tok_sp[L,272], x_think[L,64], gx_a[L,64], teacher_ctx[L,64])
    bl_toks = []
    brain.eval()
    with torch.no_grad():
        for paths, is_bl in ((traj_paths, False), (blind_paths, True)):
            for p in paths:
                d = load_hrld30([p])
                N = d["mv"].size(0)
                if N < 16:
                    continue
                tok_all, _, _, _, _, _, _, xa_all, _, _ = build_causal_kv_tensors(d, brain, device)
                ep_l = d["ep"].tolist(); st_l = d["step"].tolist()
                spans = []; s0 = 0
                for i in range(1, N):
                    if ep_l[i] != ep_l[i - 1] or st_l[i] <= st_l[i - 1]:
                        spans.append((s0, i)); s0 = i
                spans.append((s0, N))
                if is_bl:
                    for a, b in spans:
                        if b - a >= 16:
                            bl_toks.append(tok_all[a:b])
                    continue
                # For training spans, compute x_think & teacher uncondensed 64-window KV readout
                for a, b in spans:
                    L = b - a
                    if L < 16:
                        continue
                    rel_s = d["rel"][a:b].to(device); zs_s = d["zs"][a:b].to(device); zd_s = d["zd"][a:b].to(device)
                    a16_s = d["a16"][a:b].to(device); qin_s = d["qin"][a:b].to(device)
                    s_sem = brain.vis_sta_proj(zs_s) + brain.vis_dyn_proj(zd_s)
                    s_sem = s_sem * (2.0 / (torch.sqrt((s_sem * s_sem).sum(-1, keepdim=True) + 1e-8) + 2.0))
                    s_hist = brain.act_in_proj(a16_s.clamp(0.0, 1.0)) + brain.q_in_proj(qin_s)
                    s_hist = s_hist * (2.0 / (torch.sqrt((s_hist * s_hist).sum(-1, keepdim=True) + 1e-8) + 2.0))
                    slots10 = torch.cat([rel_s, s_sem.unsqueeze(1), s_hist.unsqueeze(1)], dim=1)
                    g0 = brain.goal_init.expand(L, -1) + qin_s
                    g0 = g0 * (2.0 / (torch.sqrt((g0 * g0).sum(-1, keepdim=True) + 1e-8) + 2.0))
                    xt = brain.think_layer(g0, slots10)
                    gxa = xa_all[a:b].to(device)
                    # Teacher: full uncondensed L0 attention (all past steps up to 128 raw tokens!)
                    tok_g = tok_all[a:b].to(device)
                    Kt, Vt = brain.kv_encode_tok(tok_g)
                    Kt = Kt.view(L, 4, 16); Vt = Vt.view(L, 4, 16)
                    Qt = brain.ctx_q_proj(torch.cat([xt, gxa], dim=-1))
                    Qt = (Qt / torch.sqrt((Qt * Qt).sum(-1, keepdim=True) + 1e-6)).view(L, 4, 16)
                    ts = torch.arange(L, device=device)
                    dt = ts.unsqueeze(1) - ts.unsqueeze(0)
                    vis = ((dt >= 1) & (dt <= 128)).float()
                    age = torch.log1p(dt.clamp(min=0).float()) / 6.0
                    dots = torch.einsum("lhd,phd->lph", Qt, Kt)
                    sc = F.relu(dots + brain.ctx_age_slope.view(1, 1, 4) * age.unsqueeze(-1) + brain.ctx_head_bias.view(1, 1, 4)).square() * vis.unsqueeze(-1)
                    w = sc / (sc.sum(dim=1, keepdim=True) + 1e-4)
                    t_ctx = brain.ctx_o_proj(torch.einsum("lph,phd->lhd", w, Vt).reshape(L, D))
                    t_ctx = t_ctx * (2.0 / (torch.sqrt((t_ctx * t_ctx).sum(-1, keepdim=True) + 1e-8) + 2.0))
                    tr_spans.append((tok_g, xt, gxa, t_ctx))

    nest_prefixes = ("nest_tok_in", "nest_c_", "nest_comm_a", "nest_u_", "nest_k_proj", "nest_v_proj", "nest_mass_slope")
    nest_params = []
    for n, p in brain.named_parameters():
        if any(n.startswith(k) for k in nest_prefixes):
            p.requires_grad_(True)
            nest_params.append(p)
        else:
            p.requires_grad_(False)
    print(f"  [PHASE-A] Trainable Recursive-Nesting params: {sum(p.numel() for p in nest_params):,} ({sum(p.numel() for p in nest_params)*2/1024:.1f} KB FP16), spans={len(tr_spans)}", flush=True)

    opt = torch.optim.AdamW(nest_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    # Concatenate all training tokens into 8-clause blocks for fast batched Depth-1/2/3 invertibility
    blocks8_l = []
    for tok_g, _, _, _ in tr_spans:
        n8 = tok_g.size(0) // 8
        if n8 >= 1:
            blocks8_l.append(tok_g[: n8 * 8].view(n8, 8, KV_RAW_DIM))
    blocks8 = torch.cat(blocks8_l, dim=0)  # [M8, 8, 272] on GPU!
    M8 = blocks8.size(0)

    for ep in range(1, epochs + 1):
        brain.train()
        perm = torch.randperm(M8, device=device)
        s_i1 = s_i2 = s_i3 = s_eq = 0.0
        n_b = 0
        # 1) Batched Depth-1 (2->1->2), Depth-2 (4->1->4), Depth-3 (8->1->8) Recursive Invertibility!
        for st in range(0, M8, 256):
            bi = perm[st : st + 256]
            if bi.numel() < 16:
                continue
            x = brain.nest_encode_tok(blocks8[bi])  # [B, 8, D]
            # Depth 1
            z1 = brain.nest_condense(x[:, 0::2], x[:, 1::2])  # [B, 4, D]
            a1, b1 = brain.nest_unbind(z1)
            l_i1 = F.mse_loss(a1, x[:, 0::2]) + F.mse_loss(b1, x[:, 1::2]) + 0.25 * (
                (1.0 - F.cosine_similarity(a1, x[:, 0::2], dim=-1)).mean()
                + (1.0 - F.cosine_similarity(b1, x[:, 1::2], dim=-1)).mean()
            )
            # Depth 2 (4 -> 1 -> 4!)
            z2 = brain.nest_condense(z1[:, 0::2], z1[:, 1::2])  # [B, 2, D]
            z1a, z1b = brain.nest_unbind(z2)
            x0h, x1h = brain.nest_unbind(z1a); x2h, x3h = brain.nest_unbind(z1b)
            rec2 = torch.stack([x0h, x1h, x2h, x3h], dim=2).reshape(-1, 8, D)
            l_i2 = (
                F.mse_loss(z1a, z1[:, 0::2]) + F.mse_loss(z1b, z1[:, 1::2])
                + F.mse_loss(rec2, x) + 0.30 * (1.0 - F.cosine_similarity(rec2, x, dim=-1)).mean()
            )
            # Depth 3 (8 -> 1 -> 8!)
            z3 = brain.nest_condense(z2[:, 0], z2[:, 1])  # [B, D]
            u2a, u2b = brain.nest_unbind(z3)
            u1a, u1b = brain.nest_unbind(u2a); u1c, u1d = brain.nest_unbind(u2b)
            r0, r1 = brain.nest_unbind(u1a); r2, r3 = brain.nest_unbind(u1b)
            r4, r5 = brain.nest_unbind(u1c); r6, r7 = brain.nest_unbind(u1d)
            rec3 = torch.stack([r0, r1, r2, r3, r4, r5, r6, r7], dim=1)
            l_i3 = F.mse_loss(rec3, x) + 0.25 * (1.0 - F.cosine_similarity(rec3, x, dim=-1)).mean()

            # 2) Self-Distillation Context Equivalence on a random full span (O(log L) self-stacked == 128-token uncondensed!)
            sp_idx = (ep * 31 + n_b) % len(tr_spans)
            tok_sp, xt_sp, gxa_sp, t_ctx = tr_spans[sp_idx]
            ctx_nest, _, _ = build_self_stacked_context_for_span(brain, tok_sp, xt_sp, gxa_sp)
            l_eq = F.mse_loss(ctx_nest[1:], t_ctx[1:]) + 0.30 * (1.0 - F.cosine_similarity(ctx_nest[1:], t_ctx[1:], dim=-1)).mean()

            # Prevent latent collapse: keep atomic tokens rich & unit-spread
            l_var = F.relu(0.18 - x.reshape(-1, D).std(dim=0)).square().mean() * 2.0

            loss = 1.0 * l_i1 + 1.0 * l_i2 + 0.6 * l_i3 + 1.2 * l_eq + l_var
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nest_params, 1.5)
            opt.step()
            s_i1 += float(l_i1); s_i2 += float(l_i2); s_i3 += float(l_i3); s_eq += float(l_eq)
            n_b += 1
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"  [PHASE-A EP {ep:02d}/{epochs}] inv1={s_i1/n_b:.4f} inv2={s_i2/n_b:.4f} inv3={s_i3/n_b:.4f} eq={s_eq/n_b:.4f}", flush=True)
            audit_invertibility(brain, bl_toks, device, f"BLIND-EP{ep:02d}")


@torch.no_grad()
def extract_hbrn13_features(
    paths: list[Path],
    brain: PureHCOM1ClusterBrain,
    device: torch.device,
    is_cf_pack: bool = False,
    tag: str = "traj",
):
    """Extract World-Operator features using HBRN0013's unified O(log T) Recursive Self-Stacking Nested Context!"""
    all_sit_in, all_gap, all_a16, all_dxa, all_xdn = [], [], [], [], []
    all_y8, all_m8, all_vnext = [], [], []
    all_gid, all_tbr, all_post, all_ep = [], [], [], []
    all_feat_out, all_mv9, all_sk7 = [], [], []
    gid_offset = 0
    ep_offset = 0

    brain.eval()
    for p in paths:
        d = load_hrld30([p])
        raw_bytes = p.read_bytes() if is_cf_pack else None
        N = d["mv"].size(0)
        if N < 4:
            continue
        ev5 = d["ev5"]
        has_ev5 = bool((ev5[:, 0] > 0).any() or (ev5[:, 2] > 0).any() or (ev5[:, 3] > 0).any())
        tok_all, _, _, _, _, _, _, xa_all, xd_all, _ = build_causal_kv_tensors(d, brain, device)
        ep_l = d["ep"].tolist(); st_l = d["step"].tolist()
        done_l = d["done"].tolist(); rew_l = d["rew"].tolist()
        mv_l = d["mv"].tolist(); sk_l = d["sk"].tolist()

        spans = []; s0 = 0
        for i in range(1, N):
            if ep_l[i] != ep_l[i - 1] or st_l[i] <= st_l[i - 1]:
                spans.append((s0, i)); s0 = i
        spans.append((s0, N))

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
        feat_buf = torch.zeros((N, D * 2), dtype=torch.float32)
        mv9_buf = torch.zeros((N, 9), dtype=torch.float32)
        sk7_buf = torch.zeros((N, 7), dtype=torch.float32)

        gb_l = []
        for st in range(0, N, 512):
            gb_l.append(brain.goal_step_op(xa_all[st : min(st + 512, N)].to(device)).cpu())
        gb_all = torch.cat(gb_l, dim=0)
        ggap_all = gb_all - xa_all

        def sc64(t):
            r = torch.sqrt((t * t).sum(dim=-1, keepdim=True) + 1e-8)
            return t * (2.0 / (r + 2.0))

        for sp_idx, (a, b) in enumerate(spans):
            L = b - a
            if L < 2:
                continue
            rel_s = d["rel"][a:b].to(device); zs_s = d["zs"][a:b].to(device); zd_s = d["zd"][a:b].to(device)
            a16_s = d["a16"][a:b].to(device); qin_s = d["qin"][a:b].to(device)
            s_sem = sc64(brain.vis_sta_proj(zs_s) + brain.vis_dyn_proj(zd_s))
            s_hist = sc64(brain.act_in_proj(a16_s.clamp(0.0, 1.0)) + brain.q_in_proj(qin_s))
            slots10 = torch.cat([rel_s, s_sem.unsqueeze(1), s_hist.unsqueeze(1)], dim=1)
            g0 = sc64(brain.goal_init.expand(L, -1) + qin_s)
            x_think = brain.think_layer(g0, slots10)
            gx_a_s = xa_all[a:b].to(device)
            gx_b_s = gb_all[a:b].to(device)
            gx_gap_s = ggap_all[a:b].to(device)

            # Exact HBRN0013 unified O(log L) self-stacked invertible nested context!
            ctx_raw, _, _ = build_self_stacked_context_for_span(brain, tok_all[a:b].to(device), x_think, gx_a_s)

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
            feat = torch.cat([x_think, x_act], dim=-1)
            h_raw = torch.einsum("bd,krd->bkr", feat, brain.cl_w1) + brain.cl_b1.unsqueeze(0)
            h_w = (0.5 * F.relu(h_raw).square()) * w_cl.unsqueeze(-1)
            feat_out = feat + torch.einsum("bkr,kdr->bd", h_w, brain.cl_w2) + brain.v_sub_out(torch.cat([e_b, e_d, e_pur], dim=-1))
            w_hm, w_hs = brain.eff_hab_weights()
            hab16 = F.relu(a16_s - 1.0)
            mv9 = brain.head_mv9(feat_out) + torch.einsum("bkr,kor->bo", h_w, brain.cl_mv) + F.linear(hab16, w_hm)
            sk7 = brain.head_sk7(feat_out) + torch.einsum("bkr,kor->bo", h_w, brain.cl_sk) + F.linear(hab16, w_hs)

            sit_in_buf[a:b] = torch.cat([x_think, x_act, ctx_raw, gx_a_s], dim=-1).cpu()
            gap_buf[a:b] = ggap_all[a:b]
            feat_buf[a:b] = feat.cpu()
            mv9_buf[a:b] = mv9.cpu()
            sk7_buf[a:b] = sk7.cpu()

            for i in range(a, b):
                a16_buf[i, min(8, mv_l[i])] = 1.0
                a16_buf[i, 9 + min(6, sk_l[i])] = 1.0
                if i + 1 < b:
                    dxa_buf[i] = xa_all[min(b - 1, i + 4)] - xa_all[i]
                    xdn_buf[i] = xd_all[i + 1]
                    vnext_buf[i] = 1.0

            ev_sp = ev5[a:b]
            end_is_go = (done_l[b - 1] > 0.5) and (rew_l[b - 1] < 0.0)
            end_is_s2 = (done_l[b - 1] > 0.5) and (rew_l[b - 1] > 50.0)
            xa_sp = xa_all[a:b]
            gap_sp = ggap_all[a:b]
            gap_norm_sp = gap_sp / (gap_sp.norm(dim=-1, keepdim=True) + 1e-6)

            lv_ev = (ev_sp[:, 3] > 0.5).float()
            if end_is_go:
                lv_ev[-1] = 1.0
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

                h_lv = min(L, loc + 14)
                has_lv_fut = float(lv_ev[loc:h_lv].max()) > 0.5
                y8_buf[gi, 0] = 1.0 if has_lv_fut else 0.0
                m8_buf[gi, 0] = 1.0 if (has_ev5 or end_is_go) else 0.0

                y8_buf[gi, 1] = math.exp(-float((L - 1) - loc) / 18.0) if end_is_go else 0.0
                m8_buf[gi, 1] = 1.0

                h_hp = min(L, loc + 10)
                y8_buf[gi, 2] = 1.0 if float(hp_ev[loc:h_hp].max()) > 0.5 else 0.0
                m8_buf[gi, 2] = 1.0 if has_ev5 else 0.0

                h_mh = min(L, loc + 16)
                y8_buf[gi, 3] = 1.0 if float(hp_ev[loc:h_mh].sum()) >= 2.0 else 0.0
                m8_buf[gi, 3] = 1.0 if has_ev5 else 0.0

                h_sc = min(L, loc + 8)
                y8_buf[gi, 4] = 1.0 if float(sc_ev[loc:h_sc].max()) > 0.5 else 0.0
                m8_buf[gi, 4] = 1.0 if has_ev5 else 0.0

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

                if loc + 10 < L:
                    no_combat = (not has_ev5) or (
                        float(sc_ev[loc : loc + 10].sum()) == 0.0
                        and float(hp_ev[loc : loc + 10].sum()) == 0.0
                        and float(lv_ev[loc : loc + 10].sum()) == 0.0
                    )
                    diffs = (xa_sp[loc + 1 : loc + 11] - xa_sp[loc : loc + 1]).norm(dim=-1)
                    is_zw = no_combat and (float(diffs.max()) < 0.34) and (float(diffs[-1]) < 0.24)
                    y8_buf[gi, 6] = 1.0 if is_zw else 0.0
                    m8_buf[gi, 6] = 1.0

                is_s2_near = end_is_s2 and ((L - 1 - loc) <= 36)
                is_big_prog = (best_help >= 0.26) and (not has_lv_fut)
                y8_buf[gi, 7] = 1.0 if (is_s2_near or is_big_prog) else 0.0
                m8_buf[gi, 7] = 1.0 if (loc + 14 < L or end_is_s2) else 0.0

        all_sit_in.append(sit_in_buf); all_gap.append(gap_buf); all_a16.append(a16_buf)
        all_dxa.append(dxa_buf); all_xdn.append(xdn_buf)
        all_y8.append(y8_buf); all_m8.append(m8_buf); all_vnext.append(vnext_buf)
        all_gid.append(gid_buf); all_tbr.append(tbr_buf); all_post.append(post_buf); all_ep.append(ep_buf)
        all_feat_out.append(feat_buf); all_mv9.append(mv9_buf); all_sk7.append(sk7_buf)
        if is_cf_pack:
            gid_offset = int(gid_buf.max().item()) + 1
        ep_offset += len(spans)
        pos_str = " ".join(f"{OUT_NAMES[k][:4]}={int((y8_buf[:,k]*m8_buf[:,k]>0.5).sum())}" for k in range(8))
        print(f"  [LOAD {tag}] {p.name}: N={N} spans={len(spans)} ev5={int(has_ev5)} | {pos_str}", flush=True)

    return {
        "sit_in": torch.cat(all_sit_in, dim=0), "gap": torch.cat(all_gap, dim=0), "a16": torch.cat(all_a16, dim=0),
        "dxa": torch.cat(all_dxa, dim=0), "xdn": torch.cat(all_xdn, dim=0),
        "y8": torch.cat(all_y8, dim=0), "m8": torch.cat(all_m8, dim=0), "vnext": torch.cat(all_vnext, dim=0),
        "gid": torch.cat(all_gid, dim=0), "tbr": torch.cat(all_tbr, dim=0), "post": torch.cat(all_post, dim=0), "ep": torch.cat(all_ep, dim=0),
        "feat": torch.cat(all_feat_out, dim=0), "mv9": torch.cat(all_mv9, dim=0), "sk7": torch.cat(all_sk7, dim=0),
    }


def compile_reasoning_into_fast_hippo(brain: PureHCOM1ClusterBrain, tr_ds: dict, device: torch.device, epochs: int = 8, lr: float = 2.5e-4):
    """Phase C: Pure-Reasoning Slow-to-Fast Self-Distillation (ZERO PPO! ZERO hand-crafted RL rewards!):
    Queries the trained 8x8 World-Operator across training states to find survival-first optimal action sentences
    `(mv*, sk*)` whenever the fast Action Hippocampus's reflex is predicted dangerous/futile, and compiles those
    verified reasoning solutions directly into the fast O(1) K=16 Action Hippocampus (`cl_mv`, `cl_sk`, `head_mv9/sk7`)!
    """
    print("\n================ PHASE C: PURE-REASONING SLOW-TO-FAST SELF-DISTILLATION (ZERO PPO!) ================", flush=True)
    brain.eval()
    N = tr_ds["sit_in"].size(0)
    # Build 20 core candidate action sentences
    cand_pairs = [(m, 0) for m in range(9)] + [(m, s) for m in (3, 4) for s in (1, 2, 3, 4)] + [(0, 1), (0, 2), (0, 3)]
    C = len(cand_pairs)
    cand_a16 = torch.zeros((C, 16), device=device)
    for ci, (m, s) in enumerate(cand_pairs):
        cand_a16[ci, m] = 1.0; cand_a16[ci, 9 + s] = 1.0
    cand_mv = torch.tensor([m for m, _ in cand_pairs], dtype=torch.long, device=device)
    cand_sk = torch.tensor([s for _, s in cand_pairs], dtype=torch.long, device=device)

    # Identify states where WorldOp decisively vetoes fast reflex (high predicted life_drop / multi_hit / zero_work)
    sub_n = min(40000, N)
    perm = torch.randperm(N)[:sub_n]
    opt_mv = torch.zeros(sub_n, dtype=torch.long)
    opt_sk = torch.zeros(sub_n, dtype=torch.long)
    is_veto = torch.zeros(sub_n, dtype=torch.bool)

    with torch.no_grad():
        for st in range(0, sub_n, 512):
            bi = perm[st : st + 512]
            B = bi.numel()
            si = tr_ds["sit_in"][bi].to(device)
            gp = tr_ds["gap"][bi].to(device)
            mv9_f = tr_ds["mv9"][bi].to(device)
            sk7_f = tr_ds["sk7"][bi].to(device)
            mv_f = mv9_f.argmax(dim=-1)
            sk_f = sk7_f.argmax(dim=-1)
            a16_f = torch.zeros((B, 16), device=device)
            a16_f.scatter_(1, mv_f.unsqueeze(1), 1.0)
            a16_f.scatter_(1, (9 + sk_f).unsqueeze(1), 1.0)
            _, _, p_fast, _ = wm_forward_from_sitin(brain, si, gp, a16_f)

            # Evaluate all C candidates in parallel
            si_c = si.unsqueeze(1).expand(B, C, D * 4).reshape(B * C, D * 4)
            gp_c = gp.unsqueeze(1).expand(B, C, D).reshape(B * C, D)
            a_c = cand_a16.unsqueeze(0).expand(B, C, 16).reshape(B * C, 16)
            _, _, p_c, _ = wm_forward_from_sitin(brain, si_c, gp_c, a_c)
            p_c = p_c.view(B, C, 8)

            min_life = p_c[:, :, 0].min(dim=1, keepdim=True).values
            min_go = p_c[:, :, 1].min(dim=1, keepdim=True).values
            safe_l = (min_life + 0.10).clamp(min=0.32)
            safe_g = (min_go + 0.12).clamp(min=0.36)
            ex_l = F.relu(p_c[:, :, 0] - safe_l)
            ex_g = F.relu(p_c[:, :, 1] - safe_g)
            u_c = (
                -12.0 * ex_l - 7.0 * ex_g
                - 3.8 * p_c[:, :, 0] - 2.2 * p_c[:, :, 1]
                - 2.0 * p_c[:, :, 3] - 0.9 * p_c[:, :, 2] - 1.4 * p_c[:, :, 6]
                + 1.8 * p_c[:, :, 4] + 2.4 * p_c[:, :, 5] + 2.2 * p_c[:, :, 7]
            )
            best_ci = u_c.argmax(dim=1)
            p_best = p_c[torch.arange(B, device=device), best_ci]
            deadly_v = (p_fast[:, 0] >= 0.42) & (p_fast[:, 0] > p_best[:, 0] + 0.12)
            hurt_v = (p_fast[:, 3] >= 0.48) & (p_fast[:, 3] > p_best[:, 3] + 0.12)
            zw_v = (p_fast[:, 6] >= 0.65) & (p_fast[:, 6] > p_best[:, 6] + 0.14)
            veto_m = deadly_v | hurt_v | zw_v
            opt_mv[st : st + B] = torch.where(veto_m, cand_mv[best_ci], mv_f).cpu()
            opt_sk[st : st + B] = torch.where(veto_m, cand_sk[best_ci], sk_f).cpu()
            is_veto[st : st + B] = veto_m.cpu()

    n_veto = int(is_veto.sum())
    print(f"  [PHASE-C] Audited {sub_n} states -> WorldOp found {n_veto} ({100.0*n_veto/sub_n:.1f}%) survival/anti-stasis upgrades!", flush=True)
    if n_veto < 50:
        return

    # Compile gently into fast Action Hippocampus policy heads ONLY (with strong preservation anchor on safe states!)
    fast_params = [brain.cl_mv, brain.cl_sk, brain.head_mv9.weight, brain.head_mv9.bias, brain.head_sk7.weight, brain.head_sk7.bias]
    for p in brain.parameters():
        p.requires_grad_(False)
    for p in fast_params:
        p.requires_grad_(True)
    opt_c = torch.optim.AdamW(fast_params, lr=lr, weight_decay=1e-4)

    # Precompute cluster weights & feat_out from tr_ds["feat"] & sit_in[:, :64] (x_think)
    feat_sub = tr_ds["feat"][perm].to(device)
    xt_sub = tr_ds["sit_in"][perm, :D].to(device)
    mv9_ref = tr_ds["mv9"][perm].to(device)
    sk7_ref = tr_ds["sk7"][perm].to(device)
    omv_g = opt_mv.to(device); osk_g = opt_sk.to(device); vet_g = is_veto.to(device)

    with torch.no_grad():
        q_ctx = brain.router_q(xt_sub)
        q_ctx = q_ctx / torch.sqrt((q_ctx * q_ctx).sum(-1, keepdim=True) + 1e-6)
        kn = brain.cluster_keys / torch.sqrt((brain.cluster_keys * brain.cluster_keys).sum(-1, keepdim=True) + 1e-6)
        ca = F.relu(q_ctx @ kn.t() + brain.cluster_bias.unsqueeze(0)).square()
        w_cl_s = ca / (ca.sum(-1, keepdim=True) + 1e-4)
        h_raw = torch.einsum("bd,krd->bkr", feat_sub, brain.cl_w1) + brain.cl_b1.unsqueeze(0)
        h_w_s = (0.5 * F.relu(h_raw).square()) * w_cl_s.unsqueeze(-1)
        # Reconstruct base feat_out shift (head_mv9(feat_out) - head_mv9(feat) is constant since cl_w2 & v_sub_out are frozen!)
        mv9_base_err = mv9_ref - (brain.head_mv9(feat_sub) + torch.einsum("bkr,kor->bo", h_w_s, brain.cl_mv))
        sk7_base_err = sk7_ref - (brain.head_sk7(feat_sub) + torch.einsum("bkr,kor->bo", h_w_s, brain.cl_sk))

    for ep in range(1, epochs + 1):
        p_ord = torch.randperm(sub_n, device=device)
        tot_l = 0.0; nb = 0
        for st in range(0, sub_n, 512):
            bi = p_ord[st : st + 512]
            mv9 = brain.head_mv9(feat_sub[bi]) + torch.einsum("bkr,kor->bo", h_w_s[bi], brain.cl_mv) + mv9_base_err[bi]
            sk7 = brain.head_sk7(feat_sub[bi]) + torch.einsum("bkr,kor->bo", h_w_s[bi], brain.cl_sk) + sk7_base_err[bi]
            vm = vet_g[bi]
            # On WorldOp-vetoed dangerous states: compile optimal action; on safe states: preserve fluent Hippocampus!
            l_keep = F.mse_loss(mv9[~vm], mv9_ref[bi][~vm]) + F.mse_loss(sk7[~vm], sk7_ref[bi][~vm]) if (~vm).any() else 0.0
            if vm.any():
                l_up = F.cross_entropy(mv9[vm], omv_g[bi][vm]) + F.cross_entropy(sk7[vm], osk_g[bi][vm])
            else:
                l_up = 0.0
            loss = 1.5 * l_keep + 0.65 * l_up
            opt_c.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fast_params, 1.0)
            opt_c.step()
            tot_l += float(loss); nb += 1
        if ep == 1 or ep == epochs:
            print(f"  [PHASE-C EP {ep:02d}/{epochs}] compile_loss={tot_l/nb:.4f}", flush=True)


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
    ap.add_argument("--nest-epochs", type=int, default=30)
    ap.add_argument("--wm-epochs", type=int, default=45)
    ap.add_argument("--compile-fast", action="store_true")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20270103)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[HBRN0013-INVERT-REASON] device={device} init={args.init_pt} nest_ep={args.nest_epochs} wm_ep={args.wm_epochs} compile_fast={args.compile_fast}", flush=True)

    brain = PureHCOM1ClusterBrain(k_clusters=args.k_clusters).to(device)
    sd = torch.load(args.init_pt, map_location="cpu", weights_only=True)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    elif "model" in sd:
        sd = sd["model"]
    res = load_compat_sd(brain, sd)
    non_new_missing = [k for k in res.missing_keys if not (k.startswith("wm_") or k.startswith("nest_"))]
    print(f"  [LOAD-INIT] loaded={len(sd)} missing_new={len(res.missing_keys)-len(non_new_missing)} missing_core={non_new_missing}", flush=True)
    assert len(non_new_missing) == 0, f"CRITICAL: core trunk failed to load! missing={non_new_missing}"
    brain.to(device)

    # Phase A: Recursive Invertible Self-Distillation (NO fixed 3 tiers!)
    train_phase_a_invertible_nesting(brain, args.traj, args.blind_traj, device, epochs=args.nest_epochs)

    # Phase B: Extract features with the trained O(log T) self-stacked context & train World-Operator!
    print("\n================ PHASE B: WORLD-OPERATOR PREDICTIVE & COUNTERFACTUAL REASONING ================", flush=True)
    t0 = time.time()
    ds_traj = extract_hbrn13_features(args.traj, brain, device, is_cf_pack=False, tag="TRAJ")
    ds_cf = extract_hbrn13_features(args.cf_pack, brain, device, is_cf_pack=True, tag="CF") if args.cf_pack else None
    ds_blind = extract_hbrn13_features(args.blind_traj, brain, device, is_cf_pack=False, tag="BLIND")
    print(f"  [HBRN0013 FEATURES READY in {time.time()-t0:.1f}s]", flush=True)

    wm_names = ("wm_sit_proj", "wm_act_ml", "wm_act_mr", "wm_fuse", "wm_fc1", "wm_dxa", "wm_xd_next", "wm_out8")
    wm_params = []
    for n, p in brain.named_parameters():
        if any(n.startswith(w + ".") for w in wm_names):
            p.requires_grad_(True)
            wm_params.append(p)
        else:
            p.requires_grad_(False)

    eps_u = torch.unique(ds_traj["ep"]).tolist()
    rng_sp = random.Random(args.seed)
    rng_sp.shuffle(eps_u)
    n_val_ep = max(2, int(round(0.15 * len(eps_u))))
    val_eps = set(eps_u[:n_val_ep])
    tr_traj_idx = torch.tensor([i for i, e in enumerate(ds_traj["ep"].tolist()) if e not in val_eps], dtype=torch.long)
    va_traj_idx = torch.tensor([i for i, e in enumerate(ds_traj["ep"].tolist()) if e in val_eps], dtype=torch.long)

    keys_keep = ("sit_in", "gap", "a16", "dxa", "xdn", "y8", "m8", "vnext", "feat", "mv9", "sk7")
    if ds_cf is not None:
        gids_u = [g for g in torch.unique(ds_cf["gid"]).tolist() if g >= 0]
        rng_sp.shuffle(gids_u)
        n_g = len(gids_u)
        n_blind_g = max(3, int(round(0.20 * n_g)))
        n_val_g = max(2, int(round(0.15 * n_g)))
        blind_gids = set(gids_u[:n_blind_g])
        val_gids = set(gids_u[n_blind_g : n_blind_g + n_val_g])
        tr_gids = set(gids_u[n_blind_g + n_val_g :])
        print(f"  [CF-GROUP SPLIT] total={n_g} -> train={len(tr_gids)} internal_val={len(val_gids)} FROZEN_BLIND_UNSEEN_S0={len(blind_gids)}", flush=True)

        tr_cf_pi, tr_cf_pj, tr_cf_pk, tr_cnt = build_cf_pairs(ds_cf, tr_gids, max_t_off=14, max_pairs_per_gid_head=500)
        va_cf_pi, va_cf_pj, va_cf_pk, va_cnt = build_cf_pairs(ds_cf, val_gids, max_t_off=14, max_pairs_per_gid_head=500)
        bl_cf_pi, bl_cf_pj, bl_cf_pk, bl_cnt = build_cf_pairs(ds_cf, blind_gids, max_t_off=14, max_pairs_per_gid_head=500)
        print(f"  [CF-PAIRS] train={tr_cf_pi.numel()} {tr_cnt} | val={va_cf_pi.numel()} {va_cnt} | BLIND={bl_cf_pi.numel()} {bl_cnt}", flush=True)

        tr_cf_idx = torch.tensor([i for i, g in enumerate(ds_cf["gid"].tolist()) if g in tr_gids], dtype=torch.long)
        va_cf_idx = torch.tensor([i for i, g in enumerate(ds_cf["gid"].tolist()) if g in val_gids], dtype=torch.long)
        tr_ds = {k: torch.cat([ds_traj[k][tr_traj_idx], ds_cf[k][tr_cf_idx]], dim=0) for k in keys_keep}
        va_ds = {k: torch.cat([ds_traj[k][va_traj_idx], ds_cf[k][va_cf_idx]], dim=0) for k in keys_keep}
    else:
        tr_cf_pi = tr_cf_pj = tr_cf_pk = va_cf_pi = va_cf_pj = va_cf_pk = bl_cf_pi = bl_cf_pj = bl_cf_pk = None
        tr_ds = {k: ds_traj[k][tr_traj_idx] for k in keys_keep}
        va_ds = {k: ds_traj[k][va_traj_idx] for k in keys_keep}

    pos_w = torch.ones(8, device=device)
    for k in range(8):
        mk = tr_ds["m8"][:, k] > 0.5
        if mk.any():
            p_rate = float(tr_ds["y8"][mk, k].mean().clamp(0.01, 0.99))
            pos_w[k] = min(12.0, math.sqrt((1.0 - p_rate) / p_rate))
    print("  [TRAIN POS-BALANCE WEIGHTS]", " ".join(f"{OUT_NAMES[k][:4]}={pos_w[k].item():.2f}" for k in range(8)), flush=True)

    tr_gpu = {k: tr_ds[k].to(device) for k in ("sit_in", "gap", "a16", "dxa", "xdn", "y8", "m8", "vnext")}
    N_tr = tr_gpu["sit_in"].size(0)
    if ds_cf is not None and tr_cf_pi.numel() > 0:
        cf_gpu = {k: ds_cf[k].to(device) for k in ("sit_in", "gap", "a16")}
        tr_pi_g = tr_cf_pi.to(device); tr_pj_g = tr_cf_pj.to(device); tr_pk_g = tr_cf_pk.to(device)
        N_cfp = tr_pi_g.numel()
        # Balanced sampling across heads so life_drop & multi_hit CF pairs get strong gradient even when goal pairs are huge!
        head_buckets = {}
        for k in range(8):
            idx_k = torch.where(tr_pk_g == k)[0]
            if idx_k.numel() > 0:
                head_buckets[k] = idx_k
        active_heads = sorted(head_buckets.keys())
    else:
        cf_gpu = None; N_cfp = 0; head_buckets = {}; active_heads = []

    opt = torch.optim.AdamW(wm_params, lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.wm_epochs, eta_min=args.lr * 0.05)
    cf_margins = torch.tensor([0.30, 0.24, 0.24, 0.26, 0.22, 0.20, 0.22, 0.24], device=device)

    best_val = -1e9
    best_sd = None
    va_all_idx = torch.arange(va_ds["sit_in"].size(0), dtype=torch.long)
    va_cf_tuple = (va_cf_pi, va_cf_pj, va_cf_pk) if va_cf_pi is not None else None

    for ep in range(1, args.wm_epochs + 1):
        brain.train()
        perm = torch.randperm(N_tr, device=device)
        sum_phys = sum_sens = sum_out = sum_cf = 0.0
        n_steps = 0
        for st in range(0, N_tr, args.batch_size):
            bi = perm[st : st + args.batch_size]
            if bi.numel() < 32:
                continue
            si = tr_gpu["sit_in"][bi]; gp = tr_gpu["gap"][bi]; a16 = tr_gpu["a16"][bi]
            dxa_t = tr_gpu["dxa"][bi]; xdn_t = tr_gpu["xdn"][bi]
            y8 = tr_gpu["y8"][bi]; m8 = tr_gpu["m8"][bi]; vn = tr_gpu["vnext"][bi] > 0.5

            dxa_p, xdn_p, p8, _ = wm_forward_from_sitin(brain, si, gp, a16)

            if vn.any():
                l_phys = F.mse_loss(dxa_p[vn], dxa_t[vn]) + F.mse_loss(xdn_p[vn], xdn_t[vn])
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
                l_phys = torch.tensor(0.0, device=device); l_sens = torch.tensor(0.0, device=device)

            p_c = p8.clamp(1e-4, 1.0 - 1e-4)
            w_bal = torch.where(y8 >= 0.5, pos_w.unsqueeze(0), torch.ones_like(y8))
            is_atk = a16[:, 10:16].sum(dim=-1) > 0.5
            wh = w_bal.clone()
            wh[:, 4] = torch.where(is_atk & (y8[:, 4] < 0.5), torch.full_like(wh[:, 4], 3.5), wh[:, 4])
            bce = -(y8 * torch.log(p_c) + (1.0 - y8) * torch.log(1.0 - p_c))
            brier = (p8 - y8).square()
            l_out = ((bce + 0.5 * brier) * wh * m8).sum() / (m8.sum() + 1e-4)

            if active_heads:
                per_h = max(32, 512 // len(active_heads))
                ci_l = []
                for k in active_heads:
                    bk = head_buckets[k]
                    ri = torch.randint(0, bk.numel(), (per_h,), device=device)
                    ci_l.append(bk[ri])
                ci = torch.cat(ci_l, dim=0)
                ia = tr_pi_g[ci]; ib = tr_pj_g[ci]; hk = tr_pk_g[ci]
                _, _, p8a, _ = wm_forward_from_sitin(brain, cf_gpu["sit_in"][ia], cf_gpu["gap"][ia], cf_gpu["a16"][ia])
                _, _, p8b, _ = wm_forward_from_sitin(brain, cf_gpu["sit_in"][ib], cf_gpu["gap"][ib], cf_gpu["a16"][ib])
                va = p8a.gather(1, hk.unsqueeze(1)).squeeze(1)
                vb = p8b.gather(1, hk.unsqueeze(1)).squeeze(1)
                marg = cf_margins[hk]
                hw = torch.where((hk <= 1) | (hk == 3), torch.full_like(marg, 2.2), torch.ones_like(marg))
                l_cf = (hw * F.relu(marg - (va - vb)).square()).mean() * 4.5
            else:
                l_cf = torch.tensor(0.0, device=device)

            loss = 1.5 * l_phys + 1.0 * l_sens + 1.0 * l_out + 1.4 * l_cf
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm_params, 1.5)
            opt.step()
            sum_phys += float(l_phys); sum_sens += float(l_sens); sum_out += float(l_out); sum_cf += float(l_cf)
            n_steps += 1
        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == args.wm_epochs:
            print(f"[PHASE-B EP {ep:02d}/{args.wm_epochs}] phys={sum_phys/n_steps:.4f} sens={sum_sens/n_steps:.4f} out={sum_out/n_steps:.4f} cf={sum_cf/n_steps:.4f}", flush=True)
            val_score, _, _, _, _ = evaluate_world_reasoner(brain, va_ds, va_all_idx, va_cf_tuple, ds_cf, device, f"VAL ep{ep:02d}")
            if val_score > best_val:
                best_val = val_score
                best_sd = {k: v.detach().cpu().clone() for k, v in brain.state_dict().items()}

    print("\n================ STRICT FROZEN BLIND AUDIT (NEVER SEEN IN TRAINING OR SELECTION!) ================", flush=True)
    bl_traj_idx = torch.arange(ds_blind["sit_in"].size(0), dtype=torch.long)
    bl_cf_tuple = (bl_cf_pi, bl_cf_pj, bl_cf_pk) if bl_cf_pi is not None else None
    evaluate_world_reasoner(brain, ds_blind, bl_traj_idx, bl_cf_tuple, ds_cf, device, "BLIND-LAST-EPOCH (zero selection)")

    if best_sd is not None:
        brain.load_state_dict(best_sd)
        brain.to(device)
    evaluate_world_reasoner(brain, ds_blind, bl_traj_idx, bl_cf_tuple, ds_cf, device, "BLIND-BEST-VAL   (internal-val selected)")

    # Phase C: Optional Pure-Reasoning Slow-to-Fast Self-Distillation into Action Hippocampus (ZERO PPO!)
    if args.compile_fast:
        compile_reasoning_into_fast_hippo(brain, tr_ds, device, epochs=8, lr=2.5e-4)

    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in brain.state_dict().items()}, "k_clusters": args.k_clusters}, args.out_pt)
    s_rel, s_zs, s_zd, s_a16, s_txt, s_q = load_parity_inputs(args.parity_ref)
    export_hbrn13_fp16_and_parity(brain, args.out_hbrn, s_rel, s_zs, s_zd, s_a16, s_txt, s_q)
    print(f"[DONE] Saved {args.out_pt} & {args.out_hbrn}", flush=True)


if __name__ == "__main__":
    main()
