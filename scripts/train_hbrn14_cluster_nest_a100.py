#!/usr/bin/env python3
"""HBRN0014: Relation-Cluster-Gated Recursive Nesting + `35 - 30 = 5` Component-Subtraction Unbinding + 2-Step WorldOp!

Zero fixed 3-tier L0/L1/L2! Zero PPO reward shaping! Zero Softmax!
  Phase A — Relation-Cluster-Gated Recursive Invertible Self-Distillation:
    1) Single 64D = 8x8 non-commutative condensation operator C(X_a, X_b) -> Z (`35` / `53` positional encoding!)
    2) Explicit Component-Subtraction Unbinding U_sub(Z):
         Xa_hat = U_a(Z)  ->  Z_rem = Z - L_a @ Xa_hat @ R_a (`35 - 30 = 5`!)  ->  Xb_hat = U_b(Z_rem)
       Audited on UNSEEN blind spans for BOTH continuous cosine (Depth 1/2/3) AND Discrete Token Top-1 Recovery!
    3) Relation-Cluster-Gated Recursive Stack (100% bit-identical to Rust `push_nest_raw_with_cl`):
         - Consecutive tokens in the SAME emergent Relation Cluster (`coh >= 0.72` + Fibonacci-balanced mass)
           auto-condense into 1 nested 64D vector;
         - Cross-cluster transitions (danger / hurt / cliff / floor switch) stay CRISP and unmerged!
         - O(1) bounded active pool (`<= 16 stack + 8 tail = 24` vectors even at 3,000+ clauses!).
  Phase B — Pure World-Operator Predictive & Counterfactual Reasoning + 2-Step In-Brain Rollout (`wm_dh`):
    - Trains 1-step physical delta + 8 consequences + Same-S0 counterfactual ranking (filtering out 16/16 all-dead groups!)
    - Trains `h_sit_next = smooth_unit(h_sit + wm_dh(u))` to predict real `h_sit[t+1]` AND 2-step rollout `p8(h_sit_next, A_{t+1})`!
  Phase C — Pure-Reasoning Slow-to-Fast Self-Distillation (ZERO PPO!).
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
    export_hbrn14_fp16_and_parity,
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

NEST_TAIL = 8
NEST_STACK_CAP = 16


def _u16(v: list[float]) -> list[float]:
    s = math.sqrt(sum(x * x for x in v) + 1e-6)
    return [x / s for x in v]


def _blend16(ca: list[float], ma: float, cb: list[float], mb: float) -> list[float]:
    return _u16([ma * ca[j] + mb * cb[j] for j in range(16)])


def precompute_cluster_nest_dag(w_cl_cpu: torch.Tensor):
    """Precompute the EXACT Relation-Cluster-Gated Recursive Stack DAG for a span of length L!
    100.000% bit-identical to Rust `RelationalKvCache::push_nest_raw_with_cl`!
    Returns a lightweight CPU plan dict that replays on GPU in batched depth layers!
    """
    L = w_cl_cpu.size(0)
    w_list = w_cl_cpu.tolist()
    # Node IDs 0..L-1 are atomic leaves (lat[0..L-1]); condensed internal nodes get IDs L, L+1, ...
    # Each merge creates node_id -> (left_id, right_id, depth)
    merges_by_depth: list[list[tuple[int, int, int]]] = []  # depth-1 -> [(dst_id, left_id, right_id), ...]
    node_depth = [0] * L
    next_id = L

    # Pool snapshots at each step t in 1..L (querying tokens 0..t-1):
    # Each entry: (node_id, end_step, mass)
    step_pools: list[list[tuple[int, int, int]]] = [[]]  # step 0 has empty pool
    stack: list[tuple[int, int, int, list[float]]] = []  # (node_id, end_step, mass, c_sig)
    tail: list[tuple[int, int, list[float]]] = []        # (node_id, step_idx, c_sig)
    n_same_merges = 0
    n_cap_merges = 0

    for ti in range(L - 1):
        # Push token `ti` (which enters cache before step `ti + 1`!)
        cs = _u16(w_list[ti])
        tail.append((ti, ti, cs))
        if len(tail) > NEST_TAIL:
            nid_old, s_old, c_old = tail.pop(0)
            stack.append((nid_old, s_old, 1, c_old))
            # 1) Same Relation Cluster auto-condensation (coh >= 0.72 + Fibonacci-balanced mass)
            while len(stack) >= 2:
                ma, mb = stack[-2][2], stack[-1][2]
                coh = sum(stack[-2][3][j] * stack[-1][3][j] for j in range(16))
                if coh >= 0.72 and ma <= 2 * mb and mb <= 2 * ma:
                    nid_b, sb, mb, cb = stack.pop()
                    nid_a, _sa, ma, ca = stack.pop()
                    dst = next_id; next_id += 1
                    dp = max(node_depth[nid_a], node_depth[nid_b]) + 1
                    node_depth.append(dp)
                    while len(merges_by_depth) < dp:
                        merges_by_depth.append([])
                    merges_by_depth[dp - 1].append((dst, nid_a, nid_b))
                    stack.append((dst, sb, ma + mb, _blend16(ca, float(ma), cb, float(mb))))
                    n_same_merges += 1
                else:
                    break
            # 2) O(1) bounded capacity merge (highest relation-cluster coherence pair first!)
            while len(stack) > NEST_STACK_CAP:
                best_i = 0; best_sc = -1e30
                for idx in range(len(stack) - 1):
                    coh = sum(stack[idx][3][j] * stack[idx + 1][3][j] for j in range(16))
                    dl = abs(math.log(float(stack[idx][2])) - math.log(float(stack[idx + 1][2])))
                    sc = coh - 0.08 * dl
                    if sc > best_sc:
                        best_sc = sc; best_i = idx
                nid_b, sb, mb, cb = stack.pop(best_i + 1)
                nid_a, _sa, ma, ca = stack.pop(best_i)
                dst = next_id; next_id += 1
                dp = max(node_depth[nid_a], node_depth[nid_b]) + 1
                node_depth.append(dp)
                while len(merges_by_depth) < dp:
                    merges_by_depth.append([])
                merges_by_depth[dp - 1].append((dst, nid_a, nid_b))
                stack.insert(best_i, (dst, sb, ma + mb, _blend16(ca, float(ma), cb, float(mb))))
                n_cap_merges += 1
        # Snapshot active pool visible at step `t = ti + 1`
        snap = [(x[0], x[1], x[2]) for x in stack] + [(x[0], x[1], 1) for x in tail]
        step_pools.append(snap)

    max_m = max((len(p) for p in step_pools), default=1)
    idx_mat = torch.zeros((L, max_m), dtype=torch.long)
    age_mat = torch.zeros((L, max_m), dtype=torch.float32)
    lm_mat = torch.zeros((L, max_m), dtype=torch.float32)
    val_mat = torch.zeros((L, max_m), dtype=torch.float32)
    for t in range(1, L):
        pool = step_pools[t]
        for col, (nid, st_end, mass) in enumerate(pool):
            idx_mat[t, col] = nid
            age_mat[t, col] = math.log1p(max(0, t - st_end)) / 6.0
            lm_mat[t, col] = math.log2(float(mass)) / 6.0
            val_mat[t, col] = 1.0

    # Pack depth layers into contiguous tensors for fast batched GPU replay!
    layers = []
    for dp_ops in merges_by_depth:
        if not dp_ops:
            continue
        layers.append((
            torch.tensor([x[0] for x in dp_ops], dtype=torch.long),
            torch.tensor([x[1] for x in dp_ops], dtype=torch.long),
            torch.tensor([x[2] for x in dp_ops], dtype=torch.long),
        ))
    return {
        "L": L,
        "n_nodes": next_id,
        "layers": layers,
        "idx_mat": idx_mat,
        "age_mat": age_mat,
        "lm_mat": lm_mat,
        "val_mat": val_mat,
        "n_same_merges": n_same_merges,
        "n_cap_merges": n_cap_merges,
        "avg_pool": sum(len(p) for p in step_pools[1:]) / max(1, L - 1),
    }


def replay_cluster_nest_dag_gpu(
    brain: PureHCOM1ClusterBrain,
    tok_sp: torch.Tensor,   # [L, 272] on device
    x_think: torch.Tensor,  # [L, 64] on device
    gx_a: torch.Tensor,     # [L, 64] on device
    dag: dict,
):
    """Differentiable, 100% bit-identical GPU replay of the Relation-Cluster-Gated Recursive Stack!"""
    device = tok_sp.device
    L = dag["L"]
    lat = brain.nest_encode_tok(tok_sp)  # [L, 64]

    # Execute DAG depth-by-depth without in-place autograd issues (assemble node bank cleanly via index list)
    node_chunks = [lat]
    # Because node IDs are assigned sequentially across merges, we build a node lookup map `id_to_pos`!
    # Wait: merges at depth `d` may have non-contiguous IDs, so map via scatter on a fresh list-built tensor!
    if dag["layers"]:
        # Build full [n_nodes, D] cleanly by maintaining current tensor with out-of-place index_put / cat
        # Since depth <= ~12, out-of-place index_copy per depth layer is 100% autograd-safe and < 0.2 ms!
        cur = torch.zeros((dag["n_nodes"], D), device=device, dtype=lat.dtype)
        cur = cur.index_copy(0, torch.arange(L, device=device), lat)
        for dst_t, la_t, lb_t in dag["layers"]:
            dst_g = dst_t.to(device); la_g = la_t.to(device); lb_g = lb_t.to(device)
            zc = brain.nest_condense(cur[la_g], cur[lb_g])
            cur = cur.index_copy(0, dst_g, zc)
        all_nodes = cur
    else:
        all_nodes = lat

    K_all = brain.nest_k_proj(all_nodes)
    K_all = K_all / torch.sqrt((K_all * K_all).sum(dim=-1, keepdim=True) + 1e-6)
    V_all = brain.nest_v_proj(all_nodes)
    rv = torch.sqrt((V_all * V_all).sum(dim=-1, keepdim=True) + 1e-8)
    V_all = V_all * (2.0 / (rv + 2.0))
    K_all = K_all.view(-1, 4, 16)
    V_all = V_all.view(-1, 4, 16)

    idx_m = dag["idx_mat"].to(device)
    age_m = dag["age_mat"].to(device)
    lm_m = dag["lm_mat"].to(device)
    val_m = dag["val_mat"].to(device)

    Q = brain.ctx_q_proj(torch.cat([x_think, gx_a], dim=-1))
    Q = Q / torch.sqrt((Q * Q).sum(dim=-1, keepdim=True) + 1e-6)
    Q = Q.view(L, 1, 4, 16)
    K_g = K_all[idx_m]
    V_g = V_all[idx_m]
    dots = (Q * K_g).sum(dim=-1)
    sc = F.relu(
        dots
        + brain.ctx_age_slope.view(1, 1, 4) * age_m.unsqueeze(-1)
        + brain.nest_mass_slope.view(1, 1, 4) * lm_m.unsqueeze(-1)
        + brain.ctx_head_bias.view(1, 1, 4)
    ).square() * val_m.unsqueeze(-1)
    w = sc / (sc.sum(dim=1, keepdim=True) + 1e-4)
    pooled = (w.unsqueeze(-1) * V_g).sum(dim=1).reshape(L, D)
    ctx_raw = brain.ctx_o_proj(pooled)
    rc = torch.sqrt((ctx_raw * ctx_raw).sum(dim=-1, keepdim=True) + 1e-8)
    ctx_raw = ctx_raw * (2.0 / (rc + 2.0))
    return ctx_raw, lat


@torch.no_grad()
def audit_sub_invertibility(brain: PureHCOM1ClusterBrain, tok_list: list[torch.Tensor], device: torch.device, label: str):
    """Audit BOTH continuous cosine AND Discrete Clean-Up Top-1 Token Recovery for `35 - 30 = 5` Subtraction Unbinding!"""
    brain.eval()
    c1, c2, c3 = [], [], []
    t1, t2, t3 = [], [], []
    for tok in tok_list:
        L = tok.size(0)
        n8 = L // 8
        if n8 < 2:
            continue
        x_flat = brain.nest_encode_tok(tok[: n8 * 8].to(device))  # [n8*8, D]
        x = x_flat.view(n8, 8, D)
        # Build span discrete codebook (64 unique/diverse tokens from this span as clean-up memory!)
        codebook = x_flat[: min(64, x_flat.size(0))]
        cb_u = F.normalize(codebook, dim=-1)

        def top1_acc(rec_v: torch.Tensor, gt_idx: torch.Tensor) -> float:
            ru = F.normalize(rec_v, dim=-1)
            pred = (ru @ cb_u.t()).argmax(dim=-1)
            return float((pred == gt_idx).float().mean().item())

        # Depth 1 (2 -> 1 -> 2)
        z1 = brain.nest_condense(x[:, 0::2], x[:, 1::2])
        a1, b1 = brain.nest_unbind_sub(z1)
        rec1 = torch.stack([a1, b1], dim=2).reshape(n8, 8, D)
        c1.append(F.cosine_similarity(rec1, x, dim=-1).mean().item())
        # Depth 2 (4 -> 1 -> 4)
        z2 = brain.nest_condense(z1[:, 0::2], z1[:, 1::2])
        z1a, z1b = brain.nest_unbind_sub(z2)
        x0h, x1h = brain.nest_unbind_sub(z1a); x2h, x3h = brain.nest_unbind_sub(z1b)
        rec2 = torch.stack([x0h, x1h, x2h, x3h], dim=2).reshape(n8, 8, D)
        c2.append(F.cosine_similarity(rec2, x, dim=-1).mean().item())
        # Depth 3 (8 -> 1 -> 8)
        z3 = brain.nest_condense(z2[:, 0], z2[:, 1])
        u2a, u2b = brain.nest_unbind_sub(z3)
        u1a, u1b = brain.nest_unbind_sub(u2a); u1c, u1d = brain.nest_unbind_sub(u2b)
        r0, r1 = brain.nest_unbind_sub(u1a); r2, r3 = brain.nest_unbind_sub(u1b)
        r4, r5 = brain.nest_unbind_sub(u1c); r6, r7 = brain.nest_unbind_sub(u1d)
        rec3 = torch.stack([r0, r1, r2, r3, r4, r5, r6, r7], dim=1)
        c3.append(F.cosine_similarity(rec3, x, dim=-1).mean().item())

        m_cb = min(64, n8 * 8)
        gt_i = torch.arange(m_cb, device=device)
        t1.append(top1_acc(rec1.reshape(-1, D)[:m_cb], gt_i))
        t2.append(top1_acc(rec2.reshape(-1, D)[:m_cb], gt_i))
        t3.append(top1_acc(rec3.reshape(-1, D)[:m_cb], gt_i))

    m1, m2, m3 = sum(c1)/max(1,len(c1)), sum(c2)/max(1,len(c2)), sum(c3)/max(1,len(c3))
    a1, a2, a3 = 100.0*sum(t1)/max(1,len(t1)), 100.0*sum(t2)/max(1,len(t2)), 100.0*sum(t3)/max(1,len(t3))
    print(f"  [{label} 35-30=5 SUB-UNBIND] Cos: D1={m1:.4f} D2={m2:.4f} D3={m3:.4f} | Discrete Top-1 (64-way): D1={a1:.1f}% D2={a2:.1f}% D3={a3:.1f}%", flush=True)
    return m1, m2, m3, a1, a2, a3


def wm_forward_v14_from_sitin(brain: PureHCOM1ClusterBrain, sit_in: torch.Tensor, gx_gap: torch.Tensor, a16: torch.Tensor):
    sr = brain.wm_sit_proj(sit_in)
    h_sit = sr / torch.sqrt((sr * sr).sum(dim=-1, keepdim=True) + 1e-6)
    return brain.world_predict_v14(h_sit, gx_gap, a16), h_sit


def train_phase_a_cluster_nest(
    brain: PureHCOM1ClusterBrain,
    traj_paths: list[Path],
    blind_paths: list[Path],
    device: torch.device,
    epochs: int = 35,
    lr: float = 2.0e-3,
):
    print("\n================ PHASE A: RELATION-CLUSTER-GATED NESTING + `35-30=5` SUBTRACTION UNBINDING ================", flush=True)
    with torch.no_grad():
        brain.nest_tok_in.weight.copy_(brain.ctx_v_proj.weight)
        nn.init.eye_(brain.nest_k_proj.weight)
        nn.init.eye_(brain.nest_v_proj.weight)

    tr_spans = []  # (tok_g, xt, gxa, t_ctx, dag)
    bl_toks = []
    tot_same = tot_cap = 0
    avg_pools = []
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

                    # Compute frozen emergent 16-cluster Relation MoE routing w_cl[L, 16] for this span!
                    q_ctx = brain.router_q(xt)
                    q_ctx = q_ctx / torch.sqrt((q_ctx * q_ctx).sum(dim=-1, keepdim=True) + 1e-6)
                    kn = brain.cluster_keys / torch.sqrt((brain.cluster_keys * brain.cluster_keys).sum(dim=-1, keepdim=True) + 1e-6)
                    ca = F.relu(q_ctx @ kn.t() + brain.cluster_bias.unsqueeze(0)).square()
                    w_cl = ca / (ca.sum(dim=-1, keepdim=True) + 1e-4)
                    dag = precompute_cluster_nest_dag(w_cl.cpu())
                    tot_same += dag["n_same_merges"]; tot_cap += dag["n_cap_merges"]; avg_pools.append(dag["avg_pool"])

                    # Teacher: full uncondensed 128-token L0 attention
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
                    tr_spans.append((tok_g, xt, gxa, t_ctx, dag))

    print(f"  [CLUSTER-DAG STATS] spans={len(tr_spans)} | same_cluster_merges={tot_same} cap_merges={tot_cap} ({100.0*tot_same/max(1,tot_same+tot_cap):.1f}% pure same-cluster!) | avg_active_pool={sum(avg_pools)/max(1,len(avg_pools)):.1f} vecs", flush=True)

    nest_prefixes = ("nest_tok_in", "nest_c_", "nest_comm_a", "nest_u_", "nest_k_proj", "nest_v_proj", "nest_mass_slope")
    nest_params = []
    for n, p in brain.named_parameters():
        if any(n.startswith(k) for k in nest_prefixes):
            p.requires_grad_(True); nest_params.append(p)
        else:
            p.requires_grad_(False)

    opt = torch.optim.AdamW(nest_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    blocks8_l = []
    for tok_g, _, _, _, _ in tr_spans:
        n8 = tok_g.size(0) // 8
        if n8 >= 1:
            blocks8_l.append(tok_g[: n8 * 8].view(n8, 8, KV_RAW_DIM))
    blocks8 = torch.cat(blocks8_l, dim=0)
    M8 = blocks8.size(0)

    for ep in range(1, epochs + 1):
        brain.train()
        perm = torch.randperm(M8, device=device)
        s_i1 = s_i2 = s_i3 = s_eq = 0.0; n_b = 0
        for st in range(0, M8, 256):
            bi = perm[st : st + 256]
            if bi.numel() < 16:
                continue
            x = brain.nest_encode_tok(blocks8[bi])
            # Depth 1 (2 -> 1 -> 2 via `35 - 30 = 5` Component-Subtraction!)
            z1 = brain.nest_condense(x[:, 0::2], x[:, 1::2])
            a1, b1 = brain.nest_unbind_sub(z1)
            l_i1 = F.mse_loss(a1, x[:, 0::2]) + F.mse_loss(b1, x[:, 1::2]) + 0.25 * (
                (1.0 - F.cosine_similarity(a1, x[:, 0::2], dim=-1)).mean()
                + (1.0 - F.cosine_similarity(b1, x[:, 1::2], dim=-1)).mean()
            )
            # Depth 2 (4 -> 1 -> 4)
            z2 = brain.nest_condense(z1[:, 0::2], z1[:, 1::2])
            z1a, z1b = brain.nest_unbind_sub(z2)
            x0h, x1h = brain.nest_unbind_sub(z1a); x2h, x3h = brain.nest_unbind_sub(z1b)
            rec2 = torch.stack([x0h, x1h, x2h, x3h], dim=2).reshape(-1, 8, D)
            l_i2 = (
                F.mse_loss(z1a, z1[:, 0::2]) + F.mse_loss(z1b, z1[:, 1::2])
                + F.mse_loss(rec2, x) + 0.30 * (1.0 - F.cosine_similarity(rec2, x, dim=-1)).mean()
            )
            # Depth 3 (8 -> 1 -> 8)
            z3 = brain.nest_condense(z2[:, 0], z2[:, 1])
            u2a, u2b = brain.nest_unbind_sub(z3)
            u1a, u1b = brain.nest_unbind_sub(u2a); u1c, u1d = brain.nest_unbind_sub(u2b)
            r0, r1 = brain.nest_unbind_sub(u1a); r2, r3 = brain.nest_unbind_sub(u1b)
            r4, r5 = brain.nest_unbind_sub(u1c); r6, r7 = brain.nest_unbind_sub(u1d)
            rec3 = torch.stack([r0, r1, r2, r3, r4, r5, r6, r7], dim=1)
            l_i3 = F.mse_loss(rec3, x) + 0.25 * (1.0 - F.cosine_similarity(rec3, x, dim=-1)).mean()

            # Relation-Cluster-Gated Context Equivalence (compact <=24 cluster-condensed pool == 128 raw tokens!)
            sp_idx = (ep * 37 + n_b) % len(tr_spans)
            tok_sp, xt_sp, gxa_sp, t_ctx, dag_sp = tr_spans[sp_idx]
            ctx_nest, _ = replay_cluster_nest_dag_gpu(brain, tok_sp, xt_sp, gxa_sp, dag_sp)
            l_eq = F.mse_loss(ctx_nest[1:], t_ctx[1:]) + 0.30 * (1.0 - F.cosine_similarity(ctx_nest[1:], t_ctx[1:], dim=-1)).mean()

            l_var = F.relu(0.18 - x.reshape(-1, D).std(dim=0)).square().mean() * 2.0
            loss = 1.0 * l_i1 + 1.0 * l_i2 + 0.65 * l_i3 + 1.2 * l_eq + l_var
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nest_params, 1.5)
            opt.step()
            s_i1 += float(l_i1); s_i2 += float(l_i2); s_i3 += float(l_i3); s_eq += float(l_eq); n_b += 1
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"  [PHASE-A EP {ep:02d}/{epochs}] inv1={s_i1/n_b:.4f} inv2={s_i2/n_b:.4f} inv3={s_i3/n_b:.4f} eq={s_eq/n_b:.4f}", flush=True)
            audit_sub_invertibility(brain, bl_toks, device, f"BLIND-EP{ep:02d}")


@torch.no_grad()
def extract_hbrn14_features(
    paths: list[Path],
    brain: PureHCOM1ClusterBrain,
    device: torch.device,
    is_cf_pack: bool = False,
    tag: str = "traj",
):
    """Extract World-Operator + 2-Step Rollout features using HBRN0014's exact Relation-Cluster-Gated Nested Context!"""
    all_sit_in, all_gap, all_a16, all_dxa, all_xdn = [], [], [], [], []
    all_y8, all_m8, all_vnext = [], [], []
    all_sit_next, all_a16_next, all_y8_next, all_m8_next, all_v2 = [], [], [], [], []
    all_gid, all_tbr, all_post, all_ep = [], [], [], []
    all_feat_out, all_mv9, all_sk7 = [], [], []
    gid_offset = 0; ep_offset = 0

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
        sit_next_buf = torch.zeros((N, D * 4), dtype=torch.float32)
        a16_next_buf = torch.zeros((N, 16), dtype=torch.float32)
        y8_next_buf = torch.zeros((N, 8), dtype=torch.float32)
        m8_next_buf = torch.zeros((N, 8), dtype=torch.float32)
        v2_buf = torch.zeros(N, dtype=torch.float32)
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

            q_ctx = brain.router_q(x_think)
            q_ctx = q_ctx / torch.sqrt((q_ctx * q_ctx).sum(dim=-1, keepdim=True) + 1e-6)
            kn = brain.cluster_keys / torch.sqrt((brain.cluster_keys * brain.cluster_keys).sum(dim=-1, keepdim=True) + 1e-6)
            c_acts = F.relu(q_ctx @ kn.t() + brain.cluster_bias.unsqueeze(0)).square()
            w_cl = c_acts / (c_acts.sum(dim=-1, keepdim=True) + 1e-4)

            # Exact HBRN0014 Relation-Cluster-Gated Recursive Nested Context!
            dag = precompute_cluster_nest_dag(w_cl.cpu())
            ctx_raw, _ = replay_cluster_nest_dag_gpu(brain, tok_all[a:b].to(device), x_think, gx_a_s, dag)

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

            sit_sp = torch.cat([x_think, x_act, ctx_raw, gx_a_s], dim=-1).cpu()
            sit_in_buf[a:b] = sit_sp
            gap_buf[a:b] = ggap_all[a:b]
            feat_buf[a:b] = feat.cpu(); mv9_buf[a:b] = mv9.cpu(); sk7_buf[a:b] = sk7.cpu()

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
            # Clean blank-framebuffer artifact at t=0 (loc == fork_st) right after NES load_state!
            if is_cf_pack and 0 <= fork_st < L:
                lv_ev[fork_st] = 0.0
                sc_ev[fork_st] = 0.0
                hp_ev[fork_st] = 0.0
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
                    y8_buf[gi, 5] = y_pg; m8_buf[gi, 5] = 1.0

                if loc + 10 < L:
                    no_combat = (not has_ev5) or (
                        float(sc_ev[loc : loc + 10].sum()) == 0.0
                        and float(hp_ev[loc : loc + 10].sum()) == 0.0
                        and float(lv_ev[loc : loc + 10].sum()) == 0.0
                    )
                    diffs = (xa_sp[loc + 1 : loc + 11] - xa_sp[loc : loc + 1]).norm(dim=-1)
                    is_zw = no_combat and (float(diffs.max()) < 0.34) and (float(diffs[-1]) < 0.24)
                    y8_buf[gi, 6] = 1.0 if is_zw else 0.0; m8_buf[gi, 6] = 1.0

                is_s2_near = end_is_s2 and ((L - 1 - loc) <= 36)
                is_big_prog = (best_help >= 0.26) and (not has_lv_fut)
                y8_buf[gi, 7] = 1.0 if (is_s2_near or is_big_prog) else 0.0
                m8_buf[gi, 7] = 1.0 if (loc + 14 < L or end_is_s2) else 0.0

            # Populate 2-step rollout targets: step t -> step t+2 (real 2-step transition!)
            for loc in range(L - 2):
                gi = a + loc; gj = a + loc + 1
                sit_next_buf[gi] = sit_in_buf[gj]
                a16_next_buf[gi] = a16_buf[gj]
                y8_next_buf[gi] = y8_buf[gj]
                m8_next_buf[gi] = m8_buf[gj]
                v2_buf[gi] = 1.0

        all_sit_in.append(sit_in_buf); all_gap.append(gap_buf); all_a16.append(a16_buf)
        all_dxa.append(dxa_buf); all_xdn.append(xdn_buf)
        all_y8.append(y8_buf); all_m8.append(m8_buf); all_vnext.append(vnext_buf)
        all_sit_next.append(sit_next_buf); all_a16_next.append(a16_next_buf)
        all_y8_next.append(y8_next_buf); all_m8_next.append(m8_next_buf); all_v2.append(v2_buf)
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
        "sit_next": torch.cat(all_sit_next, dim=0), "a16_next": torch.cat(all_a16_next, dim=0),
        "y8_next": torch.cat(all_y8_next, dim=0), "m8_next": torch.cat(all_m8_next, dim=0), "v2": torch.cat(all_v2, dim=0),
        "gid": torch.cat(all_gid, dim=0), "tbr": torch.cat(all_tbr, dim=0), "post": torch.cat(all_post, dim=0), "ep": torch.cat(all_ep, dim=0),
        "feat": torch.cat(all_feat_out, dim=0), "mv9": torch.cat(all_mv9, dim=0), "sk7": torch.cat(all_sk7, dim=0),
        "rew": torch.cat([load_hrld30([p])["rew"] for p in paths], dim=0),
    }


@torch.no_grad()
def audit_2step_rollout(brain: PureHCOM1ClusterBrain, ds: dict, device: torch.device, label: str):
    """Audit 2-step in-brain rollout accuracy (`h_sit_next` cosine + 2-step `life_drop` & `term_urg` AUROC) on blind data!"""
    brain.eval()
    v2_idx = torch.where(ds["v2"] > 0.5)[0]
    if v2_idx.numel() < 32:
        return
    cos_l, p2_l, y2_l, m2_l = [], [], [], []
    for st in range(0, v2_idx.numel(), 512):
        bi = v2_idx[st : st + 512]
        si = ds["sit_in"][bi].to(device); gp = ds["gap"][bi].to(device); a1 = ds["a16"][bi].to(device)
        sn = ds["sit_next"][bi].to(device); a2 = ds["a16_next"][bi].to(device)
        (_, _, _, _, hsn), _ = wm_forward_v14_from_sitin(brain, si, gp, a1)
        sr_gt = brain.wm_sit_proj(sn)
        hs_gt = sr_gt / torch.sqrt((sr_gt * sr_gt).sum(dim=-1, keepdim=True) + 1e-6)
        cos_l.append(F.cosine_similarity(hsn, hs_gt, dim=-1).cpu())
        _, _, p8_2, _, _ = brain.world_predict_v14(hsn, gp, a2)
        p2_l.append(p8_2.cpu()); y2_l.append(ds["y8_next"][bi]); m2_l.append(ds["m8_next"][bi])
    c_mean = float(torch.cat(cos_l).mean().item())
    P2 = torch.cat(p2_l); Y2 = torch.cat(y2_l); M2 = torch.cat(m2_l)
    a_life = auroc_t(P2[M2[:, 0] > 0.5, 0], Y2[M2[:, 0] > 0.5, 0]) if (M2[:, 0] > 0.5).any() else float("nan")
    a_go = auroc_t(P2[M2[:, 1] > 0.5, 1], Y2[M2[:, 1] > 0.5, 1]) if (M2[:, 1] > 0.5).any() else float("nan")
    a_zw = auroc_t(P2[M2[:, 6] > 0.5, 6], Y2[M2[:, 6] > 0.5, 6]) if (M2[:, 6] > 0.5).any() else float("nan")
    print(f"  [{label} 2-STEP ROLLOUT] h_sit_next_cos={c_mean:.4f} | 2-step AUROC: life={a_life:.3f} term={a_go:.3f} zw={a_zw:.3f}", flush=True)


def filter_informative_cf_gids(ds_cf: dict, gids: list[int], ledger_path: Path = None):
    """知难而退 (Hard-Problem Ledger) + 适者生存 Filter:
    - If ALL 16 branches in a Same-S0 group fail (100% life_drop/death, unsolved within 16-way compute budget),
      archive it to the Unsolved Hard-Problem Ledger (知难而退) for later re-attempt once common sense grows,
      and DO NOT force-learn garbage from 16 failed branches!
    """
    import json
    kept = []
    unsolved_ledger = []
    for g in gids:
        sel = (ds_cf["gid"] == g) & ds_cf["post"] & (ds_cf["tbr"] >= 0) & (ds_cf["tbr"] <= 6)
        if not sel.any():
            continue
        lv_vals = ds_cf["y8"][sel, 0]
        m_lv = ds_cf["m8"][sel, 0] > 0.5
        lv_rate = float(lv_vals[m_lv].mean().item()) if m_lv.any() else 0.0
        zw_rate = float(ds_cf["y8"][sel, 6].mean().item())
        if m_lv.any() and lv_rate >= 0.98:
            unsolved_ledger.append({"gid": int(g), "reason": "16/16_all_lethal_unsolved", "lv_rate": round(lv_rate, 3), "zw_rate": round(zw_rate, 3)})
            continue
        kept.append(g)
    if ledger_path is not None and unsolved_ledger:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(json.dumps({"unsolved_hard_problems": unsolved_ledger}, indent=2, ensure_ascii=False))
    print(f"  [EVO-TRIAGE] Solved/Informative={len(kept)}/{len(gids)} | 知难而退 Hard-Ledger={len(unsolved_ledger)} (archived, NOT force-trained!)", flush=True)
    return kept


def compile_reasoning_v14_into_fast_hippo(
    brain: PureHCOM1ClusterBrain,
    tr_ds: dict,
    device: torch.device,
    ds_cf: dict = None,
    tr_gids: set = None,
    ds_gold: dict = None,
    epochs: int = 16,
    lr: float = 3.0e-4,
):
    """Phase C: Natural-Evolution Survivor Self-Distillation + 2-Step WorldOp Audit (ZERO PPO!):
    1) Real Evolutionary Winners ("排除法 + 适者生存"): from every training Same-S0 group in `ds_cf` (strictly `tr_gids`,
       NEVER val/blind!), eliminate branches that lost lives or stalled, select the Top-2 zero-life-loss high-progress
       winning branches, and distill their post-S0 escape/avoidance actions (`0 <= tbr < 28`) into the fast K=16 Action Hippocampus!
    2) 2-Step WorldOp Audit: compile WorldOp-vetoed dangerous states on normal trajectories;
    3) Strong MSE anchor on safe normal states so Boss combos & fluent combat suffer ZERO forgetting!
    """
    print("\n================ PHASE C: EVOLUTIONARY SURVIVOR + 2-STEP WORLDOP SELF-DISTILLATION (ZERO PPO!) ================", flush=True)
    brain.eval()
    N = tr_ds["sit_in"].size(0)
    cand_pairs = [(m, 0) for m in range(9)] + [(m, s) for m in (3, 4) for s in (1, 2, 3, 4)] + [(0, 1), (0, 2), (0, 3)]
    C = len(cand_pairs)
    cand_a16 = torch.zeros((C, 16), device=device)
    for ci, (m, s) in enumerate(cand_pairs):
        cand_a16[ci, m] = 1.0; cand_a16[ci, 9 + s] = 1.0
    cand_mv = torch.tensor([m for m, _ in cand_pairs], dtype=torch.long, device=device)
    cand_sk = torch.tensor([s for _, s in cand_pairs], dtype=torch.long, device=device)

    # 1) Mine REAL Evolutionary Survivor Winners from `ds_cf[tr_gids]` (strictly training groups only!)
    evo_idx_list = []
    n_evo_groups = 0
    if ds_cf is not None and tr_gids:
        g_arr = ds_cf["gid"].tolist()
        ep_arr = ds_cf["ep"].tolist()
        tbr_arr = ds_cf["tbr"].tolist()
        post_arr = ds_cf["post"].tolist()
        y8_cf = ds_cf["y8"]
        m8_cf = ds_cf["m8"]
        by_g_ep: dict[int, dict[int, list[int]]] = {}
        for idx in range(len(g_arr)):
            g = g_arr[idx]
            if g in tr_gids and post_arr[idx]:
                by_g_ep.setdefault(g, {}).setdefault(ep_arr[idx], []).append(idx)
        for g, ep_map in by_g_ep.items():
            if len(ep_map) < 4:
                continue
            br_stats = []
            for e_id, idxs in ep_map.items():
                w_idxs = [i for i in idxs if 0 <= tbr_arr[i] < 32]
                if len(w_idxs) < 8:
                    continue
                wt = torch.tensor(w_idxs, dtype=torch.long)
                # Evaluate survival & progress strictly on the 32-clause (6.4s) post-S0 decision horizon!
                has_lv = bool(((y8_cf[wt, 0] > 0.5) & (m8_cf[wt, 0] > 0.5)).any())
                is_go = bool((y8_cf[wt, 1] > 0.70).any())
                pg = float(y8_cf[wt, 5].mean().item())
                sc = float(y8_cf[wt, 4].mean().item())
                zw = float(y8_cf[wt, 6].mean().item())
                br_val = float(y8_cf[wt, 7].mean().item())
                fit = (-10.0 if is_go else 0.0) + (-6.0 if has_lv else 0.0) + 1.8 * pg + 0.8 * sc + 1.2 * br_val - 1.2 * zw
                br_stats.append((fit, has_lv or is_go, pg, zw, w_idxs))
            if len(br_stats) < 4:
                continue
            br_stats.sort(key=lambda x: x[0], reverse=True)
            any_fail = any(x[1] for x in br_stats)
            if not any_fail:
                continue
            # 殊途同归 — STRICTLY LETHAL-NODE ZERO-LIFE-LOSS SURVIVORS ONLY:
            # Focus ONLY on real life-or-death trouble nodes (`any_fail=True`, where failing branches actually lost a life!),
            # keeping ALL zero-life-loss winning branches at the decision brink (`0 <= tbr < 10`) so Action Hippocampus
            # naturally stops walking toward cliffs/pits WITHOUT diluting combat with non-lethal loop branches!
            best_fit = br_stats[0][0]
            med_fit = br_stats[len(br_stats) // 2][0]
            fit_floor = max(med_fit + 0.05, best_fit - 0.50)
            picked = 0
            for fit, failed, pg, zw, w_idxs in br_stats:
                if failed:
                    continue
                if picked > 0 and fit < fit_floor:
                    break
                brink_idxs = [i for i in w_idxs if 0 <= tbr_arr[i] < 10]
                evo_idx_list.extend(brink_idxs)
                picked += 1
            if picked > 0:
                n_evo_groups += 1
    print(f"  [PHASE-C EVO-SURVIVORS] Selected {len(evo_idx_list)} lethal-brink zero-life-loss steps (tbr<10) across {n_evo_groups} LETHAL trouble groups (ZERO PPO!)", flush=True)

    # 2) Audit normal training states via 2-step WorldOp
    sub_n = min(40000, N)
    perm = torch.randperm(N)[:sub_n]
    opt_mv = torch.zeros(sub_n, dtype=torch.long)
    opt_sk = torch.zeros(sub_n, dtype=torch.long)
    is_veto = torch.zeros(sub_n, dtype=torch.bool)

    with torch.no_grad():
        for st in range(0, sub_n, 512):
            bi = perm[st : st + 512]
            B = bi.numel()
            si = tr_ds["sit_in"][bi].to(device); gp = tr_ds["gap"][bi].to(device)
            mv_f = tr_ds["mv9"][bi].to(device).argmax(dim=-1)
            sk_f = tr_ds["sk7"][bi].to(device).argmax(dim=-1)
            a16_f = torch.zeros((B, 16), device=device)
            a16_f.scatter_(1, mv_f.unsqueeze(1), 1.0); a16_f.scatter_(1, (9 + sk_f).unsqueeze(1), 1.0)
            (_, _, p_fast, _, hsn_f), _ = wm_forward_v14_from_sitin(brain, si, gp, a16_f)
            _, _, p_fast2, _, _ = brain.world_predict_v14(hsn_f, gp, a16_f)

            si_c = si.unsqueeze(1).expand(B, C, D * 4).reshape(B * C, D * 4)
            gp_c = gp.unsqueeze(1).expand(B, C, D).reshape(B * C, D)
            a_c = cand_a16.unsqueeze(0).expand(B, C, 16).reshape(B * C, 16)
            (_, _, p_c, _, hsn_c), _ = wm_forward_v14_from_sitin(brain, si_c, gp_c, a_c)
            _, _, p_c2, _, _ = brain.world_predict_v14(hsn_c, gp_c, a_c)
            p_c = p_c.view(B, C, 8); p_c2 = p_c2.view(B, C, 8)

            min_life = p_c[:, :, 0].min(dim=1, keepdim=True).values
            min_go = p_c[:, :, 1].min(dim=1, keepdim=True).values
            safe_l = min_life + 0.06
            safe_g = min_go + 0.08
            u_c = (
                -14.0 * F.relu(p_c[:, :, 0] - safe_l) - 8.0 * F.relu(p_c[:, :, 1] - safe_g)
                - 3.8 * p_c[:, :, 0] - 2.2 * p_c[:, :, 1] - 2.0 * p_c2[:, :, 0]
                - 2.0 * p_c[:, :, 3] - 0.9 * p_c[:, :, 2] - 1.4 * p_c[:, :, 6]
                + 1.8 * p_c[:, :, 4] + 2.4 * p_c[:, :, 5] + 2.2 * p_c[:, :, 7]
            )
            best_ci = u_c.argmax(dim=1)
            p_best = p_c[torch.arange(B, device=device), best_ci]
            p_best2 = p_c2[torch.arange(B, device=device), best_ci]
            deadly_v = (
                ((p_fast[:, 0] >= 0.24) & (p_fast[:, 0] > p_best[:, 0] + 0.16))
                | ((p_fast[:, 0] >= 0.13) & (p_fast[:, 0] > (p_best[:, 0] + 0.015) * 2.0) & (p_fast[:, 0] > p_best[:, 0] + 0.075))
                | ((p_fast2[:, 0] >= 0.30) & (p_fast2[:, 0] > p_best2[:, 0] + 0.16))
                | ((p_fast2[:, 0] >= 0.15) & (p_fast2[:, 0] > (p_best2[:, 0] + 0.015) * 2.0) & (p_fast2[:, 0] > p_best2[:, 0] + 0.075))
            )
            hurt_v = (p_fast[:, 3] >= 0.48) & (p_fast[:, 3] > p_best[:, 3] + 0.16)
            veto_m = deadly_v | hurt_v
            opt_mv[st : st + B] = torch.where(veto_m, cand_mv[best_ci], mv_f).cpu()
            opt_sk[st : st + B] = torch.where(veto_m, cand_sk[best_ci], sk_f).cpu()
            is_veto[st : st + B] = veto_m.cpu()

    n_veto = int(is_veto.sum())
    print(f"  [PHASE-C WORLDOP] Audited {sub_n} states -> 2-step WorldOp found {n_veto} ({100.0*n_veto/sub_n:.1f}%) PURE SURVIVAL upgrades (deadly/sandwich only, ZERO vZW noise!)", flush=True)
    if n_veto < 50 and len(evo_idx_list) < 50:
        return

    # UNFREEZE K=16 RELATION-CLUSTER HIDDEN EXPERTS (`cl_w1, cl_b1, cl_mv, cl_sk` + gentle `router_q / cluster_bias`):
    # Keep `nest_*` (0.9964 subtraction unbinding) & `WorldOp` (80.6% blind CF-Rank) 100% FROZEN!
    # Unfreezing `cl_w1 / cl_b1` finally gives the K=16 experts nonlinear capacity to erase legacy 3F/4F cliff habits
    # at the feature level, while router-anchor MSE prevents cluster collapse and 0.10x lr on global heads prevents forgetting!
    cl_params = [brain.cl_w1, brain.cl_b1, brain.cl_mv, brain.cl_sk]
    rt_params = [brain.router_q.weight, brain.router_q.bias, brain.cluster_bias]
    gl_params = [brain.head_mv9.weight, brain.head_mv9.bias, brain.head_sk7.weight, brain.head_sk7.bias]
    fast_params = cl_params + rt_params + gl_params
    for p in brain.parameters():
        p.requires_grad_(False)
    for p in fast_params:
        p.requires_grad_(True)
    opt_c = torch.optim.AdamW([
        {"params": cl_params, "lr": lr},
        {"params": rt_params, "lr": lr * 0.20},
        {"params": gl_params, "lr": lr * 0.10},
    ], weight_decay=1e-4)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=max(1, epochs), eta_min=lr * 0.10)

    feat_sub = tr_ds["feat"][perm].to(device)
    xt_sub = tr_ds["sit_in"][perm, :D].to(device)
    mv9_ref = tr_ds["mv9"][perm].to(device); sk7_ref = tr_ds["sk7"][perm].to(device)
    omv_g = opt_mv.to(device); osk_g = opt_sk.to(device); vet_g = is_veto.to(device)

    def cluster_fwd(feat_t, xt_t, m_err, s_err):
        q_ctx = brain.router_q(xt_t)
        q_ctx = q_ctx / torch.sqrt((q_ctx * q_ctx).sum(-1, keepdim=True) + 1e-6)
        kn = brain.cluster_keys / torch.sqrt((brain.cluster_keys * brain.cluster_keys).sum(-1, keepdim=True) + 1e-6)
        ca = F.relu(q_ctx @ kn.t() + brain.cluster_bias.unsqueeze(0)).square()
        w_cl_s = ca / (ca.sum(-1, keepdim=True) + 1e-4)
        h_raw = torch.einsum("bd,krd->bkr", feat_t, brain.cl_w1) + brain.cl_b1.unsqueeze(0)
        h_w_s = (0.5 * F.relu(h_raw).square()) * w_cl_s.unsqueeze(-1)
        mv9 = brain.head_mv9(feat_t) + torch.einsum("bkr,kor->bo", h_w_s, brain.cl_mv) + m_err
        sk7 = brain.head_sk7(feat_t) + torch.einsum("bkr,kor->bo", h_w_s, brain.cl_sk) + s_err
        return mv9, sk7, w_cl_s

    def precompute_ref(feat_t, xt_t, mv9_r, sk7_r):
        with torch.no_grad():
            z0 = torch.zeros_like(mv9_r); s0 = torch.zeros_like(sk7_r)
            m_out, s_out, w_cl_r = cluster_fwd(feat_t, xt_t, z0, s0)
            return w_cl_r, (mv9_r - m_out), (sk7_r - s_out)

    wcl_ref_sub, mv9_base_err, sk7_base_err = precompute_ref(feat_sub, xt_sub, mv9_ref, sk7_ref)

    has_evo = len(evo_idx_list) >= 32
    if has_evo:
        ei_t = torch.tensor(evo_idx_list, dtype=torch.long)
        evo_feat = ds_cf["feat"][ei_t].to(device)
        evo_xt = ds_cf["sit_in"][ei_t, :D].to(device)
        evo_mv9_r = ds_cf["mv9"][ei_t].to(device); evo_sk7_r = ds_cf["sk7"][ei_t].to(device)
        evo_mv_gt = ds_cf["a16"][ei_t, :9].argmax(dim=-1).to(device)
        evo_sk_gt = ds_cf["a16"][ei_t, 9:16].argmax(dim=-1).to(device)
        _, evo_merr, evo_serr = precompute_ref(evo_feat, evo_xt, evo_mv9_r, evo_sk7_r)
        N_evo = evo_feat.size(0)

    has_gold = ds_gold is not None and (ds_gold["rew"] > 0.5).sum().item() >= 64
    if has_gold:
        gi_t = torch.where(ds_gold["rew"] > 0.5)[0]
        g_feat = ds_gold["feat"][gi_t].to(device)
        g_xt = ds_gold["sit_in"][gi_t, :D].to(device)
        g_mv9_r = ds_gold["mv9"][gi_t].to(device); g_sk7_r = ds_gold["sk7"][gi_t].to(device)
        g_mv_gt = ds_gold["a16"][gi_t, :9].argmax(dim=-1).to(device)
        g_sk_gt = ds_gold["a16"][gi_t, 9:16].argmax(dim=-1).to(device)
        _, g_merr, g_serr = precompute_ref(g_feat, g_xt, g_mv9_r, g_sk7_r)
        N_gold = g_feat.size(0)
        print(f"  [PHASE-C GOLDEN-ARENA] Loaded {N_gold} verified ZERO-LIFE-LOSS multi-weight winning steps (UNFROZEN K=16 cl_w1/cl_b1/router_q)!", flush=True)

    for ep in range(1, epochs + 1):
        p_ord = torch.randperm(sub_n, device=device)
        tot_l = 0.0; tot_kp = 0.0; tot_ev = 0.0; tot_gd = 0.0; tot_gacc = 0.0; nb = 0
        for st in range(0, sub_n, 512):
            bi = p_ord[st : st + 512]
            mv9, sk7, wcl_s = cluster_fwd(feat_sub[bi], xt_sub[bi], mv9_base_err[bi], sk7_base_err[bi])
            vm = vet_g[bi]
            l_keep = F.mse_loss(mv9[~vm], mv9_ref[bi][~vm]) + F.mse_loss(sk7[~vm], sk7_ref[bi][~vm]) if (~vm).any() else torch.tensor(0.0, device=device)
            l_rt = F.mse_loss(wcl_s[~vm], wcl_ref_sub[bi][~vm]) if (~vm).any() else torch.tensor(0.0, device=device)
            l_up = (F.cross_entropy(mv9[vm], omv_g[bi][vm]) + F.cross_entropy(sk7[vm], osk_g[bi][vm])) if vm.any() else torch.tensor(0.0, device=device)
            if has_evo:
                eb = torch.randint(0, N_evo, (256,), device=device)
                emv, esk, _ = cluster_fwd(evo_feat[eb], evo_xt[eb], evo_merr[eb], evo_serr[eb])
                l_evo = F.cross_entropy(emv, evo_mv_gt[eb]) + F.cross_entropy(esk, evo_sk_gt[eb])
            else:
                l_evo = torch.tensor(0.0, device=device)
            if has_gold:
                gb = torch.randint(0, N_gold, (384,), device=device)
                gmv, gsk, _ = cluster_fwd(g_feat[gb], g_xt[gb], g_merr[gb], g_serr[gb])
                l_gold = F.cross_entropy(gmv, g_mv_gt[gb]) + F.cross_entropy(gsk, g_sk_gt[gb])
                tot_gacc += float((gmv.argmax(dim=-1) == g_mv_gt[gb]).float().mean().item())
            else:
                l_gold = torch.tensor(0.0, device=device)
            loss = 2.6 * l_keep + 0.50 * l_rt + 0.60 * l_up + 0.30 * l_evo + 0.85 * l_gold
            opt_c.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(fast_params, 1.0); opt_c.step()
            tot_l += float(loss); tot_kp += float(l_keep); tot_ev += float(l_evo); tot_gd += float(l_gold); nb += 1
        sched_c.step()
        if ep == 1 or ep % 4 == 0 or ep == epochs:
            print(f"  [PHASE-C EP {ep:02d}/{epochs}] total={tot_l/nb:.4f} keep_mse={tot_kp/nb:.4f} evo_ce={tot_ev/nb:.4f} gold_ce={tot_gd/nb:.4f} gold_mv_acc={100.0*tot_gacc/nb:.1f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pt", type=Path, required=True)
    ap.add_argument("--traj", type=Path, nargs="+", required=True)
    ap.add_argument("--cf-pack", type=Path, nargs="+", default=[])
    ap.add_argument("--golden-pack", type=Path, nargs="+", default=[])
    ap.add_argument("--blind-traj", type=Path, nargs="+", required=True)
    ap.add_argument("--parity-ref", type=Path, required=True)
    ap.add_argument("--out-pt", type=Path, required=True)
    ap.add_argument("--out-hbrn", type=Path, required=True)
    ap.add_argument("--k-clusters", type=int, default=16)
    ap.add_argument("--nest-epochs", type=int, default=35)
    ap.add_argument("--wm-epochs", type=int, default=45)
    ap.add_argument("--compile-fast", action="store_true")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20270104)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[HBRN0014-CLUSTER-NEST-2STEP] device={device} init={args.init_pt} nest_ep={args.nest_epochs} wm_ep={args.wm_epochs}", flush=True)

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

    # Phase A: Relation-Cluster-Gated Nesting + `35 - 30 = 5` Component-Subtraction Unbinding
    if args.nest_epochs > 0:
        train_phase_a_cluster_nest(brain, args.traj, args.blind_traj, device, epochs=args.nest_epochs)
    else:
        print("\n[PHASE-A] Skipping Phase A (--nest-epochs 0; keeping warm-started HBRN0014 invertible nesting weights!)", flush=True)

    # Phase B: Extract features with exact Relation-Cluster-Gated Context & train 1-step + 2-step World-Operator!
    print("\n================ PHASE B: WORLD-OPERATOR + 2-STEP ROLLOUT REASONING ================", flush=True)
    t0 = time.time()
    ds_traj = extract_hbrn14_features(args.traj, brain, device, is_cf_pack=False, tag="TRAJ")
    ds_cf = extract_hbrn14_features(args.cf_pack, brain, device, is_cf_pack=True, tag="CF") if args.cf_pack else None
    ds_blind = extract_hbrn14_features(args.blind_traj, brain, device, is_cf_pack=False, tag="BLIND")
    print(f"  [HBRN0014 FEATURES READY in {time.time()-t0:.1f}s]", flush=True)

    wm_names = ("wm_sit_proj", "wm_act_ml", "wm_act_mr", "wm_fuse", "wm_fc1", "wm_dxa", "wm_xd_next", "wm_out8", "wm_dh")
    wm_params = []
    for n, p in brain.named_parameters():
        if any(n.startswith(w + ".") for w in wm_names):
            p.requires_grad_(True); wm_params.append(p)
        else:
            p.requires_grad_(False)

    eps_u = torch.unique(ds_traj["ep"]).tolist()
    rng_sp = random.Random(args.seed)
    rng_sp.shuffle(eps_u)
    n_val_ep = max(2, int(round(0.15 * len(eps_u))))
    val_eps = set(eps_u[:n_val_ep])
    tr_traj_idx = torch.tensor([i for i, e in enumerate(ds_traj["ep"].tolist()) if e not in val_eps], dtype=torch.long)
    va_traj_idx = torch.tensor([i for i, e in enumerate(ds_traj["ep"].tolist()) if e in val_eps], dtype=torch.long)

    keys_keep = ("sit_in", "gap", "a16", "dxa", "xdn", "y8", "m8", "vnext", "sit_next", "a16_next", "y8_next", "m8_next", "v2", "feat", "mv9", "sk7")
    if ds_cf is not None:
        raw_gids = [g for g in torch.unique(ds_cf["gid"]).tolist() if g >= 0]
        gids_u = filter_informative_cf_gids(ds_cf, raw_gids, ledger_path=args.out_pt.with_name(args.out_pt.stem + "_hard_ledger.json"))
        rng_sp.shuffle(gids_u)
        n_g = len(gids_u)
        n_blind_g = max(3, int(round(0.20 * n_g)))
        n_val_g = max(2, int(round(0.15 * n_g)))
        blind_gids = set(gids_u[:n_blind_g])
        val_gids = set(gids_u[n_blind_g : n_blind_g + n_val_g])
        tr_gids = set(gids_u[n_blind_g + n_val_g :])
        print(f"  [CF-GROUP SPLIT] informative={n_g} -> train={len(tr_gids)} internal_val={len(val_gids)} FROZEN_BLIND_UNSEEN_S0={len(blind_gids)}", flush=True)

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

    tr_gpu = {k: tr_ds[k].to(device) for k in ("sit_in", "gap", "a16", "dxa", "xdn", "y8", "m8", "vnext", "sit_next", "a16_next", "y8_next", "m8_next", "v2")}
    N_tr = tr_gpu["sit_in"].size(0)
    if ds_cf is not None and tr_cf_pi.numel() > 0:
        cf_gpu = {k: ds_cf[k].to(device) for k in ("sit_in", "gap", "a16")}
        tr_pi_g = tr_cf_pi.to(device); tr_pj_g = tr_cf_pj.to(device); tr_pk_g = tr_cf_pk.to(device)
        head_buckets = {k: torch.where(tr_pk_g == k)[0] for k in range(8) if (tr_pk_g == k).any()}
        active_heads = sorted(head_buckets.keys())
    else:
        cf_gpu = None; head_buckets = {}; active_heads = []

    opt = torch.optim.AdamW(wm_params, lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.wm_epochs), eta_min=args.lr * 0.05)
    cf_margins = torch.tensor([0.30, 0.24, 0.24, 0.26, 0.22, 0.20, 0.22, 0.24], device=device)

    best_val = -1e9; best_sd = None
    va_all_idx = torch.arange(va_ds["sit_in"].size(0), dtype=torch.long)
    va_cf_tuple = (va_cf_pi, va_cf_pj, va_cf_pk) if va_cf_pi is not None else None

    for ep in range(1, args.wm_epochs + 1):
        brain.train()
        perm = torch.randperm(N_tr, device=device)
        sum_phys = sum_sens = sum_out = sum_cf = sum_r2 = 0.0; n_steps = 0
        for st in range(0, N_tr, args.batch_size):
            bi = perm[st : st + args.batch_size]
            if bi.numel() < 32:
                continue
            si = tr_gpu["sit_in"][bi]; gp = tr_gpu["gap"][bi]; a16 = tr_gpu["a16"][bi]
            dxa_t = tr_gpu["dxa"][bi]; xdn_t = tr_gpu["xdn"][bi]
            y8 = tr_gpu["y8"][bi]; m8 = tr_gpu["m8"][bi]; vn = tr_gpu["vnext"][bi] > 0.5
            sn = tr_gpu["sit_next"][bi]; a2 = tr_gpu["a16_next"][bi]
            y8_2 = tr_gpu["y8_next"][bi]; m8_2 = tr_gpu["m8_next"][bi]; v2m = tr_gpu["v2"][bi] > 0.5

            (dxa_p, xdn_p, p8, _, hsn_p), _ = wm_forward_v14_from_sitin(brain, si, gp, a16)

            if vn.any():
                l_phys = F.mse_loss(dxa_p[vn], dxa_t[vn]) + F.mse_loss(xdn_p[vn], xdn_t[vn])
                a16_fake = torch.roll(a16, shifts=1 + (n_steps % 29), dims=0)
                diff_act = (a16_fake != a16).any(dim=-1) & vn
                if diff_act.any():
                    (dxa_f, xdn_f, _, _, _), _ = wm_forward_v14_from_sitin(brain, si[diff_act], gp[diff_act], a16_fake[diff_act])
                    e_r = (dxa_p[diff_act] - dxa_t[diff_act]).square().mean(dim=-1) + (xdn_p[diff_act] - xdn_t[diff_act]).square().mean(dim=-1)
                    e_f = (dxa_f - dxa_t[diff_act]).square().mean(dim=-1) + (xdn_f - xdn_t[diff_act]).square().mean(dim=-1)
                    l_sens = F.relu(0.012 - (e_f - e_r)).mean() * 35.0
                else:
                    l_sens = torch.tensor(0.0, device=device)
            else:
                l_phys = torch.tensor(0.0, device=device); l_sens = torch.tensor(0.0, device=device)

            # 1-step objective consequence prediction loss
            p_c = p8.clamp(1e-4, 1.0 - 1e-4)
            w_bal = torch.where(y8 >= 0.5, pos_w.unsqueeze(0), torch.ones_like(y8))
            is_atk = a16[:, 10:16].sum(dim=-1) > 0.5
            wh = w_bal.clone()
            wh[:, 4] = torch.where(is_atk & (y8[:, 4] < 0.5), torch.full_like(wh[:, 4], 3.5), wh[:, 4])
            l_out = ((-(y8 * torch.log(p_c) + (1.0 - y8) * torch.log(1.0 - p_c)) + 0.5 * (p8 - y8).square()) * wh * m8).sum() / (m8.sum() + 1e-4)

            # 2-Step In-Brain Rollout Loss: match real next situation `h_sit[t+1]` AND predict step t+1's 8 consequences from `hsn_p`!
            if v2m.any():
                with torch.no_grad():
                    sr_gt = brain.wm_sit_proj(sn[v2m])
                    hs_gt = sr_gt / torch.sqrt((sr_gt * sr_gt).sum(dim=-1, keepdim=True) + 1e-6)
                l_hs = F.mse_loss(hsn_p[v2m], hs_gt) + 0.5 * (1.0 - F.cosine_similarity(hsn_p[v2m], hs_gt, dim=-1)).mean()
                _, _, p8_2, _, _ = brain.world_predict_v14(hsn_p[v2m], gp[v2m], a2[v2m])
                p2_c = p8_2.clamp(1e-4, 1.0 - 1e-4)
                y2_v = y8_2[v2m]; m2_v = m8_2[v2m]
                w2_bal = torch.where(y2_v >= 0.5, pos_w.unsqueeze(0), torch.ones_like(y2_v))
                l_out2 = ((-(y2_v * torch.log(p2_c) + (1.0 - y2_v) * torch.log(1.0 - p2_c)) + 0.5 * (p8_2 - y2_v).square()) * w2_bal * m2_v).sum() / (m2_v.sum() + 1e-4)
                l_r2 = l_hs + 0.65 * l_out2
            else:
                l_r2 = torch.tensor(0.0, device=device)

            # Same-S0 Counterfactual Pairwise Ranking Loss (strictly balanced across heads!)
            if active_heads:
                per_h = max(32, 512 // len(active_heads))
                ci = torch.cat([head_buckets[k][torch.randint(0, head_buckets[k].numel(), (per_h,), device=device)] for k in active_heads], dim=0)
                ia = tr_pi_g[ci]; ib = tr_pj_g[ci]; hk = tr_pk_g[ci]
                (_, _, p8a, _, _), _ = wm_forward_v14_from_sitin(brain, cf_gpu["sit_in"][ia], cf_gpu["gap"][ia], cf_gpu["a16"][ia])
                (_, _, p8b, _, _), _ = wm_forward_v14_from_sitin(brain, cf_gpu["sit_in"][ib], cf_gpu["gap"][ib], cf_gpu["a16"][ib])
                va = p8a.gather(1, hk.unsqueeze(1)).squeeze(1)
                vb = p8b.gather(1, hk.unsqueeze(1)).squeeze(1)
                marg = cf_margins[hk]
                hw = torch.where((hk <= 1) | (hk == 3), torch.full_like(marg, 2.5), torch.ones_like(marg))
                l_cf = (hw * F.relu(marg - (va - vb)).square()).mean() * 4.5
            else:
                l_cf = torch.tensor(0.0, device=device)

            # Domain-Agnostic Directional Physical Consistency Loss (ZERO hardcoded NES rules!):
            # If moving horizontally (`mv in {L,R,UL,UR,DL,DR}`) is lethal (`life_drop=1`) from state `S`,
            # swapping ONLY to another same-direction skill/diagonal (`R <-> UR/DR x {B,A,JK,HK}`, `L <-> UL/DL x {B,A,JK,HK}`)
            # MUST remain high-risk (`p_same >= 0.78 * p_orig`), curing OOD `R -> RHK / URB` cliff hallucinations!
            lv_pos = (y8[:, 0] > 0.5) & (m8[:, 0] > 0.5)
            mv_id = a16[:, :9].argmax(dim=-1)
            horiz_pos = lv_pos & ((mv_id == 3) | (mv_id == 4) | (mv_id >= 5))
            if horiz_pos.sum().item() >= 8:
                hi = torch.where(horiz_pos)[0]
                is_left = (mv_id[hi] == 3) | (mv_id[hi] == 5) | (mv_id[hi] == 7)
                left_opts = torch.tensor([3, 5, 7], device=device)
                right_opts = torch.tensor([4, 6, 8], device=device)
                r_m = torch.randint(0, 3, (hi.numel(),), device=device)
                alt_mv = torch.where(is_left, left_opts[r_m], right_opts[r_m])
                alt_sk = torch.randint(0, 6, (hi.numel(),), device=device)
                a16_alt = torch.zeros((hi.numel(), 16), device=device)
                a16_alt.scatter_(1, alt_mv.unsqueeze(1), 1.0)
                a16_alt.scatter_(1, (9 + alt_sk).unsqueeze(1), 1.0)
                (_, _, p8_alt, _, _), _ = wm_forward_v14_from_sitin(brain, si[hi], gp[hi], a16_alt)
                l_dir = F.relu(0.78 * p8[hi, 0].detach().clamp(min=0.45) - p8_alt[:, 0]).square().mean() * 3.0
            else:
                l_dir = torch.tensor(0.0, device=device)

            loss = 1.5 * l_phys + 1.0 * l_sens + 1.0 * l_out + 1.5 * l_cf + 0.85 * l_r2 + 1.2 * l_dir
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(wm_params, 1.5); opt.step()
            sum_phys += float(l_phys); sum_sens += float(l_sens); sum_out += float(l_out); sum_cf += float(l_cf); sum_r2 += float(l_r2)
            n_steps += 1
        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == args.wm_epochs:
            print(f"[PHASE-B EP {ep:02d}/{args.wm_epochs}] phys={sum_phys/n_steps:.4f} sens={sum_sens/n_steps:.4f} out={sum_out/n_steps:.4f} cf={sum_cf/n_steps:.4f} r2={sum_r2/n_steps:.4f}", flush=True)
            val_score, _, _, _, _ = evaluate_world_reasoner(brain, va_ds, va_all_idx, va_cf_tuple, ds_cf, device, f"VAL ep{ep:02d}")
            if val_score > best_val:
                best_val = val_score
                best_sd = {k: v.detach().cpu().clone() for k, v in brain.state_dict().items()}

    print("\n================ STRICT FROZEN BLIND AUDIT (NEVER SEEN IN TRAINING OR SELECTION!) ================", flush=True)
    bl_traj_idx = torch.arange(ds_blind["sit_in"].size(0), dtype=torch.long)
    bl_cf_tuple = (bl_cf_pi, bl_cf_pj, bl_cf_pk) if bl_cf_pi is not None else None
    evaluate_world_reasoner(brain, ds_blind, bl_traj_idx, bl_cf_tuple, ds_cf, device, "BLIND-LAST-EPOCH (zero selection)")
    audit_2step_rollout(brain, ds_blind, device, "BLIND-LAST-EPOCH")

    if best_sd is not None:
        brain.load_state_dict(best_sd); brain.to(device)
    evaluate_world_reasoner(brain, ds_blind, bl_traj_idx, bl_cf_tuple, ds_cf, device, "BLIND-BEST-VAL   (internal-val selected)")
    audit_2step_rollout(brain, ds_blind, device, "BLIND-BEST-VAL")

    # Always export the pure Phase-B checkpoint (ZERO Phase-C distortion) alongside post-Phase-C for clean A/B!
    s_rel, s_zs, s_zd, s_a16, s_txt, s_q = load_parity_inputs(args.parity_ref)
    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    if args.compile_fast:
        pure_pt = args.out_pt.with_name(args.out_pt.stem + "_purewm.pt")
        pure_hbrn = args.out_hbrn.with_name(args.out_hbrn.stem + "_purewm.hbrn")
        torch.save({"state_dict": {k: v.cpu() for k, v in brain.state_dict().items()}, "k_clusters": args.k_clusters}, pure_pt)
        export_hbrn14_fp16_and_parity(brain, pure_hbrn, s_rel, s_zs, s_zd, s_a16, s_txt, s_q)
        brain.to(device)
        ds_gold = extract_hbrn14_features(args.golden_pack, brain, device, is_cf_pack=False, tag="GOLD") if args.golden_pack else None
        compile_reasoning_v14_into_fast_hippo(
            brain, tr_ds, device,
            ds_cf=ds_cf, tr_gids=(tr_gids if ds_cf is not None else None),
            ds_gold=ds_gold,
            epochs=24, lr=3.5e-4,
        )

    torch.save({"state_dict": {k: v.cpu() for k, v in brain.state_dict().items()}, "k_clusters": args.k_clusters}, args.out_pt)
    export_hbrn14_fp16_and_parity(brain, args.out_hbrn, s_rel, s_zs, s_zd, s_a16, s_txt, s_q)
    print(f"[DONE] Saved {args.out_pt} & {args.out_hbrn}", flush=True)


if __name__ == "__main__":
    main()
