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
N_V_SUB = 3
N_GOAL_SLOTS = 2  # s_goal_b (local bridge B_hat) + s_goal_gap (x_b - x_a missing-relation gap!)
N_ACT_SLOTS = N_SLOTS + N_V_SUB + 1 + N_GOAL_SLOTS  # 16: 8 visual + sem + hist + [e_B, e_D, e_pur] + s_ltm + [s_goal_b, s_goal_gap]
K_GOAL_OPS = 8
K_CLUSTERS = 4
CLUSTER_RANK = 24


def signed_harmonic_intersect(a: torch.Tensor, c: torch.Tensor, eps: float = 1e-4):
    """Exact differentiable ZERO-Softmax signed intersection `a ∩ c` and V-complement `(a ∪ c) \\ (a ∩ c)`."""
    ap, an = F.relu(a), F.relu(-a)
    cp, cn = F.relu(c), F.relu(-c)
    ip = (2.0 * ap * cp) / (ap + cp + eps)
    in_ = (2.0 * an * cn) / (an + cn + eps)
    z_inter = ip - in_
    dp = F.relu(ap - ip) + F.relu(cp - ip)
    dn = F.relu(an - in_) + F.relu(cn - in_)
    z_diff = dp - dn
    return z_inter, z_diff


class PureHCOM1ClusterBrain(nn.Module):
    """Pure Dual-Layer HCOM1 + K=4 Emergent Sparse ReLU^2 Weight Clusters + GramNestedV + Diagonal Habituation (`HBRN0005`, ~498 KB FP16!)."""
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
        self.act_layer = HcomV3Layer(n_slots=N_ACT_SLOTS)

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

        # Stage V: ZERO-Softmax GramNestedV V-Conflict Intersection (`A ∩ C -> B`) & Sub-Expressions Written Into V (HBRN0005, +80.5 KB FP16)
        # Zero-loss warm-start from HBRN0004: `v_sub_gate = 0` and `v_sub_out = 0` => exact 0.0 diff at step 0!
        self.v_basis_in = nn.Linear(D, D, bias=False)
        self.v_basis_out = nn.Linear(D, D, bias=False)
        nn.init.eye_(self.v_basis_in.weight)
        nn.init.eye_(self.v_basis_out.weight)
        self.v_q_gate = nn.Linear(D, D)
        self.v_k_gate = nn.Linear(D, D)
        self.v_repel_b = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        # Tiny non-zero init (0.06) breaks ReLU^2 zero-gradient saddle point while keeping CL78 warm-start nearly exact!
        self.v_sub_gate = nn.Parameter(torch.full((N_V_SUB,), 0.06, dtype=torch.float32))
        self.v_sub_out = nn.Linear(D * N_V_SUB, D * 2)
        nn.init.zeros_(self.v_sub_out.weight)
        nn.init.zeros_(self.v_sub_out.bias)
        tri = torch.triu(torch.ones(8, 8, dtype=torch.bool), diagonal=1)
        ti, tj = torch.where(tri)
        self.register_buffer("v_pair_i", ti, persistent=False)
        self.register_buffer("v_pair_j", tj, persistent=False)

        # Stage LTM: First-Class Long-Memory Outcome Context (`HBRN0006`, +2.5 KB FP16)
        # Integrates 128D S^{127} EpisodicOutcomeMemory (`ltm32 = [ltm_bad(16), ltm_good(16)]`) as:
        #   1) 14th `ROLE_HISTORY_DONE` context slot into `act_layer`'s V bank (zero-init for clean warm-start)
        #   2) Diagonal pitfall-avoidance (`ltm_neg <= 0`) & proven-action reinforcement (`ltm_pos >= 0`) gates
        self.ltm_slot_proj = nn.Linear(32, D)
        nn.init.zeros_(self.ltm_slot_proj.weight)
        nn.init.zeros_(self.ltm_slot_proj.bias)
        self.ltm_ctx_gate = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        self.ltm_neg_mv = nn.Linear(16, 9, bias=False)
        self.ltm_neg_sk = nn.Linear(16, 7, bias=False)
        self.ltm_pos_mv = nn.Linear(16, 9, bias=False)
        self.ltm_pos_sk = nn.Linear(16, 7, bias=False)
        with torch.no_grad():
            self.ltm_neg_mv.weight.copy_(-0.90 * hm_m)
            self.ltm_neg_sk.weight.copy_(-0.55 * hs_m)
            self.ltm_pos_mv.weight.copy_(0.15 * hm_m)
            self.ltm_pos_sk.weight.copy_(0.15 * hs_m)

        # Stage G: Slow-Thinking Local 64D = 8x8 Non-Commutative Abstract Goal Operator (`HBRN0007`, +51.3 KB FP16)
        # Trained FIRST on long-memory (A, B, C, D) chains in Eye v3's crisp 4x64D `s_env` space (ZERO Softmax, ZERO WRAM!).
        # Outputs local bridge `x_b = Op(x_a)` and missing-relation gap `x_gap = x_b - x_a` as 2 gated V-bank slots BEFORE sparse clusters!
        self.goal_enc = nn.Linear(4 * D, D, bias=False)
        self.goal_dec = nn.Linear(D, 4 * D, bias=False)  # Python Stage-1 training decoder only (not exported to Rust!)
        self.goal_route_k = nn.Parameter(torch.randn(K_GOAL_OPS, D) * 0.15)
        self.goal_route_b = nn.Parameter(torch.zeros(K_GOAL_OPS))
        self.goal_op_ml = nn.Parameter(torch.eye(8).unsqueeze(0).repeat(K_GOAL_OPS, 1, 1) * 0.2 + torch.randn(K_GOAL_OPS, 8, 8) * 0.08)
        self.goal_op_mr = nn.Parameter(torch.eye(8).unsqueeze(0).repeat(K_GOAL_OPS, 1, 1) * 0.2 + torch.randn(K_GOAL_OPS, 8, 8) * 0.08)
        self.register_buffer("goal_eye8", torch.eye(8), persistent=False)
        self.goal_b_proj = nn.Linear(D, D)
        self.goal_gap_proj = nn.Linear(D, D)
        nn.init.normal_(self.goal_b_proj.weight, std=0.004); nn.init.zeros_(self.goal_b_proj.bias)
        nn.init.normal_(self.goal_gap_proj.weight, std=0.004); nn.init.zeros_(self.goal_gap_proj.bias)
        # Tiny non-zero gate (0.001) + std=0.004 breaks zero-grad saddle while keeping CL138 Boss 0.00% flip at step 0!
        self.goal_slot_gate = nn.Parameter(torch.full((N_GOAL_SLOTS,), 0.001, dtype=torch.float32))

    def goal_encode_sv(self, s_env_u: torch.Tensor) -> torch.Tensor:
        return smooth_unit(self.goal_enc(s_env_u))

    def goal_decode_sv(self, x64: torch.Tensor) -> torch.Tensor:
        return smooth_unit(self.goal_dec(x64))

    def goal_step_op(self, x64: torch.Tensor) -> torch.Tensor:
        w = F.relu(torch.matmul(x64, self.goal_route_k.t()) + self.goal_route_b.unsqueeze(0)).square()
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-5)
        ml = torch.einsum("bk,kij->bij", w, self.goal_op_ml)
        mr = torch.einsum("bk,kij->bij", w, self.goal_op_mr)
        X = x64.view(-1, 8, 8)
        eye8 = self.goal_eye8.unsqueeze(0)
        Y = torch.bmm(ml, X) + torch.bmm(eye8 - ml, torch.bmm(X, mr))
        return smooth_unit(Y.reshape(-1, D))

    def eff_hab_weights(self):
        w_hm = -F.relu(-self.hab_mv.weight) * self.hab_mv_mask
        w_hs = -F.relu(-self.hab_sk.weight) * self.hab_sk_mask
        return w_hm, w_hs

    def eff_ltm_weights(self):
        w_ln_m = -F.relu(-self.ltm_neg_mv.weight) * self.hab_mv_mask
        w_ln_s = -F.relu(-self.ltm_neg_sk.weight) * self.hab_sk_mask
        w_lp_m = F.relu(self.ltm_pos_mv.weight) * self.hab_mv_mask
        w_lp_s = F.relu(self.ltm_pos_sk.weight) * self.hab_sk_mask
        return w_ln_m, w_ln_s, w_lp_m, w_lp_s

    def step_clause(
        self,
        rel_slots: torch.Tensor,  # [B, 8, 64]
        z_static: torch.Tensor,   # [B, 128]
        z_dyn: torch.Tensor,      # [B, 128]
        prev_a16: torch.Tensor,   # [B, 16]
        txt_emb: torch.Tensor,    # [B, 128]
        q_chain: torch.Tensor,    # [B, 64]
        hab_grad_mask: torch.Tensor = None,  # Optional [B, 1] straight-through mask so only adv<0 stasis updates hab!
        ltm32: torch.Tensor = None,          # Optional [B, 32] long-memory outcome ledger [ltm_bad(16), ltm_good(16)]
        ltm_neg_grad_mask: torch.Tensor = None,
        ltm_pos_grad_mask: torch.Tensor = None,
    ):
        B = rel_slots.size(0)
        if ltm32 is None:
            ltm32 = torch.zeros((B, 32), device=rel_slots.device, dtype=rel_slots.dtype)
        ltm_bad = F.relu(ltm32[:, :16])
        ltm_good = F.relu(ltm32[:, 16:32])
        # Super-linear ReLU^2 futility conviction: gentle when ltm_bad<=2.0 (normal play/Boss combat untouched!),
        # quadratic conviction above 2.0 so repeatedly proven-useless actions ALWAYS overturn strong habits!
        ltm_bad_eff = ltm_bad + 0.35 * F.relu(ltm_bad - 2.0).square()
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

        # --- Stage V: ZERO-Softmax GramNestedV V-Conflict Intersection & Complement Sub-Expressions Written Into V! ---
        z_v = self.v_basis_in(slots_vis_foc)                    # [B, 8, 64]
        zu_v = smooth_unit(z_v)                                 # [B, 8, 64]
        gram = torch.matmul(zu_v, zu_v.transpose(1, 2))         # [B, 8, 8]
        pair_g = F.relu(gram[:, self.v_pair_i, self.v_pair_j]).square()  # [B, 28]
        qk_v = F.relu((self.v_k_gate(slots_vis_foc) * self.v_q_gate(x_think).unsqueeze(1)).sum(-1) / math.sqrt(D))  # [B, 8]
        pw_raw = pair_g * (0.25 + qk_v[:, self.v_pair_i] * qk_v[:, self.v_pair_j])
        pw = pw_raw / (pw_raw.sum(dim=-1, keepdim=True) + 1e-6) # [B, 28]

        zi = z_v[:, self.v_pair_i, :]                           # [B, 28, 64]
        zj = z_v[:, self.v_pair_j, :]                           # [B, 28, 64]
        z_inter, z_diff = signed_harmonic_intersect(zi, zj)
        z_b = (z_inter * pw.unsqueeze(-1)).sum(dim=1)           # [B, 64] derived midpoint B = A ∩ C
        z_d = ((z_diff - F.relu(self.v_repel_b) * z_inter) * pw.unsqueeze(-1)).sum(dim=1)  # [B, 64] V-complement D = (A∪C)\B
        z_all_b = z_inter.max(dim=1).values                     # [B, 64]
        z_pur = (
            F.relu(F.relu(z_v) - F.relu(z_all_b).unsqueeze(1))
            - F.relu(F.relu(-z_v) - F.relu(-z_all_b).unsqueeze(1))
        ).sum(dim=1)

        e_b = soft_cap64(self.v_basis_out(z_b), 2.0)
        e_d = soft_cap64(self.v_basis_out(z_d), 2.0)
        e_pur = soft_cap64(self.v_basis_out(z_pur), 2.0)
        g_sub = self.v_sub_gate / (1.0 + self.v_sub_gate.abs()) # [3] in (-1, 1); 0.0 at warm-start!
        sub_slots = torch.stack([g_sub[0] * e_b, g_sub[1] * e_d, g_sub[2] * e_pur], dim=1)  # [B, 3, 64]

        # Append derived V-conflict sub-expressions + Long-Memory Outcome Context + Slow-Thinking 8x8 GoalOp slots into act_layer's V bank (16 slots)!
        g_ltm = self.ltm_ctx_gate / (1.0 + self.ltm_ctx_gate.abs())
        s_ltm = g_ltm * soft_cap64(self.ltm_slot_proj(ltm32.clamp(0.0, 4.0)), 2.0)  # [B, 64]

        # Stage G: Slow-Thinking Local 8x8 GoalOp (abstract local bridge B_hat + missing-relation gap x_b - x_a!)
        s_env_u = smooth_unit(rel_slots[:, :4, :].reshape(B, 4 * D))
        gx_a = self.goal_encode_sv(s_env_u)                                          # [B, 64]
        gx_b = self.goal_step_op(gx_a)                                               # [B, 64]
        gx_gap = gx_b - gx_a                                                         # [B, 64]
        g_goal = self.goal_slot_gate / (1.0 + self.goal_slot_gate.abs())             # [2] in (-1, 1)
        s_goal_b = g_goal[0] * soft_cap64(self.goal_b_proj(gx_b), 2.0)               # [B, 64] slot 14
        s_goal_gap = g_goal[1] * soft_cap64(self.goal_gap_proj(gx_gap), 2.0)         # [B, 64] slot 15

        slots_foc = torch.cat(
            [slots_vis_foc, s_sem.unsqueeze(1), s_hist.unsqueeze(1), sub_slots, s_ltm.unsqueeze(1), s_goal_b.unsqueeze(1), s_goal_gap.unsqueeze(1)],
            dim=1,
        )  # [B, 16, 64]

        x_act = self.act_layer(x_think, slots_foc)
        feat = torch.cat([x_think, x_act], dim=-1)              # [B, 128]

        # --- Stage B: Post-Act Low-Rank Sparse ReLU^2 Weight Clusters + NestedV Readout ---
        h_raw = torch.einsum("bd,krd->bkr", feat, self.cl_w1) + self.cl_b1.unsqueeze(0)
        h_cl = 0.5 * F.relu(h_raw).square()
        h_weighted = h_cl * w_cl.unsqueeze(-1)                  # [B, K, R] exact 0 for inactive clusters!

        dfeat = torch.einsum("bkr,kdr->bd", h_weighted, self.cl_w2)
        feat_out = feat + dfeat + self.v_sub_out(torch.cat([e_b, e_d, e_pur], dim=-1))

        w_hm, w_hs = self.eff_hab_weights()
        hab_mv_term = F.linear(hab16, w_hm)
        hab_sk_term = F.linear(hab16, w_hs)
        if hab_grad_mask is not None:
            hab_mv_term = hab_grad_mask * hab_mv_term + (1.0 - hab_grad_mask) * hab_mv_term.detach()
            hab_sk_term = hab_grad_mask * hab_sk_term + (1.0 - hab_grad_mask) * hab_sk_term.detach()
        w_ln_m, w_ln_s, w_lp_m, w_lp_s = self.eff_ltm_weights()
        ltm_neg_mv_t = F.linear(ltm_bad_eff, w_ln_m)
        ltm_neg_sk_t = F.linear(ltm_bad_eff, w_ln_s)
        ltm_pos_mv_t = F.linear(ltm_good, w_lp_m)
        ltm_pos_sk_t = F.linear(ltm_good, w_lp_s)
        if ltm_neg_grad_mask is not None:
            ltm_neg_mv_t = ltm_neg_grad_mask * ltm_neg_mv_t + (1.0 - ltm_neg_grad_mask) * ltm_neg_mv_t.detach()
            ltm_neg_sk_t = ltm_neg_grad_mask * ltm_neg_sk_t + (1.0 - ltm_neg_grad_mask) * ltm_neg_sk_t.detach()
        if ltm_pos_grad_mask is not None:
            ltm_pos_mv_t = ltm_pos_grad_mask * ltm_pos_mv_t + (1.0 - ltm_pos_grad_mask) * ltm_pos_mv_t.detach()
            ltm_pos_sk_t = ltm_pos_grad_mask * ltm_pos_sk_t + (1.0 - ltm_pos_grad_mask) * ltm_pos_sk_t.detach()
        mv9 = self.head_mv9(feat_out) + torch.einsum("bkr,kor->bo", h_weighted, self.cl_mv) + hab_mv_term + ltm_neg_mv_t + ltm_pos_mv_t
        sk7 = self.head_sk7(feat_out) + torch.einsum("bkr,kor->bo", h_weighted, self.cl_sk) + hab_sk_term + ltm_neg_sk_t + ltm_pos_sk_t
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
    """Export `PureHCOM1ClusterBrain` to FP16 `HBRN0006` + golden parity `HBRNP005` (both params & buffers FP16!)."""
    out_hbrn.parent.mkdir(parents=True, exist_ok=True)
    m = brain.cpu().eval()
    with torch.no_grad():
        w_hm, w_hs = m.eff_hab_weights()
        m.hab_mv.weight.copy_(w_hm)
        m.hab_sk.weight.copy_(w_hs)
        w_ln_m, w_ln_s, w_lp_m, w_lp_s = m.eff_ltm_weights()
        m.ltm_neg_mv.weight.copy_(w_ln_m)
        m.ltm_neg_sk.weight.copy_(w_ln_s)
        m.ltm_pos_mv.weight.copy_(w_lp_m)
        m.ltm_pos_sk.weight.copy_(w_lp_s)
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
        f.write(b"HBRN0007")
        f.write(struct.pack("<II", m.k_clusters, m.rank))
        # Shared trunk (act_layer.decays length = 16)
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
        # Stage V: GramNestedV V-Conflict Sub-Expressions in V (HBRN0005)
        wf16(f, m.v_basis_in.weight); wf16(f, m.v_basis_out.weight)
        w_lin(f, m.v_q_gate); w_lin(f, m.v_k_gate)
        wf16(f, m.v_repel_b.view(1)); wf16(f, m.v_sub_gate)
        w_lin(f, m.v_sub_out)
        # Stage LTM: Long-Memory Outcome Context (HBRN0006)
        w_lin(f, m.ltm_slot_proj)
        wf16(f, m.ltm_ctx_gate.view(1))
        wf16(f, m.ltm_neg_mv.weight); wf16(f, m.ltm_neg_sk.weight)
        wf16(f, m.ltm_pos_mv.weight); wf16(f, m.ltm_pos_sk.weight)
        # Stage G: Slow-Thinking Local 8x8 GoalOp (HBRN0007, +51.3 KB FP16)
        wf16(f, m.goal_enc.weight)
        wf16(f, m.goal_route_k); wf16(f, m.goal_route_b)
        wf16(f, m.goal_op_ml); wf16(f, m.goal_op_mr)
        w_lin(f, m.goal_b_proj); w_lin(f, m.goal_gap_proj)
        wf16(f, m.goal_slot_gate)
    print(f"[EXPORT-HBRN0007] Wrote {out_hbrn} ({out_hbrn.stat().st_size/1024:.1f} KB FP16)", flush=True)

    par_p = out_hbrn.with_suffix(".parity.bin")
    n = s_rel.size(0)
    s_a16_p = s_a16.clone()
    s_ltm_p = torch.zeros((n, 32), dtype=torch.float32)
    if n >= 4:
        s_a16_p[2, 4] = 3.5; s_a16_p[2, 9] = 3.5
        s_a16_p[3, 3] = 2.8; s_a16_p[3, 15] = 2.8
        # Inject non-zero LTM bad (>2.0 to exercise quadratic futility!) & good action ledgers on parity samples 2 & 3!
        s_ltm_p[2, 4] = 4.6; s_ltm_p[2, 9] = 1.8; s_ltm_p[2, 16 + 1] = 1.5
        s_ltm_p[3, 3] = 5.2; s_ltm_p[3, 12] = 2.8; s_ltm_p[3, 16 + 4] = 2.1; s_ltm_p[3, 16 + 13] = 1.4
    with par_p.open("wb") as f:
        f.write(b"HBRNP005")
        f.write(struct.pack("<III", n, m.k_clusters, m.rank))
        with torch.no_grad():
            for i in range(n):
                out = m.step_clause(
                    s_rel[i:i+1], s_zs[i:i+1], s_zd[i:i+1], s_a16_p[i:i+1],
                    s_txt[i:i+1], s_q[i:i+1], ltm32=s_ltm_p[i:i+1],
                )
                for arr in [
                    s_rel[i].reshape(-1), s_zs[i], s_zd[i], s_a16_p[i], s_txt[i], s_q[i], s_ltm_p[i],
                    out["mv9"][0], out["sk7"][0], out["next_z"][0],
                    out["stall_logit"].view(1), out["vloss"].view(1), out["q_next"][0],
                    out["cluster_w"][0], out["slot_focus"][0],
                ]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
    print(f"[EXPORT-HBRN0006] Wrote golden parity {par_p} ({par_p.stat().st_size/1024:.1f} KB)", flush=True)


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
    has_ltm_in = (magic == b"HBRNP005")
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
        if has_ltm_in:
            pos[0] += 4 * 32
        pos[0] += 4 * tail_f
    return torch.stack(rels), torch.stack(zss), torch.stack(zds), torch.stack(a16s), torch.stack(txts), torch.stack(qs)


def load_compat_sd(model: PureHCOM1ClusterBrain, sd: dict):
    sd2 = dict(sd)
    old_dec = None
    # Clean zero-loss warm-start from HBRN0003/4/5 (preserve all existing decays when widening act_layer 10/13 -> 14)!
    if "act_layer.decays" in sd2 and sd2["act_layer.decays"].shape != model.act_layer.decays.shape:
        old_dec = sd2.pop("act_layer.decays")
    res = model.load_state_dict(sd2, strict=False)
    if old_dec is not None:
        with torch.no_grad():
            n_copy = min(old_dec.size(-1), model.act_layer.decays.size(-1))
            model.act_layer.decays[:, :n_copy].copy_(old_dec[:, :n_copy])
    return res


def mine_slow_goal_abcd(paths: list[Path], max_per_ep: int = 120, seed: int = 42):
    """Mine HARD zero-damage wandering dead-end (A, B, C, D) tuples in Eye v3's 4x64D `s_env` space (100% pure pixels!)."""
    rng = torch.Generator().manual_seed(seed)
    tr = load_hrld30(paths)
    N = tr["mv"].size(0)
    ep, rew, zone, step = tr["ep"], tr["rew"], tr["zone"], tr["step"]
    sv = smooth_unit(tr["rel"][:, :4, :].reshape(N, 4 * D))

    spans, s0 = [], 0
    for i in range(1, N):
        if int(ep[i]) != int(ep[i - 1]) or int(step[i]) <= int(step[i - 1]):
            spans.append((s0, i))
            s0 = i
    spans.append((s0, N))

    wander_by_zone = {z: [] for z in range(5)}
    for a0, a1 in spans:
        L = a1 - a0
        if L < 24:
            continue
        er, ez = rew[a0:a1], zone[a0:a1]
        for t in range(10, L - 10, 2):
            win = er[t - 10 : t + 10]
            if float(win.min()) > -0.5 and float(win.max()) < 0.8 and float(win.sum()) <= 0.1:
                wander_by_zone[int(ez[t])].append(a0 + t)
    wander_t = {z: torch.tensor(v, dtype=torch.long) for z, v in wander_by_zone.items() if len(v) >= 16}

    idx_a, idx_b, idx_c, idx_d, kind_l, zone_l, ep_l = [], [], [], [], [], [], []
    n_floor = n_prog = 0
    for ep_i, (a0, a1) in enumerate(spans):
        L = a1 - a0
        if L < 24:
            continue
        ep_rew, ep_sv, ep_z = rew[a0:a1], sv[a0:a1], zone[a0:a1]
        milestones = []
        for t in range(16, L):
            if float(ep_rew[t]) >= 8.0:
                milestones.append((t, 1))
            elif t % 10 == 0 and float(ep_rew[t - 6 : t + 1].sum()) >= 2.5 and float(ep_rew[t - 6 : t + 1].min()) > -2.0:
                milestones.append((t, 0))
        added = 0
        for t_c, knd in milestones:
            for dt in (16, 24, 34, 46):
                t_a = t_c - dt
                if t_a < 2:
                    continue
                t_b = t_a + (dt // 2)
                if float((ep_sv[t_a] * ep_sv[t_b]).sum()) > 0.94 or float((ep_sv[t_a] * ep_sv[t_c]).sum()) > 0.92:
                    continue
                za = int(ep_z[t_a])
                if za not in wander_t:
                    continue
                cand = wander_t[za]
                perm = cand[torch.randint(0, len(cand), (min(64, len(cand)),), generator=rng)]
                vc = sv[perm]
                c_ad = (vc * ep_sv[t_a].unsqueeze(0)).sum(-1)
                c_bd = (vc * ep_sv[t_b].unsqueeze(0)).sum(-1)
                c_cd = (vc * ep_sv[t_c].unsqueeze(0)).sum(-1)
                valid = (c_bd < 0.78) & (c_cd < 0.78)
                if not valid.any():
                    continue
                best_j = int(torch.where(valid, c_ad - 0.35 * c_bd, torch.full_like(c_ad, -9.0)).argmax())
                idx_a.append(a0 + t_a); idx_b.append(a0 + t_b); idx_c.append(a0 + t_c); idx_d.append(int(perm[best_j]))
                kind_l.append(knd); zone_l.append(za); ep_l.append(ep_i)
                if knd == 1: n_floor += 1
                else: n_prog += 1
                added += 1
                if added >= max_per_ep:
                    break
            if added >= max_per_ep:
                break

    if not idx_a:
        return None
    ia, ib, ic, id_ = [torch.tensor(x, dtype=torch.long) for x in (idx_a, idx_b, idx_c, idx_d)]
    return {
        "sv_a": sv[ia], "sv_b": sv[ib], "sv_c": sv[ic], "sv_d": sv[id_],
        "kind": torch.tensor(kind_l, dtype=torch.long),
        "zone": torch.tensor(zone_l, dtype=torch.long),
        "ep_idx": torch.tensor(ep_l, dtype=torch.long),
        "n_floor": n_floor, "n_prog": n_prog, "n_spans": len(spans),
    }


@torch.no_grad()
def eval_slow_goal_op(brain: PureHCOM1ClusterBrain, ds: dict, device, tag: str):
    if ds is None or len(ds["kind"]) == 0:
        return {"bd1": 0.0, "bdf1": 0.0, "cd2": 0.0, "margin": 0.0}
    brain.eval()
    sa = ds["sv_a"].to(device); sb = ds["sv_b"].to(device); sc = ds["sv_c"].to(device); sd = ds["sv_d"].to(device)
    xa = brain.goal_encode_sv(sa)
    xb = brain.goal_step_op(xa)
    xc = brain.goal_step_op(xb)
    gb = brain.goal_decode_sv(xb)
    gc = brain.goal_decode_sv(xc)
    cb1 = (gb * sb).sum(-1); cc1 = (gb * sc).sum(-1); cd1 = (gb * sd).sum(-1)
    cc2 = (gc * sc).sum(-1); cd2 = (gc * sd).sum(-1)
    bd1 = float((cb1 > cd1).float().mean()) * 100.0
    ord1 = float((cb1 > cc1).float().mean()) * 100.0
    cd2_acc = float((cc2 > cd2).float().mean()) * 100.0
    mf = ds["kind"].to(device) == 1
    bdf1 = float((cb1[mf] > cd1[mf]).float().mean()) * 100.0 if mf.any() else 0.0
    margin = float((cb1 - cd1).mean())
    z_t = ds["zone"].to(device)
    z_parts = []
    for z in range(5):
        zm = z_t == z
        if zm.sum() >= 5:
            z_parts.append(f"z{z}:{float((cb1[zm] > cd1[zm]).float().mean())*100:.0f}%({int(zm.sum())})")
    print(
        f"  [SLOW-GOAL {tag:12s}] N={len(ds['kind']):4d}(fl={int(mf.sum()):3d}) | Hop1 B>D={bd1:5.1f}% (Floor:{bdf1:5.1f}% B>C:{ord1:4.1f}% B-D={margin:+.3f}) | Hop2 C>D={cd2_acc:5.1f}% | {' '.join(z_parts)}",
        flush=True,
    )
    return {"bd1": bd1, "bdf1": bdf1, "cd2": cd2_acc, "margin": margin}


def train_slow_goal_stage1(brain: PureHCOM1ClusterBrain, ds_all: dict, device, epochs: int = 25, lr: float = 3.0e-3, blind_ds: dict = None):
    """Stage 1 Causal Slow-Thinking Trainer: splits ds_all by contiguous episode IDs (85% train / 15% internal-val, ZERO blind leakage!),
    trains ONLY `GoalOp` core (`goal_enc/dec/route/op_ml/op_mr`), picks best on internal-val, and audits blind read-only!"""
    if ds_all is None or len(ds_all["kind"]) < 64:
        print("  [SLOW-GOAL] Too few (A,B,C,D) tuples; skipping Stage-1 update.", flush=True)
        return False, {"bd1": 0.0, "bdf1": 0.0, "cd2": 0.0, "margin": 0.0}
    # Episode-disjoint strided split (every 7th episode -> ~14.3% internal-val covering ALL 5 zones evenly, ZERO blind leakage!)
    m_iv = (ds_all["ep_idx"] % 7) == 6
    m_tr = ~m_iv
    if m_iv.sum() < 24 or m_tr.sum() < 64:
        n = len(ds_all["kind"]); cut = int(n * 0.85)
        m_tr = torch.arange(n) < cut; m_iv = ~m_tr

    def sub_ds(mask):
        return {k: (v[mask] if isinstance(v, torch.Tensor) else v) for k, v in ds_all.items()}

    ds_tr, ds_iv = sub_ds(m_tr), sub_ds(m_iv)
    goal_core_pre = ("goal_enc", "goal_dec", "goal_route_", "goal_op_")
    params = [p for n, p in brain.named_parameters() if n.startswith(goal_core_pre)]
    for p in params: p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    sa_t = ds_tr["sv_a"].to(device); sb_t = ds_tr["sv_b"].to(device)
    sc_t = ds_tr["sv_c"].to(device); sd_t = ds_tr["sv_d"].to(device)
    Ntr = sa_t.size(0)
    best_iv = -1.0
    best_sd = {n: p.detach().cpu().clone() for n, p in brain.named_parameters() if n.startswith(goal_core_pre)}

    for ep in range(1, epochs + 1):
        brain.train()
        perm = torch.randperm(Ntr, device=device)
        for st in range(0, Ntr, 128):
            bi = perm[st : st + 128]
            if len(bi) < 16: continue
            sa, sb, sc, sd = sa_t[bi], sb_t[bi], sc_t[bi], sd_t[bi]
            xa = brain.goal_encode_sv(sa)
            xb = brain.goal_step_op(xa)
            xc = brain.goal_step_op(xb)
            ga, gb, gc = brain.goal_decode_sv(xa), brain.goal_decode_sv(xb), brain.goal_decode_sv(xc)
            l_rec = (1.0 - (ga * sa).sum(-1)).square().mean()
            cb1, cc1, cd1 = (gb * sb).sum(-1), (gb * sc).sum(-1), (gb * sd).sum(-1)
            cb2, cc2, cd2 = (gc * sb).sum(-1), (gc * sc).sum(-1), (gc * sd).sum(-1)
            l_h1 = (1.0 - cb1).square().mean() + 2.0 * F.relu(cd1 - cb1 + 0.30).square().mean() + 0.5 * F.relu(cc1 - cb1 + 0.05).square().mean()
            l_h2 = (1.0 - cc2).square().mean() + 2.0 * F.relu(cd2 - cc2 + 0.30).square().mean() + 0.8 * F.relu(cb2 - cc2 + 0.05).square().mean()
            loss = 0.5 * l_rec + l_h1 + l_h2
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
        if ep == epochs or ep % 5 == 0:
            with torch.no_grad():
                brain.eval()
                xa_v = brain.goal_encode_sv(ds_iv["sv_a"].to(device))
                gb_v = brain.goal_decode_sv(brain.goal_step_op(xa_v))
                iv_bd = float(((gb_v * ds_iv["sv_b"].to(device)).sum(-1) > (gb_v * ds_iv["sv_d"].to(device)).sum(-1)).float().mean()) * 100.0
                if iv_bd > best_iv:
                    best_iv = iv_bd
                    best_sd = {n: p.detach().cpu().clone() for n, p in brain.named_parameters() if n.startswith(goal_core_pre)}

    # Restore best internal-val Slow-Thinking weights (ZERO blind peeking!)
    with torch.no_grad():
        for n, p in brain.named_parameters():
            if n in best_sd:
                p.copy_(best_sd[n].to(device))
    eval_slow_goal_op(brain, ds_tr, device, "INTERNAL-TR")
    iv_res = eval_slow_goal_op(brain, ds_iv, device, "INTERNAL-VAL")
    if blind_ds is not None:
        eval_slow_goal_op(brain, blind_ds, device, "BLIND-ONLY")
    verified = iv_res["bd1"] >= 78.0
    print(f"  [SLOW-GOAL GATE] internal_val B>D={iv_res['bd1']:.1f}% (>=78% required) -> verified={verified}", flush=True)
    return verified, iv_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["warmup", "goal_warmup", "ppo"], required=True)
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
    ap.add_argument("--goal-traj", nargs="*", default=[], help="Long-memory HRLD3003 trajectories for Stage-1 Slow-Thinking GoalOp (A,B,C,D) mining")
    ap.add_argument("--goal-blind-traj", nargs="*", default=[], help="Strictly held-out blind HRLD3003 trajectories for read-only Slow-Thinking audit (NEVER trained on!)")
    ap.add_argument("--goal-epochs", type=int, default=10, help="Stage-1 Slow-Thinking GoalOp epochs per round")
    ap.add_argument("--goal-lr", type=float, default=2.0e-3, help="Stage-1 Slow-Thinking GoalOp LR")
    ap.add_argument("--unattenuate-goal-slots", action="store_true", help="Set act_layer.decays[14:16]=1.0 so Slow-Thinking GoalOp slots are NOT attenuated by 0.92^14 (~0.29x)!")
    ap.add_argument("--soft-rescale-focus", type=float, default=0.0, help="If >0 and |cluster_slot_focus|_max > val, rescale smoothly to [-val, val] on load")
    ap.add_argument("--ref-uses-a16", action="store_true", help="Pass real prev_a16 to ref_brain (use when ref_pt is CL37+ trained with HRLD3002)")
    ap.add_argument("--align-eye-v2", action="store_true", help="Align brain & GramNestedV onto Eye v2 disentangled s_env[0..3] tokens")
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
    miss, unexp = load_compat_sd(brain, sd)
    if args.soft_rescale_focus > 0.0:
        with torch.no_grad():
            mx = float(brain.cluster_slot_focus.abs().max())
            if mx > args.soft_rescale_focus:
                brain.cluster_slot_focus.mul_(args.soft_rescale_focus / mx)
                print(f"[SLOT-FOCUS RESCALE] Rescaled exploded cluster_slot_focus max {mx:.2f} -> {args.soft_rescale_focus:.2f}", flush=True)
    n_p = sum(p.numel() for p in brain.parameters())
    print(f"[HCOM1-CLUSTER mode={args.mode}] N={N} params={n_p:,} ({n_p*2/1024:.1f} KB FP16) | new_cluster_keys={len(miss)} unexp={len(unexp)}", flush=True)

    rel_g = data["rel"].to(device); zs_g = data["zs"].to(device); zd_g = data["zd"].to(device)
    qin_g = data["qin"].to(device); a16_g = data["a16"].to(device); ltm32_g = data["ltm32"].to(device)
    mv_g = data["mv"].to(device); sk_g = data["sk"].to(device)
    olp_g = data["old_lp"].to(device); adv_g = adv.to(device)
    z_a16 = torch.zeros((N, 16), device=device)
    z_ltm = torch.zeros((N, 32), device=device)
    z_txt = torch.zeros((N, SEM_DIM), device=device)

    if args.mode == "warmup":
        # Phase 1: Emergent Self-Organized Cluster Discovery / Eye-v2 Alignment (ZERO scene labels to router!)
        aw = torch.exp((adv_g * 0.7).clamp(-1.5, 1.8))
        aw = aw / aw.mean()

        if args.align_eye_v2:
            with torch.no_grad():
                brain.v_sub_gate.fill_(0.15)
        cl_prefixes = ("router_", "cluster_", "cl_", "act_in_proj", "v_")
        trunk_p = [p for n, p in brain.named_parameters() if not n.startswith(cl_prefixes)]
        cl_p = [p for n, p in brain.named_parameters() if n.startswith(cl_prefixes)]
        opt = torch.optim.AdamW([
            {"params": trunk_p, "lr": args.lr * (0.65 if args.align_eye_v2 else 0.12)},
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
                loss = la + (0.25 if args.align_eye_v2 else 0.55) * lr_org
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.5)
                opt.step()
                if args.align_eye_v2:
                    with torch.no_grad():
                        brain.hab_mv.weight.copy_(brain.hab_mv.weight.clamp(-2.4, -0.15) * brain.hab_mv_mask)
                        brain.hab_sk.weight.copy_(brain.hab_sk.weight.clamp(-2.4, -0.15) * brain.hab_sk_mask)
                l_act_s += float(la.detach()); l_reg_s += float(lr_org.detach()); nb += 1
            if ep == 1 or ep % 4 == 0 or ep == args.epochs:
                sg = (brain.v_sub_gate / (1.0 + brain.v_sub_gate.abs())).detach().tolist()
                print(f"  [WARMUP Ep {ep:2d}/{args.epochs}] act_loss={l_act_s/max(1,nb):.3f} self_org={l_reg_s/max(1,nb):.3f} v_sub={[round(x,2) for x in sg]}", flush=True)
        print_emergent_cluster_heatmap(brain, rel_g, zs_g, zd_g, a16_g, qin_g, data["zone"], device)

    elif args.mode == "goal_warmup":
        # Stage 1 Pure Slow-Thinking Pre-Training: FREEZE 100% of init trunk/cluster weights,
        # carve out (or refine) the 64D = 8x8 GoalOp abstract relational space from long-memory (A, B, C, D) chains FIRST!
        for p in brain.parameters():
            p.requires_grad_(False)
        if args.unattenuate_goal_slots:
            with torch.no_grad():
                old_d = brain.act_layer.decays[0, 14:16].tolist()
                brain.act_layer.decays[:, 14:16].fill_(1.0)
                print(f"[UNATTENUATE] act_layer.decays[14:16]: {[round(x,3) for x in old_d]} -> [1.0, 1.0] (3.3x Slow-Thinking slot release!)", flush=True)
        goal_paths = [Path(p) for p in (args.goal_traj if args.goal_traj else args.traj)]
        blind_paths = [Path(p) for p in args.goal_blind_traj] if args.goal_blind_traj else []
        print(f"[STAGE-1 GOAL-WARMUP] Mining (A,B,C,D) from {len(goal_paths)} train bins (blind={len(blind_paths)} bins)...", flush=True)
        ds_goal = mine_slow_goal_abcd(goal_paths, max_per_ep=120, seed=args.seed)
        ds_blind = mine_slow_goal_abcd(blind_paths, max_per_ep=120, seed=args.seed + 99) if blind_paths else None
        goal_ok, _ = train_slow_goal_stage1(brain, ds_goal, device, epochs=args.epochs, lr=args.goal_lr, blind_ds=ds_blind)

        # Stage 1.5: Bridge Alignment (ONLY train goal_b_proj, goal_gap_proj, goal_slot_gate while BOTH GoalOp core AND trunk/clusters stay 100% FROZEN!)
        ref_b = PureHCOM1ClusterBrain().to(device)
        load_compat_sd(ref_b, sd)
        had_goal_in_init = ("goal_enc.weight" in sd)
        if not had_goal_in_init:
            with torch.no_grad():
                ref_b.goal_slot_gate.zero_()
        ref_b.eval().requires_grad_(False)

        if goal_ok and args.cs_traj and Path(args.cs_traj).exists():
            print(f"\n[STAGE-1.5 BRIDGE-ALIGN] Aligning ONLY (goal_b_proj, goal_gap_proj, goal_slot_gate) into frozen act_layer V-bank (had_goal={had_goal_in_init})...", flush=True)
            for p in brain.parameters():
                p.requires_grad_(False)
            bridge_pre = ("goal_b_proj", "goal_gap_proj", "goal_slot_gate")
            br_params = [p for n, p in brain.named_parameters() if n.startswith(bridge_pre)]
            for p in br_params:
                p.requires_grad_(True)
            with torch.no_grad():
                if not had_goal_in_init:
                    nn.init.normal_(brain.goal_b_proj.weight, std=0.08); nn.init.zeros_(brain.goal_b_proj.bias)
                    nn.init.normal_(brain.goal_gap_proj.weight, std=0.08); nn.init.zeros_(brain.goal_gap_proj.bias)
                    brain.goal_slot_gate.fill_(0.22)
                elif args.unattenuate_goal_slots:
                    # Smoothly re-center gate before 3.3x decay boost so initial logits stay close to init checkpoint!
                    brain.goal_slot_gate.mul_(0.55)

            csd = load_hrld30([Path(args.cs_traj)])
            cs_n = csd["mv"].size(0)
            cr = csd["rel"].to(device); czs = csd["zs"].to(device); czd = csd["zd"].to(device)
            cq = csd["qin"].to(device); cmv = csd["mv"].to(device); csk = csd["sk"].to(device)
            ca16 = csd["a16"].to(device); ctxt = torch.zeros((cs_n, SEM_DIM), device=device)

            with torch.no_grad():
                r_pm_l, r_ps_l = [], []
                for st in range(0, N, 256):
                    sl = slice(st, st + 256)
                    ro = ref_b.step_clause(rel_g[sl], zs_g[sl], zd_g[sl], a16_g[sl], z_txt[sl], qin_g[sl], ltm32=ltm32_g[sl])
                    r_pm_l.append(F.softmax(ro["mv9"] / args.temp, -1))
                    r_ps_l.append(F.softmax(ro["sk7"] / args.temp, -1))
                ref_pm_all, ref_ps_all = torch.cat(r_pm_l), torch.cat(r_ps_l)

                ce0_l = []
                for st in range(0, cs_n, 256):
                    sl = slice(st, st + 256)
                    co0 = ref_b.step_clause(cr[sl], czs[sl], czd[sl], ca16[sl], ctxt[sl], cq[sl])
                    ce0_l.append(F.cross_entropy(co0["mv9"], cmv[sl], reduction="none") + F.cross_entropy(co0["sk7"], csk[sl], reduction="none"))
                base_cs_ce = float(torch.cat(ce0_l).mean())
                print(f"  [STAGE-1.5 BASELINE] Frozen init CS action CE = {base_cs_ce:.4f} (N={cs_n})", flush=True)

            pos_m = (adv_g > 0.35) & (data["zone"].to(device) != 4)
            boss_m = data["zone"].to(device) == 4
            pos_idx = torch.where(pos_m)[0]
            boss_idx = torch.where(boss_m)[0]
            opt_br = torch.optim.AdamW(br_params, lr=2.5e-3, weight_decay=1e-4)

            for ep in range(1, 17):
                brain.train()
                perm = torch.randperm(cs_n, device=device)
                ce_s = klb_s = adv_s = 0.0; nb = 0
                for st in range(0, cs_n, 128):
                    ci = perm[st : st + 128]
                    if len(ci) < 16: continue
                    co = brain.step_clause(cr[ci], czs[ci], czd[ci], ca16[ci], ctxt[ci], cq[ci])
                    l_ce = (F.cross_entropy(co["mv9"], cmv[ci]) + F.cross_entropy(co["sk7"], csk[ci]))
                    loss = l_ce

                    if pos_idx.numel() >= 32:
                        pi = pos_idx[torch.randint(0, pos_idx.numel(), (64,), device=device)]
                        po = brain.step_clause(rel_g[pi], zs_g[pi], zd_g[pi], a16_g[pi], z_txt[pi], qin_g[pi], ltm32=ltm32_g[pi])
                        l_pos = 0.45 * (F.cross_entropy(po["mv9"], mv_g[pi]) + F.cross_entropy(po["sk7"], sk_g[pi]))
                        loss = loss + l_pos
                        adv_s += float(l_pos.detach())

                    if boss_idx.numel() >= 32:
                        bi = boss_idx[torch.randint(0, boss_idx.numel(), (64,), device=device)]
                        bo = brain.step_clause(rel_g[bi], zs_g[bi], zd_g[bi], a16_g[bi], z_txt[bi], qin_g[bi], ltm32=ltm32_g[bi])
                        blm = F.log_softmax(bo["mv9"] / args.temp, -1); bls = F.log_softmax(bo["sk7"] / args.temp, -1)
                        kl_b = (ref_pm_all[bi] * (torch.log(ref_pm_all[bi] + 1e-8) - blm)).sum(-1).mean() + (
                            ref_ps_all[bi] * (torch.log(ref_ps_all[bi] + 1e-8) - bls)
                        ).sum(-1).mean()
                        loss = loss + 4.5 * kl_b
                        klb_s += float(kl_b.detach())

                    opt_br.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(br_params, 1.5)
                    opt_br.step()
                    ce_s += float(l_ce.detach()); nb += 1
                if ep == 1 or ep % 4 == 0 or ep == 16:
                    gg = (brain.goal_slot_gate / (1.0 + brain.goal_slot_gate.abs())).detach().tolist()
                    print(f"  [STAGE-1.5 Ep {ep:2d}/16] cs_ce={ce_s/max(1,nb):.4f} (base={base_cs_ce:.4f}) boss_kl={klb_s/max(1,nb):.5f} goal_g=({gg[0]:+.3f},{gg[1]:+.3f})", flush=True)

        # Verify Boss action preservation & per-zone causal Slow-Goal influence!
        with torch.no_grad():
            brain.eval()
            mb = data["zone"] == 4
            if mb.any():
                o0 = ref_b.step_clause(rel_g[mb], zs_g[mb], zd_g[mb], a16_g[mb], z_txt[mb], qin_g[mb], ltm32=ltm32_g[mb])
                o1 = brain.step_clause(rel_g[mb], zs_g[mb], zd_g[mb], a16_g[mb], z_txt[mb], qin_g[mb], ltm32=ltm32_g[mb])
                fmv = float((o0["mv9"].argmax(-1) != o1["mv9"].argmax(-1)).float().mean()) * 100.0
                fsk = float((o0["sk7"].argmax(-1) != o1["sk7"].argmax(-1)).float().mean()) * 100.0
                gg = (brain.goal_slot_gate / (1.0 + brain.goal_slot_gate.abs())).detach().tolist()
                print(f"  [STAGE-1.5 BOSS CHECK] Boss flip vs init (N={int(mb.sum())}): mv9={fmv:.2f}% sk7={fsk:.2f}% | goal_g=({gg[0]:+.3f},{gg[1]:+.3f})", flush=True)
            # Measure causal Slow-Goal influence (brain vs zeroed goal_slot_gate) per zone!
            b_off = copy.deepcopy(brain).eval(); b_off.goal_slot_gate.zero_()
            z_t = data["zone"]
            parts = []
            for z, zn in enumerate(["st", "1f", "2f", "3f", "bs"]):
                zm = z_t == z
                if zm.sum() < 16: continue
                o_on = brain.step_clause(rel_g[zm], zs_g[zm], zd_g[zm], a16_g[zm], z_txt[zm], qin_g[zm], ltm32=ltm32_g[zm])
                o_of = b_off.step_clause(rel_g[zm], zs_g[zm], zd_g[zm], a16_g[zm], z_txt[zm], qin_g[zm], ltm32=ltm32_g[zm])
                dm = float((o_on["mv9"].argmax(-1) != o_of["mv9"].argmax(-1)).float().mean()) * 100.0
                parts.append(f"{zn}:{dm:.1f}%")
            print(f"  [STAGE-1.5 CAUSAL SLOW->FAST mv9] {' '.join(parts)}", flush=True)

    else:
        # Phase 2: Causal Two-Stage Closed Loop!
        # Step 2.0: Audit exact old_logp parity BEFORE updating GoalOp!
        ref_brain = PureHCOM1ClusterBrain().to(device)
        rck = torch.load(args.ref_pt, map_location="cpu", weights_only=False)
        load_compat_sd(ref_brain, rck["state_dict"] if "state_dict" in rck else rck)
        ref_brain.eval().requires_grad_(False)

        with torch.no_grad():
            be = copy.deepcopy(brain).eval()
            for p in be.parameters(): p.copy_(p.half().float())
            for b in be.buffers():
                if b.is_floating_point(): b.copy_(b.half().float())
            lps, ref_pm_l, ref_ps_l = [], [], []
            for st in range(0, N, 256):
                sl = slice(st, st + 256)
                o = be.step_clause(rel_g[sl], zs_g[sl], zd_g[sl], a16_g[sl], z_txt[sl], qin_g[sl], ltm32=ltm32_g[sl])
                lps.append(F.log_softmax(o["mv9"] / args.temp, -1).gather(1, mv_g[sl].unsqueeze(1)).squeeze(1)
                           + F.log_softmax(o["sk7"] / args.temp, -1).gather(1, sk_g[sl].unsqueeze(1)).squeeze(1))
                ref_a16 = a16_g[sl] if args.ref_uses_a16 else z_a16[sl]
                ro = ref_brain.step_clause(rel_g[sl], zs_g[sl], zd_g[sl], ref_a16, z_txt[sl], qin_g[sl], ltm32=z_ltm[sl])
                ref_pm_l.append(F.softmax(ro["mv9"] / args.temp, -1))
                ref_ps_l.append(F.softmax(ro["sk7"] / args.temp, -1))
            lp_diff = (torch.cat(lps) - olp_g).abs()
            ref_pm, ref_ps = torch.cat(ref_pm_l), torch.cat(ref_ps_l)
            a16_nz = float((a16_g.abs().sum(dim=-1) > 0).float().mean()) * 100.0
            ltm_nz = float((ltm32_g.abs().sum(dim=-1) > 0).float().mean()) * 100.0
            print(f"[PPO-CLUSTER] zones={torch.bincount(data['zone'], minlength=5).tolist()} rew_sum={data['rew'].sum():+.1f} a16_nz={a16_nz:.1f}% ltm_nz={ltm_nz:.1f}% | old_logp diff: mean={lp_diff.mean():.2e} max={lp_diff.max():.2e}", flush=True)
            del be

        # Step 2.1 (STAGE 1 FIRST): Update & Verify Slow-Thinking 8x8 GoalOp on Long-Memory (A, B, C, D) BEFORE Fast Thinking PPO!
        goal_verified = True
        if args.goal_traj:
            goal_paths = [Path(p) for p in args.goal_traj if Path(p).exists()]
            blind_paths = [Path(p) for p in args.goal_blind_traj if Path(p).exists()] if args.goal_blind_traj else []
            ds_goal = mine_slow_goal_abcd(goal_paths, max_per_ep=120, seed=args.seed)
            ds_blind = mine_slow_goal_abcd(blind_paths, max_per_ep=120, seed=args.seed + 99) if blind_paths else None
            goal_verified, _ = train_slow_goal_stage1(
                brain, ds_goal, device, epochs=args.goal_epochs, lr=args.goal_lr, blind_ds=ds_blind
            )
            # Re-check fresh trajectory only (how much new (A,B,C,D) signal Fast Thinking just discovered!)
            ds_new = mine_slow_goal_abcd([Path(p) for p in args.traj], max_per_ep=120, seed=args.seed + 7)
            if ds_new is not None:
                eval_slow_goal_op(brain, ds_new, device, "FRESH-FAST")

        # Freeze GoalOp core (`goal_enc/dec/route/op_ml/op_mr`) during Stage-2 PPO so PPO noise NEVER corrupts Slow Thinking!
        goal_core_prefixes = ("goal_enc", "goal_dec", "goal_route_", "goal_op_")
        goal_bridge_prefixes = ("goal_b_proj", "goal_gap_proj", "goal_slot_gate")
        for n, p in brain.named_parameters():
            if n.startswith(goal_core_prefixes):
                p.requires_grad_(False)
            elif n.startswith(goal_bridge_prefixes):
                p.requires_grad_(goal_verified)
            else:
                p.requires_grad_(True)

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

        # Tamed LRs after CL141-148 causal ablation:
        #   trunk (0.30x), clusters (1.0x), focus (1.8x), v_sub (1.5x, was 3.5x), ltm (4.0x, was 20x!),
        #   hab (12.0x), goal_bridge (3.0x ONLY when Slow-Thinking Stage-1 passed!)
        cl_prefixes = ("router_", "cluster_", "cl_", "act_in_proj")
        hab_prefixes = ("hab_mv", "hab_sk")
        vsub_prefixes = ("v_basis_", "v_q_gate", "v_k_gate", "v_repel_b", "v_sub_")
        ltm_prefixes = ("ltm_",)
        all_special = cl_prefixes + hab_prefixes + vsub_prefixes + ltm_prefixes + goal_core_prefixes + goal_bridge_prefixes
        trunk_p = [p for n, p in brain.named_parameters() if p.requires_grad and not n.startswith(all_special)]
        focus_p = [p for n, p in brain.named_parameters() if p.requires_grad and n == "cluster_slot_focus"]
        hab_p = [p for n, p in brain.named_parameters() if p.requires_grad and n.startswith(hab_prefixes)]
        vsub_p = [p for n, p in brain.named_parameters() if p.requires_grad and n.startswith(vsub_prefixes)]
        ltm_p = [p for n, p in brain.named_parameters() if p.requires_grad and n.startswith(ltm_prefixes)]
        goal_br_p = [p for n, p in brain.named_parameters() if p.requires_grad and n.startswith(goal_bridge_prefixes)]
        cl_p = [p for n, p in brain.named_parameters() if p.requires_grad and n.startswith(cl_prefixes) and n != "cluster_slot_focus"]
        param_groups = [
            {"params": trunk_p, "lr": args.lr * 0.30},
            {"params": cl_p, "lr": args.lr},
            {"params": focus_p, "lr": args.lr * 1.8},
            {"params": vsub_p, "lr": args.lr * 1.5},
            {"params": ltm_p, "lr": args.lr * 4.0, "weight_decay": 0.0},
            {"params": hab_p, "lr": args.lr * 12.0, "weight_decay": 0.0},
        ]
        if goal_br_p:
            param_groups.append({"params": goal_br_p, "lr": args.lr * 8.0})
        opt = torch.optim.AdamW(param_groups, weight_decay=2e-4)

        # Ensure diagonal habituation & LTM gates stay in biologically clean sign domains!
        # CRITICAL FIX from CL141-148 ablation: ltm_pos lower bound MUST stay 0.0 (never force >=0.25 which locks Boss combat!).
        with torch.no_grad():
            brain.hab_mv.weight.copy_(brain.hab_mv.weight.clamp(-2.8, -0.35) * brain.hab_mv_mask)
            brain.hab_sk.weight.copy_(brain.hab_sk.weight.clamp(-2.4, -0.15) * brain.hab_sk_mask)
            brain.ltm_neg_mv.weight.copy_(brain.ltm_neg_mv.weight.clamp(-3.0, -0.45) * brain.hab_mv_mask)
            brain.ltm_neg_sk.weight.copy_(brain.ltm_neg_sk.weight.clamp(-2.2, -0.20) * brain.hab_sk_mask)
            brain.ltm_pos_mv.weight.copy_(brain.ltm_pos_mv.weight.clamp(0.0, 0.90) * brain.hab_mv_mask)
            brain.ltm_pos_sk.weight.copy_(brain.ltm_pos_sk.weight.clamp(0.0, 0.90) * brain.hab_sk_mask)

        for ep in range(1, args.epochs + 1):
            brain.train()
            perm = torch.randperm(N, device=device)
            kl_s = ent_s = cf_s = cs_s = 0.0; nb = 0
            for st in range(0, N, args.batch_size):
                bi = perm[st : st + args.batch_size]
                if len(bi) < 16: continue
                hab_mag = F.relu(a16_g[bi] - 1.0).max(dim=-1).values
                ltm_bad_mag = F.relu(ltm32_g[bi, :16]).max(dim=-1).values
                ltm_good_mag = F.relu(ltm32_g[bi, 16:32]).max(dim=-1).values
                # Negative-advantage-gated habituation & LTM pitfall gradients!
                hab_gmask = ((adv_g[bi] < 0.0) & (hab_mag > 0.3)).float().unsqueeze(-1)
                ltm_neg_gmask = ((adv_g[bi] < 0.0) & (ltm_bad_mag > 0.2)).float().unsqueeze(-1)
                ltm_pos_gmask = ((adv_g[bi] > 0.0) & (ltm_good_mag > 0.2)).float().unsqueeze(-1)
                o = brain.step_clause(
                    rel_g[bi], zs_g[bi], zd_g[bi], a16_g[bi], z_txt[bi], qin_g[bi],
                    hab_grad_mask=hab_gmask, ltm32=ltm32_g[bi],
                    ltm_neg_grad_mask=ltm_neg_gmask, ltm_pos_grad_mask=ltm_pos_gmask,
                )
                lm = F.log_softmax(o["mv9"] / args.temp, -1); ls = F.log_softmax(o["sk7"] / args.temp, -1)
                pm, ps = lm.exp(), ls.exp()
                new_lp = lm.gather(1, mv_g[bi].unsqueeze(1)).squeeze(1) + ls.gather(1, sk_g[bi].unsqueeze(1)).squeeze(1)
                ratio = torch.exp((new_lp - olp_g[bi]).clamp(-5.0, 5.0))
                l_ppo = -torch.min(ratio * adv_g[bi], ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * adv_g[bi]).mean()
                # Disable KL pull back toward old ref_brain on genuine stasis (hab>0.3) OR LTM pitfall avoidance (ltm_bad>0.4)!
                kl_w = torch.where((hab_mag > 0.3) | (ltm_bad_mag > 0.4), torch.zeros_like(hab_mag), torch.ones_like(hab_mag))
                kl_vec = (ref_pm[bi] * (torch.log(ref_pm[bi] + 1e-8) - lm)).sum(-1) + (ref_ps[bi] * (torch.log(ref_ps[bi] + 1e-8) - ls)).sum(-1)
                kl = (kl_w * kl_vec).mean()
                ent = -(pm * lm).sum(-1).mean() - (ps * ls).sum(-1).mean()
                l_org = router_self_org_loss(o["cluster_w"], o["k_norm"], o["cluster_scores"])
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
                    cs_hab_mask = (F.relu(ca16[ci] - 1.0).max(dim=-1).values > 0.5).float().unsqueeze(-1)
                    co = brain.step_clause(cr[ci], czs[ci], czd[ci], ca16[ci], ctxt[ci], cq[ci], hab_grad_mask=cs_hab_mask)
                    w_up = torch.where((cmv[ci] == 1) & (csk[ci] == 0), 1.25, 1.0)
                    l_cs = (w_up * (F.cross_entropy(co["mv9"], cmv[ci], reduction="none") + F.cross_entropy(co["sk7"], csk[ci], reduction="none"))).mean()
                    loss = loss + args.cs_weight * l_cs
                    cs_s += float(l_cs.detach())
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.2)
                opt.step()
                with torch.no_grad():
                    brain.hab_mv.weight.copy_(brain.hab_mv.weight.clamp(-2.8, -0.35) * brain.hab_mv_mask)
                    brain.hab_sk.weight.copy_(brain.hab_sk.weight.clamp(-2.4, -0.15) * brain.hab_sk_mask)
                    brain.ltm_neg_mv.weight.copy_(brain.ltm_neg_mv.weight.clamp(-3.0, -0.45) * brain.hab_mv_mask)
                    brain.ltm_neg_sk.weight.copy_(brain.ltm_neg_sk.weight.clamp(-2.2, -0.20) * brain.hab_sk_mask)
                    brain.ltm_pos_mv.weight.copy_(brain.ltm_pos_mv.weight.clamp(0.0, 0.90) * brain.hab_mv_mask)
                    brain.ltm_pos_sk.weight.copy_(brain.ltm_pos_sk.weight.clamp(0.0, 0.90) * brain.hab_sk_mask)
                kl_s += float(kl.detach()); ent_s += float(ent.detach()); cf_s += float(((ratio - 1.0).abs() > args.clip).float().mean()); nb += 1
            hm_v = torch.diagonal(brain.hab_mv.weight[:, :9]).detach()
            hs_d = float(torch.diagonal(brain.hab_sk.weight[:, 9:16]).mean().detach())
            ln_d = float(torch.diagonal(brain.ltm_neg_mv.weight[:, :9]).mean().detach())
            lp_d = float(torch.diagonal(brain.ltm_pos_mv.weight[:, :9]).mean().detach())
            lg_v = float((brain.ltm_ctx_gate / (1.0 + brain.ltm_ctx_gate.abs())).detach())
            sg = (brain.v_sub_gate / (1.0 + brain.v_sub_gate.abs())).detach().tolist()
            gg = (brain.goal_slot_gate / (1.0 + brain.goal_slot_gate.abs())).detach().tolist()
            print(f"  [PPO-CL Ep {ep}/{args.epochs}] kl={kl_s/max(1,nb):.4f} ent={ent_s/max(1,nb):.3f} clip={cf_s/max(1,nb)*100:.1f}% cs={cs_s/max(1,nb):.3f} |sf|={float(brain.cluster_slot_focus.detach().abs().max()):.2f} hab(停/左/右={hm_v[0]:+.2f}/{hm_v[3]:+.2f}/{hm_v[4]:+.2f},sk={hs_d:+.2f}) ltm(neg={ln_d:+.2f},pos={lp_d:+.2f},g={lg_v:+.2f}) v_sub=({sg[0]:+.2f},{sg[1]:+.2f},{sg[2]:+.2f}) goal_g=({gg[0]:+.3f},{gg[1]:+.3f})", flush=True)
        print_emergent_cluster_heatmap(brain, rel_g, zs_g, zd_g, a16_g, qin_g, data["zone"], device)

    out_pt = Path(args.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in brain.state_dict().items()}}, out_pt)
    s_rel, s_zs, s_zd, s_a16, s_txt, s_q = load_parity_inputs(Path(args.parity_ref))
    export_hbrn3_fp16_and_parity(brain, Path(args.out_hbrn), s_rel, s_zs, s_zd, s_a16, s_txt, s_q)
    print(f"[HCOM1-CLUSTER DONE] Total time={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
