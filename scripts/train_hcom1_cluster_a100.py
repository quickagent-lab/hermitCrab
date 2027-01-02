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
N_KV_SLOTS = 1    # s_ctx_kv (4-head ZERO-Softmax Sparse ReLU^2 Relational KV Cache context!)
N_ACT_SLOTS = N_SLOTS + N_V_SUB + 1 + N_GOAL_SLOTS + N_KV_SLOTS  # 17 slots
K_GOAL_OPS = 8
KV_RAW_DIM = 272  # HBRN0011 Static+Dynamic atomic + Non-Commutative 8x8 Commutator Span-RAG token (272D)
KV_HEADS = 4
KV_HD = D // KV_HEADS  # 16
KV_MAX_M = 512    # Legacy HBRN0010 flat window
SPAN_L0_WIN = 32  # L0 atomic recent window (6.4s fast reflexes)
SPAN_L1_LEN = 16  # L1 condensed Span-RAG chunk size (3.2s -> 1 vector reference)
SPAN_L1_MAX = 64  # Up to 64 L1 span references (1,024 clauses)
SPAN_L2_LEN = 64  # L2 condensed Macro Chapter-RAG size (12.8s -> 1 macro reference)
SPAN_L2_MAX = 64  # Up to 64 L2 chapter references (4,096 clauses = 13.6 min full Stage-1!)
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

        # Stage K: Transformer-Isomorphic 4-Head ZERO-Softmax Sparse ReLU^2 Relational KV Cache (`HBRN0008`, +62.5 KB FP16)
        # Caches past relational transitions `(x_a, dx, a16_exec, ev5) -> (K[64], V[64])` once & attends with 4 sparse ReLU^2 heads!
        # ZERO hand-coded buckets, ZERO 3-tier rules, ZERO hardcoded maze DFS!
        self.ctx_k_proj = nn.Linear(KV_RAW_DIM, D, bias=False)
        self.ctx_v_proj = nn.Linear(KV_RAW_DIM, D, bias=False)
        self.ctx_q_proj = nn.Linear(D * 2, D, bias=True)
        self.ctx_o_proj = nn.Linear(D, D, bias=False)
        self.ctx_age_slope = nn.Parameter(torch.tensor([-1.2, -0.5, -0.15, 0.15], dtype=torch.float32))
        self.ctx_head_bias = nn.Parameter(torch.full((KV_HEADS,), 0.25, dtype=torch.float32))
        self.ctx_kv_gate = nn.Parameter(torch.tensor(0.20, dtype=torch.float32))
        self.ctx_vloss_head = nn.Linear(D, 1, bias=False)
        nn.init.zeros_(self.ctx_vloss_head.weight)
        # Training-only self-supervised loop/dead-end detector & causal precondition efficacy head (not exported to Rust!)
        self.ctx_loop_head = nn.Linear(D, 1, bias=True)
        self.ctx_eff_fc1 = nn.Linear(D * 2, 64)
        self.ctx_eff_out = nn.Linear(64, 9)
        # Stage S: HBRN0011 Hierarchical Non-Commutative 8x8 Nested Span-RAG (+69.6 KB FP16)
        # Projects L1 (16-clause) & L2 (64-clause) condensed non-commutative span summaries into RAG (K, V) references!
        self.span_k_proj = nn.Linear(KV_RAW_DIM, D, bias=False)
        self.span_v_proj = nn.Linear(KV_RAW_DIM, D, bias=False)
        self.span_level_bias = nn.Parameter(torch.tensor([
            [0.0, 0.0, 0.0, 0.0],
            [-0.15, -0.05, 0.15, 0.25],
            [-0.30, -0.15, 0.10, 0.35],
        ], dtype=torch.float32))
        # Training-only self-supervised Span-RAG summary head: classifies condensed L1/L2 span as Zero-Work vs Goal-Progress!
        self.span_zw_head = nn.Linear(D, 1, bias=True)
        # Stage W: HBRN0012 Action-Conditioned 8x8 Non-Commutative World-Operator Reasoning Head (+146 KB FP16, ZERO Softmax!)
        # Predicts next physical state sentence (dxa, xd_next) AND 8 objective future consequence sentences:
        #   [0:life_drop, 1:term_urg(T_GO), 2:hp_drop, 3:multi_hit, 4:score_hit, 5:goal_prog, 6:zero_work, 7:breakthrough]
        self.wm_sit_proj = nn.Linear(D * 4, D, bias=True)
        self.wm_act_ml = nn.Linear(16, D, bias=False)
        self.wm_act_mr = nn.Linear(16, D, bias=False)
        self.wm_fuse = nn.Linear(D * 3, D, bias=True)
        self.wm_fc1 = nn.Linear(D * 3, 128, bias=True)
        self.wm_dxa = nn.Linear(128, D, bias=True)
        self.wm_xd_next = nn.Linear(128, D, bias=True)
        self.wm_out8 = nn.Linear(128, 8, bias=True)
        # Stage W-v14: 2-Step In-Brain Rollout Situation Transition Head (+16.1 KB FP16, ZERO Softmax!)
        self.wm_dh = nn.Linear(128, D, bias=True)
        nn.init.zeros_(self.wm_dh.weight)
        nn.init.zeros_(self.wm_dh.bias)
        # Stage N: HBRN0013 Recursive Self-Stacking Invertible Nested Condensation (ZERO hardcoded 3-tier L0/L1/L2!)
        # Single unified 64D = 8x8 non-commutative operator C(Xa, Xb) -> Z (arbitrary emergent depth)
        # + Invertible Unbinding U(Z) -> (Xa_hat, Xb_hat) + single-space 4-head Sparse ReLU^2 attention!
        self.nest_tok_in = nn.Linear(KV_RAW_DIM, D, bias=False)
        eye8_i = torch.eye(8)
        self.nest_c_la = nn.Parameter(0.65 * eye8_i + torch.randn(8, 8) * 0.06)
        self.nest_c_ra = nn.Parameter(eye8_i + torch.randn(8, 8) * 0.05)
        self.nest_c_lb = nn.Parameter(0.65 * eye8_i - torch.randn(8, 8) * 0.06)
        self.nest_c_rb = nn.Parameter(eye8_i + torch.randn(8, 8) * 0.05)
        self.nest_comm_a = nn.Parameter(torch.tensor(0.20, dtype=torch.float32))
        self.nest_u_la = nn.Parameter(0.80 * eye8_i + torch.randn(8, 8) * 0.05)
        self.nest_u_ra = nn.Parameter(eye8_i + torch.randn(8, 8) * 0.05)
        self.nest_u_lb = nn.Parameter(0.80 * eye8_i - torch.randn(8, 8) * 0.05)
        self.nest_u_rb = nn.Parameter(eye8_i + torch.randn(8, 8) * 0.05)
        self.nest_u_fc1 = nn.Linear(D, 128, bias=True)
        self.nest_u_a = nn.Linear(128, D, bias=True)
        self.nest_u_b = nn.Linear(128, D, bias=True)
        self.nest_k_proj = nn.Linear(D, D, bias=False)
        self.nest_v_proj = nn.Linear(D, D, bias=False)
        self.nest_mass_slope = nn.Parameter(torch.tensor([-0.15, -0.05, 0.10, 0.22], dtype=torch.float32))
        # Release decays on GoalOp (14..15) + Relational KV / Nested Stack (16) to full 1.0x citizenship!
        with torch.no_grad():
            self.act_layer.decays[:, 14:17].fill_(1.0)

    def nest_encode_tok(self, tok272: torch.Tensor) -> torch.Tensor:
        return soft_cap64(self.nest_tok_in(tok272), 2.0)

    def nest_condense(self, xa: torch.Tensor, xb: torch.Tensor) -> torch.Tensor:
        """Single Recursive Non-Commutative 8x8 Condensation Operator C(Xa, Xb) -> Z (64D):
        Shrinks 2 tokens (or 2 already-nested vectors of ANY depth!) into 1 single 64D vector while preserving order!
        """
        orig_shape = xa.shape
        Xa = xa.reshape(-1, 8, 8)
        Xb = xb.reshape(-1, 8, 8)
        pa = torch.matmul(torch.matmul(self.nest_c_la, Xa), self.nest_c_ra)
        pb = torch.matmul(torch.matmul(self.nest_c_lb, Xb), self.nest_c_rb)
        comm = torch.matmul(Xb, Xa.transpose(-1, -2)) - torch.matmul(Xa, Xb.transpose(-1, -2))
        raw = (pa + pb + self.nest_comm_a * comm).reshape(-1, D)
        return soft_cap64(raw, 2.0).reshape(orig_shape)

    def nest_unbind(self, z: torch.Tensor):
        """Invertible Unbinding Operator U(Z) -> (Xa_hat, Xb_hat): recovers BOTH constituent vectors from ONE 64D nested vector!"""
        orig_shape = z.shape
        zf = z.reshape(-1, D)
        Zm = zf.view(-1, 8, 8)
        hu = 0.5 * F.relu(self.nest_u_fc1(zf)).square()
        xa_hat = soft_cap64(torch.matmul(torch.matmul(self.nest_u_la, Zm), self.nest_u_ra).reshape(-1, D) + self.nest_u_a(hu), 2.0)
        xb_hat = soft_cap64(torch.matmul(torch.matmul(self.nest_u_lb, Zm), self.nest_u_rb).reshape(-1, D) + self.nest_u_b(hu), 2.0)
        return xa_hat.reshape(orig_shape), xb_hat.reshape(orig_shape)

    def nest_unbind_sub(self, z: torch.Tensor):
        """HBRN0014 Explicit Component-Subtraction Unbinding (`35 -> 3 -> 35 - 30 = 5 -> 5`! ZERO extra params!):
        1) Recover channel-A constituent Xa_hat from Z;
        2) Explicitly subtract Xa_hat's channel-A projection `L_a @ Xa_hat @ R_a` from Z -> purified remainder Z_rem;
        3) Recover channel-B constituent Xb_hat cleanly from Z_rem (eliminating A->B cross-talk!).
        """
        orig_shape = z.shape
        zf = z.reshape(-1, D)
        Zm = zf.view(-1, 8, 8)
        hu_a = 0.5 * F.relu(self.nest_u_fc1(zf)).square()
        xa_hat = soft_cap64(torch.matmul(torch.matmul(self.nest_u_la, Zm), self.nest_u_ra).reshape(-1, D) + self.nest_u_a(hu_a), 2.0)
        pa_hat = torch.matmul(torch.matmul(self.nest_c_la, xa_hat.view(-1, 8, 8)), self.nest_c_ra)
        z_rem_m = Zm - pa_hat
        z_rem_f = z_rem_m.reshape(-1, D)
        hu_b = 0.5 * F.relu(self.nest_u_fc1(z_rem_f)).square()
        xb_hat = soft_cap64(torch.matmul(torch.matmul(self.nest_u_lb, z_rem_m), self.nest_u_rb).reshape(-1, D) + self.nest_u_b(hu_b), 2.0)
        return xa_hat.reshape(orig_shape), xb_hat.reshape(orig_shape)

    @staticmethod
    def nest_common_8x8(xa: torch.Tensor, xb: torch.Tensor, ma=1.0, mb=1.0):
        """HBRN0015 Per-Row ReLU^2 Common-Factor Extraction (`ax + bx -> x_common`, ZERO Softmax, ZERO extra params!):
        Discovers shared invariant structure row-by-row across the 8x8 matrix subspaces:
          gamma_r = ReLU(<Xa[r], Xb[r]> / (||Xa[r]|| * ||Xb[r]||))^2 in [0, 1]
          X_new[r] = gamma_r * (wa * Xa[r] + wb * Xb[r])
        Returns (x_new, gamma_row_mean).
        """
        orig_shape = xa.shape
        Xa = xa.reshape(-1, 8, 8)
        Xb = xb.reshape(-1, 8, 8)
        dot = (Xa * Xb).sum(dim=-1, keepdim=True)
        na = torch.sqrt((Xa * Xa).sum(dim=-1, keepdim=True) + 1e-6)
        nb = torch.sqrt((Xb * Xb).sum(dim=-1, keepdim=True) + 1e-6)
        gamma = F.relu(dot / (na * nb)).square()  # [N, 8, 1]
        if torch.is_tensor(ma):
            ma_t = ma.reshape(-1, 1, 1).to(device=Xa.device, dtype=Xa.dtype)
            mb_t = mb.reshape(-1, 1, 1).to(device=Xa.device, dtype=Xa.dtype)
            denom = ma_t + mb_t + 1e-6
            wa = ma_t / denom
            wb = mb_t / denom
        else:
            denom = float(ma) + float(mb) + 1e-6
            wa = float(ma) / denom
            wb = float(mb) / denom
        x_new = (gamma * (wa * Xa + wb * Xb)).reshape(orig_shape)
        return x_new, gamma.squeeze(-1).mean(dim=-1)

    def nest_factor_merge(self, xa: torch.Tensor, fa: torch.Tensor, xb: torch.Tensor, fb: torch.Tensor, ma=1.0, mb=1.0):
        """HBRN0015 Factorized Nesting Operator (`ax + bx -> (a+b)x`, ZERO extra params, ZERO Softmax!):
        1) Extracts shared invariant base `X_new = Common_8x8(Xa, Xb, ma, mb)` (stored ONCE, never duplicated!).
        2) Promotes pure non-common residuals into the active focus channel:
             A_eff = Fa + (Xa - X_new),   B_eff = Fb + (Xb - X_new)
        3) Decomposes into Symmetric Net Sum `(A+B)` (exact `a+b` focus; auto-cancels back-and-forth `a + (-a) = 0`!)
           + Anti-Symmetric Order `(A-B)` + Non-Commutative Commutator `(B A^T - A B^T)`!
        """
        orig_shape = xa.shape
        x_new, avg_gamma = self.nest_common_8x8(xa, xb, ma, mb)
        a_eff = fa + (xa - x_new)
        b_eff = fb + (xb - x_new)
        Aa = a_eff.reshape(-1, 8, 8)
        Bb = b_eff.reshape(-1, 8, 8)
        s_ab = Aa + Bb
        d_ab = Aa - Bb
        p_sum = torch.matmul(torch.matmul(self.nest_c_la, s_ab), self.nest_c_ra)
        p_ord = torch.matmul(torch.matmul(self.nest_c_lb, d_ab), self.nest_c_rb)
        comm = torch.matmul(Bb, Aa.transpose(-1, -2)) - torch.matmul(Aa, Bb.transpose(-1, -2))
        f_new = soft_cap64((p_sum + p_ord + self.nest_comm_a * comm).reshape(-1, D), 2.0).reshape(orig_shape)
        return x_new, f_new, avg_gamma

    def nest_factor_unbind_sub(self, f_net: torch.Tensor):
        """HBRN0015 Component-Subtraction Factorized Unbinding (`35 - 30 = 5` on `F_net` + exact Haar inversion!):
        1) Recover symmetric net sum `S_hat` from `F_net`;
        2) Subtract `L_sym @ S_hat @ R_sym` from `F_net` -> purified order residual `F_rem`;
        3) Recover anti-symmetric order difference `D_hat` from `F_rem`;
        4) Exact orthogonal inversion: `A_hat = 0.5*(S_hat + D_hat)`, `B_hat = 0.5*(S_hat - D_hat)`!
        """
        orig_shape = f_net.shape
        zf = f_net.reshape(-1, D)
        Zm = zf.view(-1, 8, 8)
        hu_s = 0.5 * F.relu(self.nest_u_fc1(zf)).square()
        s_hat = soft_cap64(torch.matmul(torch.matmul(self.nest_u_la, Zm), self.nest_u_ra).reshape(-1, D) + self.nest_u_a(hu_s), 2.0)
        ps_hat = torch.matmul(torch.matmul(self.nest_c_la, s_hat.view(-1, 8, 8)), self.nest_c_ra)
        z_rem_m = Zm - ps_hat
        z_rem_f = z_rem_m.reshape(-1, D)
        hu_d = 0.5 * F.relu(self.nest_u_fc1(z_rem_f)).square()
        d_hat = soft_cap64(torch.matmul(torch.matmul(self.nest_u_lb, z_rem_m), self.nest_u_rb).reshape(-1, D) + self.nest_u_b(hu_d), 2.0)
        a_hat = 0.5 * (s_hat + d_hat)
        b_hat = 0.5 * (s_hat - d_hat)
        return a_hat.reshape(orig_shape), b_hat.reshape(orig_shape)

    def nest_kv_factorized(self, x_base: torch.Tensor, f_view: torch.Tensor):
        """HBRN0015 Split 4-Head Focus-Only-on-(a+b) KV Projection (ZERO extra params!):
        - Heads 0 & 1 (dims 0..32): read ONLY `f_view` (pure factored net change `a+b`, ZERO static background!)
        - Heads 2 & 3 (dims 32..64): read `x_base` (shared invariant base `x`!)
        Normalized independently per 32D half so 95% static background CANNOT crush a 5% lethal signal!
        """
        kf_raw = F.linear(f_view, self.nest_k_proj.weight[:32])
        kx_raw = F.linear(x_base, self.nest_k_proj.weight[32:])
        kf = kf_raw / torch.sqrt((kf_raw * kf_raw).sum(dim=-1, keepdim=True) + 1e-4)
        kx = kx_raw / torch.sqrt((kx_raw * kx_raw).sum(dim=-1, keepdim=True) + 1e-4)
        K = torch.cat([kf, kx], dim=-1)
        vf_raw = F.linear(f_view, self.nest_v_proj.weight[:32])
        vx_raw = F.linear(x_base, self.nest_v_proj.weight[32:])
        rvf = torch.sqrt((vf_raw * vf_raw).sum(dim=-1, keepdim=True) + 1e-8)
        rvx = torch.sqrt((vx_raw * vx_raw).sum(dim=-1, keepdim=True) + 1e-8)
        V = torch.cat([vf_raw * (2.0 / (rvf + 2.0)), vx_raw * (2.0 / (rvx + 2.0))], dim=-1)
        return K, V

    def nest_attend_factorized(
        self,
        x_think: torch.Tensor,
        gx_a: torch.Tensor,
        nest_x_vecs: torch.Tensor,
        nest_f_vecs: torch.Tensor,
        nest_age: torch.Tensor,
        nest_log_mass: torch.Tensor,
        nest_valid: torch.Tensor = None,
    ):
        """HBRN0015 Split 4-Head ZERO-Softmax Sparse ReLU^2 Attention over Factorized `(X_base, F_net)` Pool!"""
        B, M, _ = nest_x_vecs.shape
        valid = nest_valid if nest_valid is not None else ((nest_x_vecs.abs().sum(dim=-1) + nest_f_vecs.abs().sum(dim=-1)) > 1e-6).float()
        K_f, V_f = self.nest_kv_factorized(nest_x_vecs, nest_f_vecs)
        K = K_f.view(B, M, KV_HEADS, KV_HD)
        V = V_f.view(B, M, KV_HEADS, KV_HD)
        Q = smooth_unit(self.ctx_q_proj(torch.cat([x_think, gx_a], dim=-1))).view(B, 1, KV_HEADS, KV_HD)
        dots = (Q * K).sum(dim=-1)
        s = F.relu(
            dots
            + self.ctx_age_slope.view(1, 1, KV_HEADS) * nest_age.unsqueeze(-1)
            + self.nest_mass_slope.view(1, 1, KV_HEADS) * nest_log_mass.unsqueeze(-1)
            + self.ctx_head_bias.view(1, 1, KV_HEADS)
        ).square() * valid.unsqueeze(-1)
        w = s / (s.sum(dim=1, keepdim=True) + 1e-4)
        pooled = (w.unsqueeze(-1) * V).sum(dim=1).reshape(B, D)
        return soft_cap64(self.ctx_o_proj(pooled), 2.0), w

    def nest_attend(self, x_think: torch.Tensor, gx_a: torch.Tensor, nest_vecs: torch.Tensor, nest_age: torch.Tensor, nest_log_mass: torch.Tensor, nest_valid: torch.Tensor = None):
        """Unified 4-Head ZERO-Softmax Sparse ReLU^2 Attention over self-stacked 64D nested pool (NO fixed 3 tiers!)."""
        B, M, _ = nest_vecs.shape
        valid = nest_valid if nest_valid is not None else (nest_vecs.abs().sum(dim=-1) > 1e-6).float()
        K = smooth_unit(self.nest_k_proj(nest_vecs)).view(B, M, KV_HEADS, KV_HD)
        V = soft_cap64(self.nest_v_proj(nest_vecs), 2.0).view(B, M, KV_HEADS, KV_HD)
        Q = smooth_unit(self.ctx_q_proj(torch.cat([x_think, gx_a], dim=-1))).view(B, 1, KV_HEADS, KV_HD)
        dots = (Q * K).sum(dim=-1)
        s = F.relu(
            dots
            + self.ctx_age_slope.view(1, 1, KV_HEADS) * nest_age.unsqueeze(-1)
            + self.nest_mass_slope.view(1, 1, KV_HEADS) * nest_log_mass.unsqueeze(-1)
            + self.ctx_head_bias.view(1, 1, KV_HEADS)
        ).square() * valid.unsqueeze(-1)
        w = s / (s.sum(dim=1, keepdim=True) + 1e-4)
        pooled = (w.unsqueeze(-1) * V).sum(dim=1).reshape(B, D)
        return soft_cap64(self.ctx_o_proj(pooled), 2.0), w

    def world_situation(self, x_think: torch.Tensor, x_act: torch.Tensor, ctx_raw: torch.Tensor, gx_a: torch.Tensor) -> torch.Tensor:
        return smooth_unit(self.wm_sit_proj(torch.cat([x_think, x_act, ctx_raw, gx_a], dim=-1)))

    def world_predict(self, h_sit: torch.Tensor, gx_gap: torch.Tensor, a16_cand: torch.Tensor):
        """Action-Conditioned 8x8 Non-Commutative World Operator (ZERO Softmax!):
        Computes Y_L = M_L(A) @ X, Y_R = X @ M_R(A), Y_C = (I - M_L(A)) @ X -> Sparse ReLU^2 -> (dxa, xd_next, p_out8).
        """
        B = h_sit.size(0)
        X = h_sit.view(B, 8, 8)
        ml = self.wm_act_ml(a16_cand).view(B, 8, 8)
        mr = self.wm_act_mr(a16_cand).view(B, 8, 8)
        eye8 = self.goal_eye8.unsqueeze(0)
        y_l = torch.bmm(ml, X).reshape(B, D)
        y_r = torch.bmm(X, mr).reshape(B, D)
        y_c = torch.bmm(eye8 - ml, X).reshape(B, D)
        z_pred = soft_cap64(self.wm_fuse(torch.cat([y_l, y_r, y_c], dim=-1)), 2.0)
        u = 0.5 * F.relu(self.wm_fc1(torch.cat([h_sit, z_pred, gx_gap], dim=-1))).square()
        dxa_pred = self.wm_dxa(u)
        xd_pred = self.wm_xd_next(u)
        raw8 = self.wm_out8(u)
        p_out8 = 0.5 * (1.0 + raw8 / (1.0 + raw8.abs()))
        return dxa_pred, xd_pred, p_out8, raw8

    def world_predict_v14(self, h_sit: torch.Tensor, gx_gap: torch.Tensor, a16_cand: torch.Tensor):
        """HBRN0014 World-Operator + Next-Situation Rollout (`h_sit_next = smooth_unit(h_sit + wm_dh(u))`) for 2-step in-brain lookahead!"""
        B = h_sit.size(0)
        X = h_sit.view(B, 8, 8)
        ml = self.wm_act_ml(a16_cand).view(B, 8, 8)
        mr = self.wm_act_mr(a16_cand).view(B, 8, 8)
        eye8 = self.goal_eye8.unsqueeze(0)
        y_l = torch.bmm(ml, X).reshape(B, D)
        y_r = torch.bmm(X, mr).reshape(B, D)
        y_c = torch.bmm(eye8 - ml, X).reshape(B, D)
        z_pred = soft_cap64(self.wm_fuse(torch.cat([y_l, y_r, y_c], dim=-1)), 2.0)
        u = 0.5 * F.relu(self.wm_fc1(torch.cat([h_sit, z_pred, gx_gap], dim=-1))).square()
        dxa_pred = self.wm_dxa(u)
        xd_pred = self.wm_xd_next(u)
        raw8 = self.wm_out8(u)
        p_out8 = 0.5 * (1.0 + raw8 / (1.0 + raw8.abs()))
        h_sit_next = smooth_unit(h_sit + self.wm_dh(u))
        return dxa_pred, xd_pred, p_out8, raw8, h_sit_next

    def kv_encode_tok(self, tok272: torch.Tensor):
        return smooth_unit(self.ctx_k_proj(tok272)), soft_cap64(self.ctx_v_proj(tok272), 2.0)

    def span_encode_tok(self, tok272: torch.Tensor):
        return smooth_unit(self.span_k_proj(tok272)), soft_cap64(self.span_v_proj(tok272), 2.0)

    def kv_attend(self, x_think: torch.Tensor, gx_a: torch.Tensor, kv_raw: torch.Tensor, kv_age: torch.Tensor, kv_lvl: torch.Tensor = None):
        """4-Head ZERO-Softmax Sparse ReLU^2 Hierarchical Span-RAG Attention over L0 (atomic) + L1 (16-clause) + L2 (64-clause)!"""
        B, M, _ = kv_raw.shape
        valid = (kv_raw.abs().sum(dim=-1) > 1e-6).float()  # [B, M]
        if kv_lvl is None:
            K, V = self.kv_encode_tok(kv_raw)
            lb = self.span_level_bias[0].view(1, 1, KV_HEADS)
        else:
            is_span = (kv_lvl >= 1).unsqueeze(-1)  # [B, M, 1]
            K0, V0 = self.kv_encode_tok(kv_raw)
            Ks, Vs = self.span_encode_tok(kv_raw)
            K = torch.where(is_span, Ks, K0)
            V = torch.where(is_span, Vs, V0)
            lb = self.span_level_bias[kv_lvl.clamp(0, 2)]  # [B, M, 4]
        K = K.view(B, M, KV_HEADS, KV_HD)
        V = V.view(B, M, KV_HEADS, KV_HD)
        Q = smooth_unit(self.ctx_q_proj(torch.cat([x_think, gx_a], dim=-1))).view(B, 1, KV_HEADS, KV_HD)
        dots = (Q * K).sum(dim=-1)  # Q,K are 64D unit -> each 16D head already carries 1/4=1/sqrt(16) scale!
        s = F.relu(dots + self.ctx_age_slope.view(1, 1, KV_HEADS) * kv_age.unsqueeze(-1) + self.ctx_head_bias.view(1, 1, KV_HEADS) + lb).square()
        s = s * valid.unsqueeze(-1)
        w = s / (s.sum(dim=1, keepdim=True) + 1e-4)  # [B, M, 4]
        pooled = (w.unsqueeze(-1) * V).sum(dim=1).reshape(B, D)
        ctx_raw = soft_cap64(self.ctx_o_proj(pooled), 2.0)
        return ctx_raw, w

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
        kv_raw: torch.Tensor = None,         # Optional [B, M, 272] cached L0+L1+L2 Span-RAG context sequence
        kv_age: torch.Tensor = None,         # Optional [B, M] log-age recency
        kv_lvl: torch.Tensor = None,         # Optional [B, M] hierarchy level (0=L0 atomic, 1=L1 16-clause, 2=L2 64-clause)
        nest_vecs: torch.Tensor = None,      # Optional [B, M, 64] HBRN0013/14/15 unified self-stacked nested pool (X_base for v15)
        nest_age: torch.Tensor = None,       # Optional [B, M] log-age recency
        nest_log_mass: torch.Tensor = None,  # Optional [B, M] log2(mass)/6.0 continuous scale
        nest_f_vecs: torch.Tensor = None,    # Optional [B, M, 64] HBRN0015 factorized focus net operator `F_net` (`a+b`)!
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

        # Stage K/S/N: HBRN0015 Factorized Nesting OR HBRN0013/14 Unified Self-Stacking Nest OR legacy KV
        if nest_vecs is not None and nest_vecs.size(1) > 0:
            if nest_f_vecs is not None:
                ctx_raw, kv_w = self.nest_attend_factorized(x_think, gx_a, nest_vecs, nest_f_vecs, nest_age, nest_log_mass)
            else:
                ctx_raw, kv_w = self.nest_attend(x_think, gx_a, nest_vecs, nest_age, nest_log_mass)
        elif kv_raw is not None and kv_raw.size(1) > 0:
            ctx_raw, kv_w = self.kv_attend(x_think, gx_a, kv_raw, kv_age, kv_lvl=kv_lvl)
        else:
            ctx_raw = torch.zeros((B, D), device=rel_slots.device, dtype=rel_slots.dtype)
            kv_w = None
        g_kv = self.ctx_kv_gate / (1.0 + self.ctx_kv_gate.abs())
        s_ctx_kv = g_kv * ctx_raw                                                    # [B, 64] slot 16

        slots_foc = torch.cat(
            [slots_vis_foc, s_sem.unsqueeze(1), s_hist.unsqueeze(1), sub_slots, s_ltm.unsqueeze(1), s_goal_b.unsqueeze(1), s_goal_gap.unsqueeze(1), s_ctx_kv.unsqueeze(1)],
            dim=1,
        )  # [B, 17, 64]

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
        vl_raw = self.head_vloss(x_think).squeeze(-1) + self.ctx_vloss_head(ctx_raw).squeeze(-1)
        vloss = vl_raw / (1.0 + vl_raw.abs())

        h_sit = self.world_situation(x_think, x_act, ctx_raw, gx_a)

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
            "ctx_raw": ctx_raw,
            "kv_w": kv_w,
            "feat_out": feat_out,
            "h_sit": h_sit,
            "gx_a": gx_a,
            "gx_gap": gx_gap,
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
        f.write(b"HBRN0011")
        f.write(struct.pack("<II", m.k_clusters, m.rank))
        # Shared trunk (act_layer.decays length = 17)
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
        # Stage K: 4-Head ZERO-Softmax Static+Dynamic Atomic KV Cache (272D)
        wf16(f, m.ctx_k_proj.weight); wf16(f, m.ctx_v_proj.weight)
        w_lin(f, m.ctx_q_proj); wf16(f, m.ctx_o_proj.weight)
        wf16(f, m.ctx_age_slope); wf16(f, m.ctx_head_bias)
        wf16(f, m.ctx_kv_gate.view(1)); wf16(f, m.ctx_vloss_head.weight)
        # Stage S: HBRN0011 Hierarchical Non-Commutative 8x8 Nested Span-RAG (L1 16-clause + L2 64-clause Vector References!)
        wf16(f, m.span_k_proj.weight); wf16(f, m.span_v_proj.weight)
        wf16(f, m.span_level_bias)
    print(f"[EXPORT-HBRN0011] Wrote {out_hbrn} ({out_hbrn.stat().st_size/1024:.1f} KB FP16)", flush=True)

    par_p = out_hbrn.with_suffix(".parity.bin")
    n = s_rel.size(0)
    s_a16_p = s_a16.clone()
    s_ltm_p = torch.zeros((n, 32), dtype=torch.float32)
    if n >= 4:
        s_a16_p[2, 4] = 3.5; s_a16_p[2, 9] = 3.5
        s_a16_p[3, 3] = 2.8; s_a16_p[3, 15] = 2.8
    # Deterministic non-zero Mixed L0(0) + L1(1) + L2(2) Span-RAG entries on samples 2 & 3 so 0-BIT PASS strictly verifies HBRN0011!
    rng_p = torch.Generator().manual_seed(20270101)
    with par_p.open("wb") as f:
        f.write(b"HBRNP009")
        f.write(struct.pack("<III", n, m.k_clusters, m.rank))
        with torch.no_grad():
            for i in range(n):
                if i >= 2:
                    n_kv = 6
                    kv_r = torch.randn((1, n_kv, KV_RAW_DIM), generator=rng_p) * 0.25
                    kv_a = torch.tensor([[0.05, 0.15, 0.45, 0.85, 1.15, 1.65]], dtype=torch.float32)
                    kv_lv = torch.tensor([[0, 0, 1, 1, 2, 2]], dtype=torch.long)
                else:
                    n_kv = 0
                    kv_r = None
                    kv_a = None
                    kv_lv = None
                out = m.step_clause(
                    s_rel[i:i+1], s_zs[i:i+1], s_zd[i:i+1], s_a16_p[i:i+1],
                    s_txt[i:i+1], s_q[i:i+1], ltm32=s_ltm_p[i:i+1], kv_raw=kv_r, kv_age=kv_a, kv_lvl=kv_lv,
                )
                for arr in [s_rel[i].reshape(-1), s_zs[i], s_zd[i], s_a16_p[i], s_txt[i], s_q[i], s_ltm_p[i]]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
                f.write(struct.pack("<I", n_kv))
                for k_i in range(n_kv):
                    vals = kv_r[0, k_i].detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{KV_RAW_DIM}f", *vals))
                    f.write(struct.pack("<fI", float(kv_a[0, k_i]), int(kv_lv[0, k_i])))
                for arr in [
                    out["mv9"][0], out["sk7"][0], out["next_z"][0],
                    out["stall_logit"].view(1), out["vloss"].view(1), out["q_next"][0],
                    out["cluster_w"][0], out["slot_focus"][0],
                ]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
    print(f"[EXPORT-HBRN0011] Wrote golden parity {par_p} ({par_p.stat().st_size/1024:.1f} KB)", flush=True)


def export_hbrn12_fp16_and_parity(brain: PureHCOM1ClusterBrain, out_hbrn: Path, s_rel, s_zs, s_zd, s_a16, s_txt, s_q):
    """Export `PureHCOM1ClusterBrain` to FP16 `HBRN0012` (World-Operator Reasoning) + golden parity `HBRNP010`!"""
    out_hbrn.parent.mkdir(parents=True, exist_ok=True)
    m = copy.deepcopy(brain).cpu().eval()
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
        f.write(b"HBRN0012")
        f.write(struct.pack("<II", m.k_clusters, m.rank))
        w_lin(f, m.vis_sta_proj); w_lin(f, m.vis_dyn_proj); w_lin(f, m.txt_sem_proj)
        w_lin(f, m.act_in_proj); w_lin(f, m.q_in_proj)
        wf16(f, m.goal_init.view(-1))
        w_hcom(f, m.think_layer); w_hcom(f, m.act_layer)
        w_lin(f, m.head_mv9); w_lin(f, m.head_sk7)
        w_lin(f, m.head_next_z); w_lin(f, m.head_stall); w_lin(f, m.head_vloss)
        w_lin(f, m.head_rec_mv); w_lin(f, m.head_rec_act)
        w_lin(f, m.router_q)
        wf16(f, m.cluster_keys); wf16(f, m.cluster_bias)
        wf16(f, m.cluster_slot_focus)
        wf16(f, m.cl_w1); wf16(f, m.cl_b1); wf16(f, m.cl_w2)
        wf16(f, m.cl_mv); wf16(f, m.cl_sk)
        wf16(f, m.hab_mv.weight); wf16(f, m.hab_sk.weight)
        wf16(f, m.v_basis_in.weight); wf16(f, m.v_basis_out.weight)
        w_lin(f, m.v_q_gate); w_lin(f, m.v_k_gate)
        wf16(f, m.v_repel_b.view(1)); wf16(f, m.v_sub_gate)
        w_lin(f, m.v_sub_out)
        w_lin(f, m.ltm_slot_proj)
        wf16(f, m.ltm_ctx_gate.view(1))
        wf16(f, m.ltm_neg_mv.weight); wf16(f, m.ltm_neg_sk.weight)
        wf16(f, m.ltm_pos_mv.weight); wf16(f, m.ltm_pos_sk.weight)
        wf16(f, m.goal_enc.weight)
        wf16(f, m.goal_route_k); wf16(f, m.goal_route_b)
        wf16(f, m.goal_op_ml); wf16(f, m.goal_op_mr)
        w_lin(f, m.goal_b_proj); w_lin(f, m.goal_gap_proj)
        wf16(f, m.goal_slot_gate)
        wf16(f, m.ctx_k_proj.weight); wf16(f, m.ctx_v_proj.weight)
        w_lin(f, m.ctx_q_proj); wf16(f, m.ctx_o_proj.weight)
        wf16(f, m.ctx_age_slope); wf16(f, m.ctx_head_bias)
        wf16(f, m.ctx_kv_gate.view(1)); wf16(f, m.ctx_vloss_head.weight)
        wf16(f, m.span_k_proj.weight); wf16(f, m.span_v_proj.weight)
        wf16(f, m.span_level_bias)
        # Stage W: HBRN0012 Action-Conditioned 8x8 Non-Commutative World-Operator Reasoning Head
        w_lin(f, m.wm_sit_proj)
        wf16(f, m.wm_act_ml.weight); wf16(f, m.wm_act_mr.weight)
        w_lin(f, m.wm_fuse); w_lin(f, m.wm_fc1)
        w_lin(f, m.wm_dxa); w_lin(f, m.wm_xd_next); w_lin(f, m.wm_out8)
    print(f"[EXPORT-HBRN0012] Wrote {out_hbrn} ({out_hbrn.stat().st_size/1024:.1f} KB FP16)", flush=True)

    par_p = out_hbrn.with_suffix(".parity.bin")
    n = s_rel.size(0)
    s_a16_p = s_a16.clone()
    s_ltm_p = torch.zeros((n, 32), dtype=torch.float32)
    if n >= 4:
        s_a16_p[2, 4] = 3.5; s_a16_p[2, 9] = 3.5
        s_a16_p[3, 3] = 2.8; s_a16_p[3, 15] = 2.8
    rng_p = torch.Generator().manual_seed(20270102)
    probe_acts = [(4, 0), (3, 1), (1, 0), (4, 5)]
    with par_p.open("wb") as f:
        f.write(b"HBRNP010")
        f.write(struct.pack("<III", n, m.k_clusters, m.rank))
        with torch.no_grad():
            for i in range(n):
                if i >= 2:
                    n_kv = 6
                    kv_r = torch.randn((1, n_kv, KV_RAW_DIM), generator=rng_p) * 0.25
                    kv_a = torch.tensor([[0.05, 0.15, 0.45, 0.85, 1.15, 1.65]], dtype=torch.float32)
                    kv_lv = torch.tensor([[0, 0, 1, 1, 2, 2]], dtype=torch.long)
                else:
                    n_kv = 0; kv_r = None; kv_a = None; kv_lv = None
                out = m.step_clause(
                    s_rel[i:i+1], s_zs[i:i+1], s_zd[i:i+1], s_a16_p[i:i+1],
                    s_txt[i:i+1], s_q[i:i+1], ltm32=s_ltm_p[i:i+1], kv_raw=kv_r, kv_age=kv_a, kv_lvl=kv_lv,
                )
                pmv, psk = probe_acts[i % len(probe_acts)]
                ca16 = torch.zeros((1, 16), dtype=torch.float32)
                ca16[0, pmv] = 1.0; ca16[0, 9 + psk] = 1.0
                dxa_p, xd_p, po8_p, _ = m.world_predict(out["h_sit"], out["gx_gap"], ca16)
                for arr in [s_rel[i].reshape(-1), s_zs[i], s_zd[i], s_a16_p[i], s_txt[i], s_q[i], s_ltm_p[i]]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
                f.write(struct.pack("<I", n_kv))
                for k_i in range(n_kv):
                    vals = kv_r[0, k_i].detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{KV_RAW_DIM}f", *vals))
                    f.write(struct.pack("<fI", float(kv_a[0, k_i]), int(kv_lv[0, k_i])))
                for arr in [
                    out["mv9"][0], out["sk7"][0], out["next_z"][0],
                    out["stall_logit"].view(1), out["vloss"].view(1), out["q_next"][0],
                    out["cluster_w"][0], out["slot_focus"][0],
                ]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
                f.write(struct.pack("<II", pmv, psk))
                for arr in [dxa_p[0], xd_p[0], po8_p[0]]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
    print(f"[EXPORT-HBRN0012] Wrote golden parity {par_p} ({par_p.stat().st_size/1024:.1f} KB)", flush=True)


def export_hbrn13_fp16_and_parity(brain: PureHCOM1ClusterBrain, out_hbrn: Path, s_rel, s_zs, s_zd, s_a16, s_txt, s_q):
    """Export `PureHCOM1ClusterBrain` to FP16 `HBRN0013` (Self-Stacking Invertible Nested Condensation + World-Operator,
    ZERO hardcoded 3-tier L0/L1/L2!) + golden parity `HBRNP011` verifying trunk, nested stack, condense, unbind & world_predict!"""
    out_hbrn.parent.mkdir(parents=True, exist_ok=True)
    m = copy.deepcopy(brain).cpu().eval()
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
        f.write(b"HBRN0013")
        f.write(struct.pack("<II", m.k_clusters, m.rank))
        w_lin(f, m.vis_sta_proj); w_lin(f, m.vis_dyn_proj); w_lin(f, m.txt_sem_proj)
        w_lin(f, m.act_in_proj); w_lin(f, m.q_in_proj)
        wf16(f, m.goal_init.view(-1))
        w_hcom(f, m.think_layer); w_hcom(f, m.act_layer)
        w_lin(f, m.head_mv9); w_lin(f, m.head_sk7)
        w_lin(f, m.head_next_z); w_lin(f, m.head_stall); w_lin(f, m.head_vloss)
        w_lin(f, m.head_rec_mv); w_lin(f, m.head_rec_act)
        w_lin(f, m.router_q)
        wf16(f, m.cluster_keys); wf16(f, m.cluster_bias)
        wf16(f, m.cluster_slot_focus)
        wf16(f, m.cl_w1); wf16(f, m.cl_b1); wf16(f, m.cl_w2)
        wf16(f, m.cl_mv); wf16(f, m.cl_sk)
        wf16(f, m.hab_mv.weight); wf16(f, m.hab_sk.weight)
        wf16(f, m.v_basis_in.weight); wf16(f, m.v_basis_out.weight)
        w_lin(f, m.v_q_gate); w_lin(f, m.v_k_gate)
        wf16(f, m.v_repel_b.view(1)); wf16(f, m.v_sub_gate)
        w_lin(f, m.v_sub_out)
        w_lin(f, m.ltm_slot_proj)
        wf16(f, m.ltm_ctx_gate.view(1))
        wf16(f, m.ltm_neg_mv.weight); wf16(f, m.ltm_neg_sk.weight)
        wf16(f, m.ltm_pos_mv.weight); wf16(f, m.ltm_pos_sk.weight)
        wf16(f, m.goal_enc.weight)
        wf16(f, m.goal_route_k); wf16(f, m.goal_route_b)
        wf16(f, m.goal_op_ml); wf16(f, m.goal_op_mr)
        w_lin(f, m.goal_b_proj); w_lin(f, m.goal_gap_proj)
        wf16(f, m.goal_slot_gate)
        # Shared attention readout (NO fixed 3-tier span_k/v/level_bias!)
        w_lin(f, m.ctx_q_proj); wf16(f, m.ctx_o_proj.weight)
        wf16(f, m.ctx_age_slope); wf16(f, m.ctx_head_bias)
        wf16(f, m.ctx_kv_gate.view(1)); wf16(f, m.ctx_vloss_head.weight)
        # Stage N: Recursive Self-Stacking Invertible Nested Condensation
        wf16(f, m.nest_tok_in.weight)
        wf16(f, m.nest_c_la); wf16(f, m.nest_c_ra); wf16(f, m.nest_c_lb); wf16(f, m.nest_c_rb)
        wf16(f, m.nest_comm_a.view(1))
        wf16(f, m.nest_u_la); wf16(f, m.nest_u_ra); wf16(f, m.nest_u_lb); wf16(f, m.nest_u_rb)
        w_lin(f, m.nest_u_fc1); w_lin(f, m.nest_u_a); w_lin(f, m.nest_u_b)
        wf16(f, m.nest_k_proj.weight); wf16(f, m.nest_v_proj.weight)
        wf16(f, m.nest_mass_slope)
        # Stage W: Action-Conditioned 8x8 World-Operator Reasoning Head
        w_lin(f, m.wm_sit_proj)
        wf16(f, m.wm_act_ml.weight); wf16(f, m.wm_act_mr.weight)
        w_lin(f, m.wm_fuse); w_lin(f, m.wm_fc1)
        w_lin(f, m.wm_dxa); w_lin(f, m.wm_xd_next); w_lin(f, m.wm_out8)
    print(f"[EXPORT-HBRN0013] Wrote {out_hbrn} ({out_hbrn.stat().st_size/1024:.1f} KB FP16)", flush=True)

    par_p = out_hbrn.with_suffix(".parity.bin")
    n = s_rel.size(0)
    s_a16_p = s_a16.clone()
    s_ltm_p = torch.zeros((n, 32), dtype=torch.float32)
    if n >= 4:
        s_a16_p[2, 4] = 3.5; s_a16_p[2, 9] = 3.5
        s_a16_p[3, 3] = 2.8; s_a16_p[3, 15] = 2.8
    rng_p = torch.Generator().manual_seed(20270103)
    probe_acts = [(4, 0), (3, 1), (1, 0), (4, 5)]
    with par_p.open("wb") as f:
        f.write(b"HBRNP011")
        f.write(struct.pack("<III", n, m.k_clusters, m.rank))
        with torch.no_grad():
            for i in range(n):
                if i >= 2:
                    # Feed 12 raw atomic tokens -> push through recursive self-stacking carry-cascade (depth 2!)
                    raw_toks = torch.randn((12, KV_RAW_DIM), generator=rng_p) * 0.25
                    lat = m.nest_encode_tok(raw_toks)  # [12, 64]
                    # Simulate exact Rust RecursiveNestedStack (TAIL=8 + binary carry-cascade)
                    stack = []
                    tail = []
                    for ti in range(12):
                        tail.append((ti, lat[ti]))
                        if len(tail) > 8:
                            s_old, v_old = tail.pop(0)
                            stack.append((s_old, 1, v_old))
                            while len(stack) >= 2 and stack[-1][1] == stack[-2][1]:
                                _, mb, vb = stack.pop()
                                _, ma, va = stack.pop()
                                zc = m.nest_condense(va, vb)
                                stack.append((s_old, ma + mb, zc))
                    pool_v = [x[2] for x in stack] + [x[1] for x in tail]
                    pool_age = [math.log1p(max(0, 12 - x[0])) / 6.0 for x in stack] + [math.log1p(max(0, 12 - x[0])) / 6.0 for x in tail]
                    pool_lm = [math.log2(float(x[1])) / 6.0 for x in stack] + [0.0 for _ in tail]
                    nv = torch.stack(pool_v, dim=0).unsqueeze(0)
                    na = torch.tensor([pool_age], dtype=torch.float32)
                    nlm = torch.tensor([pool_lm], dtype=torch.float32)
                    # Also test explicit condense + unbind parity on first two latents!
                    z_pair = m.nest_condense(lat[0], lat[1])
                    ua_hat, ub_hat = m.nest_unbind(z_pair)
                    n_raw = 12
                else:
                    n_raw = 0; raw_toks = None; nv = None; na = None; nlm = None
                    z_pair = torch.zeros(D); ua_hat = torch.zeros(D); ub_hat = torch.zeros(D)
                out = m.step_clause(
                    s_rel[i:i+1], s_zs[i:i+1], s_zd[i:i+1], s_a16_p[i:i+1],
                    s_txt[i:i+1], s_q[i:i+1], ltm32=s_ltm_p[i:i+1],
                    nest_vecs=nv, nest_age=na, nest_log_mass=nlm,
                )
                pmv, psk = probe_acts[i % len(probe_acts)]
                ca16 = torch.zeros((1, 16), dtype=torch.float32)
                ca16[0, pmv] = 1.0; ca16[0, 9 + psk] = 1.0
                dxa_p, xd_p, po8_p, _ = m.world_predict(out["h_sit"], out["gx_gap"], ca16)
                for arr in [s_rel[i].reshape(-1), s_zs[i], s_zd[i], s_a16_p[i], s_txt[i], s_q[i], s_ltm_p[i]]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
                f.write(struct.pack("<I", n_raw))
                for k_i in range(n_raw):
                    vals = raw_toks[k_i].detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{KV_RAW_DIM}f", *vals))
                for arr in [
                    out["mv9"][0], out["sk7"][0], out["next_z"][0],
                    out["stall_logit"].view(1), out["vloss"].view(1), out["q_next"][0],
                    out["cluster_w"][0], out["slot_focus"][0],
                ]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
                f.write(struct.pack("<II", pmv, psk))
                for arr in [dxa_p[0], xd_p[0], po8_p[0], z_pair, ua_hat, ub_hat]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
    print(f"[EXPORT-HBRN0013] Wrote golden parity {par_p} ({par_p.stat().st_size/1024:.1f} KB)", flush=True)


def export_hbrn14_fp16_and_parity(brain: PureHCOM1ClusterBrain, out_hbrn: Path, s_rel, s_zs, s_zd, s_a16, s_txt, s_q):
    """Export `PureHCOM1ClusterBrain` to FP16 `HBRN0014` (Relation-Cluster-Gated Recursive Nesting +
    `35 - 30 = 5` Component-Subtraction Unbinding + 2-Step WorldOp `wm_dh`) + golden parity `HBRNP012`!"""
    out_hbrn.parent.mkdir(parents=True, exist_ok=True)
    m = brain.cpu().eval()
    with torch.no_grad():
        w_hm, w_hs = m.eff_hab_weights()
        m.hab_mv.weight.copy_(w_hm); m.hab_sk.weight.copy_(w_hs)
        w_ln_m, w_ln_s, w_lp_m, w_lp_s = m.eff_ltm_weights()
        m.ltm_neg_mv.weight.copy_(w_ln_m); m.ltm_neg_sk.weight.copy_(w_ln_s)
        m.ltm_pos_mv.weight.copy_(w_lp_m); m.ltm_pos_sk.weight.copy_(w_lp_s)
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
        f.write(b"HBRN0014")
        f.write(struct.pack("<II", m.k_clusters, m.rank))
        w_lin(f, m.vis_sta_proj); w_lin(f, m.vis_dyn_proj); w_lin(f, m.txt_sem_proj)
        w_lin(f, m.act_in_proj); w_lin(f, m.q_in_proj)
        wf16(f, m.goal_init.view(-1))
        w_hcom(f, m.think_layer); w_hcom(f, m.act_layer)
        w_lin(f, m.head_mv9); w_lin(f, m.head_sk7)
        w_lin(f, m.head_next_z); w_lin(f, m.head_stall); w_lin(f, m.head_vloss)
        w_lin(f, m.head_rec_mv); w_lin(f, m.head_rec_act)
        w_lin(f, m.router_q)
        wf16(f, m.cluster_keys); wf16(f, m.cluster_bias)
        wf16(f, m.cluster_slot_focus)
        wf16(f, m.cl_w1); wf16(f, m.cl_b1); wf16(f, m.cl_w2)
        wf16(f, m.cl_mv); wf16(f, m.cl_sk)
        wf16(f, m.hab_mv.weight); wf16(f, m.hab_sk.weight)
        wf16(f, m.v_basis_in.weight); wf16(f, m.v_basis_out.weight)
        w_lin(f, m.v_q_gate); w_lin(f, m.v_k_gate)
        wf16(f, m.v_repel_b.view(1)); wf16(f, m.v_sub_gate)
        w_lin(f, m.v_sub_out)
        w_lin(f, m.ltm_slot_proj)
        wf16(f, m.ltm_ctx_gate.view(1))
        wf16(f, m.ltm_neg_mv.weight); wf16(f, m.ltm_neg_sk.weight)
        wf16(f, m.ltm_pos_mv.weight); wf16(f, m.ltm_pos_sk.weight)
        wf16(f, m.goal_enc.weight)
        wf16(f, m.goal_route_k); wf16(f, m.goal_route_b)
        wf16(f, m.goal_op_ml); wf16(f, m.goal_op_mr)
        w_lin(f, m.goal_b_proj); w_lin(f, m.goal_gap_proj)
        wf16(f, m.goal_slot_gate)
        w_lin(f, m.ctx_q_proj); wf16(f, m.ctx_o_proj.weight)
        wf16(f, m.ctx_age_slope); wf16(f, m.ctx_head_bias)
        wf16(f, m.ctx_kv_gate.view(1)); wf16(f, m.ctx_vloss_head.weight)
        # Stage N: Relation-Cluster-Gated Invertible Nested Condensation + Subtraction Unbinding
        wf16(f, m.nest_tok_in.weight)
        wf16(f, m.nest_c_la); wf16(f, m.nest_c_ra); wf16(f, m.nest_c_lb); wf16(f, m.nest_c_rb)
        wf16(f, m.nest_comm_a.view(1))
        wf16(f, m.nest_u_la); wf16(f, m.nest_u_ra); wf16(f, m.nest_u_lb); wf16(f, m.nest_u_rb)
        w_lin(f, m.nest_u_fc1); w_lin(f, m.nest_u_a); w_lin(f, m.nest_u_b)
        wf16(f, m.nest_k_proj.weight); wf16(f, m.nest_v_proj.weight)
        wf16(f, m.nest_mass_slope)
        # Stage W: Action-Conditioned 8x8 World-Operator + 2-Step Rollout Transition `wm_dh`
        w_lin(f, m.wm_sit_proj)
        wf16(f, m.wm_act_ml.weight); wf16(f, m.wm_act_mr.weight)
        w_lin(f, m.wm_fuse); w_lin(f, m.wm_fc1)
        w_lin(f, m.wm_dxa); w_lin(f, m.wm_xd_next); w_lin(f, m.wm_out8)
        w_lin(f, m.wm_dh)
    print(f"[EXPORT-HBRN0014] Wrote {out_hbrn} ({out_hbrn.stat().st_size/1024:.1f} KB FP16)", flush=True)

    def _u16(v: list[float]) -> list[float]:
        s = math.sqrt(sum(x * x for x in v) + 1e-6)
        return [x / s for x in v]

    def _blend16(ca: list[float], ma: float, cb: list[float], mb: float) -> list[float]:
        return _u16([ma * ca[j] + mb * cb[j] for j in range(16)])

    par_p = out_hbrn.with_suffix(".parity.bin")
    n = s_rel.size(0)
    s_a16_p = s_a16.clone()
    s_ltm_p = torch.zeros((n, 32), dtype=torch.float32)
    if n >= 4:
        s_a16_p[2, 4] = 3.5; s_a16_p[2, 9] = 3.5
        s_a16_p[3, 3] = 2.8; s_a16_p[3, 15] = 2.8
    rng_p = torch.Generator().manual_seed(20270104)
    probe_acts = [(4, 0), (3, 1), (1, 0), (4, 5)]
    probe_acts2 = [(3, 0), (4, 0), (2, 0), (1, 0)]
    with par_p.open("wb") as f:
        f.write(b"HBRNP012")
        f.write(struct.pack("<III", n, m.k_clusters, m.rank))
        with torch.no_grad():
            for i in range(n):
                if i >= 2:
                    # Feed 28 tokens with realistic cluster transitions (triggers BOTH same-cluster auto-condense AND cap=16 coherence merge!)
                    n_raw = 28
                    raw_toks = torch.randn((n_raw, KV_RAW_DIM), generator=rng_p) * 0.25
                    raw_wcl = []
                    for ti in range(n_raw):
                        w = [0.0] * 16
                        if ti < 5:
                            w[0] = 0.9; w[1] = 0.1
                        elif ti < 7:
                            w[5] = 1.0  # sudden turnpoint cluster!
                        elif ti < 12:
                            w[2] = 0.85; w[3] = 0.15
                        else:
                            w[(ti - 12) % 16] = 1.0  # 16 distinct clusters to also exercise cap-merge!
                        raw_wcl.append(w)
                    lat = m.nest_encode_tok(raw_toks)
                    stack = []
                    tail = []
                    for ti in range(n_raw):
                        cs = _u16(raw_wcl[ti])
                        tail.append((ti, lat[ti], cs))
                        if len(tail) > 8:
                            s_old, v_old, c_old = tail.pop(0)
                            stack.append((s_old, 1, v_old, c_old))
                            while len(stack) >= 2:
                                ma, mb = stack[-2][1], stack[-1][1]
                                coh = sum(stack[-2][3][j] * stack[-1][3][j] for j in range(16))
                                if coh >= 0.72 and ma <= 2 * mb and mb <= 2 * ma:
                                    sb, mb, vb, cb = stack.pop()
                                    _, ma, va, ca = stack.pop()
                                    zc = m.nest_condense(va, vb)
                                    stack.append((sb, ma + mb, zc, _blend16(ca, float(ma), cb, float(mb))))
                                else:
                                    break
                            while len(stack) > 16:
                                best_i = 0; best_sc = -1e30
                                for idx in range(len(stack) - 1):
                                    coh = sum(stack[idx][3][j] * stack[idx + 1][3][j] for j in range(16))
                                    dl = abs(math.log(float(stack[idx][1])) - math.log(float(stack[idx + 1][1])))
                                    sc = coh - 0.08 * dl
                                    if sc > best_sc:
                                        best_sc = sc; best_i = idx
                                sb, mb, vb, cb = stack.pop(best_i + 1)
                                _, ma, va, ca = stack.pop(best_i)
                                zc = m.nest_condense(va, vb)
                                stack.insert(best_i, (sb, ma + mb, zc, _blend16(ca, float(ma), cb, float(mb))))
                    pool_v = [x[2] for x in stack] + [x[1] for x in tail]
                    pool_age = [math.log1p(max(0, n_raw - x[0])) / 6.0 for x in stack] + [math.log1p(max(0, n_raw - x[0])) / 6.0 for x in tail]
                    pool_lm = [math.log2(float(x[1])) / 6.0 for x in stack] + [0.0 for _ in tail]
                    nv = torch.stack(pool_v, dim=0).unsqueeze(0)
                    na = torch.tensor([pool_age], dtype=torch.float32)
                    nlm = torch.tensor([pool_lm], dtype=torch.float32)
                    z_pair = m.nest_condense(lat[0], lat[1])
                    ua_hat, ub_hat = m.nest_unbind_sub(z_pair)
                else:
                    n_raw = 0; raw_toks = None; raw_wcl = None; nv = None; na = None; nlm = None
                    z_pair = torch.zeros(D); ua_hat = torch.zeros(D); ub_hat = torch.zeros(D)
                out = m.step_clause(
                    s_rel[i:i+1], s_zs[i:i+1], s_zd[i:i+1], s_a16_p[i:i+1],
                    s_txt[i:i+1], s_q[i:i+1], ltm32=s_ltm_p[i:i+1],
                    nest_vecs=nv, nest_age=na, nest_log_mass=nlm,
                )
                pmv, psk = probe_acts[i % len(probe_acts)]
                ca16 = torch.zeros((1, 16), dtype=torch.float32)
                ca16[0, pmv] = 1.0; ca16[0, 9 + psk] = 1.0
                dxa_p, xd_p, po8_p, _, hsn_p = m.world_predict_v14(out["h_sit"], out["gx_gap"], ca16)
                pmv2, psk2 = probe_acts2[i % len(probe_acts2)]
                ca16_2 = torch.zeros((1, 16), dtype=torch.float32)
                ca16_2[0, pmv2] = 1.0; ca16_2[0, 9 + psk2] = 1.0
                _, _, po8_2, _, _ = m.world_predict_v14(hsn_p, out["gx_gap"], ca16_2)
                for arr in [s_rel[i].reshape(-1), s_zs[i], s_zd[i], s_a16_p[i], s_txt[i], s_q[i], s_ltm_p[i]]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
                f.write(struct.pack("<I", n_raw))
                for k_i in range(n_raw):
                    vals = raw_toks[k_i].detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{KV_RAW_DIM}f", *vals))
                    f.write(struct.pack("<16f", *raw_wcl[k_i]))
                for arr in [
                    out["mv9"][0], out["sk7"][0], out["next_z"][0],
                    out["stall_logit"].view(1), out["vloss"].view(1), out["q_next"][0],
                    out["cluster_w"][0], out["slot_focus"][0],
                ]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
                f.write(struct.pack("<IIII", pmv, psk, pmv2, psk2))
                for arr in [dxa_p[0], xd_p[0], po8_p[0], hsn_p[0], po8_2[0], z_pair, ua_hat, ub_hat]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
    print(f"[EXPORT-HBRN0014] Wrote golden parity {par_p} ({par_p.stat().st_size/1024:.1f} KB)", flush=True)


def export_hbrn15_fp16_and_parity(brain: PureHCOM1ClusterBrain, out_hbrn: Path, s_rel, s_zs, s_zd, s_a16, s_txt, s_q):
    """Export `PureHCOM1ClusterBrain` to FP16 `HBRN0015` (Factorized Nesting `ax + bx -> (a+b)x` +
    Split 4-Head Focus-Only-on-(a+b) Attention + `35-30=5` Haar Unbinding + 2-Step WorldOp) + golden parity `HBRNP013`!"""
    out_hbrn.parent.mkdir(parents=True, exist_ok=True)
    m = brain.cpu().eval()
    with torch.no_grad():
        w_hm, w_hs = m.eff_hab_weights()
        m.hab_mv.weight.copy_(w_hm); m.hab_sk.weight.copy_(w_hs)
        w_ln_m, w_ln_s, w_lp_m, w_lp_s = m.eff_ltm_weights()
        m.ltm_neg_mv.weight.copy_(w_ln_m); m.ltm_neg_sk.weight.copy_(w_ln_s)
        m.ltm_pos_mv.weight.copy_(w_lp_m); m.ltm_pos_sk.weight.copy_(w_lp_s)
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
        f.write(b"HBRN0015")
        f.write(struct.pack("<II", m.k_clusters, m.rank))
        w_lin(f, m.vis_sta_proj); w_lin(f, m.vis_dyn_proj); w_lin(f, m.txt_sem_proj)
        w_lin(f, m.act_in_proj); w_lin(f, m.q_in_proj)
        wf16(f, m.goal_init.view(-1))
        w_hcom(f, m.think_layer); w_hcom(f, m.act_layer)
        w_lin(f, m.head_mv9); w_lin(f, m.head_sk7)
        w_lin(f, m.head_next_z); w_lin(f, m.head_stall); w_lin(f, m.head_vloss)
        w_lin(f, m.head_rec_mv); w_lin(f, m.head_rec_act)
        w_lin(f, m.router_q)
        wf16(f, m.cluster_keys); wf16(f, m.cluster_bias)
        wf16(f, m.cluster_slot_focus)
        wf16(f, m.cl_w1); wf16(f, m.cl_b1); wf16(f, m.cl_w2)
        wf16(f, m.cl_mv); wf16(f, m.cl_sk)
        wf16(f, m.hab_mv.weight); wf16(f, m.hab_sk.weight)
        wf16(f, m.v_basis_in.weight); wf16(f, m.v_basis_out.weight)
        w_lin(f, m.v_q_gate); w_lin(f, m.v_k_gate)
        wf16(f, m.v_repel_b.view(1)); wf16(f, m.v_sub_gate)
        w_lin(f, m.v_sub_out)
        w_lin(f, m.ltm_slot_proj)
        wf16(f, m.ltm_ctx_gate.view(1))
        wf16(f, m.ltm_neg_mv.weight); wf16(f, m.ltm_neg_sk.weight)
        wf16(f, m.ltm_pos_mv.weight); wf16(f, m.ltm_pos_sk.weight)
        wf16(f, m.goal_enc.weight)
        wf16(f, m.goal_route_k); wf16(f, m.goal_route_b)
        wf16(f, m.goal_op_ml); wf16(f, m.goal_op_mr)
        w_lin(f, m.goal_b_proj); w_lin(f, m.goal_gap_proj)
        wf16(f, m.goal_slot_gate)
        w_lin(f, m.ctx_q_proj); wf16(f, m.ctx_o_proj.weight)
        wf16(f, m.ctx_age_slope); wf16(f, m.ctx_head_bias)
        wf16(f, m.ctx_kv_gate.view(1)); wf16(f, m.ctx_vloss_head.weight)
        # Stage N: HBRN0015 Factorized Nesting (ZERO extra params!)
        wf16(f, m.nest_tok_in.weight)
        wf16(f, m.nest_c_la); wf16(f, m.nest_c_ra); wf16(f, m.nest_c_lb); wf16(f, m.nest_c_rb)
        wf16(f, m.nest_comm_a.view(1))
        wf16(f, m.nest_u_la); wf16(f, m.nest_u_ra); wf16(f, m.nest_u_lb); wf16(f, m.nest_u_rb)
        w_lin(f, m.nest_u_fc1); w_lin(f, m.nest_u_a); w_lin(f, m.nest_u_b)
        wf16(f, m.nest_k_proj.weight); wf16(f, m.nest_v_proj.weight)
        wf16(f, m.nest_mass_slope)
        # Stage W: Action-Conditioned 8x8 World-Operator + 2-Step Rollout Transition `wm_dh`
        w_lin(f, m.wm_sit_proj)
        wf16(f, m.wm_act_ml.weight); wf16(f, m.wm_act_mr.weight)
        w_lin(f, m.wm_fuse); w_lin(f, m.wm_fc1)
        w_lin(f, m.wm_dxa); w_lin(f, m.wm_xd_next); w_lin(f, m.wm_out8)
        w_lin(f, m.wm_dh)
    print(f"[EXPORT-HBRN0015] Wrote {out_hbrn} ({out_hbrn.stat().st_size/1024:.1f} KB FP16)", flush=True)

    def _u16(v: list[float]) -> list[float]:
        s = math.sqrt(sum(x * x for x in v) + 1e-6)
        return [x / s for x in v]

    def _blend16(ca: list[float], ma: float, cb: list[float], mb: float) -> list[float]:
        return _u16([ma * ca[j] + mb * cb[j] for j in range(16)])

    par_p = out_hbrn.with_suffix(".parity.bin")
    n = s_rel.size(0)
    s_a16_p = s_a16.clone()
    s_ltm_p = torch.zeros((n, 32), dtype=torch.float32)
    if n >= 4:
        s_a16_p[2, 4] = 3.5; s_a16_p[2, 9] = 3.5
        s_a16_p[3, 3] = 2.8; s_a16_p[3, 15] = 2.8
    rng_p = torch.Generator().manual_seed(20270105)
    probe_acts = [(4, 0), (3, 1), (1, 0), (4, 5)]
    probe_acts2 = [(3, 0), (4, 0), (2, 0), (1, 0)]
    z0 = torch.zeros(D, dtype=torch.float32)
    with par_p.open("wb") as f:
        f.write(b"HBRNP013")
        f.write(struct.pack("<III", n, m.k_clusters, m.rank))
        with torch.no_grad():
            for i in range(n):
                if i >= 2:
                    n_raw = 28
                    # Inject shared structure + varying deltas so common-factor extraction gamma > 0 is thoroughly exercised!
                    base_tok = torch.randn((1, KV_RAW_DIM), generator=rng_p) * 0.20
                    raw_toks = base_tok + torch.randn((n_raw, KV_RAW_DIM), generator=rng_p) * 0.18
                    raw_wcl = []
                    for ti in range(n_raw):
                        w = [0.0] * 16
                        if ti < 5:
                            w[0] = 0.9; w[1] = 0.1
                        elif ti < 7:
                            w[5] = 1.0
                        elif ti < 12:
                            w[2] = 0.85; w[3] = 0.15
                        else:
                            w[(ti - 12) % 16] = 1.0
                        raw_wcl.append(w)
                    lat = m.nest_encode_tok(raw_toks)
                    stack = []  # (end_step, mass, x_base, f_merge, f_view, c_sig)
                    tail = []   # (step_idx, x_base, f_view, c_sig)
                    prev_lat = None
                    for ti in range(n_raw):
                        cs = _u16(raw_wcl[ti])
                        if prev_lat is None:
                            fv = lat[ti]
                        else:
                            xc_leaf, _ = m.nest_common_8x8(prev_lat, lat[ti], 1.0, 1.0)
                            fv = lat[ti] - xc_leaf
                        prev_lat = lat[ti]
                        tail.append((ti, lat[ti], fv, cs))
                        if len(tail) > 8:
                            s_old, x_old, fv_old, c_old = tail.pop(0)
                            stack.append((s_old, 1, x_old, z0.clone(), fv_old, c_old))
                            while len(stack) >= 2:
                                ma, mb = stack[-2][1], stack[-1][1]
                                coh = sum(stack[-2][5][j] * stack[-1][5][j] for j in range(16))
                                if coh >= 0.72 and ma <= 2 * mb and mb <= 2 * ma:
                                    sb, mb, xb, fb, _fvb, cb = stack.pop()
                                    _, ma, xa, fa, _fva, ca = stack.pop()
                                    xn, fn, _ = m.nest_factor_merge(xa, fa, xb, fb, float(ma), float(mb))
                                    stack.append((sb, ma + mb, xn, fn, fn, _blend16(ca, float(ma), cb, float(mb))))
                                else:
                                    break
                            while len(stack) > 16:
                                best_i = 0; best_sc = -1e30
                                for idx in range(len(stack) - 1):
                                    coh = sum(stack[idx][5][j] * stack[idx + 1][5][j] for j in range(16))
                                    dl = abs(math.log(float(stack[idx][1])) - math.log(float(stack[idx + 1][1])))
                                    sc = coh - 0.08 * dl
                                    if sc > best_sc:
                                        best_sc = sc; best_i = idx
                                sb, mb, xb, fb, _fvb, cb = stack.pop(best_i + 1)
                                _, ma, xa, fa, _fva, ca = stack.pop(best_i)
                                xn, fn, _ = m.nest_factor_merge(xa, fa, xb, fb, float(ma), float(mb))
                                stack.insert(best_i, (sb, ma + mb, xn, fn, fn, _blend16(ca, float(ma), cb, float(mb))))
                    pool_x = [x[2] for x in stack] + [x[1] for x in tail]
                    pool_f = [x[4] for x in stack] + [x[2] for x in tail]
                    pool_age = [math.log1p(max(0, n_raw - x[0])) / 6.0 for x in stack] + [math.log1p(max(0, n_raw - x[0])) / 6.0 for x in tail]
                    pool_lm = [math.log2(float(x[1])) / 6.0 for x in stack] + [0.0 for _ in tail]
                    nx = torch.stack(pool_x, dim=0).unsqueeze(0)
                    nf = torch.stack(pool_f, dim=0).unsqueeze(0)
                    na = torch.tensor([pool_age], dtype=torch.float32)
                    nlm = torch.tensor([pool_lm], dtype=torch.float32)
                    xp_pair, fp_pair, _ = m.nest_factor_merge(lat[0], z0, lat[1], z0, 1.0, 1.0)
                    da_hat, db_hat = m.nest_factor_unbind_sub(fp_pair)
                    ua_hat = xp_pair + da_hat
                    ub_hat = xp_pair + db_hat
                else:
                    n_raw = 0; raw_toks = None; raw_wcl = None; nx = None; nf = None; na = None; nlm = None
                    xp_pair = torch.zeros(D); fp_pair = torch.zeros(D); ua_hat = torch.zeros(D); ub_hat = torch.zeros(D)
                out = m.step_clause(
                    s_rel[i:i+1], s_zs[i:i+1], s_zd[i:i+1], s_a16_p[i:i+1],
                    s_txt[i:i+1], s_q[i:i+1], ltm32=s_ltm_p[i:i+1],
                    nest_vecs=nx, nest_age=na, nest_log_mass=nlm, nest_f_vecs=nf,
                )
                pmv, psk = probe_acts[i % len(probe_acts)]
                ca16 = torch.zeros((1, 16), dtype=torch.float32)
                ca16[0, pmv] = 1.0; ca16[0, 9 + psk] = 1.0
                dxa_p, xd_p, po8_p, _, hsn_p = m.world_predict_v14(out["h_sit"], out["gx_gap"], ca16)
                pmv2, psk2 = probe_acts2[i % len(probe_acts2)]
                ca16_2 = torch.zeros((1, 16), dtype=torch.float32)
                ca16_2[0, pmv2] = 1.0; ca16_2[0, 9 + psk2] = 1.0
                _, _, po8_2, _, _ = m.world_predict_v14(hsn_p, out["gx_gap"], ca16_2)
                for arr in [s_rel[i].reshape(-1), s_zs[i], s_zd[i], s_a16_p[i], s_txt[i], s_q[i], s_ltm_p[i]]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
                f.write(struct.pack("<I", n_raw))
                for k_i in range(n_raw):
                    vals = raw_toks[k_i].detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{KV_RAW_DIM}f", *vals))
                    f.write(struct.pack("<16f", *raw_wcl[k_i]))
                for arr in [
                    out["mv9"][0], out["sk7"][0], out["next_z"][0],
                    out["stall_logit"].view(1), out["vloss"].view(1), out["q_next"][0],
                    out["cluster_w"][0], out["slot_focus"][0],
                ]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
                f.write(struct.pack("<IIII", pmv, psk, pmv2, psk2))
                for arr in [dxa_p[0], xd_p[0], po8_p[0], hsn_p[0], po8_2[0], xp_pair, fp_pair, ua_hat, ub_hat]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
    print(f"[EXPORT-HBRN0015] Wrote golden parity {par_p} ({par_p.stat().st_size/1024:.1f} KB)", flush=True)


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
        if len(wz) <= 6:
            w_str = " ".join(f"C{c}={v*100:4.1f}%" for c, v in enumerate(wz))
        else:
            top = sorted(enumerate(wz), key=lambda x: x[1], reverse=True)[:5]
            w_str = " ".join(f"C{c:02d}={v*100:4.1f}%" for c, v in top)
        print(f"    {znames[z]} (n={int(m.sum()):4d}): {w_str} | slot_focus(static={sta_m:.2f}x, dyn={dyn_m:.2f}x)", flush=True)


def load_parity_inputs(par_ref: Path):
    raw = par_ref.read_bytes()
    magic = raw[:8]
    pos = [8]
    has_ltm_in = magic in (b"HBRNP005", b"HBRNP006", b"HBRNP007", b"HBRNP008", b"HBRNP009", b"HBRNP010")
    has_kv_in = magic in (b"HBRNP006", b"HBRNP007", b"HBRNP008", b"HBRNP009", b"HBRNP010")
    has_kv_lvl = magic in (b"HBRNP009", b"HBRNP010")
    has_wm_tail = magic == b"HBRNP010"
    kv_in_dim = 272 if magic in (b"HBRNP008", b"HBRNP009", b"HBRNP010") else (144 if magic == b"HBRNP007" else 149)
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
        if has_kv_in:
            (n_kv,) = struct.unpack_from("<I", raw, pos[0]); pos[0] += 4
            pos[0] += n_kv * 4 * (kv_in_dim + (2 if has_kv_lvl else 1))
        pos[0] += 4 * tail_f
        if has_wm_tail:
            pos[0] += 8 + 4 * (D + D + 8)
    return torch.stack(rels), torch.stack(zss), torch.stack(zds), torch.stack(a16s), torch.stack(txts), torch.stack(qs)


def load_compat_sd(model: PureHCOM1ClusterBrain, sd: dict):
    sd2 = dict(sd)
    old_dec = None
    if "act_layer.decays" in sd2 and sd2["act_layer.decays"].shape != model.act_layer.decays.shape:
        old_dec = sd2.pop("act_layer.decays")
    # Smoothly migrate HBRN0009 (144D) -> HBRN0010 (272D) AND K=4 -> K=16 O(1) nested operator clusters verbatim!
    cur = model.state_dict()
    migrated_kv = {}
    migrated_cl = {}
    cl_keys = ("cluster_keys", "cluster_bias", "cluster_slot_focus", "cl_w1", "cl_b1", "cl_w2", "cl_mv", "cl_sk")
    for k in list(sd2.keys()):
        if k in cur and sd2[k].shape != cur[k].shape:
            old_w = sd2.pop(k)
            if k in ("ctx_k_proj.weight", "ctx_v_proj.weight") and old_w.shape == (D, 144) and cur[k].shape == (D, 272):
                migrated_kv[k] = old_w
            elif k in cl_keys and old_w.shape[1:] == cur[k].shape[1:] and old_w.shape[0] < cur[k].shape[0]:
                migrated_cl[k] = old_w
    res = model.load_state_dict(sd2, strict=False)
    if old_dec is not None:
        with torch.no_grad():
            n_copy = min(old_dec.size(-1), model.act_layer.decays.size(-1))
            model.act_layer.decays[:, :n_copy].copy_(old_dec[:, :n_copy])
    if migrated_kv:
        with torch.no_grad():
            for k, old_w in migrated_kv.items():
                p = dict(model.named_parameters())[k]
                nn.init.normal_(p, std=0.02)
                p[:, :128].copy_(old_w[:, :128])
                p[:, 256:272].copy_(old_w[:, 128:144])
            model.ctx_age_slope.copy_(torch.tensor([-1.2, -0.5, -0.15, 0.15], dtype=torch.float32, device=model.ctx_age_slope.device))
    if migrated_cl:
        with torch.no_grad():
            pdict = dict(model.named_parameters())
            for k, old_w in migrated_cl.items():
                p = pdict[k]
                k_old = old_w.shape[0]
                if k == "cluster_keys":
                    nn.init.orthogonal_(p)
                elif k == "cluster_bias":
                    p.fill_(0.05)
                elif k == "cluster_slot_focus":
                    p.zero_()
                elif k == "cl_w1":
                    nn.init.normal_(p, std=0.08)
                elif k == "cl_b1":
                    p.fill_(0.05)
                else:
                    nn.init.normal_(p, std=0.01)
                p[:k_old].copy_(old_w)
            print(f"[CLUSTER-EXPAND] Smoothly migrated K={k_old} -> K={model.k_clusters} O(1) sparse nested clusters (C0..C{k_old-1} verbatim)!", flush=True)
    if "span_k_proj.weight" not in sd2 and hasattr(model, "span_k_proj"):
        with torch.no_grad():
            model.span_k_proj.weight.copy_(model.ctx_k_proj.weight * 0.5)
            model.span_v_proj.weight.copy_(model.ctx_v_proj.weight * 0.5)
            print("[SPAN-RAG-MIGRATE] Warm-started HBRN0011 L1/L2 span_k_proj & span_v_proj from ctx_k/v_proj (preserving CL228 Boss 0-flip)!", flush=True)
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


class SpanRagMeta:
    """Compact GPU-friendly metadata for HBRN0011 Hierarchical Non-Commutative 8x8 Nested Span-RAG:
      - L0: last 32 raw atomic transitions (6.4s fast reflexes)
      - L1: up to 64 condensed 16-clause Span-RAG vector references (1,024 clauses)
      - L2: up to 64 condensed 64-clause Macro Chapter-RAG references (4,096 clauses = 13.6 min!)
    Bit-identical to Rust's RelationalKvCache::push_with_xd + SpanCondenserAcc!"""
    def __init__(self, ep_start, l1_tok, l1_ep_base, l1_ep_cnt, l2_tok, l2_ep_base, l2_ep_cnt, l1_zw, l2_zw):
        self.ep_start = ep_start
        self.l1_tok = l1_tok
        self.l1_ep_base = l1_ep_base
        self.l1_ep_cnt = l1_ep_cnt
        self.l2_tok = l2_tok
        self.l2_ep_base = l2_ep_base
        self.l2_ep_cnt = l2_ep_cnt
        self.l1_zw = l1_zw
        self.l2_zw = l2_zw

    def to(self, device):
        return SpanRagMeta(
            self.ep_start.to(device), self.l1_tok.to(device), self.l1_ep_base.to(device), self.l1_ep_cnt.to(device),
            self.l2_tok.to(device), self.l2_ep_base.to(device), self.l2_ep_cnt.to(device),
            self.l1_zw.to(device), self.l2_zw.to(device),
        )

    @staticmethod
    def concat(metas: list, step_offsets: list):
        ep_s, l1_t, l1_b, l1_c, l2_t, l2_b, l2_c, l1_z, l2_z = [], [], [], [], [], [], [], [], []
        l1_t.append(torch.zeros((1, KV_RAW_DIM), dtype=torch.float32))
        l2_t.append(torch.zeros((1, KV_RAW_DIM), dtype=torch.float32))
        l1_z.append(torch.full((1,), -1.0, dtype=torch.float32))
        l2_z.append(torch.full((1,), -1.0, dtype=torch.float32))
        l1_off = 1
        l2_off = 1
        for m, soff in zip(metas, step_offsets):
            ep_s.append(m.ep_start + soff)
            n1 = m.l1_tok.size(0) - 1
            n2 = m.l2_tok.size(0) - 1
            if n1 > 0:
                l1_t.append(m.l1_tok[1:])
                l1_z.append(m.l1_zw[1:])
            if n2 > 0:
                l2_t.append(m.l2_tok[1:])
                l2_z.append(m.l2_zw[1:])
            l1_b.append(torch.where(m.l1_ep_cnt > 0, m.l1_ep_base + (l1_off - 1), torch.zeros_like(m.l1_ep_base)))
            l1_c.append(m.l1_ep_cnt)
            l2_b.append(torch.where(m.l2_ep_cnt > 0, m.l2_ep_base + (l2_off - 1), torch.zeros_like(m.l2_ep_base)))
            l2_c.append(m.l2_ep_cnt)
            l1_off += n1
            l2_off += n2
        return SpanRagMeta(
            torch.cat(ep_s), torch.cat(l1_t), torch.cat(l1_b), torch.cat(l1_c),
            torch.cat(l2_t), torch.cat(l2_b), torch.cat(l2_c),
            torch.cat(l1_z), torch.cat(l2_z),
        )


def condense_span_272(xa_start: torch.Tensor, xa_end: torch.Tensor, exd_next: torch.Tensor, dxd_sq: torch.Tensor, act_oh_seg: torch.Tensor) -> torch.Tensor:
    """Bit-identical Non-Commutative 8x8 Lie-Commutator Span-RAG Condenser matching Rust SpanCondenserAcc::build_span_tok!
      [0..64]   : xa_start
      [64..128] : xa_end - xa_start (cancels micro-jitter & exposes zero-work!)
      [128..192]: peak-energy xd_next (strict > tie-break, preserves flashing white glove / KO burst!)
      [192..256]: soft_cap64(2.0 * (X_end @ X_start^T - X_start @ X_end^T), 2.0) (EXACT 0.0 on zero-work loop!)
      [256..272]: mean(a16) action distribution across span."""
    best_i = 0
    best_v = float(dxd_sq[0].item())
    for k in range(1, dxd_sq.size(0)):
        v = float(dxd_sq[k].item())
        if v > best_v:
            best_v = v
            best_i = k
    best_xd = exd_next[best_i]
    x0 = xa_start.view(8, 8)
    x1 = xa_end.view(8, 8)
    comm_raw = (2.0 * (x1 @ x0.t() - x0 @ x1.t())).reshape(D)
    comm = soft_cap64(comm_raw, 2.0)
    a_mean = act_oh_seg.mean(dim=0)
    return torch.cat([xa_start, xa_end - xa_start, best_xd, comm, a_mean], dim=-1)


def gather_kv_batch(tok_all: torch.Tensor, meta: SpanRagMeta, idx: torch.Tensor):
    """Zero-copy exact chronological Hierarchical Span-RAG gather (L0=32 + L1<=64 + L2<=64, max 160 entries -> 4,096 clauses!)
    Bit-identical to Rust's RelationalKvCache::step_clause_ltm_kv!"""
    B = idx.size(0)
    dev = tok_all.device
    ep_s = meta.ep_start[idx]
    t_rel = idx - ep_s  # exact Rust cur_step

    # L0: last 32 raw atomic steps (oldest -> newest)
    m0 = min(SPAN_L0_WIN, max(1, int(t_rel.max().item()) if B > 0 else 1))
    off0 = torch.arange(m0, 0, -1, device=dev)
    src0 = idx.unsqueeze(1) - off0.unsqueeze(0)
    v0 = src0 >= ep_s.unsqueeze(1)
    raw0 = tok_all[src0.clamp(min=0)] * v0.unsqueeze(-1).float()
    age0 = (torch.log1p(off0.float()) / 4.0).unsqueeze(0).expand(B, m0)
    lvl0 = torch.zeros((B, m0), dtype=torch.long, device=dev)
    raws, ages, lvls = [raw0], [age0], [lvl0]

    # L1: up to 64 completed 16-clause condensed Span-RAG references
    n1 = torch.minimum(t_rel // SPAN_L1_LEN, meta.l1_ep_cnt[idx])
    m1 = min(SPAN_L1_MAX, int(n1.max().item()) if B > 0 else 0)
    if m1 > 0:
        k1 = torch.arange(m1, device=dev)
        b1 = n1.unsqueeze(1) - m1 + k1.unsqueeze(0)  # oldest -> newest completed block index
        v1 = b1 >= 0
        tidx1 = torch.where(v1, meta.l1_ep_base[idx].unsqueeze(1) + b1.clamp(min=0), torch.zeros_like(b1))
        raw1 = meta.l1_tok[tidx1]
        end_u1 = b1.clamp(min=0) * SPAN_L1_LEN + (SPAN_L1_LEN - 1)
        d1 = (t_rel.unsqueeze(1) - end_u1).clamp(min=0).float()
        age1 = torch.log1p(d1) / 4.0
        lvl1 = torch.ones((B, m1), dtype=torch.long, device=dev)
        raws.append(raw1); ages.append(age1); lvls.append(lvl1)

    # L2: up to 64 completed 64-clause Macro Chapter-RAG references (4,096 clauses!)
    n2 = torch.minimum(t_rel // SPAN_L2_LEN, meta.l2_ep_cnt[idx])
    m2 = min(SPAN_L2_MAX, int(n2.max().item()) if B > 0 else 0)
    if m2 > 0:
        k2 = torch.arange(m2, device=dev)
        b2 = n2.unsqueeze(1) - m2 + k2.unsqueeze(0)
        v2 = b2 >= 0
        tidx2 = torch.where(v2, meta.l2_ep_base[idx].unsqueeze(1) + b2.clamp(min=0), torch.zeros_like(b2))
        raw2 = meta.l2_tok[tidx2]
        end_u2 = b2.clamp(min=0) * SPAN_L2_LEN + (SPAN_L2_LEN - 1)
        d2 = (t_rel.unsqueeze(1) - end_u2).clamp(min=0).float()
        age2 = torch.log1p(d2) / 4.0
        lvl2 = torch.full((B, m2), 2, dtype=torch.long, device=dev)
        raws.append(raw2); ages.append(age2); lvls.append(lvl2)

    return torch.cat(raws, dim=1), torch.cat(ages, dim=1), torch.cat(lvls, dim=1)


def build_causal_kv_tensors(data: dict, brain: PureHCOM1ClusterBrain, device):
    """HBRN0011 100% ZERO-HANDCODED-EVENT Hierarchical Nested Span-RAG (`L0=32 + L1=64x16 + L2=64x64`, 4,096 clauses)!"""
    N = data["mv"].size(0)
    rel = data["rel"]; zd = data["zd"]; mv = data["mv"]; sk = data["sk"]; rew = data["rew"]
    done = data["done"]; ep = data["ep"]; step = data["step"]
    ev5_raw = data.get("ev5", torch.zeros(N, 5))

    brain_ev = brain.eval()
    xa_l, xd_l = [], []
    with torch.no_grad():
        for st in range(0, N, 512):
            sl = slice(st, min(st + 512, N))
            r_g = rel[sl].to(device)
            sv = smooth_unit(r_g[:, :4, :].reshape(r_g.size(0), 4 * D))
            xa_l.append(brain_ev.goal_encode_sv(sv).cpu())
            xd_l.append(soft_cap64(brain_ev.vis_dyn_proj(zd[sl].to(device)), 2.0).cpu())
    xa = torch.cat(xa_l, dim=0)  # [N, 64]
    xd = torch.cat(xd_l, dim=0)  # [N, 64]
    gb_l = []
    with torch.no_grad():
        for st in range(0, N, 512):
            gb_l.append(brain_ev.goal_step_op(xa[st : min(st + 512, N)].to(device)).cpu())
    gb = torch.cat(gb_l, dim=0)  # [N, 64] unit GoalOp target
    zone_all = data["zone"]

    spans, s0 = [], 0
    for i in range(1, N):
        if int(ep[i]) != int(ep[i - 1]) or int(step[i]) <= int(step[i - 1]):
            spans.append((s0, i))
            s0 = i
    spans.append((s0, N))

    tok_all = torch.zeros((N, KV_RAW_DIM), dtype=torch.float32)
    ep_start = torch.zeros(N, dtype=torch.long)
    l1_ep_base = torch.zeros(N, dtype=torch.long)
    l1_ep_cnt = torch.zeros(N, dtype=torch.long)
    l2_ep_base = torch.zeros(N, dtype=torch.long)
    l2_ep_cnt = torch.zeros(N, dtype=torch.long)
    l1_tok_l = [torch.zeros((1, KV_RAW_DIM), dtype=torch.float32)]
    l2_tok_l = [torch.zeros((1, KV_RAW_DIM), dtype=torch.float32)]
    l1_zw_l = [-1.0]
    l2_zw_l = [-1.0]
    y_ttg = torch.zeros(N, dtype=torch.float32)
    w_ep = torch.ones(N, dtype=torch.float32)
    y_vis_loop = torch.zeros(N, dtype=torch.float32)
    is_futile = torch.zeros(N, dtype=torch.float32)
    is_breakout = torch.zeros(N, dtype=torch.float32)
    dk_audit = torch.zeros(N, dtype=torch.long)
    y_waste_audit = torch.zeros(N, dtype=torch.float32)

    for a0, a1 in spans:
        L = a1 - a0
        ep_start[a0:a1] = a0
        if L < 2:
            continue
        er = rew[a0:a1]; ed = done[a0:a1]; exa = xa[a0:a1]; exd = xd[a0:a1]; egb = gb[a0:a1]; emv = mv[a0:a1]; esk = sk[a0:a1]
        ez = zone_all[a0:a1]
        eev = ev5_raw[a0:a1]
        sc_ev = (eev[:, 0] > 0.5) | (er > 0.5)
        hp_ev = eev[:, 2] > 0.05
        lv_ev = eev[:, 3] > 0.5

        # 1) L0 Atomic Static+Dynamic pure visual-sentence token [xa(64), dx_a(64), xdyn(64), dx_d(64), a16(16)] = 272D!
        dx_a = torch.zeros(L, D); dx_a[:-1] = exa[1:] - exa[:-1]
        dx_d = torch.zeros(L, D); dx_d[:-1] = exd[1:] - exd[:-1]
        dxd_sq = (dx_d * dx_d).sum(dim=-1)  # [L]
        act_oh = torch.zeros(L, 16)
        act_oh.scatter_(1, emv.unsqueeze(1), 1.0)
        act_oh.scatter_(1, (9 + esk).unsqueeze(1), 1.0)
        tok_all[a0:a1] = torch.cat([exa, dx_a, exd, dx_d, act_oh], dim=-1)

        # 1b) L1 (16-clause) & L2 (64-clause) Non-Commutative 8x8 Condensed Span-RAG Vector References!
        n1_ep = (L - 1) // SPAN_L1_LEN
        if n1_ep > 0:
            l1_ep_base[a0:a1] = len(l1_tok_l)
            l1_ep_cnt[a0:a1] = n1_ep
            for b in range(n1_ep):
                u0 = b * SPAN_L1_LEN
                u1 = u0 + SPAN_L1_LEN  # xa_end at u1 <= L - 1
                st_tok = condense_span_272(exa[u0], exa[u1], exd[u0 + 1 : u1 + 1], dxd_sq[u0:u1], act_oh[u0:u1])
                l1_tok_l.append(st_tok.unsqueeze(0))
                d_net = float((exa[u1] - exa[u0]).norm())
                g_h = float((exa[u1] * egb[u0]).sum() - (exa[u0] * egb[u0]).sum())
                cb = bool(sc_ev[u0:u1].any() or hp_ev[u0:u1].any() or lv_ev[u0:u1].any()) or (int(ez[u0]) == 4)
                if (not cb) and d_net < 0.35 and g_h <= 0.02:
                    l1_zw_l.append(1.0)  # True empty-room Zero-Work Span (NEVER combat!)
                elif d_net >= 0.45 and g_h >= 0.02:
                    l1_zw_l.append(0.0)  # Goal-Progress Span!
                else:
                    l1_zw_l.append(-1.0)
        n2_ep = (L - 1) // SPAN_L2_LEN
        if n2_ep > 0:
            l2_ep_base[a0:a1] = len(l2_tok_l)
            l2_ep_cnt[a0:a1] = n2_ep
            for c in range(n2_ep):
                u0 = c * SPAN_L2_LEN
                u1 = u0 + SPAN_L2_LEN
                st_tok = condense_span_272(exa[u0], exa[u1], exd[u0 + 1 : u1 + 1], dxd_sq[u0:u1], act_oh[u0:u1])
                l2_tok_l.append(st_tok.unsqueeze(0))
                d_net = float((exa[u1] - exa[u0]).norm())
                g_h = float((exa[u1] * egb[u0]).sum() - (exa[u0] * egb[u0]).sum())
                cb = bool(sc_ev[u0:u1].any() or hp_ev[u0:u1].any() or lv_ev[u0:u1].any()) or (int(ez[u0]) == 4)
                if (not cb) and d_net < 0.40 and g_h <= 0.02:
                    l2_zw_l.append(1.0)
                elif d_net >= 0.65 and g_h >= 0.02:
                    l2_zw_l.append(0.0)
                else:
                    l2_zw_l.append(-1.0)

        # 2) Native Risk Hierarchy `y_ttg`: EVERY LifeDrop (X3->X2, X2->X1, X0->GO = 1.0) > Sandwiched MultiHit (0.65) > SingleHit (0.25) > Safe (0.0)!
        is_go = (float(ed[-1]) > 0.5) and (float(er[-1]) < 50.0)
        if is_go:
            sp_w = 1.0 + 4.0 / (L / 30.0 + 0.5)
            for t in range(L):
                dt = (L - 1) - t
                yf = math.exp(-dt / 12.0)
                ys = math.exp(-dt / 45.0)
                y_ttg[a0 + t] = 0.45 * yf + 0.55 * ys
                w_ep[a0 + t] = sp_w
        # Also alarm on intermediate Life-1 / Life-2 drops & sandwiched consecutive hits ("一处一直挨干")!
        for t in range(L):
            if bool(lv_ev[t]):
                # Fast countdown into this life drop (cliff fall or beat-to-death!)
                for u in range(max(0, t - 24), t + 1):
                    val = math.exp(-(t - u) / 8.0)
                    if val > float(y_ttg[a0 + u]):
                        y_ttg[a0 + u] = val
                        w_ep[a0 + u] = max(float(w_ep[a0 + u]), 2.2)
            elif bool(hp_ev[t]):
                n_hit_win = int(hp_ev[max(0, t - 12) : min(L, t + 12)].sum())
                peak_v = 0.68 if n_hit_win >= 2 else 0.28
                for u in range(max(0, t - 8), t + 1):
                    val = peak_v * math.exp(-(t - u) / 5.0)
                    if val > float(y_ttg[a0 + u]):
                        y_ttg[a0 + u] = val
                        w_ep[a0 + u] = max(float(w_ep[a0 + u]), 1.6 if n_hit_win >= 2 else 1.2)

        # 3) Pure Eye-v3 visual-sentence self-revisit + Empty-Room Zero-Work ("无用功", NEVER misclassifying combat!) & Breakout
        sim = torch.matmul(exa, exa.t())
        last_fut_t = -999
        last_fut_m = -1
        for t in range(16, L):
            lo = max(0, t - 36); hi = t - 8
            cur_m = int(emv[t])
            d_fwd4 = float((exa[min(L - 1, t + 4)] - exa[t]).norm())
            d_fwd6 = float((exa[min(L - 1, t + 6)] - exa[t]).norm())
            d_fwd16 = float((exa[min(L - 1, t + 16)] - exa[t]).norm())
            g0 = float((exa[t] * egb[t]).sum())
            gh8 = float((exa[min(L - 1, t + 8)] * egb[t]).sum()) - g0
            gh16 = float((exa[min(L - 1, t + 16)] * egb[t]).sum()) - g0
            gh24 = float((exa[min(L - 1, t + 24)] * egb[t]).sum()) - g0
            g_help = max(gh8, gh16, gh24)
            # Protect ALL real combat exchanges (hitting OR getting hit OR Boss arena)!
            w_lo = max(0, t - 6); w_hi = min(L, t + 16)
            has_combat = bool(sc_ev[w_lo:w_hi].any() or hp_ev[w_lo:w_hi].any() or lv_ev[w_lo:w_hi].any()) or (int(ez[t]) == 4)
            if float(sim[t, lo:hi].max()) > 0.92 and float(sim[t, t - 8 : t].mean()) > 0.91:
                y_vis_loop[a0 + t] = 1.0
                rep_m = int((emv[max(0, t - 5) : t + 1] == cur_m).sum())
                is_zero_work_seg = (not has_combat) and (g_help <= 0.025) and (d_fwd16 < 0.38)
                if (not has_combat) and ((rep_m >= 3 and d_fwd4 < 0.34) or is_zero_work_seg):
                    is_futile[a0 + t] = 1.0
                    last_fut_t = t
                    last_fut_m = cur_m
            if is_futile[a0 + t] < 0.5 and last_fut_t >= 0 and (1 <= (t - last_fut_t) <= 18):
                if (cur_m != last_fut_m or int(esk[t]) == 0) and (d_fwd4 >= 0.30 or d_fwd6 >= 0.36 or g_help >= 0.07):
                    is_breakout[a0 + t] = 1.0

        # 4) READ-ONLY audit labels (strictly for blind diagnostics printouts, NEVER in training loss!)
        has_ep_ev5 = float(ev5_raw[a0:a1].abs().sum()) > 0.5
        hp_i = torch.zeros(L); lv_i = torch.zeros(L)
        if has_ep_ev5:
            ev = ev5_raw[a0:a1]
            hp_i = (ev[:, 2] > 0.05).float(); lv_i = (ev[:, 3] > 0.5).float()
        else:
            for t in range(L):
                r = float(er[t])
                if r <= -10.0: lv_i[t] = 1.0
                elif r <= -0.8: hp_i[t] = 1.0
        for t in range(L):
            n_hp = 0; has_lv = False
            for k in range(min(8, L - t)):
                if lv_i[t + k] > 0.5: has_lv = True
                elif hp_i[t + k] > 0.5: n_hp += 1
            dk_audit[a0 + t] = 3 if has_lv else (2 if n_hp >= 2 else (1 if n_hp == 1 else 0))
            r = float(er[t])
            if r <= -0.15 and r > -0.8:
                y_waste_audit[a0 + t] = 1.0

    meta = SpanRagMeta(
        ep_start, torch.cat(l1_tok_l, dim=0), l1_ep_base, l1_ep_cnt,
        torch.cat(l2_tok_l, dim=0), l2_ep_base, l2_ep_cnt,
        torch.tensor(l1_zw_l, dtype=torch.float32), torch.tensor(l2_zw_l, dtype=torch.float32),
    )
    return tok_all, meta, y_ttg, w_ep, y_vis_loop, is_futile, is_breakout, xa, dk_audit, y_waste_audit


def load_cf_replay_pack(cf_paths: list[Path], brain: PureHCOM1ClusterBrain, device):
    """Load Same-S0 Save-State Counterfactual Replay Packs with WITHIN-S0 RELATIVE Goal-Match Ranking (scale-invariant!)
    so Upper Bound (`will_advance`, highest goal-aligned breakthroughs) and Lower Bound (`will_block`, deadlocks, zero-work,
    and off-goal drift) stay cleanly balanced inside EVERY S0 group for Goal x Action (G, mv, sk) Margin Squeeze!"""
    all_rel, all_zs, all_zd, all_qin, all_a16, all_mv, all_sk = [], [], [], [], [], [], []
    all_tok, all_meta, step_offs, all_xa, all_wb, all_wa, all_wa_long, all_pre, all_yt, all_we = [], [], [], [], [], [], [], [], [], []
    g_tensors = []
    base_off = 0
    for pi, cf_path in enumerate(cf_paths):
        cfd = load_hrld30([cf_path])
        raw_bytes = cf_path.read_bytes()
        tok_cf, meta_cf, y_ttg_cf, w_ep_cf, _, _, _, xa_cf, _, _ = build_causal_kv_tensors(cfd, brain, device)
        N = cfd["mv"].size(0)
        with torch.no_grad():
            brain.eval()
            gb_cf_l = []
            for st in range(0, N, 512):
                gb_cf_l.append(brain.goal_step_op(xa_cf[st : min(st + 512, N)].to(device)).cpu())
            gb_cf = torch.cat(gb_cf_l, dim=0)
        ep_l = cfd["ep"].tolist(); st_l = cfd["step"].tolist()
        done_l = cfd["done"].tolist(); rew_l = cfd["rew"].tolist(); zone_l = cfd["zone"].tolist()
        spans, s0 = [], 0
        for i in range(1, N):
            if ep_l[i] != ep_l[i - 1] or st_l[i] <= st_l[i - 1]:
                spans.append((s0, i)); s0 = i
        spans.append((s0, N))

        will_block = torch.zeros(N, dtype=torch.float32)
        will_advance = torch.zeros(N, dtype=torch.float32)
        is_long_adv = torch.zeros(N, dtype=torch.float32)
        is_pre = torch.ones(N, dtype=torch.float32)
        gid_valid_idx = {}

        # First pass: collect within-S0 relative Goal-Match distribution per group!
        gid_cand_gh = {}
        span_info = []
        for a0, a1 in spans:
            L = a1 - a0
            if L < 20: continue
            gid = int(ep_l[a0]) >> 8
            fork_step = int(round(struct.unpack_from("<f", raw_bytes, 12 + a0 * 3568 + 3556)[0]))
            exa = xa_cf[a0:a1]; egb = gb_cf[a0:a1]
            d_step = (exa[1:] - exa[:-1]).norm(dim=-1).tolist()
            is_dl = [0.0] * L
            run = 0
            for t in range(L - 1):
                if d_step[t] <= 0.24:
                    run += 1
                    if run >= 3: is_dl[t] = 1.0
                else:
                    run = 0
            gh_list = []
            for t in range(fork_step, max(fork_step, L - 16)):
                g0 = float((exa[t] * egb[t]).sum())
                gh = max(
                    float((exa[min(L - 1, t + 8)] * egb[t]).sum()) - g0,
                    float((exa[min(L - 1, t + 16)] * egb[t]).sum()) - g0,
                    float((exa[min(L - 1, t + 28)] * egb[t]).sum()) - g0,
                )
                gh_list.append(gh)
                gid_cand_gh.setdefault(gid, []).append(gh)
            span_info.append((a0, a1, L, gid, fork_step, is_dl, gh_list))

        # Per-group median Goal-Match baseline (100% scale-invariant!)
        gid_med = {}
        for g, vals in gid_cand_gh.items():
            sv = sorted(vals)
            gid_med[g] = sv[len(sv) // 2] if sv else 0.0

        for a0, a1, L, gid, fork_step, is_dl, gh_list in span_info:
            exa = xa_cf[a0:a1]
            g_med = gid_med.get(gid, 0.0)
            for idx_t, t in enumerate(range(fork_step, max(fork_step, L - 16))):
                is_pre[a0 + t] = 0.0 if is_dl[t] > 0.5 else 1.0
                fut_win = sum(is_dl[t + 1 : min(L, t + 17)])
                d_net8 = float((exa[min(L - 1, t + 8)] - exa[t]).norm())
                d_net16 = float((exa[min(L - 1, t + 16)] - exa[t]).norm())
                d_net28 = float((exa[min(L - 1, t + 28)] - exa[t]).norm())
                g_help = gh_list[idx_t]
                has_cb = any(rew_l[a0 + u] > 0.5 for u in range(t, min(L, t + 16))) or (zone_l[a0 + t] == 4)
                die_soon = any(done_l[a0 + u] > 0.5 and rew_l[a0 + u] < -1.0 for u in range(t, min(L, t + 14)))
                is_drift_away = (not has_cb) and (g_help < g_med - 0.05) and (d_net16 >= 0.35)
                is_empty_zw = (not has_cb) and (t + 28 < L and d_net28 < 0.35 and g_help <= g_med)
                if fut_win >= 6.0 or (is_dl[t] > 0.5 and d_net8 < 0.30) or die_soon or is_drift_away or is_empty_zw or (t + 28 < L and d_net28 < 0.32 and d_net16 < 0.38):
                    will_block[a0 + t] = 1.0
                    gid_valid_idx.setdefault(gid, []).append(base_off + a0 + t)
                elif (fut_win <= 2.0 and d_net28 >= 0.85 and d_net16 >= 0.35 and g_help >= g_med - 0.01):
                    will_advance[a0 + t] = 1.0
                    if g_help >= g_med + 0.025:
                        is_long_adv[a0 + t] = 1.0
                    gid_valid_idx.setdefault(gid, []).append(base_off + a0 + t)
                elif (fut_win <= 1.0 and d_net16 >= 0.75 and d_net8 >= 0.42 and g_help >= g_med):
                    will_advance[a0 + t] = 1.0
                    gid_valid_idx.setdefault(gid, []).append(base_off + a0 + t)

        all_rel.append(cfd["rel"]); all_zs.append(cfd["zs"]); all_zd.append(cfd["zd"])
        all_qin.append(cfd["qin"]); all_a16.append(cfd["a16"]); all_mv.append(cfd["mv"]); all_sk.append(cfd["sk"])
        all_tok.append(tok_cf); all_meta.append(meta_cf); step_offs.append(base_off); all_xa.append(xa_cf)
        all_wb.append(will_block); all_wa.append(will_advance); all_wa_long.append(is_long_adv); all_pre.append(is_pre)
        all_yt.append(y_ttg_cf); all_we.append(w_ep_cf)
        for g, v in sorted(gid_valid_idx.items()):
            if len(v) >= 32:
                g_tensors.append(torch.tensor(v, dtype=torch.long, device=device))
        base_off += N

    tot_wb = int(sum(x.sum().item() for x in all_wb))
    tot_wa = int(sum(x.sum().item() for x in all_wa))
    tot_wl = int(sum(x.sum().item() for x in all_wa_long))
    merged_meta = SpanRagMeta.concat(all_meta, step_offs).to(device)
    print(f"[CF-CAUSAL-PACK HBRN0011] Loaded {len(cf_paths)} packs: N={base_off} groups={len(g_tensors)} will_block={tot_wb} will_advance={tot_wa} (top_goal={tot_wl}) | L1_spans={merged_meta.l1_tok.size(0)-1} L2_chapters={merged_meta.l2_tok.size(0)-1}", flush=True)
    return {
        "rel": torch.cat(all_rel).to(device), "zs": torch.cat(all_zs).to(device), "zd": torch.cat(all_zd).to(device),
        "qin": torch.cat(all_qin).to(device), "a16": torch.cat(all_a16).to(device),
        "mv": torch.cat(all_mv).to(device), "sk": torch.cat(all_sk).to(device),
        "tok": torch.cat(all_tok).to(device), "eps": merged_meta, "xa": torch.cat(all_xa).to(device),
        "wb": torch.cat(all_wb).to(device), "wa": torch.cat(all_wa).to(device), "wa_long": torch.cat(all_wa_long).to(device),
        "pre": torch.cat(all_pre).to(device), "yt": torch.cat(all_yt).to(device), "we": torch.cat(all_we).to(device),
        "groups": g_tensors,
    }


def compute_cf_causal_loss(brain: PureHCOM1ClusterBrain, cf_pack: dict, temp: float, device, policy_weight: float = 0.25):
    """Within-S0 Causal Precondition Contrast ("去成分找不同"):
      1. Trains `ctx_eff_out(feat_out)` on prospective `will_block` (2x weight on PRE-deadlock frames!) vs `will_advance`
      2. Mines Same-Anchor Same-Action pairs (`cos(xa_i, xa_j) > 0.85 & mv_i == mv_j`) strictly INSIDE the same S0 group!
      3. Balanced Within-S0 Causal Policy Shaping: suppresses doomed `will_block` actions (0.50) AND strongly reinforces
         sibling `will_advance` breakthroughs (0.55, 1.5x on sustained 28-clause floor climbs / screen transitions!)."""
    groups = cf_pack["groups"]
    if not groups:
        z = torch.tensor(0.0, device=device)
        return z, z
    g_idx = groups[int(torch.randint(0, len(groups), (1,)).item())]
    B = min(192, g_idx.size(0))
    sel = g_idx[torch.randperm(g_idx.size(0), device=device)[:B]]
    kv_r, kv_a, kv_l = gather_kv_batch(cf_pack["tok"], cf_pack["eps"], sel)
    o = brain.step_clause(
        cf_pack["rel"][sel], cf_pack["zs"][sel], cf_pack["zd"][sel], cf_pack["a16"][sel],
        torch.zeros((B, SEM_DIM), device=device), cf_pack["qin"][sel],
        ltm32=torch.zeros((B, 32), device=device), kv_raw=kv_r, kv_age=kv_a, kv_lvl=kv_l,
    )
    eff9 = brain.ctx_eff_out(F.relu(brain.ctx_eff_fc1(o["feat_out"])))
    mv_s = cf_pack["mv"][sel]; sk_s = cf_pack["sk"][sel]
    wb_s = cf_pack["wb"][sel]; wa_s = cf_pack["wa"][sel]; wal_s = cf_pack["wa_long"][sel]; pre_s = cf_pack["pre"][sel]
    eff_a = eff9.gather(1, mv_s.unsqueeze(1)).squeeze(1)

    pre_w = torch.where(pre_s > 0.5, 2.0, 1.0)
    l_eff = (F.binary_cross_entropy_with_logits(eff_a, wb_s, reduction="none") * pre_w).mean()

    ib = torch.nonzero((wb_s > 0.5) & (pre_s > 0.5), as_tuple=False).squeeze(-1)
    ia = torch.nonzero(wa_s > 0.5, as_tuple=False).squeeze(-1)
    l_con = torch.tensor(0.0, device=device)
    if ib.numel() >= 2 and ia.numel() >= 2:
        sim = torch.matmul(cf_pack["xa"][sel[ib]], cf_pack["xa"][sel[ia]].t())
        pm = (sim > 0.85) & (mv_s[ib].unsqueeze(1) == mv_s[ia].unsqueeze(0))
        if pm.any():
            diff = eff_a[ib].unsqueeze(1) - eff_a[ia].unsqueeze(0)
            l_con = F.softplus(1.5 - diff)[pm].mean()

    l_pol = torch.tensor(0.0, device=device)
    if policy_weight > 0.0:
        bm = wb_s > 0.5
        am = wa_s > 0.5
        if bm.sum() >= 4:
            pm_b = F.softmax(o["mv9"][bm] / temp, dim=-1)
            ps_b = F.softmax(o["sk7"][bm] / temp, dim=-1)
            l_pol = l_pol + 0.50 * pm_b.gather(1, mv_s[bm].unsqueeze(1)).mean()
            # Suppress ONLY empty-air jumping (`sk >= 3`: jump-kick/spin/knee/upper), NEVER punches (`sk=1,2`)!
            sk_jmp = sk_s[bm] >= 3
            if sk_jmp.sum() >= 2:
                l_pol = l_pol + 0.25 * ps_b[sk_jmp].gather(1, sk_s[bm][sk_jmp].unsqueeze(1)).mean()
        if am.sum() >= 4:
            w_adv = torch.where(wal_s[am] > 0.5, 1.6, 1.0)
            ce_mv = F.cross_entropy(o["mv9"][am], mv_s[am], reduction="none")
            ce_sk = F.cross_entropy(o["sk7"][am], sk_s[am], reduction="none")
            l_pol = l_pol + 0.55 * (w_adv * (ce_mv + 0.55 * ce_sk)).mean()
            # Same-S0 Goal x Action Margin Squeeze (夹逼): at the SAME anchor & Goal G, pull goal-matching (mv*, sk*)
            # ABOVE zero-work / off-goal (mv_bad, sk_bad) by margin 1.8!
            if bm.sum() >= 2:
                ia_sq = torch.nonzero(am, as_tuple=False).squeeze(-1)
                ib_sq = torch.nonzero(bm, as_tuple=False).squeeze(-1)
                sim_sq = torch.matmul(cf_pack["xa"][sel[ia_sq]], cf_pack["xa"][sel[ib_sq]].t())
                diff_act = (mv_s[ia_sq].unsqueeze(1) != mv_s[ib_sq].unsqueeze(0)) | (sk_s[ia_sq].unsqueeze(1) != sk_s[ib_sq].unsqueeze(0))
                sq_m = (sim_sq > 0.85) & diff_act
                if sq_m.any():
                    sc_a = (o["mv9"][ia_sq].gather(1, mv_s[ia_sq].unsqueeze(1)).squeeze(1) + 0.65 * o["sk7"][ia_sq].gather(1, sk_s[ia_sq].unsqueeze(1)).squeeze(1)) / temp
                    sc_b = (o["mv9"][ib_sq].gather(1, mv_s[ib_sq].unsqueeze(1)).squeeze(1) + 0.65 * o["sk7"][ib_sq].gather(1, sk_s[ib_sq].unsqueeze(1)).squeeze(1)) / temp
                    l_pol = l_pol + 0.45 * F.softplus(1.8 - (sc_a.unsqueeze(1) - sc_b.unsqueeze(0)))[sq_m].mean()
            # Slow-to-Fast O(1) Nested Compilation: compile solved breakthrough decisions from 512-KV into O(1) K=16 sparse clusters!
            am_idx = torch.nonzero(am, as_tuple=False).squeeze(-1)
            if am_idx.numel() > 64:
                am_idx = am_idx[:64]
            sel_a = sel[am_idx]
            Ba = sel_a.size(0)
            o_fast = brain.step_clause(
                cf_pack["rel"][sel_a], cf_pack["zs"][sel_a], cf_pack["zd"][sel_a], cf_pack["a16"][sel_a],
                torch.zeros((Ba, SEM_DIM), device=device), cf_pack["qin"][sel_a],
                ltm32=torch.zeros((Ba, 32), device=device), kv_raw=None, kv_age=None,
            )
            p_slow_m = F.softmax(o["mv9"][am_idx].detach() / temp, dim=-1)
            p_slow_s = F.softmax(o["sk7"][am_idx].detach() / temp, dim=-1)
            l_s2f_kl = (p_slow_m * (torch.log(p_slow_m + 1e-8) - F.log_softmax(o_fast["mv9"] / temp, dim=-1))).sum(-1).mean() + (
                0.5 * (p_slow_s * (torch.log(p_slow_s + 1e-8) - F.log_softmax(o_fast["sk7"] / temp, dim=-1))).sum(-1).mean()
            )
            l_s2f_ce = F.cross_entropy(o_fast["mv9"], mv_s[am_idx]) + 0.55 * F.cross_entropy(o_fast["sk7"], sk_s[am_idx])
            l_pol = l_pol + 0.25 * l_s2f_kl + 0.25 * l_s2f_ce + 0.12 * router_self_org_loss(o_fast["cluster_w"], o_fast["k_norm"], o_fast["cluster_scores"])
        yt_s = cf_pack["yt"][sel]
        if (yt_s > 0.05).any():
            vt = yt_s * 1.15 - 0.15
            l_pol = l_pol + 0.5 * (cf_pack["we"][sel] * (1.0 + 4.0 * yt_s) * (o["vloss"] - vt).square()).mean()

    return l_eff + 0.8 * l_con, policy_weight * l_pol


def mine_slow_goal_clean(pos_paths: list[Path], neg_paths: list[Path], max_per_ep: int = 120, seed: int = 42):
    """ZERO-FAKE-FLOOR GoalOp Miner:
      - Positive forward chains (A, B, C) ONLY from clean human Stage-1 visual chain (`pos_paths`)
        AND self-play episodes that genuinely achieved terminal Stage-2 Clear (`done[-1]==1 & rew[-1]>=50`)!
      - Negative dead-end distractors D ONLY from pure Eye-v3 visual-revisit loops in `neg_paths`
        (naturally places 1F yellow-brick dead-end into D instead of fake +14 floor!)."""
    rng = torch.Generator().manual_seed(seed)
    neg_tr = load_hrld30(neg_paths) if neg_paths else None
    pos_tr = load_hrld30(pos_paths) if pos_paths else None
    if pos_tr is None and neg_tr is None:
        return None

    # 1) Build pure Eye-v3 visual-revisit dead-end pool D by zone from self-play `neg_paths` (ZERO 16x12, ZERO rew!)
    dead_by_zone = {z: [] for z in range(5)}
    sv_neg = None
    clear_spans_neg = []
    if neg_tr is not None:
        Nn = neg_tr["mv"].size(0)
        sv_neg = smooth_unit(neg_tr["rel"][:, :4, :].reshape(Nn, 4 * D))
        ep_n, st_n, z_n, d_n, r_n = neg_tr["ep"], neg_tr["step"], neg_tr["zone"], neg_tr["done"], neg_tr["rew"]
        spans_n, s0 = [], 0
        for i in range(1, Nn):
            if int(ep_n[i]) != int(ep_n[i - 1]) or int(st_n[i]) <= int(st_n[i - 1]):
                spans_n.append((s0, i)); s0 = i
        spans_n.append((s0, Nn))
        for a0, a1 in spans_n:
            L = a1 - a0
            if L < 24: continue
            if float(d_n[a1 - 1]) > 0.5 and float(r_n[a1 - 1]) >= 50.0:
                clear_spans_neg.append((a0, a1))
            esv = sv_neg[a0:a1]
            sim = torch.matmul(esv, esv.t())
            for t in range(16, L, 2):
                lo = max(0, t - 36); hi = t - 8
                if float(sim[t, lo:hi].max()) > 0.90 and float(sim[t, t - 8 : t].mean()) > 0.89:
                    dead_by_zone[int(z_n[a0 + t])].append(a0 + t)
        # Fallback if a zone had few loops: add late non-clear frames from same zone
        for a0, a1 in spans_n:
            L = a1 - a0
            if L >= 24 and not (float(d_n[a1 - 1]) > 0.5 and float(r_n[a1 - 1]) >= 50.0):
                z0 = int(z_n[a0])
                if len(dead_by_zone[z0]) < 32:
                    for t in range(L // 2, L, 4):
                        dead_by_zone[z0].append(a0 + t)
    dead_t = {z: torch.tensor(v, dtype=torch.long) for z, v in dead_by_zone.items() if len(v) >= 8}
    if not dead_t or sv_neg is None:
        return None

    # 2) Mine genuine forward (A, B, C) chains from clean human visual trajectories + terminal Stage-2 clears!
    sv_a_l, sv_b_l, sv_c_l, sv_d_l, kind_l, zone_l, ep_l = [], [], [], [], [], [], []
    ep_counter = 0

    def mine_from_spans(sv_src, z_src, spans_src, kind_val):
        nonlocal ep_counter
        for a0, a1 in spans_src:
            L = a1 - a0
            if L < 18: continue
            ep_counter += 1
            esv = sv_src[a0:a1]; ez = z_src[a0:a1]
            added = 0
            for t_c in range(16, L, 4):
                for dt in (12, 20, 30, 42):
                    t_a = t_c - dt
                    if t_a < 0: continue
                    t_b = t_a + (dt // 2)
                    if float((esv[t_a] * esv[t_b]).sum()) > 0.95 or float((esv[t_a] * esv[t_c]).sum()) > 0.93:
                        continue
                    za = int(ez[t_a])
                    cand = dead_t.get(za, dead_t[next(iter(dead_t))])
                    perm = cand[torch.randint(0, len(cand), (min(64, len(cand)),), generator=rng)]
                    vc = sv_neg[perm]
                    c_ad = (vc * esv[t_a].unsqueeze(0)).sum(-1)
                    c_bd = (vc * esv[t_b].unsqueeze(0)).sum(-1)
                    c_cd = (vc * esv[t_c].unsqueeze(0)).sum(-1)
                    valid = (c_bd < 0.80) & (c_cd < 0.80)
                    if not valid.any(): continue
                    best_j = int(torch.where(valid, c_ad - 0.35 * c_bd, torch.full_like(c_ad, -9.0)).argmax())
                    sv_a_l.append(esv[t_a]); sv_b_l.append(esv[t_b]); sv_c_l.append(esv[t_c]); sv_d_l.append(vc[best_j])
                    kind_l.append(kind_val); zone_l.append(za); ep_l.append(ep_counter)
                    added += 1
                    if added >= max_per_ep: break
                if added >= max_per_ep: break

    if pos_tr is not None:
        Np = pos_tr["mv"].size(0)
        sv_pos = smooth_unit(pos_tr["rel"][:, :4, :].reshape(Np, 4 * D))
        ep_p, st_p, z_p = pos_tr["ep"], pos_tr["step"], pos_tr["zone"]
        spans_p, s0 = [], 0
        for i in range(1, Np):
            if int(ep_p[i]) != int(ep_p[i - 1]) or int(st_p[i]) <= int(st_p[i - 1]):
                spans_p.append((s0, i)); s0 = i
        spans_p.append((s0, Np))
        mine_from_spans(sv_pos, z_p, spans_p, kind_val=1)
    if clear_spans_neg:
        mine_from_spans(sv_neg, neg_tr["zone"], clear_spans_neg, kind_val=1)

    if not sv_a_l:
        return None
    return {
        "sv_a": torch.stack(sv_a_l), "sv_b": torch.stack(sv_b_l),
        "sv_c": torch.stack(sv_c_l), "sv_d": torch.stack(sv_d_l),
        "kind": torch.tensor(kind_l, dtype=torch.long),
        "zone": torch.tensor(zone_l, dtype=torch.long),
        "ep_idx": torch.tensor(ep_l, dtype=torch.long),
        "n_floor": len(sv_a_l), "n_prog": 0, "n_spans": ep_counter,
    }


@torch.no_grad()
def compute_local_causal_adv(data: dict, xa: torch.Tensor, p_ttg: torch.Tensor, y_vis_loop: torch.Tensor, is_futile: torch.Tensor, is_breakout: torch.Tensor, brain: PureHCOM1ClusterBrain, device):
    """100% LOCAL CAUSAL CREDIT ASSIGNMENT — ZERO gamma=0.96 smearing! ZERO rz-mean cross-contamination! ZERO 16x12 fake rewards!
      1. Local Mortality Spike (learned purely from terminal Game Over TTG!): punishes ONLY the exact step that spiked danger,
         rewards ONLY the exact step that escaped danger; terminal Game Over credits ONLY the final 12 clauses!
      2. Local Pure-Visual Loop Credit (Eye v3 only): punishes staying trapped in visual dead-end, rewards breaking out!
      3. Local Clean GoalOp Forward Progress (trained ONLY on real Stage-1 chain + clears vs dead-ends): rewards non-suicidal progress!
      4. Terminal Stage-2 Clear Credit: rewards the closing winning sequence!
      Neutral sentences stay EXACTLY 0.0 -> ZERO gradient smear onto innocent sentences!"""
    N = data["mv"].size(0)
    done = data["done"]; rew = data["rew"]; ep = data["ep"]; step = data["step"]
    ev5_raw = data.get("ev5", torch.zeros(N, 5))
    # Compute clean GoalOp 1-step forward target `g_b = goal_step_op(xa)`
    brain.eval()
    gb_l = []
    for st in range(0, N, 512):
        gb_l.append(brain.goal_step_op(xa[st : min(st + 512, N)].to(device)).cpu())
    gb = torch.cat(gb_l, dim=0)  # [N, 64] unit

    spans, s0 = [], 0
    for i in range(1, N):
        if int(ep[i]) != int(ep[i - 1]) or int(step[i]) <= int(step[i - 1]):
            spans.append((s0, i)); s0 = i
    spans.append((s0, N))

    adv = torch.zeros(N, dtype=torch.float32)
    n_go = n_s2 = n_pos = n_neg = n_hit = n_dmg = n_lvd = 0
    for a0, a1 in spans:
        L = a1 - a0
        if L < 4: continue
        pt = p_ttg[a0:a1]; vl = y_vis_loop[a0:a1]; exa = xa[a0:a1]; egb = gb[a0:a1]
        eev = ev5_raw[a0:a1]
        sc_ev = (eev[:, 0] > 0.5) | (rew[a0:a1] > 0.5)
        hp_ev = eev[:, 2] > 0.05
        lv_ev = eev[:, 3] > 0.5
        is_s2 = (float(done[a1 - 1]) > 0.5) and (float(rew[a1 - 1]) >= 50.0)
        is_go = (float(done[a1 - 1]) > 0.5) and (float(rew[a1 - 1]) < 50.0)
        if is_s2: n_s2 += 1
        if is_go: n_go += 1
        sp_w = (1.0 + 3.0 / (L / 30.0 + 0.5)) if is_go else 1.0

        # Precompute exact local causal credit for EVERY life drop (X3->X2, X2->X1, X0->GO) & sandwiched multi-hits!
        lv_pen = [0.0] * L
        for u in range(L):
            if bool(lv_ev[u]):
                n_lvd += 1
                for k in range(max(0, u - 10), u + 1):
                    lv_pen[k] = min(lv_pen[k], -2.0 * math.exp(-(u - k) / 4.5))

        for t in range(L):
            a_val = lv_pen[t]
            # (1) Native combat outcome (clean hits rewarded, getting whipped/sandwiched immediately punished!)
            if bool(hp_ev[t]):
                n_dmg += 1
                n_hwin = int(hp_ev[max(0, t - 12) : min(L, t + 4)].sum())
                a_val -= (1.50 if n_hwin >= 2 else 0.85)
            elif bool(sc_ev[t]) and not bool(lv_ev[t]):
                n_hit += 1
                a_val += 0.90
            # (1b) Local mortality causal delta (only 1..5 steps ahead!)
            if t + 1 < L:
                hi = min(L, t + 6)
                d_ttg = float(pt[t + 1 : hi].max()) - float(pt[t])
                if d_ttg > 0.04:
                    a_val -= 3.5 * d_ttg
                elif d_ttg < -0.04:
                    a_val += 2.0 * (-d_ttg)
            # Fast terminal Game Over causal credit strictly on last 12 clauses (ZERO smearing 40 steps back!)
            if is_go:
                dt = (L - 1) - t
                if dt < 12:
                    a_val -= 2.0 * math.exp(-dt / 4.5) * sp_w
            # (2) Empty-room Zero-Work Self-Penalty & Breakout (NEVER fires during active combat!)
            if is_futile[a0 + t] > 0.5:
                a_val -= 1.15
            elif is_breakout[a0 + t] > 0.5:
                a_val += 1.25
            elif vl[t] > 0.5 and t + 4 < L:
                w_lo = max(0, t - 4); w_hi = min(L, t + 8)
                cb_now = bool(sc_ev[w_lo:w_hi].any() or hp_ev[w_lo:w_hi].any() or lv_ev[w_lo:w_hi].any()) or (int(data["zone"][a0 + t]) == 4)
                if not cb_now:
                    if vl[t + 4] > 0.5:
                        a_val -= 0.55
                    else:
                        a_val += 0.75
            # (3) Multi-Horizon Goal-Match Helpfulness ("匹配大则奖，空房几乎不匹配则整段判无用功惩罚!")
            if t + 8 < L:
                g0_l = float((exa[t] * egb[t]).sum())
                dg8 = float((exa[min(L - 1, t + 8)] * egb[t]).sum()) - g0_l
                dg16 = float((exa[min(L - 1, t + 16)] * egb[t]).sum()) - g0_l
                dg24 = float((exa[min(L - 1, t + 24)] * egb[t]).sum()) - g0_l
                g_help = max(dg8, dg16, dg24)
                d_ttg_loc = float(pt[t + 1 : min(L, t + 8)].max()) - float(pt[t])
                w_lo = max(0, t - 6); w_hi = min(L, t + 16)
                has_cb_l = bool(sc_ev[w_lo:w_hi].any() or hp_ev[w_lo:w_hi].any() or lv_ev[w_lo:w_hi].any()) or (int(data["zone"][a0 + t]) == 4)
                if g_help > 0.06 and d_ttg_loc <= 0.04 and vl[min(L - 1, t + 8)] < 0.5:
                    a_val += 2.6 * (g_help - 0.03)
                elif (not has_cb_l) and g_help < -0.06:
                    a_val -= 1.4 * (-g_help - 0.04)
                elif (not has_cb_l) and g_help <= 0.025 and vl[t] > 0.5:
                    a_val -= 0.75
            # (4) True terminal Stage-2 Clear!
            if is_s2:
                dt = (L - 1) - t
                if dt < 40:
                    a_val += 2.5 * math.exp(-dt / 25.0)
            a_val = max(-3.0, min(3.0, a_val))
            adv[a0 + t] = a_val
            if a_val > 0.05: n_pos += 1
            elif a_val < -0.05: n_neg += 1
    print(f"  [LOCAL-CAUSAL ADV (Native Combat+LifeDrop+GoalMatch)] GameOver={n_go} LifeDrops={n_lvd} Hits={n_hit} Dmg={n_dmg} S2={n_s2} | pos={n_pos} ({n_pos/max(1,N)*100:.1f}%) neg={n_neg} ({n_neg/max(1,N)*100:.1f}%) | mean={adv.mean():+.3f} std={adv.std():.3f}", flush=True)
    return adv


def auc_score_fast(y_true: torch.Tensor, y_score: torch.Tensor) -> float:
    pos = y_score[y_true > 0.5]; neg = y_score[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    p = pos[torch.linspace(0, len(pos) - 1, min(1500, len(pos))).long()]
    n = neg[torch.linspace(0, len(neg) - 1, min(1500, len(neg))).long()]
    return float((p.unsqueeze(1) > n.unsqueeze(0)).float().mean() + 0.5 * (p.unsqueeze(1) == n.unsqueeze(0)).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["warmup", "goal_warmup", "kv_warmup", "ppo"], required=True)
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
    ap.add_argument("--cliff-traj", default="", help="Optional pure-pixel 2F cliff fast-GameOver vs safe counterfactual HRLD3004 bin")
    ap.add_argument("--ladder-traj", default="", help="Optional pure-visual locked-ladder action-futility vs breakout counterfactual HRLD3004 bin")
    ap.add_argument("--cf-traj", nargs="*", default=[], help="Optional Same-S0 Save-State Counterfactual Replay HRLD3004 bins for Within-S0 Causal Precondition Contrast")
    ap.add_argument("--goal-traj", nargs="*", default=[], help="Long-memory HRLD3003/4 trajectories for Stage-1 Slow-Thinking GoalOp (A,B,C,D) mining")
    ap.add_argument("--goal-blind-traj", nargs="*", default=[], help="Strictly held-out blind HRLD3003/4 trajectories for read-only audit (NEVER trained on!)")
    ap.add_argument("--goal-epochs", type=int, default=10, help="Stage-1 Slow-Thinking GoalOp epochs per round")
    ap.add_argument("--goal-lr", type=float, default=2.0e-3, help="Stage-1 Slow-Thinking GoalOp LR")
    ap.add_argument("--unattenuate-goal-slots", action="store_true", help="Set act_layer.decays[14:17]=1.0 so GoalOp + KV Cache slots are unattenuated!")
    ap.add_argument("--soft-rescale-focus", type=float, default=0.0, help="If >0 and |cluster_slot_focus|_max > val, rescale smoothly to [-val, val] on load")
    ap.add_argument("--ref-uses-a16", action="store_true", help="Pass real prev_a16 to ref_brain (use when ref_pt is CL37+ trained with HRLD3002)")
    ap.add_argument("--align-eye-v2", action="store_true", help="Align brain & GramNestedV onto Eye v2 disentangled s_env[0..3] tokens")
    ap.add_argument("--k-clusters", type=int, default=16, help="Number of O(1) sparse ReLU^2 nested operator clusters (default=16)")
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

    brain = PureHCOM1ClusterBrain(k_clusters=args.k_clusters).to(device)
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

            pos_m = adv_g > 0.35
            pos_idx = torch.where(pos_m)[0]
            opt_br = torch.optim.AdamW(br_params, lr=2.5e-3, weight_decay=1e-4)

            for ep in range(1, 17):
                brain.train()
                perm = torch.randperm(cs_n, device=device)
                ce_s = kl_s = 0.0; nb = 0
                for st in range(0, cs_n, 128):
                    ci = perm[st : st + 128]
                    if len(ci) < 16: continue
                    co = brain.step_clause(cr[ci], czs[ci], czd[ci], ca16[ci], ctxt[ci], cq[ci])
                    l_ce = (F.cross_entropy(co["mv9"], cmv[ci]) + F.cross_entropy(co["sk7"], csk[ci]))
                    loss = l_ce

                    if pos_idx.numel() >= 32:
                        pi = pos_idx[torch.randint(0, pos_idx.numel(), (64,), device=device)]
                        po = brain.step_clause(rel_g[pi], zs_g[pi], zd_g[pi], a16_g[pi], z_txt[pi], qin_g[pi], ltm32=ltm32_g[pi])
                        loss = loss + 0.45 * (F.cross_entropy(po["mv9"], mv_g[pi]) + F.cross_entropy(po["sk7"], sk_g[pi]))

                    # Clean UNBIASED uniform KL anchor across ALL states (ZERO zone-specific hacks!)
                    ri = torch.randint(0, N, (96,), device=device)
                    bo = brain.step_clause(rel_g[ri], zs_g[ri], zd_g[ri], a16_g[ri], z_txt[ri], qin_g[ri], ltm32=ltm32_g[ri])
                    blm = F.log_softmax(bo["mv9"] / args.temp, -1); bls = F.log_softmax(bo["sk7"] / args.temp, -1)
                    kl_u = (ref_pm_all[ri] * (torch.log(ref_pm_all[ri] + 1e-8) - blm)).sum(-1).mean() + (
                        ref_ps_all[ri] * (torch.log(ref_ps_all[ri] + 1e-8) - bls)
                    ).sum(-1).mean()
                    loss = loss + 1.5 * kl_u
                    kl_s += float(kl_u.detach())

                    opt_br.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(br_params, 1.5)
                    opt_br.step()
                    ce_s += float(l_ce.detach()); nb += 1
                if ep == 1 or ep % 4 == 0 or ep == 16:
                    gg = (brain.goal_slot_gate / (1.0 + brain.goal_slot_gate.abs())).detach().tolist()
                    print(f"  [STAGE-1.5 Ep {ep:2d}/16] cs_ce={ce_s/max(1,nb):.4f} (base={base_cs_ce:.4f}) unif_kl={kl_s/max(1,nb):.5f} goal_g=({gg[0]:+.3f},{gg[1]:+.3f})", flush=True)

    elif args.mode == "kv_warmup":
        # HBRN0009 Stage-K Warmup (100% ZERO-HANDCODED-EVENT!):
        #   Step 1: Re-align GoalOp strictly on clean human Stage-1 visual chain + clears vs self-play pure visual-loop dead-ends (ZERO fake +14 floors!)
        #   Step 2: Freeze trunk + GoalOp core; train ONLY the 60 KB 144D 4-Head ZERO-Softmax Relational KV Cache + head_vloss
        #           PURELY on terminal `Game Over` Time-to-Death (y_ttg) + pure Eye-v3 visual revisit (y_vis_loop)!
        with torch.no_grad():
            brain.act_layer.decays[:, 14:17].fill_(1.0)
        kv_paths = [Path(p) for p in (args.goal_traj if args.goal_traj else args.traj) if Path(p).exists()]
        if args.cs_traj and Path(args.cs_traj).exists() and kv_paths:
            blind_paths = [Path(p) for p in args.goal_blind_traj if Path(p).exists()] if args.goal_blind_traj else []
            ds_clean = mine_slow_goal_clean([Path(args.cs_traj)], kv_paths, max_per_ep=120, seed=args.seed)
            ds_blind = mine_slow_goal_abcd(blind_paths, max_per_ep=120, seed=args.seed + 99) if blind_paths else None
            if ds_clean is not None:
                print(f"[KV-WARMUP] Re-cleaning GoalOp core on ZERO-FAKE-FLOOR visual chain (N={len(ds_clean['kind'])})...", flush=True)
                train_slow_goal_stage1(brain, ds_clean, device, epochs=14, lr=2.0e-3, blind_ds=ds_blind)

        for p in brain.parameters():
            p.requires_grad_(False)
        # Unfreeze Slow Span-RAG (`ctx_`, `span_`, `head_vloss`) AND Fast O(1) Nested Operator Clusters (`router_`, `cluster_`, `cl_`)!
        kv_prefixes = ("ctx_", "span_", "head_vloss", "router_", "cluster_", "cl_")
        kv_params = [p for n, p in brain.named_parameters() if n.startswith(kv_prefixes)]
        for p in kv_params:
            p.requires_grad_(True)

        if args.cliff_traj and Path(args.cliff_traj).exists():
            kv_paths.append(Path(args.cliff_traj))
            print(f"[KV-WARMUP] Including pure-terminal 2F cliff fast-GameOver video lesson: {args.cliff_traj}", flush=True)
        if args.ladder_traj and Path(args.ladder_traj).exists():
            kv_paths.append(Path(args.ladder_traj))
            print(f"[KV-WARMUP] Including pure-visual locked-ladder futility/breakout video lesson: {args.ladder_traj}", flush=True)
        tr_kv = load_hrld30(kv_paths)
        N_kv = tr_kv["mv"].size(0)
        tok_tr, eps_tr, y_ttg_tr, w_ep_tr, y_vl_tr, is_fut_tr, is_brk_tr, xa_tr, dk_tr_aud, _ = build_causal_kv_tensors(tr_kv, brain, device)
        print(f"[KV-WARMUP HBRN0011 K={brain.k_clusters} SpanRAG L0={SPAN_L0_WIN} L1={eps_tr.l1_tok.size(0)-1} L2={eps_tr.l2_tok.size(0)-1}] Train N={N_kv} ttg_nz={int((y_ttg_tr > 0.05).sum())} vis_loop={int(y_vl_tr.sum())} futile={int(is_fut_tr.sum())} breakout={int(is_brk_tr.sum())}", flush=True)

        cf_pack_kw = None
        cf_paths_kw = [Path(p) for p in args.cf_traj if Path(p).exists()]
        if cf_paths_kw:
            cf_pack_kw = load_cf_replay_pack(cf_paths_kw, brain, device)

        cs_pack_kw = None
        if args.cs_traj and Path(args.cs_traj).exists():
            csd_k = load_hrld30([Path(args.cs_traj)])
            cs_tok_k, cs_eps_k, _, _, _, _, _, _, _, _ = build_causal_kv_tensors(csd_k, brain, device)
            cs_n_k = csd_k["mv"].size(0)
            cs_pack_kw = (
                csd_k["rel"].to(device), csd_k["zs"].to(device), csd_k["zd"].to(device),
                csd_k["qin"].to(device), csd_k["mv"].to(device), csd_k["sk"].to(device),
                csd_k["a16"].to(device), torch.zeros((cs_n_k, SEM_DIM), device=device),
                torch.zeros((cs_n_k, 32), device=device), cs_tok_k.to(device), cs_eps_k.to(device),
            )
            print(f"[KV-WARMUP] Attached 272D WIN={KV_MAX_M} KV + Slow-to-Fast O(1) compilation on Stage-1 white-glove/recovery chain: N={cs_n_k}", flush=True)

        # Frozen init reference for clean uniform KL anchor (supports K=4 -> K=16 smooth migration!)
        ref_k_kw = int(sd["cluster_keys"].shape[0]) if "cluster_keys" in sd else brain.k_clusters
        ref_b = PureHCOM1ClusterBrain(k_clusters=ref_k_kw).to(device)
        load_compat_sd(ref_b, sd)
        ref_b.eval().requires_grad_(False)

        r_tr = tr_kv["rel"].to(device); zs_tr = tr_kv["zs"].to(device); zd_tr = tr_kv["zd"].to(device)
        a_tr = tr_kv["a16"].to(device); q_tr = tr_kv["qin"].to(device)
        l_tr = torch.zeros((N_kv, 32), device=device)  # HBRN0010: ZERO hand-coded ltm32!
        mv_tr = tr_kv["mv"].to(device); sk_tr = tr_kv["sk"].to(device)
        yt_tr = y_ttg_tr.to(device); we_tr = w_ep_tr.to(device); yv_tr = y_vl_tr.to(device)
        fut_tr = is_fut_tr.to(device); brk_tr = is_brk_tr.to(device)
        zt_tr = torch.zeros((N_kv, SEM_DIM), device=device)
        tok_tr_g = tok_tr.to(device); eps_tr_g = eps_tr.to(device)

        with torch.no_grad():
            rpm_l, rps_l = [], []
            for st in range(0, N_kv, 128):
                sl = slice(st, min(st + 128, N_kv))
                bi_r = torch.arange(sl.start, sl.stop, device=device)
                kr_r, ka_r, kl_r = gather_kv_batch(tok_tr_g, eps_tr_g, bi_r)
                ro = ref_b.step_clause(r_tr[sl], zs_tr[sl], zd_tr[sl], a_tr[sl], zt_tr[sl], q_tr[sl], ltm32=l_tr[sl], kv_raw=kr_r, kv_age=ka_r, kv_lvl=kl_r)
                rpm_l.append(F.softmax(ro["mv9"] / args.temp, -1)); rps_l.append(F.softmax(ro["sk7"] / args.temp, -1))
            ref_pm_kv, ref_ps_kv = torch.cat(rpm_l), torch.cat(rps_l)

        # Collect labeled condensed L1/L2 spans for direct Span-RAG Zero-Work vs Goal-Progress self-supervision!
        sp_tok_all = torch.cat([eps_tr_g.l1_tok[1:], eps_tr_g.l2_tok[1:]], dim=0)
        sp_zw_all = torch.cat([eps_tr_g.l1_zw[1:], eps_tr_g.l2_zw[1:]], dim=0)
        sp_valid_m = sp_zw_all >= 0.0
        sp_tok_sup = sp_tok_all[sp_valid_m]
        sp_zw_sup = sp_zw_all[sp_valid_m]
        print(f"[SPAN-RAG-SUP] Condensed L1+L2 labeled spans={sp_zw_sup.size(0)} (zero_work={int((sp_zw_sup > 0.5).sum())}, goal_prog={int((sp_zw_sup < 0.5).sum())})", flush=True)

        opt_kv = torch.optim.AdamW(kv_params, lr=1.5e-3, weight_decay=2e-4)

        for ep in range(1, args.epochs + 1):
            brain.train()
            perm = torch.randperm(N_kv, device=device)
            vl_s = lp_s = kl_s = av_s = cf_s = s2f_s = sz_s = 0.0; nb = 0
            for st in range(0, N_kv, 128):
                bi = perm[st : st + 128]
                if len(bi) < 32: continue
                kvr, kva, kvl = gather_kv_batch(tok_tr_g, eps_tr_g, bi)
                o = brain.step_clause(
                    r_tr[bi], zs_tr[bi], zd_tr[bi], a_tr[bi], zt_tr[bi], q_tr[bi],
                    ltm32=l_tr[bi], kv_raw=kvr, kv_age=kva, kv_lvl=kvl,
                )
                v_tgt = yt_tr[bi] * 1.15 - 0.15
                w_r = we_tr[bi] * (1.0 + 5.0 * yt_tr[bi])
                l_vloss = (w_r * (o["vloss"] - v_tgt).square()).mean()
                loop_logit = brain.ctx_loop_head(o["ctx_raw"]).squeeze(-1)
                l_loop = F.binary_cross_entropy_with_logits(loop_logit, yv_tr[bi])
                lm = F.log_softmax(o["mv9"] / args.temp, -1); ls = F.log_softmax(o["sk7"] / args.temp, -1)
                kl_m = ((fut_tr[bi] < 0.5) & (brk_tr[bi] < 0.5)).float()
                kl_vec = (ref_pm_kv[bi] * (torch.log(ref_pm_kv[bi] + 1e-8) - lm)).sum(-1) + (
                    ref_ps_kv[bi] * (torch.log(ref_ps_kv[bi] + 1e-8) - ls)
                ).sum(-1)
                kl_u = (kl_m * kl_vec).mean()
                fm = yt_tr[bi] >= 0.45
                l_avoid = lm[fm].exp().gather(1, mv_tr[bi][fm].unsqueeze(1)).mean() if fm.sum() >= 4 else torch.tensor(0.0, device=device)
                ft_m = fut_tr[bi] > 0.5
                l_self_pen = torch.tensor(0.0, device=device)
                if ft_m.sum() >= 4:
                    l_self_pen = lm[ft_m].exp().gather(1, mv_tr[bi][ft_m].unsqueeze(1)).mean()
                    ft_sk_jmp = ft_m & (sk_tr[bi] >= 3)
                    if ft_sk_jmp.sum() >= 2:
                        l_self_pen = l_self_pen + 0.30 * ls[ft_sk_jmp].exp().gather(1, sk_tr[bi][ft_sk_jmp].unsqueeze(1)).mean()
                bk_m = brk_tr[bi] > 0.5
                l_breakout = F.cross_entropy(o["mv9"][bk_m], mv_tr[bi][bk_m]) if bk_m.sum() >= 4 else torch.tensor(0.0, device=device)
                l_alive_kv = F.relu(0.15 - o["kv_w"].sum(dim=1)).square().mean()
                l_org = router_self_org_loss(o["cluster_w"], o["k_norm"], o["cluster_scores"])
                loss = 2.5 * l_vloss + 0.8 * l_loop + 1.2 * l_avoid + 1.0 * l_self_pen + 0.45 * l_breakout + 0.9 * kl_u + 0.3 * l_alive_kv + 0.25 * l_org
                if sp_zw_sup.size(0) >= 16:
                    si = torch.randint(0, sp_zw_sup.size(0), (min(128, sp_zw_sup.size(0)),), device=device)
                    _, sv_sp = brain.span_encode_tok(sp_tok_sup[si])
                    l_sp_zw = F.binary_cross_entropy_with_logits(brain.span_zw_head(sv_sp).squeeze(-1), sp_zw_sup[si])
                    loss = loss + 0.50 * l_sp_zw
                    sz_s += float(l_sp_zw.detach())
                if cs_pack_kw is not None:
                    cr, czs, czd, cq, cmv, csk, ca16, ctxt, cltm, ctok, ceps = cs_pack_kw
                    ci = torch.randint(0, cmv.size(0), (min(96, cmv.size(0)),), device=device)
                    ckr, cka, ckl = gather_kv_batch(ctok, ceps, ci)
                    co_slow = brain.step_clause(cr[ci], czs[ci], czd[ci], ca16[ci], ctxt[ci], cq[ci], ltm32=cltm[ci], kv_raw=ckr, kv_age=cka, kv_lvl=ckl)
                    l_cs_slow = F.cross_entropy(co_slow["mv9"], cmv[ci]) + F.cross_entropy(co_slow["sk7"], csk[ci])
                    # Slow-to-Fast O(1) Compilation on white-glove + dead-end recovery trajectories!
                    co_fast = brain.step_clause(cr[ci], czs[ci], czd[ci], ca16[ci], ctxt[ci], cq[ci], ltm32=cltm[ci], kv_raw=None, kv_age=None)
                    psm = F.softmax(co_slow["mv9"].detach() / args.temp, dim=-1)
                    pss = F.softmax(co_slow["sk7"].detach() / args.temp, dim=-1)
                    l_s2f = (psm * (torch.log(psm + 1e-8) - F.log_softmax(co_fast["mv9"] / args.temp, dim=-1))).sum(-1).mean() + (
                        0.5 * (pss * (torch.log(pss + 1e-8) - F.log_softmax(co_fast["sk7"] / args.temp, dim=-1))).sum(-1).mean()
                    ) + 0.5 * (F.cross_entropy(co_fast["mv9"], cmv[ci]) + F.cross_entropy(co_fast["sk7"], csk[ci]))
                    loss = loss + 0.35 * l_cs_slow + 0.25 * l_s2f
                    s2f_s += float(l_s2f.detach())
                if cf_pack_kw is not None:
                    l_cf_c, l_cf_p = compute_cf_causal_loss(brain, cf_pack_kw, args.temp, device, policy_weight=0.35)
                    loss = loss + 0.9 * l_cf_c + l_cf_p
                    cf_s += float(l_cf_c.detach())
                opt_kv.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(kv_params, 1.5)
                opt_kv.step()
                vl_s += float(l_vloss.detach()); lp_s += float(l_loop.detach()); kl_s += float(kl_u.detach()); av_s += float(l_avoid.detach()); nb += 1
            if ep == 1 or ep % 4 == 0 or ep == args.epochs:
                gkv = float((brain.ctx_kv_gate / (1.0 + brain.ctx_kv_gate.abs())).detach())
                print(f"  [KV-WARMUP Ep {ep:2d}/{args.epochs}] ttg_loss={vl_s/max(1,nb):.4f} vis_loop={lp_s/max(1,nb):.4f} span_zw={sz_s/max(1,nb):.3f} cf_causal={cf_s/max(1,nb):.3f} s2f_O1={s2f_s/max(1,nb):.3f} avoid={av_s/max(1,nb):.3f} unif_kl={kl_s/max(1,nb):.4f} kv_g={gkv:+.3f}", flush=True)
        print_emergent_cluster_heatmap(brain, r_tr, zs_tr, zd_tr, a_tr, q_tr, tr_kv["zone"], device)

        # Read-only strict blind audit on untouched it147-148!
        if args.goal_blind_traj:
            bl_paths = [Path(p) for p in args.goal_blind_traj if Path(p).exists()]
            if bl_paths:
                bl = load_hrld30(bl_paths)
                tok_b, eps_b, _, _, yv_b, _, _, _, dk_b, yw_b = build_causal_kv_tensors(bl, brain, device)
                tok_bg = tok_b.to(device); eps_bg = eps_b.to(device)
                Nb = bl["mv"].size(0)
                brain.eval()
                vl_l, lp_l, wa_l, age_l, lv_w_l = [], [], [], [], []
                with torch.no_grad():
                    for st in range(0, Nb, 128):
                        sl = slice(st, min(st + 128, Nb))
                        B = sl.stop - sl.start
                        bi_b = torch.arange(sl.start, sl.stop, device=device)
                        kr_s, ka_s, kl_s = gather_kv_batch(tok_bg, eps_bg, bi_b)
                        ob = brain.step_clause(
                            bl["rel"][sl].to(device), bl["zs"][sl].to(device), bl["zd"][sl].to(device),
                            bl["a16"][sl].to(device), torch.zeros(B, SEM_DIM, device=device),
                            bl["qin"][sl].to(device), ltm32=torch.zeros(B, 32, device=device),
                            kv_raw=kr_s, kv_age=ka_s, kv_lvl=kl_s,
                        )
                        vl_l.append(ob["vloss"].cpu())
                        lp_l.append(torch.sigmoid(brain.ctx_loop_head(ob["ctx_raw"]).squeeze(-1)).cpu())
                        w = ob["kv_w"]
                        wa_l.append(w.sum(dim=1).cpu())
                        delta_s = torch.expm1(ka_s * 4.0)
                        age_l.append(((w * delta_s.unsqueeze(-1)).sum(dim=1) / (w.sum(dim=1) + 1e-6)).cpu())
                        wm = w.mean(dim=-1)  # [B, M]
                        l0w = (wm * (kl_s == 0).float()).sum(dim=1)
                        l1w = (wm * (kl_s == 1).float()).sum(dim=1)
                        l2w = (wm * (kl_s == 2).float()).sum(dim=1)
                        lv_w_l.append(torch.stack([l0w, l1w, l2w], dim=-1).cpu())
                vl_all = torch.cat(vl_l); lp_all = torch.cat(lp_l)
                wa_m = torch.cat(wa_l).mean(dim=0).tolist(); age_m = torch.cat(age_l).mean(dim=0).tolist()
                lvm = torch.cat(lv_w_l).mean(dim=0).tolist()
                auc_lv = auc_score_fast((dk_b == 3).float(), vl_all)
                auc_mh = auc_score_fast((dk_b >= 2).float(), vl_all)
                auc_any = auc_score_fast((dk_b >= 1).float(), vl_all)
                auc_vl = auc_score_fast(yv_b, lp_all)
                auc_wst = auc_score_fast(yw_b, lp_all)
                ms = [float(vl_all[dk_b == k].mean()) if (dk_b == k).any() else 0.0 for k in range(4)]
                print(f"  [SPAN-RAG BLIND AUDIT it147-148 HBRN0011 N={Nb}] AUROC: LifeDrop={auc_lv:.3f} MultiHit+={auc_mh:.3f} AnyHarm={auc_any:.3f} VisLoop={auc_vl:.3f}(waste={auc_wst:.3f}) | vloss: Safe={ms[0]:+.3f} 1Hit={ms[1]:+.3f} Multi={ms[2]:+.3f} LifeDrop={ms[3]:+.3f} | lvl_w(L0/L1/L2)={[round(x*100,1) for x in lvm]}% h_age={[round(x,1) for x in age_m]}", flush=True)

    else:
        # Phase 2: HBRN0010 Clean Local Causal Closed Loop + Within-S0 Causal Precondition Contrast + Slow-to-Fast O(1) Compilation!
        rck = torch.load(args.ref_pt, map_location="cpu", weights_only=False)
        rsd = rck["state_dict"] if "state_dict" in rck else rck
        ref_k_ppo = int(rsd["cluster_keys"].shape[0]) if "cluster_keys" in rsd else brain.k_clusters
        ref_brain = PureHCOM1ClusterBrain(k_clusters=ref_k_ppo).to(device)
        load_compat_sd(ref_brain, rsd)
        ref_brain.eval().requires_grad_(False)
        z_ltm_all = torch.zeros((N, 32), device=device)  # HBRN0010: ZERO hand-coded ltm32!

        with torch.no_grad():
            be = copy.deepcopy(brain).eval()
            for p in be.parameters(): p.copy_(p.half().float())
            for b in be.buffers():
                if b.is_floating_point(): b.copy_(b.half().float())
            tok_data, eps_data, y_ttg_data, w_ep_data, y_vl_data, is_fut_data, is_brk_data, xa_data, _, _ = build_causal_kv_tensors(data, be, device)
            tok_g = tok_data.to(device); eps_g = eps_data.to(device)
            y_ttg_g = y_ttg_data.to(device); w_ep_g = w_ep_data.to(device); y_vl_g = y_vl_data.to(device)
            is_fut_g = is_fut_data.to(device); is_brk_g = is_brk_data.to(device)
            lps, ref_pm_l, ref_ps_l, pt_l = [], [], [], []
            for st in range(0, N, 128):
                sl = slice(st, min(st + 128, N))
                bi_s = torch.arange(sl.start, sl.stop, device=device)
                kr_s, ka_s, kl_s = gather_kv_batch(tok_g, eps_g, bi_s)
                o = be.step_clause(
                    rel_g[sl], zs_g[sl], zd_g[sl], a16_g[sl], z_txt[sl], qin_g[sl],
                    ltm32=z_ltm_all[sl], kv_raw=kr_s, kv_age=ka_s, kv_lvl=kl_s,
                )
                lps.append(F.log_softmax(o["mv9"] / args.temp, -1).gather(1, mv_g[sl].unsqueeze(1)).squeeze(1)
                           + F.log_softmax(o["sk7"] / args.temp, -1).gather(1, sk_g[sl].unsqueeze(1)).squeeze(1))
                pt_l.append(((o["vloss"] + 0.15) / 1.15).clamp(0.0, 1.0).cpu())
                ref_a16 = a16_g[sl] if args.ref_uses_a16 else z_a16[sl]
                ro = ref_brain.step_clause(
                    rel_g[sl], zs_g[sl], zd_g[sl], ref_a16, z_txt[sl], qin_g[sl],
                    ltm32=z_ltm_all[sl], kv_raw=kr_s, kv_age=ka_s, kv_lvl=kl_s,
                )
                ref_pm_l.append(F.softmax(ro["mv9"] / args.temp, -1))
                ref_ps_l.append(F.softmax(ro["sk7"] / args.temp, -1))
            lp_diff = (torch.cat(lps) - olp_g).abs()
            p_ttg_pred = torch.cat(pt_l)
            ref_pm, ref_ps = torch.cat(ref_pm_l), torch.cat(ref_ps_l)
            a16_nz = float((a16_g.abs().sum(dim=-1) > 0).float().mean()) * 100.0
            print(f"[PPO-HBRN0011 SpanRAG L0={SPAN_L0_WIN} L1={eps_g.l1_tok.size(0)-1} L2={eps_g.l2_tok.size(0)-1}] zones={torch.bincount(data['zone'], minlength=5).tolist()} ttg_nz={int((y_ttg_data > 0.05).sum())} vis_loop={int(y_vl_data.sum())} futile={int(is_fut_data.sum())} breakout={int(is_brk_data.sum())} a16_nz={a16_nz:.1f}% | old_logp diff: mean={lp_diff.mean():.2e} max={lp_diff.max():.2e}", flush=True)
            del be

        # Step 2.1 (STAGE 1 FIRST): Clean ZERO-FAKE-FLOOR GoalOp Update!
        goal_verified = True
        if args.goal_traj and args.cs_traj and Path(args.cs_traj).exists():
            neg_paths = [Path(p) for p in args.goal_traj if Path(p).exists()]
            blind_paths = [Path(p) for p in args.goal_blind_traj if Path(p).exists()] if args.goal_blind_traj else []
            ds_goal = mine_slow_goal_clean([Path(args.cs_traj)], neg_paths, max_per_ep=120, seed=args.seed)
            ds_blind = mine_slow_goal_abcd(blind_paths, max_per_ep=120, seed=args.seed + 99) if blind_paths else None
            if ds_goal is not None:
                goal_verified, _ = train_slow_goal_stage1(
                    brain, ds_goal, device, epochs=args.goal_epochs, lr=args.goal_lr, blind_ds=ds_blind
                )

        # Step 2.2: 100% LOCAL CAUSAL CREDIT ASSIGNMENT (ZERO gamma=0.96, ZERO rz-mean!)
        adv_local = compute_local_causal_adv(data, xa_data, p_ttg_pred, y_vl_data, is_fut_data, is_brk_data, brain, device)
        adv_g = adv_local.to(device)

        # Step 2.3: Protect Shared Perceptual Trunk (NO cross-sentence overwriting!)
        # Freeze perceptual trunk (`vis_*`, `txt_*`, `act_in`, `q_in`, `goal_init`, `think_layer`, `goal_core`)!
        # Update ONLY KV Cache + GoalOp bridge + Sparse ReLU^2 Clusters + v_sub + hab + gentle act_layer/heads!
        frozen_prefixes = ("vis_sta_proj", "vis_dyn_proj", "txt_sem_proj", "act_in_proj", "q_in_proj", "goal_init", "think_layer", "goal_enc", "goal_dec", "goal_route_", "goal_op_", "ltm_")
        goal_bridge_prefixes = ("goal_b_proj", "goal_gap_proj", "goal_slot_gate")
        kv_prefixes = ("ctx_", "span_", "head_vloss")
        for n, p in brain.named_parameters():
            if n.startswith(frozen_prefixes):
                p.requires_grad_(False)
            elif n.startswith(goal_bridge_prefixes):
                p.requires_grad_(goal_verified)
            else:
                p.requires_grad_(True)

        cs_pack = None
        if args.cs_traj and args.cs_weight > 0.0 and Path(args.cs_traj).exists():
            csd = load_hrld30([Path(args.cs_traj)])
            cs_tok, cs_eps, _, _, _, _, _, _, _, _ = build_causal_kv_tensors(csd, brain, device)
            cs_n = csd["mv"].size(0)
            cs_pack = (
                csd["rel"].to(device), csd["zs"].to(device), csd["zd"].to(device),
                csd["qin"].to(device), csd["mv"].to(device), csd["sk"].to(device),
                csd["a16"].to(device), torch.zeros((cs_n, SEM_DIM), device=device),
                torch.zeros((cs_n, 32), device=device), cs_tok.to(device), cs_eps.to(device),
            )
            print(f"[PPO-HBRN0010] Loaded Stage-1 white-glove/recovery chain WITH 272D WIN={KV_MAX_M} KV + Slow-to-Fast O(1): N={cs_n} weight={args.cs_weight:.3f}", flush=True)

        cliff_pack = None
        if args.cliff_traj and Path(args.cliff_traj).exists():
            cfd = load_hrld30([Path(args.cliff_traj)])
            cf_tok, cf_eps, cf_yt, cf_we, cf_yv, _, _, _, _, _ = build_causal_kv_tensors(cfd, brain, device)
            cf_n = cfd["mv"].size(0)
            cliff_pack = (
                cfd["rel"].to(device), cfd["zs"].to(device), cfd["zd"].to(device),
                cfd["qin"].to(device), cfd["mv"].to(device), cfd["sk"].to(device),
                cfd["a16"].to(device), torch.zeros((cf_n, 32), device=device),
                cf_tok.to(device), cf_eps.to(device), cf_yt.to(device), cf_we.to(device), cf_yv.to(device),
                torch.zeros((cf_n, SEM_DIM), device=device),
            )
            print(f"[PPO-HBRN0010] Loaded pure-terminal 2F cliff counterfactual pack: N={cf_n} ttg_nz={int((cf_yt > 0.05).sum())}", flush=True)

        ladder_pack = None
        if args.ladder_traj and Path(args.ladder_traj).exists():
            lfd = load_hrld30([Path(args.ladder_traj)])
            lf_tok, lf_eps, _, _, lf_yv, lf_fut, lf_brk, _, _, _ = build_causal_kv_tensors(lfd, brain, device)
            lf_n = lfd["mv"].size(0)
            ladder_pack = (
                lfd["rel"].to(device), lfd["zs"].to(device), lfd["zd"].to(device),
                lfd["qin"].to(device), lfd["mv"].to(device), lfd["sk"].to(device),
                lfd["a16"].to(device), torch.zeros((lf_n, 32), device=device),
                lf_tok.to(device), lf_eps.to(device), lf_yv.to(device), lf_fut.to(device), lf_brk.to(device),
                torch.zeros((lf_n, SEM_DIM), device=device),
            )
            print(f"[PPO-HBRN0010] Loaded pure-visual locked-ladder counterfactual pack: N={lf_n} futile={int(lf_fut.sum())} breakout={int(lf_brk.sum())}", flush=True)

        cf_causal_pack = None
        cf_paths_ppo = [Path(p) for p in args.cf_traj if Path(p).exists()]
        if cf_paths_ppo:
            cf_causal_pack = load_cf_replay_pack(cf_paths_ppo, brain, device)

        cl_prefixes = ("router_", "cluster_", "cl_")
        hab_prefixes = ("hab_mv", "hab_sk")
        vsub_prefixes = ("v_basis_", "v_q_gate", "v_k_gate", "v_repel_b", "v_sub_")
        all_special = frozen_prefixes + cl_prefixes + hab_prefixes + vsub_prefixes + goal_bridge_prefixes + kv_prefixes
        act_head_p = [p for n, p in brain.named_parameters() if p.requires_grad and not n.startswith(all_special)]
        focus_p = [p for n, p in brain.named_parameters() if p.requires_grad and n == "cluster_slot_focus"]
        hab_p = [p for n, p in brain.named_parameters() if p.requires_grad and n.startswith(hab_prefixes)]
        vsub_p = [p for n, p in brain.named_parameters() if p.requires_grad and n.startswith(vsub_prefixes)]
        goal_br_p = [p for n, p in brain.named_parameters() if p.requires_grad and n.startswith(goal_bridge_prefixes)]
        kv_p = [p for n, p in brain.named_parameters() if p.requires_grad and n.startswith(kv_prefixes)]
        cl_p = [p for n, p in brain.named_parameters() if p.requires_grad and n.startswith(cl_prefixes) and n != "cluster_slot_focus"]
        param_groups = [
            {"params": act_head_p, "lr": args.lr * 0.15},  # Gentle on shared act/heads to prevent cross-sentence forgetting!
            {"params": cl_p, "lr": args.lr * 1.5},         # Sparse ReLU^2 clusters absorb sentence-specific updates!
            {"params": focus_p, "lr": args.lr * 1.8},
            {"params": vsub_p, "lr": args.lr * 1.2},
            {"params": hab_p, "lr": args.lr * 8.0, "weight_decay": 0.0},
            {"params": kv_p, "lr": args.lr * 6.0},
        ]
        if goal_br_p:
            param_groups.append({"params": goal_br_p, "lr": args.lr * 6.0})
        opt = torch.optim.AdamW(param_groups, weight_decay=2e-4)

        with torch.no_grad():
            brain.hab_mv.weight.copy_(brain.hab_mv.weight.clamp(-2.8, 0.0) * brain.hab_mv_mask)
            brain.hab_sk.weight.copy_(brain.hab_sk.weight.clamp(-2.4, 0.0) * brain.hab_sk_mask)

        for ep in range(1, args.epochs + 1):
            brain.train()
            perm = torch.randperm(N, device=device)
            kl_s = ent_s = cf_s = cs_s = vl_s = 0.0; nb = 0
            for st in range(0, N, args.batch_size):
                bi = perm[st : st + args.batch_size]
                if len(bi) < 16: continue
                hab_mag = F.relu(a16_g[bi] - 1.0).max(dim=-1).values
                hab_gmask = ((adv_g[bi] < 0.0) & (hab_mag > 0.3)).float().unsqueeze(-1)
                kr_b, ka_b, kl_b = gather_kv_batch(tok_g, eps_g, bi)
                o = brain.step_clause(
                    rel_g[bi], zs_g[bi], zd_g[bi], a16_g[bi], z_txt[bi], qin_g[bi],
                    hab_grad_mask=hab_gmask, ltm32=z_ltm_all[bi],
                    kv_raw=kr_b, kv_age=ka_b, kv_lvl=kl_b,
                )
                lm = F.log_softmax(o["mv9"] / args.temp, -1); ls = F.log_softmax(o["sk7"] / args.temp, -1)
                pm, ps = lm.exp(), ls.exp()
                new_lp = lm.gather(1, mv_g[bi].unsqueeze(1)).squeeze(1) + ls.gather(1, sk_g[bi].unsqueeze(1)).squeeze(1)
                ratio = torch.exp((new_lp - olp_g[bi]).clamp(-5.0, 5.0))
                l_ppo = -torch.min(ratio * adv_g[bi], ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * adv_g[bi]).mean()
                kl_w = torch.where((hab_mag > 0.3) | (is_fut_g[bi] > 0.5) | (is_brk_g[bi] > 0.5), torch.zeros_like(hab_mag), torch.ones_like(hab_mag))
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
                # 100% Pure Terminal TTG + Pure Visual-Revisit + Intrinsic Self-Penalty on futile repeated actions!
                v_tgt = y_ttg_g[bi] * 1.15 - 0.15
                l_vloss = (w_ep_g[bi] * (1.0 + 5.0 * y_ttg_g[bi]) * (o["vloss"] - v_tgt).square()).mean()
                l_loop = F.binary_cross_entropy_with_logits(brain.ctx_loop_head(o["ctx_raw"]).squeeze(-1), y_vl_g[bi])
                l_alive_kv = F.relu(0.15 - o["kv_w"].sum(dim=1)).square().mean()
                ft_m = is_fut_g[bi] > 0.5
                l_self_pen = torch.tensor(0.0, device=device)
                if ft_m.sum() >= 4:
                    l_self_pen = pm[ft_m].gather(1, mv_g[bi][ft_m].unsqueeze(1)).mean()
                    ft_sk_jmp = ft_m & (sk_g[bi] >= 3)
                    if ft_sk_jmp.sum() >= 2:
                        l_self_pen = l_self_pen + 0.30 * ps[ft_sk_jmp].gather(1, sk_g[bi][ft_sk_jmp].unsqueeze(1)).mean()
                bk_m = is_brk_g[bi] > 0.5
                l_breakout = F.cross_entropy(o["mv9"][bk_m], mv_g[bi][bk_m]) if bk_m.sum() >= 4 else torch.tensor(0.0, device=device)
                loss = l_ppo + args.kl_coef * kl - args.ent_coef * ent + 0.18 * l_org + l_foc_div + 0.35 * l_vloss + 0.15 * l_loop + 0.15 * l_alive_kv + 0.30 * l_self_pen + 0.12 * l_breakout
                vl_s += float(l_vloss.detach())

                if cs_pack is not None:
                    cr, czs, czd, cq, cmv, csk, ca16, ctxt, cltm, ctok, ceps = cs_pack
                    ci = torch.randint(0, cmv.size(0), (min(96, cmv.size(0)),), device=device)
                    cs_hab_mask = (F.relu(ca16[ci] - 1.0).max(dim=-1).values > 0.5).float().unsqueeze(-1)
                    ckr, cka, ckl = gather_kv_batch(ctok, ceps, ci)
                    co = brain.step_clause(cr[ci], czs[ci], czd[ci], ca16[ci], ctxt[ci], cq[ci], hab_grad_mask=cs_hab_mask, ltm32=cltm[ci], kv_raw=ckr, kv_age=cka, kv_lvl=ckl)
                    l_cs = (F.cross_entropy(co["mv9"], cmv[ci]) + F.cross_entropy(co["sk7"], csk[ci]))
                    # Slow-to-Fast O(1) Compilation on white-glove + dead-end recovery!
                    co_f = brain.step_clause(cr[ci], czs[ci], czd[ci], ca16[ci], ctxt[ci], cq[ci], hab_grad_mask=cs_hab_mask, ltm32=cltm[ci], kv_raw=None, kv_age=None)
                    psm = F.softmax(co["mv9"].detach() / args.temp, dim=-1)
                    pss = F.softmax(co["sk7"].detach() / args.temp, dim=-1)
                    l_cs_s2f = (psm * (torch.log(psm + 1e-8) - F.log_softmax(co_f["mv9"] / args.temp, dim=-1))).sum(-1).mean() + (
                        0.5 * (pss * (torch.log(pss + 1e-8) - F.log_softmax(co_f["sk7"] / args.temp, dim=-1))).sum(-1).mean()
                    ) + 0.5 * (F.cross_entropy(co_f["mv9"], cmv[ci]) + F.cross_entropy(co_f["sk7"], csk[ci]))
                    loss = loss + args.cs_weight * (l_cs + 0.65 * l_cs_s2f)
                    cs_s += float(l_cs.detach())

                if cliff_pack is not None:
                    cfr, cfzs, cfzd, cfq, cfmv, cfsk, cfa16, cfltm, cftok, cfeps, cfyt, cfwe, cfyv, cftxt = cliff_pack
                    fi = torch.randint(0, cfmv.size(0), (min(64, cfmv.size(0)),), device=device)
                    cfkr, cfka, cfkl = gather_kv_batch(cftok, cfeps, fi)
                    fo = brain.step_clause(
                        cfr[fi], cfzs[fi], cfzd[fi], cfa16[fi], cftxt[fi], cfq[fi],
                        ltm32=cfltm[fi], kv_raw=cfkr, kv_age=cfka, kv_lvl=cfkl,
                    )
                    ftgt = cfyt[fi] * 1.15 - 0.15
                    l_cf_v = (cfwe[fi] * (1.0 + 5.0 * cfyt[fi]) * (fo["vloss"] - ftgt).square()).mean()
                    sf_m = cfyt[fi] < 0.05
                    dm_m = cfyt[fi] >= 0.45
                    l_cf_a = (F.cross_entropy(fo["mv9"][sf_m], cfmv[fi][sf_m]) + F.cross_entropy(fo["sk7"][sf_m], cfsk[fi][sf_m])) if sf_m.sum() >= 4 else torch.tensor(0.0, device=device)
                    l_cf_av = F.softmax(fo["mv9"][dm_m] / args.temp, -1).gather(1, cfmv[fi][dm_m].unsqueeze(1)).mean() if dm_m.sum() >= 4 else torch.tensor(0.0, device=device)
                    loss = loss + 0.20 * l_cf_v + 0.04 * l_cf_a + 0.12 * l_cf_av

                if ladder_pack is not None:
                    lfr, lfzs, lfzd, lfq, lfmv, lfsk, lfa16, lfltm, lftok, lfeps, lfyv, lffut, lfbrk, lftxt = ladder_pack
                    li = torch.randint(0, lfmv.size(0), (min(64, lfmv.size(0)),), device=device)
                    lfkr, lfka, lfkl = gather_kv_batch(lftok, lfeps, li)
                    lo = brain.step_clause(
                        lfr[li], lfzs[li], lfzd[li], lfa16[li], lftxt[li], lfq[li],
                        ltm32=lfltm[li], kv_raw=lfkr, kv_age=lfka, kv_lvl=lfkl,
                    )
                    l_lf_lp = F.binary_cross_entropy_with_logits(brain.ctx_loop_head(lo["ctx_raw"]).squeeze(-1), lfyv[li])
                    lfm = lffut[li] > 0.5
                    lbm = lfbrk[li] > 0.5
                    l_lf_sp = F.softmax(lo["mv9"][lfm] / args.temp, -1).gather(1, lfmv[li][lfm].unsqueeze(1)).mean() if lfm.sum() >= 2 else torch.tensor(0.0, device=device)
                    l_lf_bk = F.cross_entropy(lo["mv9"][lbm], lfmv[li][lbm]) if lbm.sum() >= 2 else torch.tensor(0.0, device=device)
                    loss = loss + 0.10 * l_lf_lp + 0.40 * l_lf_sp + 0.25 * l_lf_bk

                if cf_causal_pack is not None:
                    l_cfc, l_cfp = compute_cf_causal_loss(brain, cf_causal_pack, args.temp, device, policy_weight=0.22)
                    loss = loss + 0.35 * l_cfc + l_cfp

                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.2)
                opt.step()
                with torch.no_grad():
                    brain.hab_mv.weight.copy_(brain.hab_mv.weight.clamp(-2.8, 0.0) * brain.hab_mv_mask)
                    brain.hab_sk.weight.copy_(brain.hab_sk.weight.clamp(-2.4, 0.0) * brain.hab_sk_mask)
                kl_s += float(kl.detach()); ent_s += float(ent.detach()); cf_s += float(((ratio - 1.0).abs() > args.clip).float().mean()); nb += 1
            hm_v = torch.diagonal(brain.hab_mv.weight[:, :9]).detach()
            hs_d = float(torch.diagonal(brain.hab_sk.weight[:, 9:16]).mean().detach())
            gg = (brain.goal_slot_gate / (1.0 + brain.goal_slot_gate.abs())).detach().tolist()
            gkv = float((brain.ctx_kv_gate / (1.0 + brain.ctx_kv_gate.abs())).detach())
            print(f"  [PPO-CL Ep {ep}/{args.epochs}] kl={kl_s/max(1,nb):.4f} ent={ent_s/max(1,nb):.3f} clip={cf_s/max(1,nb)*100:.1f}% cs={cs_s/max(1,nb):.3f} ttg_l={vl_s/max(1,nb):.4f} hab(停/左/右={hm_v[0]:+.2f}/{hm_v[3]:+.2f}/{hm_v[4]:+.2f},sk={hs_d:+.2f}) goal_g=({gg[0]:+.3f},{gg[1]:+.3f}) kv_g={gkv:+.3f}", flush=True)
        print_emergent_cluster_heatmap(brain, rel_g, zs_g, zd_g, a16_g, qin_g, data["zone"], device)

    out_pt = Path(args.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in brain.state_dict().items()}}, out_pt)
    s_rel, s_zs, s_zd, s_a16, s_txt, s_q = load_parity_inputs(Path(args.parity_ref))
    export_hbrn3_fp16_and_parity(brain, Path(args.out_hbrn), s_rel, s_zs, s_zd, s_a16, s_txt, s_q)
    print(f"[HCOM1-CLUSTER DONE] Total time={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
