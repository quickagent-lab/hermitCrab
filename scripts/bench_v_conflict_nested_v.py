#!/usr/bin/env python3
"""Controlled Zero-Softmax Benchmark for User's V-Shaped Conflict Solution:
  "靠 A, C 求交集 B, 再用嵌套式子把每个小式子看成一个向量放进 V 中"

Compares 3 ZERO-Softmax 64D HCOM1 architectures on strictly unseen random concepts:
  1. Baseline HCOM1         : 2-layer HcomV3Layer (Layer 2 reads ONLY raw input V)
  2. HCOM1 + OpInV (Abl.)   : Layer 1 writes its existing (pl, pr, pc) operator states into V for Layer 2
  3. HCOM1 + NestedV-Inter  : Layer 1 computes differentiable ZERO-Softmax Harmonic Intersection `e_cap = A ∩ C (≈ B)`
                              and V-Complement `e_diff = (A ∪ C) \ B (≈ D)` in a learned 64D basis, and appends
                              these sub-expression vectors directly into V as first-class slots for Layer 2!

3 Strictly Unseen Benchmarks (fresh random concept bases on test set, ZERO overlap with train):
  - Bench 1 (1-Hop V-Conflict, Sparse Neural Basis): V=[A, C, N1, N2] -> predict D*=(A∪C)\B, reject traps {B, mid(A+C), A, C, N1}
  - Bench 2 (2-Hop Nested V-Conflict, Tests Sub-Expr in V): V=[A, C, E, N1] -> D1=(A∪C)\B1, then D2=(D1∪E)\B2!
  - Bench 3 (Dense Rotated V-Conflict, Random Orthogonal Q ∈ O(64)): dense mixed coords -> model must LEARN the basis U!
"""
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_dd2_visual_commonsense_a100 import HcomV3Layer, D, N_HEADS, HD, soft_cap64, smooth_unit, mul_8x8_normed


def signed_harmonic_intersect(a: torch.Tensor, c: torch.Tensor, eps: float = 1e-4):
    """Exact differentiable ZERO-Softmax signed set intersection `a ∩ c` and symmetric difference `(a ∪ c) \\ (a ∩ c)`.
    Works on both non-negative sparse ReLU vectors and signed vectors!
    """
    ap, an = F.relu(a), F.relu(-a)
    cp, cn = F.relu(c), F.relu(-c)
    ip = (2.0 * ap * cp) / (ap + cp + eps)
    in_ = (2.0 * an * cn) / (an + cn + eps)
    e_inter = ip - in_
    # Complement removing the shared intersection B from BOTH A and C:
    dp = F.relu(ap - ip) + F.relu(cp - ip)
    dn = F.relu(an - in_) + F.relu(cn - in_)
    e_diff = dp - dn
    # Directional pure remainders A\B and C\B:
    e_a_rem = F.relu(ap - ip) - F.relu(an - in_)
    e_c_rem = F.relu(cp - ip) - F.relu(cn - in_)
    return e_inter, e_diff, e_a_rem, e_c_rem


class HcomV3LayerWithOps(HcomV3Layer):
    """Identical HcomV3Layer that also returns its internal (pl, pr, pc) operator sub-expressions."""
    def forward_with_ops(self, x0: torch.Tensor, s_vecs: torch.Tensor):
        B = x0.size(0)
        q0 = F.linear(x0, self.op_wq).view(B, N_HEADS, HD)
        ks = F.linear(s_vecs, self.op_wk).view(B, self.n_slots, N_HEADS, HD)
        dots = (ks * q0.unsqueeze(1)).sum(dim=-1) / math.sqrt(HD)
        alphas = F.relu(dots).square().mean(dim=-1)
        asum = alphas.sum(dim=-1, keepdim=True)
        w_attn = torch.where(asum > 1e-6, alphas / (asum + 1e-8), torch.zeros_like(alphas))
        w_attn = torch.where(w_attn >= 1e-4, w_attn, torch.zeros_like(w_attn))

        v_pool = (F.linear(s_vecs, self.op_wv) * w_attn.unsqueeze(-1)).sum(dim=1)
        ml = F.linear(v_pool, self.op_wl)
        mr = F.linear(v_pool, self.op_wr)
        mc = F.linear(v_pool, self.op_wc)
        pl = mul_8x8_normed(ml, x0)
        pr = mul_8x8_normed(x0, mr)
        pc = mul_8x8_normed(pl, mc)

        out = self.forward(x0, s_vecs)
        return out, pl, pr, pc, w_attn


class PairwiseVSubExprUnit(nn.Module):
    """ZERO-Softmax Permutation-Invariant All-Pairs Gram Intersection (`A ∩ C -> B`) + V-Complement (`(A ∪ C) \\ B -> D`).
    Automatically finds every conflicting pair `(i < j)` in slot bank V via sparse `ReLU(u_i · u_j)^2` (zero dead ReLU,
    zero slot-order assumption!), computes `B = v_i ∩ v_j` and `D = (v_i ∪ v_j) \\ B` in a learned 64D basis,
    and appends `[e_B, e_D, e_union_minus_all_B]` as first-class sub-expression vectors directly into V!
    """
    def __init__(self):
        super().__init__()
        self.basis_in = nn.Linear(D, D, bias=False)
        self.basis_out = nn.Linear(D, D, bias=False)
        nn.init.eye_(self.basis_in.weight)
        nn.init.eye_(self.basis_out.weight)
        self.q_gate = nn.Linear(D, D)
        self.k_gate = nn.Linear(D, D)
        self.repel_b = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor, v_slots: torch.Tensor):
        B, M, _ = v_slots.shape
        z = self.basis_in(v_slots)                          # [B, M, 64]
        zu = smooth_unit(z)                                 # [B, M, 64]
        # Pairwise sparse ReLU^2 Gram affinity (i < j only; exact 0 for orthogonal/unrelated slots, ZERO Softmax!)
        gram = torch.matmul(zu, zu.transpose(1, 2))         # [B, M, M]
        tri = torch.triu(torch.ones(M, M, device=v_slots.device, dtype=torch.bool), diagonal=1)
        idx_i, idx_j = torch.where(tri)                     # [P] pairs
        pair_g = F.relu(gram[:, idx_i, idx_j]).square()     # [B, P]
        # Optional mild query modulation (stays strictly >= 0.25 so never dies!)
        qk = F.relu((self.k_gate(v_slots) * self.q_gate(x).unsqueeze(1)).sum(-1) / math.sqrt(D))
        pair_w_raw = pair_g * (0.25 + qk[:, idx_i] * qk[:, idx_j])
        pair_w = pair_w_raw / (pair_w_raw.sum(dim=-1, keepdim=True) + 1e-6)  # [B, P]

        zi = z[:, idx_i, :]                                 # [B, P, 64]
        zj = z[:, idx_j, :]                                 # [B, P, 64]
        z_inter, z_diff, z_irem, z_jrem = signed_harmonic_intersect(zi, zj)

        # Aggregate derived intersection B and V-complement D across active conflicting pairs
        z_b = (z_inter * pair_w.unsqueeze(-1)).sum(dim=1)                       # [B, 64]
        z_d = ((z_diff - F.relu(self.repel_b) * z_inter) * pair_w.unsqueeze(-1)).sum(dim=1)
        # Also global purified pool: subtract ALL pairwise intersections from the union of all slots in V!
        z_all_b = z_inter.max(dim=1).values
        z_purified = (F.relu(F.relu(z) - F.relu(z_all_b).unsqueeze(1)) - F.relu(F.relu(-z) - F.relu(-z_all_b).unsqueeze(1))).sum(dim=1)

        e_b = soft_cap64(self.basis_out(z_b), 2.0)
        e_d = soft_cap64(self.basis_out(z_d), 2.0)
        e_pur = soft_cap64(self.basis_out(z_purified), 2.0)
        return torch.stack([e_b, e_d, e_pur], dim=1), e_b, e_d


class VConflictReasoner(nn.Module):
    def __init__(self, mode: str, n_in_slots: int = 4):
        super().__init__()
        self.mode = mode
        self.goal = nn.Parameter(torch.randn(1, D) * 0.15)
        self.l1 = HcomV3LayerWithOps(n_slots=n_in_slots)
        if mode == "baseline":
            self.l2 = HcomV3LayerWithOps(n_slots=n_in_slots)
        elif mode == "op_in_v":
            self.l2 = HcomV3LayerWithOps(n_slots=n_in_slots + 3)
        elif mode == "nested_v":
            self.v_sub1 = PairwiseVSubExprUnit()
            self.l2 = HcomV3LayerWithOps(n_slots=n_in_slots + 6)
            self.v_sub2 = PairwiseVSubExprUnit()
            self.l3_proj = nn.Linear(D * 3, D)
        else:
            raise ValueError(mode)
        self.out_head = nn.Linear(D * 2, D)

    def forward(self, slots: torch.Tensor):
        B = slots.size(0)
        g0 = self.goal.expand(B, -1)
        x1, pl, pr, pc, _ = self.l1.forward_with_ops(g0, slots)

        if self.mode == "baseline":
            x2 = self.l2(x1, slots)
            pred = smooth_unit(self.out_head(torch.cat([x1, x2], dim=-1)))
            return pred, None
        elif self.mode == "op_in_v":
            v2 = torch.cat([slots, pl.unsqueeze(1), pr.unsqueeze(1), pc.unsqueeze(1)], dim=1)
            x2 = self.l2(x1, v2)
            pred = smooth_unit(self.out_head(torch.cat([x1, x2], dim=-1)))
            return pred, None
        else:
            # Stage 1: derive sub-expressions [e_B, e_D, e_rem] and append to V alongside (pl, pr, pc)!
            sub1, e_b1, e_d1 = self.v_sub1(x1, slots)
            v2 = torch.cat([slots, sub1, pl.unsqueeze(1), pr.unsqueeze(1), pc.unsqueeze(1)], dim=1)
            x2 = self.l2(x1, v2)
            # Stage 2: nested second-order V-intersection directly over the enriched V (now containing e_B1, e_D1)!
            sub2, e_b2, e_d2 = self.v_sub2(x2, v2)
            pred = smooth_unit(self.l3_proj(torch.cat([x2, e_d1, e_d2], dim=-1)))
            return pred, (e_b1, e_d1, e_b2, e_d2)


def sample_disjoint_sparse_basis(B: int, n_vecs: int, k_active: int, device, Q_rot=None):
    """Fully vectorized: sample `n_vecs` strictly disjoint non-negative sparse unit vectors in R^64."""
    perms = torch.rand(B, D, device=device).argsort(dim=-1)  # [B, 64]
    out = torch.zeros(B, n_vecs, D, device=device)
    vals = torch.rand(B, n_vecs, k_active, device=device) * 0.7 + 0.3
    vals = vals / (vals.norm(dim=-1, keepdim=True) + 1e-8)
    idx = perms[:, : n_vecs * k_active].view(B, n_vecs, k_active)
    out.scatter_(2, idx, vals)
    if Q_rot is not None:
        out = torch.matmul(out, Q_rot)
    return out


def make_batch_bench1(B: int, device, Q_rot=None):
    """Bench 1 / 3: 1-Hop V-Conflict. V=[A, C, N1, N2] (B is NOT given!).
    A = cos(a)*b + sin(a)*ua, C = cos(a)*b + sin(a)*uc, Target D* = normalize(ua + uc).
    Traps: {B, mid(A+C), A, C, N1}. Note linear average mid(A+C) scores 0.0% accuracy!
    """
    vecs = sample_disjoint_sparse_basis(B, 5, k_active=8, device=device, Q_rot=Q_rot)
    b, ua, uc, n1, n2 = vecs[:, 0], vecs[:, 1], vecs[:, 2], vecs[:, 3], vecs[:, 4]
    # Strong conflict: B accounts for 65%~85% of A and C!
    alpha = torch.empty(B, 1, device=device).uniform_(math.radians(24), math.radians(44))
    A = smooth_unit(torch.cos(alpha) * b + torch.sin(alpha) * ua)
    C = smooth_unit(torch.cos(alpha) * b + torch.sin(alpha) * uc)
    D_star = smooth_unit(ua + uc)
    mid_ac = smooth_unit(A + C)
    slots = torch.stack([A, C, n1, n2], dim=1)
    # 6-way retrieval candidates: 0 = TRUE D*, 1..5 = DEADLY TRAPS!
    cands = torch.stack([D_star, b, mid_ac, A, C, n1], dim=1)
    return slots, D_star, b, cands


def make_batch_bench2(B: int, device):
    """Bench 2: 2-Hop Nested V-Conflict!
    V = [A, C, E, N1].
      Hop 1: A = b1 + ua, C = b1 + (b2 + uc') -> D1 = ua + b2 + uc' (removes B1!)
      Hop 2: E = b2 + ue                      -> D2* = (D1 ∪ E) \\ B2 = normalize(ua + uc' + ue)!
    Traps: {B1, B2, mid(A+C), mid(A+C+E), D1, E}.
    """
    vecs = sample_disjoint_sparse_basis(B, 6, k_active=8, device=device)
    b1, b2, ua, uc_p, ue, n1 = vecs[:, 0], vecs[:, 1], vecs[:, 2], vecs[:, 3], vecs[:, 4], vecs[:, 5]
    A = smooth_unit(0.80 * b1 + 0.60 * ua)
    C = smooth_unit(0.75 * b1 + 0.50 * b2 + 0.43 * uc_p)
    E = smooth_unit(0.80 * b2 + 0.60 * ue)
    D1 = smooth_unit(0.60 * ua + 0.50 * b2 + 0.43 * uc_p)
    D2_star = smooth_unit(ua + uc_p + ue)
    mid_ac = smooth_unit(A + C)
    mid_all = smooth_unit(A + C + E)
    slots = torch.stack([A, C, E, n1], dim=1)
    cands = torch.stack([D2_star, b1, b2, mid_ac, mid_all, D1, E], dim=1)
    return slots, D2_star, b1, b2, cands


def run_benchmark(title: str, bench_fn, steps: int = 800, device=torch.device("cuda")):
    print(f"\n==================== {title} ====================", flush=True)
    # Fixed unseen test set (2,000 fresh random orthogonal problems!)
    torch.manual_seed(9999)
    test_pack = bench_fn(2000, device)
    t_slots, t_dstar = test_pack[0], test_pack[1]
    t_cands = test_pack[-1]
    t_b = test_pack[2]

    # Check naive linear average baseline first (analytical sanity check!)
    lin_avg = smooth_unit(t_slots[:, 0] + t_slots[:, 1])
    lin_sim = (lin_avg.unsqueeze(1) * t_cands).sum(-1)
    lin_acc = float((lin_sim.argmax(-1) == 0).float().mean()) * 100.0
    lin_cos_d = float((lin_avg * t_dstar).sum(-1).mean())
    lin_cos_b = float((lin_avg * t_b).sum(-1).mean())
    print(f"  [Linear Avg (A+C)  ] params=      0 | Top1={lin_acc:5.1f}% | cos(D*)={lin_cos_d:+.3f} | cos(Trap B)={lin_cos_b:+.3f}", flush=True)

    modes_arg = None
    if "--only-nested" in __import__("sys").argv:
        modes_arg = [("nested_v", "HCOM1 + GramNestedV")]
    else:
        modes_arg = [("baseline", "Baseline HCOM1    "), ("op_in_v", "HCOM1 + OpInV     "), ("nested_v", "HCOM1 + GramNestedV")]
    for mode, label in modes_arg:
        torch.manual_seed(42)
        model = VConflictReasoner(mode=mode, n_in_slots=4).to(device)
        n_p = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        t0 = time.time()
        for st in range(1, steps + 1):
            model.train()
            pack = bench_fn(256, device)
            sl, ds, cands = pack[0], pack[1], pack[-1]
            pred, _ = model(sl)
            # Cosine alignment to D* + contrastive margin against traps in cands (ZERO supervision on B!)
            logits = (pred.unsqueeze(1) * cands).sum(-1) * 10.0
            loss = (1.0 - (pred * ds).sum(-1)).mean() + 0.5 * F.cross_entropy(logits, torch.zeros(sl.size(0), dtype=torch.long, device=device))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            pred, aux = model(t_slots)
            sims = (pred.unsqueeze(1) * t_cands).sum(-1)
            top1 = float((sims.argmax(-1) == 0).float().mean()) * 100.0
            trap_b_rate = float((sims.argmax(-1) == 1).float().mean()) * 100.0
            cos_d = float((pred * t_dstar).sum(-1).mean())
            cos_b = float((pred * t_b).sum(-1).mean())
            extra = ""
            if aux is not None:
                eb1 = smooth_unit(aux[0])
                cos_eb = float((eb1 * t_b).sum(-1).abs().mean())
                extra = f" | |cos(e_B1, B)|={cos_eb:.3f}"
        print(
            f"  [{label}] params={n_p:6,d} ({n_p*2/1024:5.1f}KB) | Top1={top1:5.1f}% (TrapB={trap_b_rate:4.1f}%) | cos(D*)={cos_d:+.3f} | cos(Trap B)={cos_b:+.3f}{extra} | {time.time()-t0:.1f}s",
            flush=True,
        )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BENCH V-CONFLICT NESTED-V] device={device} (ZERO Softmax, Strictly Unseen Random Orthogonal Vectors!)", flush=True)

    # Bench 1: 1-Hop V-Conflict on Sparse Neural Feature Basis
    run_benchmark("BENCH 1: 1-Hop V-Conflict (Sparse Concept Basis, B NOT in Input!)", lambda b, d: make_batch_bench1(b, d, None), steps=600, device=device)

    # Bench 2: 2-Hop Nested V-Conflict (Testing Sub-Expressions Written Back Into V!)
    run_benchmark("BENCH 2: 2-Hop Nested V-Conflict (A,C->B1,D1 in V; D1,E->B2,D2*)", make_batch_bench2, steps=900, device=device)

    # Bench 3: Dense Rotated V-Conflict (Random Orthogonal Q in O(64), Model MUST Learn Basis U!)
    torch.manual_seed(2026)
    Q_rot, _ = torch.linalg.qr(torch.randn(D, D, device=device))
    run_benchmark("BENCH 3: Dense Rotated V-Conflict (Random Q in O(64), Learned Basis!)", lambda b, d: make_batch_bench1(b, d, Q_rot), steps=900, device=device)


if __name__ == "__main__":
    main()
