#!/usr/bin/env python3
"""Gradient-Based Behavior Cloning Pre-Trainer for HermitCrab Object-Level Brain (`HOBJV301`).
100% BIT-EXACT parameter layout with Rust `hermitcrab_dd2_obj_brain.rs`!
Trains with AdamW + inverse-frequency combat balancing + Gaussian feature jitter (anti-memorization!)
on all 4,718 pure-pixel object-level samples from the user's real Stage-1 clear recording.
Exports `dd2_obj_bc_init.hnes` for immediate Rust multi-jitter verification & RL refinement.
"""
import math
import struct
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

D = 64
N_HEADS = 4
HD = 16
GATE_RANK = 8
OBJ_FEAT = 12
N_VIS_SLOTS = 8
RHY_DIM = 18
GUIDE_DIM = 128
N_MOVES = 9
N_SKILLS = 7
CLAMP_EPS_F = 1e-4
DYN_TAU_MIN = 0.001
DYN_TAU_MAX = 0.045
DYN_GATE_CAP = 2.0


def soft_cap64(x: torch.Tensor, r_max: float = 2.0) -> torch.Tensor:
    r = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + 1e-8)
    return x * (r_max / (r + r_max))


def smooth_unit64(x: torch.Tensor) -> torch.Tensor:
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)


def mul_8x8_normed(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # a, b: [..., 64] -> [..., 8, 8]
    c = torch.matmul(a.view(*a.shape[:-1], 8, 8), b.view(*b.shape[:-1], 8, 8)).reshape(*a.shape[:-1], 64)
    n = torch.sqrt((c * c).sum(dim=-1, keepdim=True) / 8.0 + 1e-6)
    return c / n


class HermitCrabObjBrain(nn.Module):
    """Exact PyTorch mirror of Rust `hermitcrab_dd2_obj_brain.rs` (86,674 params)."""
    def __init__(self):
        super().__init__()
        self.w_vis = nn.Parameter(torch.randn(D, OBJ_FEAT) * (0.5 / math.sqrt(OBJ_FEAT)))
        self.b_vis = nn.Parameter(torch.zeros(D))
        self.slot_pos = nn.Parameter(torch.randn(N_VIS_SLOTS, D) * 0.08)
        self.w_rhy = nn.Parameter(torch.randn(D, RHY_DIM) * (0.5 / math.sqrt(RHY_DIM)))
        self.b_rhy = nn.Parameter(torch.zeros(D))
        self.w_guide = nn.Parameter(torch.randn(D, GUIDE_DIM) * (0.5 / math.sqrt(GUIDE_DIM)))
        self.b_guide = nn.Parameter(torch.zeros(D))
        self.w_goal = nn.Parameter(torch.randn(D, D) * (0.5 / math.sqrt(D)))

        sc = 0.5 / math.sqrt(D)
        self.op0_wq = nn.Parameter(torch.randn(D, D) * sc)
        self.op0_wk = nn.Parameter(torch.randn(D, D) * sc)
        self.op0_wv = nn.Parameter(torch.randn(D, D) * sc)
        self.op0_wo = nn.Parameter(torch.randn(D, D) * sc)
        self.op0_wl = nn.Parameter(torch.randn(D, D) * sc)
        self.op0_wr = nn.Parameter(torch.randn(D, D) * sc)
        self.op0_wc = nn.Parameter(torch.randn(D, D) * sc)
        self.op0_norm = nn.Parameter(torch.ones(D))

        self.cr_wa = nn.Parameter(torch.randn(D, D) * sc)
        self.cr_wb = nn.Parameter(torch.randn(D, D) * sc)
        self.cr_q1 = nn.Parameter(torch.randn(D, D) * sc)
        self.cr_q2 = nn.Parameter(torch.randn(D, D) * sc)
        self.cr_l2 = nn.Parameter(torch.eye(D) * 0.8 + torch.randn(D, D) * 0.05)
        self.cr_r2 = nn.Parameter(torch.eye(D) * 0.8 + torch.randn(D, D) * 0.05)
        self.cr_p8 = nn.Parameter(torch.randn(8, D) * sc)
        self.cr_q8 = nn.Parameter(torch.randn(8, D) * sc)
        self.cr_gate_base = nn.Parameter(torch.tensor([0.50, 0.50], dtype=torch.float32))
        sr = math.sqrt(0.35 / math.sqrt(D * GATE_RANK))
        self.cr_ga1_u = nn.Parameter(torch.randn(D, GATE_RANK) * sr)
        self.cr_ga1_v = nn.Parameter(torch.randn(GATE_RANK, D) * sr)
        self.cr_gb1_u = nn.Parameter(torch.randn(D, GATE_RANK) * sr)
        self.cr_gb1_v = nn.Parameter(torch.randn(GATE_RANK, D) * sr)
        self.cr_ga2_u = nn.Parameter(torch.randn(D, GATE_RANK) * sr)
        self.cr_ga2_v = nn.Parameter(torch.randn(GATE_RANK, D) * sr)
        self.cr_gb2_u = nn.Parameter(torch.randn(D, GATE_RANK) * sr)
        self.cr_gb2_v = nn.Parameter(torch.randn(GATE_RANK, D) * sr)
        self.cr_fuse = nn.Parameter(torch.randn(D, D * 3) * (0.4 / math.sqrt(D * 3)))

        self.w_mv = nn.Parameter(torch.randn(N_MOVES, D) * sc)
        self.b_mv = nn.Parameter(torch.zeros(N_MOVES))
        self.w_sk = nn.Parameter(torch.randn(N_SKILLS, D) * sc)
        self.b_sk = nn.Parameter(torch.zeros(N_SKILLS))

    def _low_rank(self, u: torch.Tensor, v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        mid = x @ v.t()        # [B, R]
        out = mid @ u.t()      # [B, 64]
        return soft_cap64(out, DYN_GATE_CAP)

    def forward(self, vis_slots: torch.Tensor, rhy: torch.Tensor, guide: torch.Tensor):
        # vis_slots: [B, 8, 12], rhy: [B, 18], guide: [B, 128]
        B = vis_slots.size(0)
        sv = F.linear(vis_slots, self.w_vis, self.b_vis) + self.slot_pos.unsqueeze(0)
        sv = 0.5 * F.relu(sv).square()
        sv = soft_cap64(sv, 2.0)  # [B, 8, 64]

        sr = soft_cap64(F.linear(rhy, self.w_rhy, self.b_rhy), 2.0)          # [B, 64]
        sg = soft_cap64(F.linear(guide, self.w_guide, self.b_guide), 2.0)    # [B, 64]
        s_vecs = torch.cat([sv, sr.unsqueeze(1), sg.unsqueeze(1)], dim=1)    # [B, 10, 64]

        g_in = 0.28 * sv[:, 0] + 0.22 * sv[:, 1] + 0.18 * sv[:, 3] + 0.14 * sr + 0.18 * sg
        x0 = soft_cap64(F.linear(g_in, self.w_goal), 2.0)                    # [B, 64]

        # 1. Operator Layer 0
        q0 = F.linear(x0, self.op0_wq).view(B, N_HEADS, HD)                  # [B, 4, 16]
        ks = F.linear(s_vecs, self.op0_wk).view(B, 10, N_HEADS, HD)          # [B, 10, 4, 16]
        dots = (ks * q0.unsqueeze(1)).sum(dim=-1) / math.sqrt(HD)            # [B, 10, 4]
        alphas = F.relu(dots).square().mean(dim=-1)                          # [B, 10]
        asum = alphas.sum(dim=-1, keepdim=True)                              # [B, 1]
        w_attn = torch.where(asum > 1e-6, alphas / (asum + 1e-8), torch.zeros_like(alphas))

        vs = F.linear(s_vecs, self.op0_wv)                                   # [B, 10, 64]
        ml = F.linear(vs, self.op0_wl)
        mr = F.linear(vs, self.op0_wr)
        mc = F.linear(vs, self.op0_wc)
        x0_exp = x0.unsqueeze(1).expand(-1, 10, -1)
        pl = mul_8x8_normed(ml, x0_exp)
        pr = mul_8x8_normed(x0_exp, mr)
        pc = mul_8x8_normed(pl, mc)
        ctx_op = ((pl + pr + pc) * (1.0 / 3.0) * w_attn.unsqueeze(-1)).sum(dim=1)
        x1 = x0 + 0.5 * F.linear(ctx_op, self.op0_wo)
        rms = torch.sqrt((x1 * x1).mean(dim=-1, keepdim=True) + 1e-5)
        x1 = (x1 / rms) * self.op0_norm

        # 2. HCOM1 v3 Ephemeral 64x64 Bilateral Clamped Relay
        av = smooth_unit64(F.linear(s_vecs, self.cr_wa))                     # [B, 10, 64]
        bv = smooth_unit64(F.linear(s_vecs, self.cr_wb))                     # [B, 10, 64]
        decays = torch.tensor([0.92 ** i for i in range(10)], device=x0.device, dtype=x0.dtype).view(1, 10)
        wg = decays * (0.25 + 0.75 * (alphas / (asum + 1e-4)))               # [B, 10]
        z0 = torch.einsum("bs,bsr,bsc->brc", wg, av, bv)                     # [B, 64, 64]

        # 2-Beam Gram-Schmidt Spotlight
        b1 = smooth_unit64(F.linear(x1, self.cr_q1))
        b2_raw = F.linear(x1, self.cr_q2)
        b2 = smooth_unit64(b2_raw - (b2_raw * b1).sum(dim=-1, keepdim=True) * b1)
        u1 = torch.bmm(z0, b1.unsqueeze(2)).squeeze(2)
        u2 = torch.bmm(z0, b2.unsqueeze(2)).squeeze(2)
        z_spot = torch.bmm(u1.unsqueeze(2), b1.unsqueeze(1)) + torch.bmm(u2.unsqueeze(2), b2.unsqueeze(1))
        z_inv = 1.0 / torch.sqrt((z_spot * z_spot).sum(dim=(1, 2), keepdim=True) + CLAMP_EPS_F ** 2)

        # Stage 1 Dynamic Matrix Gate T_1(x1)
        ga1 = self._low_rank(self.cr_ga1_u, self.cr_ga1_v, x1)
        gb1 = self._low_rank(self.cr_gb1_u, self.cr_gb1_v, x1)
        s1 = F.relu(self.cr_gate_base[0] + torch.bmm(ga1.unsqueeze(2), gb1.unsqueeze(1)))
        g2_1 = 0.5 * s1.square()
        t1 = DYN_TAU_MIN + (DYN_TAU_MAX - DYN_TAU_MIN) * (g2_1 / (1.0 + g2_1))
        z1 = F.relu(z_spot * z_inv - t1).square()

        # Stage 2 U_raw = L2 @ Z_1 @ R2^T -> T_2(x1) -> Z_2
        u_raw = torch.matmul(torch.matmul(self.cr_l2.unsqueeze(0), z1), self.cr_r2.t().unsqueeze(0))
        u_inv = 1.0 / torch.sqrt((u_raw * u_raw).sum(dim=(1, 2), keepdim=True) + CLAMP_EPS_F ** 2)
        ga2 = self._low_rank(self.cr_ga2_u, self.cr_ga2_v, x1)
        gb2 = self._low_rank(self.cr_gb2_u, self.cr_gb2_v, x1)
        s2 = F.relu(self.cr_gate_base[1] + torch.bmm(ga2.unsqueeze(2), gb2.unsqueeze(1)))
        g2_2 = 0.5 * s2.square()
        t2 = DYN_TAU_MIN + (DYN_TAU_MAX - DYN_TAU_MIN) * (g2_2 / (1.0 + g2_2))
        z2 = F.relu(u_raw * u_inv - t2).square()

        # Crystallize 8x8 operator + Non-transposed reads
        m_clamp = torch.matmul(torch.matmul(self.cr_p8.unsqueeze(0), z2), self.cr_q8.t().unsqueeze(0)).reshape(B, 64)
        m_clamp = soft_cap64(m_clamp, 2.0)
        m_act = mul_8x8_normed(m_clamp, x1)
        v_fwd = soft_cap64(torch.bmm(z2.transpose(1, 2), x1.unsqueeze(2)).squeeze(2), 2.0)
        v_bwd = soft_cap64(torch.bmm(z2, x1.unsqueeze(2)).squeeze(2), 2.0)

        cat = torch.cat([m_act, v_fwd, v_bwd], dim=-1)
        x_fin = soft_cap64(x1 + 0.5 * F.linear(cat, self.cr_fuse), 2.0)
        return F.linear(x_fin, self.w_mv, self.b_mv), F.linear(x_fin, self.w_sk, self.b_sk)

    def pack_flat(self) -> torch.Tensor:
        order = [
            self.w_vis, self.b_vis, self.slot_pos, self.w_rhy, self.b_rhy, self.w_guide, self.b_guide, self.w_goal,
            self.op0_wq, self.op0_wk, self.op0_wv, self.op0_wo, self.op0_wl, self.op0_wr, self.op0_wc, self.op0_norm,
            self.cr_wa, self.cr_wb, self.cr_q1, self.cr_q2, self.cr_l2, self.cr_r2, self.cr_p8, self.cr_q8,
            self.cr_gate_base,
            self.cr_ga1_u, self.cr_ga1_v, self.cr_gb1_u, self.cr_gb1_v,
            self.cr_ga2_u, self.cr_ga2_v, self.cr_gb2_u, self.cr_gb2_v,
            self.cr_fuse, self.w_mv, self.b_mv, self.w_sk, self.b_sk,
        ]
        return torch.cat([p.detach().cpu().float().reshape(-1) for p in order], dim=0)


def load_dataset(path: Path):
    raw = path.read_bytes()
    assert raw[:8] == b"HDBC0001"
    n, = struct.unpack_from("<I", raw, 8)
    rec_bytes = 242 * 4 + 2 + 4
    vis = torch.empty((n, N_VIS_SLOTS, OBJ_FEAT), dtype=torch.float32)
    rhy = torch.empty((n, RHY_DIM), dtype=torch.float32)
    gde = torch.empty((n, GUIDE_DIM), dtype=torch.float32)
    ymv = torch.empty((n,), dtype=torch.long)
    ysk = torch.empty((n,), dtype=torch.long)
    wts = torch.empty((n,), dtype=torch.float32)
    off = 12
    for i in range(n):
        vals = struct.unpack_from("<242f", raw, off)
        vis[i] = torch.tensor(vals[:96]).view(N_VIS_SLOTS, OBJ_FEAT)
        rhy[i] = torch.tensor(vals[96:114])
        gde[i] = torch.tensor(vals[114:242])
        mv_i, sk_i, w = struct.unpack_from("<BBf", raw, off + 242 * 4)
        ymv[i] = mv_i; ysk[i] = sk_i; wts[i] = w
        off += rec_bytes
    return vis, rhy, gde, ymv, ysk, wts


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_path = Path("checkpoints/nes_dd2_hermitcrab/dd2_obj_bc_dataset.bin")
    vis, rhy, gde, ymv, ysk, wts = load_dataset(ds_path)
    n = vis.size(0)
    # 10% block-contiguous validation split (no frame leakage!)
    val_mask = torch.zeros(n, dtype=torch.bool)
    for i in range(n):
        if (i // 30) % 10 == 7:
            val_mask[i] = True
    tr_idx = (~val_mask).nonzero(as_tuple=False).squeeze(1).to(device)
    va_idx = val_mask.nonzero(as_tuple=False).squeeze(1).to(device)

    vis, rhy, gde = vis.to(device), rhy.to(device), gde.to(device)
    ymv, ysk, wts = ymv.to(device), ysk.to(device), wts.to(device)

    model = HermitCrabObjBrain().to(device)
    flat_n = model.pack_flat().numel()
    print(f"[OBJ-BC] loaded n={n} (tr={tr_idx.numel()}, va={va_idx.numel()}) | params={flat_n} (~{flat_n*2/1024:.1f} KB FP16) | dev={device}", flush=True)

    # Inverse-frequency class weights (balanced so rare Up-ladder, punches & hurricane kicks shine!)
    mv_cnt = torch.bincount(ymv[tr_idx], minlength=N_MOVES).float().clamp(min=1.0)
    mv_w = (mv_cnt.sum() / (N_MOVES * mv_cnt)).pow(0.45).clamp(0.4, 3.5).to(device)
    sk_cnt = torch.bincount(ysk[tr_idx], minlength=N_SKILLS).float().clamp(min=1.0)
    sk_w = (sk_cnt.sum() / (N_SKILLS * sk_cnt)).pow(0.42).clamp(0.35, 4.0).to(device)
    sk_w[5] = 0.0  # no human Knee Smash labels in BC, let RL explore it freely later!

    opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=0.008)
    epochs = 150
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    best_sc, best_sd = -1.0, None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = tr_idx[torch.randperm(tr_idx.numel(), device=device)]
        lsum, st = 0.0, 0
        for s in range(0, perm.numel(), 256):
            bi = perm[s:s+256]
            # Anti-memorization Gaussian jitter on object coordinates!
            xv = vis[bi] + torch.randn_like(vis[bi]) * 0.03
            xr = rhy[bi] + torch.randn_like(rhy[bi]) * 0.02
            xg = gde[bi]
            ml, sl = model(xv, xr, xg)
            lm = (F.cross_entropy(ml, ymv[bi], weight=mv_w, reduction="none", label_smoothing=0.03) * wts[bi]).sum() / (wts[bi].sum() + 1e-6)
            ls = (F.cross_entropy(sl, ysk[bi], weight=sk_w, reduction="none", label_smoothing=0.03) * wts[bi]).sum() / (wts[bi].sum() + 1e-6)
            loss = lm + 1.25 * ls
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            lsum += float(loss.item()); st += 1
        sched.step()

        if ep in (1, 20, 40, 60, 80, 100, epochs):
            model.eval()
            with torch.no_grad():
                ml, sl = model(vis[va_idx], rhy[va_idx], gde[va_idx])
                m_acc = float((ml.argmax(-1) == ymv[va_idx]).float().mean().item())
                s_acc = float((sl.argmax(-1) == ysk[va_idx]).float().mean().item())
                pos = (ysk[va_idx] > 0)
                s_rec = float((sl[pos].argmax(-1) == ysk[va_idx][pos]).float().mean().item()) if pos.any() else 0.0
                sc = 0.55 * m_acc + 0.25 * s_acc + 0.20 * s_rec
                if sc > best_sc:
                    best_sc = sc
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"ep {ep:3d}/{epochs} ({time.time()-t0:4.1f}s) | loss={lsum/max(1,st):.4f} | val_mv={m_acc*100:.1f}% | val_sk={s_acc*100:.1f}% | val_atk_rec={s_rec*100:.1f}%", flush=True)

    if best_sd is not None:
        model.load_state_dict(best_sd)
    flat = model.pack_flat().tolist()
    out_p = Path("checkpoints/nes_dd2_hermitcrab/dd2_obj_bc_init.hnes")
    with out_p.open("wb") as f:
        f.write(b"HOBJV301")
        f.write(struct.pack("<I", len(flat)))
        f.write(struct.pack(f"<{len(flat)}f", *flat))
    print(f"[DONE] Saved {out_p} ({out_p.stat().st_size/1024:.1f} KB FP32 / {len(flat)*2/1024:.1f} KB FP16) | best_sc={best_sc*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
