#!/usr/bin/env python3
"""V6 Step-2 Dual Static+Dynamic 30-FPS Visual-Clause Hippocampus (`HCW-Clause30-Dual`, wire magic `HSEQW002`).

100% Pure Pixels, ZERO WRAM, ZERO Softmax, ZERO Manual Cliff/HUD/Map Cheats!
Unifies BOTH halves of vision inside ONE lightweight `~760 KB` FP16 organ (`~18 ms` pure CPU per 0.20s clause):
  1. Dynamic Inter-Frame Branch (warm-started from `hcw_clause30.pt`):
     - Feature-space "去成分找不同" `Y_{C,k} = (I - M_bg(B)) @ G_k` (color-inversion invariant, strips 97% static bg!)
     - Anti-symmetric 3x3 local dot-product motion matching at 2px/4px/8px + ordered 8x8 temporal operator fold
     - Outputs 4 dynamic slots `[h_last, d_net, s_peak, m_slot]` + `z_dyn (128D HCE1 v7)` + `mv9/sk7/rev/disp/blk`
  2. Static Intra-Image Spatial-Semantic Branch (NEW! Runs ONCE on latest frame `g_mid[:, -1]` -> <0.7 ms CPU!):
     - Explicit `CoordXY` + 2 stride-2 ConvRMS blocks (`30x32x66 -> 15x16x80 -> 8x8x96`) -> `4x4x96` spatial cells
     - 4 learned spatial-semantic environment tokens `s_env[4x64]` (ladders, cliffs, enemies, HUD HP!)
     - Intra-Image 25% Masked-Cell JEPA self-supervision (training-only, 0 runtime cost!)
     - Grounded on 3,327 Eagle-Eyed Qwen4 pure-visual pairs (strict temporal-block split: train/val/unseen blind!)
     - Outputs `z_static (128D HCE1 v7)` + `scene(7), enemy(5), ladder(4), cliff(4), hp(9), lives(5), events(5), vloss(1)`
  3. Unified Visual-Clause Output:
     - `rel_slots[8x64]` = `[s_env_0..3 (static intra-image), h_last, d_net, s_peak, m_slot (dynamic inter-frame)]`
     - `z_static (128D)` + `z_dyn (128D)` + `z_clause = smooth_unit(z_static + z_dyn)` ALL in frozen `HCE1 v7` sphere!
"""
import argparse
import json
import math
import struct
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_dd2_visual_commonsense_a100 import load_image_tensor_128x120
from train_hcw_action_seq6 import (
    D, SEM_DIM, MV9_NAMES, SK7_NAMES,
    ConvRMSBlock, FastMultiScaleStem, HCWActionSeqV5Hippocampus,
    soft_cap64, smooth_unit, mul_8x8_normed, local_dot_motion_13,
    load_hseq6, build_pure_physical_action_sentence, augment_frames_batch,
)
from train_vision_hippo_a100 import FrozenHCE1Encoder


class HCWClause30DualHippocampus(nn.Module):
    """Unified Static+Dynamic 30-FPS Visual-Clause Hippocampus (`HSEQW002`, ~760 KB FP16, ZERO Softmax!)."""
    def __init__(self):
        super().__init__()
        # Shared stroke-preserving stem (runs on all 6 frames, rayon-parallel in Rust!)
        self.stem = FastMultiScaleStem()

        # --- Branch A: Dynamic Inter-Frame "去成分找不同" + Anti-Sym Dot + 8x8 Temporal Fold ---
        self.bg_op = nn.Linear(D, D)
        self.fg_gate = nn.Linear(D * 2, 1)
        self.step_proj = nn.Linear(D * 2 + 39 + 5, D)
        self.anchor_proj = nn.Linear(D * 2, D)
        self.fold_ml = nn.Linear(D * 2, D)
        self.fold_mr = nn.Linear(D * 2, D)
        self.fold_in = nn.Linear(D * 2, D)
        self.temp_sal = nn.Linear(D * 2, 1)

        self.dot_dim = 39 * 2 + 13  # 91
        self.motion_fc = nn.Linear(D * 4 + self.dot_dim, D)

        self.sem_fc1 = nn.Linear(D * 6 + self.dot_dim, 192)
        self.sem_fc2 = nn.Linear(192, SEM_DIM)

        self.head_inv_mv9 = nn.Linear(D * 6 + self.dot_dim, 9)
        self.head_inv_sk7 = nn.Linear(D * 6 + self.dot_dim, 7)
        self.head_rev_dir = nn.Linear(D * 4 + self.dot_dim, 2)
        self.head_cf_disp = nn.Linear(D * 4 + self.dot_dim, 4)
        self.head_walk_blk = nn.Linear(D * 4 + self.dot_dim, 2)
        # Training-only dynamic auxiliary heads (NOT exported to runtime wire format)
        self.head_cf_cell = nn.Linear(D * 2, 1)
        self.act_embed = nn.Linear(16, D)
        self.fwd_op_l = nn.Linear(D, D)
        self.fwd_op_r = nn.Linear(D, D)
        self.fwd_cell_map = nn.Linear(D * 2, 1)

        # --- Branch B: Static Intra-Image Spatial-Semantic Relations (runs ONCE on latest frame!) ---
        self.sc4 = ConvRMSBlock(D + 2, 80, k=3, stride=2, pad=1)  # 30x32x66 -> 15x16x80
        self.sc5 = ConvRMSBlock(80, 96, k=3, stride=2, pad=1)     # 15x16x80 -> 8x8x96 -> avg2 -> 4x4x96
        self.env_pool = nn.Parameter(torch.randn(4, 16) * (0.5 / math.sqrt(16)))
        self.env_proj = nn.Linear(96, D)
        self.env_pos = nn.Parameter(torch.randn(4, D) * 0.08)

        self.env_fc1 = nn.Linear(96 * 3, 128)  # [global_mean(96), global_max(96), bottom_HUD_row(96)]
        self.env_sem = nn.Linear(128, SEM_DIM) # 128D static scene description in frozen HCE1 v7 sphere!
        self.head_scene = nn.Linear(128, 7)
        self.head_enemy = nn.Linear(128, 5)
        self.head_ladder = nn.Linear(128, 4)
        self.head_cliff = nn.Linear(128, 4)
        self.head_hp = nn.Linear(128, 9)
        self.head_lives = nn.Linear(128, 5)
        self.head_events = nn.Linear(128 + D, 5)  # [h_env(128), diff_g_mean(64)]
        self.head_vloss = nn.Linear(128 + D, 1)

        # Training-only Intra-Image Masked-Cell JEPA predictor (4x4x96 -> 4x4x96)
        self.jepa_nbr = nn.Conv2d(96, 96, kernel_size=3, padding=1)
        # Training-only spatial-semantic slot supervision on s_env[0..3] (NOT exported to HSEQW002!)
        self.aux_senv_scene = nn.Linear(D, 7)
        self.aux_senv_ladder = nn.Linear(D, 4)
        self.aux_senv_cliff = nn.Linear(D, 4)
        self.aux_senv_enemy = nn.Linear(D, 5)

        ys = torch.linspace(-1.0, 1.0, 30).view(1, 1, 30, 1).expand(1, 1, 30, 32)
        xs = torch.linspace(-1.0, 1.0, 32).view(1, 1, 1, 32).expand(1, 1, 30, 32)
        self.register_buffer("grid_xy", torch.cat([xs, ys], dim=1), persistent=False)

    def encode_static_from_gmid(self, g_first: torch.Tensor, g_last: torch.Tensor, run_jepa: bool = False):
        """Static intra-image spatial-semantic branch on latest frame `g_last [B, 64, 30, 32]` + coarse diff."""
        B = g_last.size(0)
        xy = self.grid_xy.expand(B, -1, -1, -1)
        x_in = torch.cat([g_last, xy], dim=1)  # [B, 66, 30, 32]
        f8 = self.sc5(self.sc4(x_in))          # [B, 96, 8, 8]
        f4 = F.avg_pool2d(f8, kernel_size=2, stride=2)  # [B, 96, 4, 4] (exact 2x2 avg pool for clean Rust 0-bit!)
        cells = f4.view(B, 96, 16).transpose(1, 2)      # [B, 16, 96]

        pooled = torch.einsum("kn,bnc->bkc", self.env_pool, cells)  # [B, 4, 96]
        s_env = soft_cap64(0.5 * F.relu(self.env_proj(pooled) + self.env_pos.unsqueeze(0)).square(), 2.0)  # [B, 4, 64]

        g_mean = cells.mean(dim=1)              # [B, 96]
        g_max = cells.max(dim=1).values         # [B, 96]
        g_hud = f4[:, :, 3, :].mean(dim=-1)     # [B, 96] bottom HUD row (HP, lives, score!)
        h_env = F.relu(self.env_fc1(torch.cat([g_mean, g_max, g_hud], dim=-1)))  # [B, 128]
        z_static = smooth_unit(self.env_sem(h_env))  # [B, 128] in HCE1 v7 sphere!

        diff_g = (g_last - g_first).mean(dim=(2, 3))  # [B, 64]
        ev_in = torch.cat([h_env, diff_g], dim=-1)    # [B, 192]
        vl_raw = self.head_vloss(ev_in).squeeze(-1)
        vloss = vl_raw / (1.0 + vl_raw.abs())

        l_jepa = None
        if run_jepa:
            mask = (torch.rand((B, 1, 4, 4), device=f4.device) > 0.25).float()
            f4_rec = F.relu(self.jepa_nbr(f4 * mask))
            inv_m = 1.0 - mask
            l_jepa = ((f4_rec - f4.detach()).pow(2) * inv_m).sum() / (inv_m.sum() * 96.0 + 1e-5)

        return {
            "s_env": s_env,
            "senv_scene": self.aux_senv_scene(s_env[:, 0]),
            "senv_ladder": self.aux_senv_ladder(s_env[:, 1]),
            "senv_cliff": self.aux_senv_cliff(s_env[:, 2]),
            "senv_enemy": self.aux_senv_enemy(s_env[:, 3]),
            "z_static": z_static,
            "scene": self.head_scene(h_env),
            "enemy": self.head_enemy(h_env),
            "ladder": self.head_ladder(h_env),
            "cliff": self.head_cliff(h_env),
            "hp": self.head_hp(h_env),
            "lives": self.head_lives(h_env),
            "events": self.head_events(ev_in),
            "vloss": vloss,
            "l_jepa": l_jepa,
        }

    def encode_static_pair(self, p0: torch.Tensor, p1: torch.Tensor, run_jepa: bool = False):
        """Encode a 2-frame `(prev, curr)` pair through the EXACT SAME stem + static branch."""
        B = p0.size(0)
        both = torch.stack([p0, p1], dim=1).reshape(B * 2, 3, 120, 128)
        _, f2 = self.stem(both)
        gm = f2.view(B, 2, D, 30, 32)
        return self.encode_static_from_gmid(gm[:, 0], gm[:, 1], run_jepa=run_jepa)

    def encode_clause(self, frames: torch.Tensor):
        """Full 6-frame 0.20s (30-FPS) Dual Static+Dynamic Visual Clause forward!"""
        B, K, C, H, W = frames.shape
        f1_all, f2_all = self.stem(frames.reshape(B * K, C, H, W))
        g_fine = f1_all.view(B, K, 16, 60, 64)
        g_mid = f2_all.view(B, K, D, 30, 32)

        # --- Branch B: Static intra-image spatial semantics (runs ONCE on latest frame!) ---
        st_out = self.encode_static_from_gmid(g_mid[:, 0], g_mid[:, -1], run_jepa=False)

        # --- Branch A: Dynamic inter-frame "去成分找不同" + Anti-Sym Dot + 8x8 Temporal Fold ---
        g_perm = g_mid.permute(0, 1, 3, 4, 2)
        bg = g_perm.mean(dim=1)
        m_bg = soft_cap64(self.bg_op(bg), 1.5)
        eye8 = torch.eye(8, device=frames.device).view(1, 1, 1, 1, 64)
        yc = soft_cap64(mul_8x8_normed((eye8 - m_bg.unsqueeze(1)).expand(-1, K, -1, -1, -1), g_perm), 2.0)
        diff_bg = (g_perm - bg.unsqueeze(1)).abs()

        fg_logits = self.fg_gate(torch.cat([yc, diff_bg], dim=-1)).permute(0, 1, 4, 2, 3)
        fg_prob = torch.sigmoid(fg_logits)
        fg_e = F.relu(fg_logits + 0.5).square()
        yc_chw = yc.permute(0, 1, 4, 2, 3)

        bg_fine = g_fine.mean(dim=1, keepdim=True)
        fg_fine = g_fine - bg_fine
        w_fine_all = F.interpolate(fg_e.reshape(B * K, 1, 30, 32), size=(60, 64), mode="nearest").view(B, K, 1, 60, 64)

        g0_flat = g_perm[:, 0].reshape(B, 960, D)
        gl_flat = g_perm[:, -1].reshape(B, 960, D)
        u0 = soft_cap64(self.anchor_proj(torch.cat([g0_flat.mean(dim=1), g0_flat.max(dim=1).values], dim=-1)), 2.0)
        u_last = soft_cap64(self.anchor_proj(torch.cat([gl_flat.mean(dim=1), gl_flat.max(dim=1).values], dim=-1)), 2.0)
        g0_8x8 = F.adaptive_avg_pool2d(g_mid[:, 0], (8, 8)).flatten(2).transpose(1, 2)

        xy = self.grid_xy.unsqueeze(1)
        fg_sum = fg_e.sum(dim=(3, 4)) + 1e-4
        fg_cx = (fg_e * xy[:, :, 0:1]).sum(dim=(3, 4)) / fg_sum
        fg_cy = (fg_e * xy[:, :, 1:2]).sum(dim=(3, 4)) / fg_sum
        fg_mag_k = diff_bg.mean(dim=(2, 3, 4)).unsqueeze(-1) * 10.0

        h = u0
        step_feats, sal_scores, cf_map_preds, fg_aux_preds, dot_motions = [], [], [], [], []
        for k in range(1, K):
            w_mid_pair = fg_e[:, k - 1] + fg_e[:, k] + diff_bg[:, k].mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
            w_fine_pair = w_fine_all[:, k - 1] + w_fine_all[:, k] + (g_fine[:, k] - g_fine[:, k - 1]).abs().mean(dim=1, keepdim=True)
            dm_2px = local_dot_motion_13(fg_fine[:, k - 1], fg_fine[:, k], w_fine_pair, rad=1)
            dm_4px = local_dot_motion_13(yc_chw[:, k - 1], yc_chw[:, k], w_mid_pair, rad=1)
            dm_8px = local_dot_motion_13(yc_chw[:, k - 1], yc_chw[:, k], w_mid_pair, rad=2)
            dm_k = torch.cat([dm_2px, dm_4px, dm_8px], dim=-1)
            dot_motions.append(dm_k)

            wk = fg_e[:, k] / (fg_e[:, k].sum(dim=(2, 3), keepdim=True) + 1e-4)
            fg_tok = (yc_chw[:, k] * wk).sum(dim=(2, 3))
            dtok = ((yc_chw[:, k] - yc_chw[:, k - 1]) * wk).sum(dim=(2, 3))
            kin = torch.cat([
                (fg_cx[:, k] - fg_cx[:, k - 1]) * 6.0,
                (fg_cy[:, k] - fg_cy[:, k - 1]) * 6.0,
                fg_cx[:, k], fg_cy[:, k], fg_mag_k[:, k],
            ], dim=-1)
            mk = soft_cap64(self.step_proj(torch.cat([fg_tok, dtok, dm_k, kin], dim=-1)), 2.0)

            pair_k = torch.cat([mk, h], dim=-1)
            ml = soft_cap64(self.fold_ml(pair_k), 1.5)
            mr = soft_cap64(self.fold_mr(pair_k), 1.5)
            add_k = soft_cap64(self.fold_in(pair_k), 1.5)
            h = soft_cap64(mul_8x8_normed(ml, h) + mul_8x8_normed(h, mr) + add_k, 2.0)
            step_feats.append(h)
            sal_scores.append(F.relu(self.temp_sal(pair_k)).square())

            yc_8x8 = F.adaptive_avg_pool2d(yc_chw[:, k], (8, 8)).flatten(2).transpose(1, 2)
            h_exp = h.unsqueeze(1).expand(-1, 64, -1)
            cf_map_preds.append(torch.sigmoid(self.head_cf_cell(torch.cat([yc_8x8, h_exp], dim=-1))).squeeze(-1))
            fg_aux_preds.append(F.adaptive_avg_pool2d(fg_prob[:, k], (8, 8)).flatten(1))

        w_e2e = fg_e[:, 0] + fg_e[:, -1] + (g_mid[:, -1] - g_mid[:, 0]).abs().mean(dim=1, keepdim=True)
        dm_e2e = local_dot_motion_13(yc_chw[:, 0], yc_chw[:, -1], w_e2e, rad=1)
        dm_stack = torch.stack(dot_motions, dim=1)
        half = (K - 1) // 2
        dot_summary = torch.cat([dm_stack[:, :half].mean(dim=1), dm_stack[:, half:].mean(dim=1), dm_e2e], dim=-1)

        step_stack = torch.stack(step_feats, dim=1)
        sal_stack = torch.stack(sal_scores, dim=1)
        sal_w = sal_stack / (sal_stack.sum(dim=1, keepdim=True) + 1e-4)
        s_peak = soft_cap64((step_stack * sal_w).sum(dim=1), 2.0)

        h_last = h
        d_net = soft_cap64(h_last - u0, 2.0)
        m_slot = soft_cap64(self.motion_fc(torch.cat([u0, h_last, d_net, s_peak, dot_summary], dim=-1)), 2.0)

        dyn_6 = torch.stack([u0, h_last, d_net, s_peak, m_slot, u_last], dim=1)
        flat6_m = torch.cat([dyn_6.reshape(B, D * 6), dot_summary], dim=-1)
        flat4_m = torch.cat([h_last, d_net, s_peak, m_slot, dot_summary], dim=-1)
        z_dyn = smooth_unit(self.sem_fc2(F.relu(self.sem_fc1(flat6_m))))

        # Unified 8x64D Visual-Clause Relation Slots: 4 static spatial-semantic + 4 dynamic motion-action!
        dyn_4 = torch.stack([h_last, d_net, s_peak, m_slot], dim=1)
        rel_slots_8 = torch.cat([st_out["s_env"], dyn_4], dim=1)  # [B, 8, 64]
        z_clause = smooth_unit(st_out["z_static"] + z_dyn)        # [B, 128]

        out = {
            "rel_slots": rel_slots_8,
            "z_static": st_out["z_static"],
            "z_dyn": z_dyn,
            "z_clause": z_clause,
            "u0": u0,
            "cells0": g0_8x8,
            "inv_mv9": self.head_inv_mv9(flat6_m),
            "inv_sk7": self.head_inv_sk7(flat6_m),
            "rev_dir": self.head_rev_dir(flat4_m),
            "cf_disp": self.head_cf_disp(flat4_m),
            "walk_blk": self.head_walk_blk(flat4_m),
            "cf_maps": torch.stack(cf_map_preds, dim=1),
            "fg_aux": torch.stack(fg_aux_preds, dim=1),
        }
        for k in ("scene", "enemy", "ladder", "cliff", "hp", "lives", "events", "vloss"):
            out[k] = st_out[k]
        return out

    def forward_world_5step(self, u0: torch.Tensor, cells0: torch.Tensor, a16: torch.Tensor):
        ae = soft_cap64(self.act_embed(a16), 1.5)
        ml = soft_cap64(self.fwd_op_l(ae), 1.5)
        mr = soft_cap64(self.fwd_op_r(ae), 1.5)
        h = u0
        preds = []
        for _ in range(5):
            h = soft_cap64(mul_8x8_normed(ml, h) + mul_8x8_normed(h, mr) + 0.25 * ae, 2.0)
            h_exp = h.unsqueeze(1).expand(-1, 64, -1)
            preds.append(torch.sigmoid(self.fwd_cell_map(torch.cat([cells0, h_exp], dim=-1))).squeeze(-1))
        return torch.stack(preds, dim=1)


def export_hseq2_fp16_and_parity(model: HCWClause30DualHippocampus, out_hseq: Path, frames_u8: torch.Tensor, pick_idxs: list[int]):
    """Export `HCW-Clause30-Dual` to FP16 binary `HSEQW002` + golden parity `HSEQP002`."""
    out_hseq.parent.mkdir(parents=True, exist_ok=True)
    m = model.cpu().eval()
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(p.half().float())

    def wf16(f, t: torch.Tensor):
        arr = t.detach().cpu().contiguous().half()
        f.write(struct.pack(f"<{arr.numel()}e", *arr.float().reshape(-1).tolist()))

    def w_conv(f, blk: ConvRMSBlock):
        wf16(f, blk.conv.weight); wf16(f, blk.conv.bias); wf16(f, blk.norm.view(-1))

    def w_lin(f, lin: nn.Linear):
        wf16(f, lin.weight); wf16(f, lin.bias)

    with out_hseq.open("wb") as f:
        f.write(b"HSEQW002")
        # Stem + Dynamic Branch (exact order as HSEQW001)
        w_conv(f, m.stem.c1); w_conv(f, m.stem.c2); w_conv(f, m.stem.c3)
        w_lin(f, m.bg_op); w_lin(f, m.fg_gate)
        w_lin(f, m.step_proj); w_lin(f, m.anchor_proj)
        w_lin(f, m.fold_ml); w_lin(f, m.fold_mr); w_lin(f, m.fold_in); w_lin(f, m.temp_sal)
        w_lin(f, m.motion_fc); w_lin(f, m.sem_fc1); w_lin(f, m.sem_fc2)
        w_lin(f, m.head_inv_mv9); w_lin(f, m.head_inv_sk7)
        w_lin(f, m.head_rev_dir); w_lin(f, m.head_cf_disp); w_lin(f, m.head_walk_blk)
        # Static Intra-Image Branch
        w_conv(f, m.sc4); w_conv(f, m.sc5)
        wf16(f, m.env_pool); w_lin(f, m.env_proj); wf16(f, m.env_pos)
        w_lin(f, m.env_fc1); w_lin(f, m.env_sem)
        w_lin(f, m.head_scene); w_lin(f, m.head_enemy); w_lin(f, m.head_ladder)
        w_lin(f, m.head_cliff); w_lin(f, m.head_hp); w_lin(f, m.head_lives)
        w_lin(f, m.head_events); w_lin(f, m.head_vloss)
    print(f"[EXPORT-HSEQW002] Wrote {out_hseq} ({out_hseq.stat().st_size/1024:.1f} KB FP16)", flush=True)

    par_p = out_hseq.with_suffix(".parity.bin")
    with par_p.open("wb") as f:
        f.write(b"HSEQP002")
        f.write(struct.pack("<I", len(pick_idxs)))
        with torch.no_grad():
            for idx in pick_idxs:
                fr_u8 = frames_u8[idx]
                out = m.encode_clause(fr_u8.unsqueeze(0).float() / 255.0)
                f.write(struct.pack("<I", idx))
                f.write(bytes(fr_u8.contiguous().view(-1).tolist()))
                for arr in [
                    out["rel_slots"][0].reshape(-1),  # 512
                    out["z_static"][0],               # 128
                    out["z_dyn"][0],                  # 128
                    out["z_clause"][0],               # 128
                    out["scene"][0],                  # 7
                    out["enemy"][0],                  # 5
                    out["ladder"][0],                 # 4
                    out["cliff"][0],                  # 4
                    out["hp"][0],                     # 9
                    out["lives"][0],                  # 5
                    out["events"][0],                 # 5
                    out["vloss"].view(1),             # 1
                    out["inv_mv9"][0],                # 9
                    out["inv_sk7"][0],                # 7
                ]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
    print(f"[EXPORT-HSEQW002] Wrote golden parity {par_p} ({par_p.stat().st_size/1024:.1f} KB)", flush=True)


def mild_static_aug(p0: torch.Tensor, p1: torch.Tensor):
    """Color-preserving brightness/contrast jitter for static semantics (preserves blue Billy vs red Boss & yellow ladders!)."""
    B = p0.size(0)
    gain = 0.90 + 0.20 * torch.rand((B, 1, 1, 1), device=p0.device)
    bias = -0.04 + 0.08 * torch.rand((B, 1, 1, 1), device=p0.device)
    return (p0 * gain + bias).clamp(0.0, 1.0), (p1 * gain + bias).clamp(0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clause-bin", required=True)
    ap.add_argument("--qwen4-dir", required=True)
    ap.add_argument("--qwen4-jsonl", required=True)
    ap.add_argument("--extra-ask-jsonl", default="")
    ap.add_argument("--extra-frames-dir", default="")
    ap.add_argument("--extra-blindspot-jsonl", default="")
    ap.add_argument("--extra-blindspot-dir", default="")
    ap.add_argument("--hce1", required=True)
    ap.add_argument("--init-dyn-pt", default="")
    ap.add_argument("--init-dual-pt", default="")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--out-pt", required=True)
    ap.add_argument("--out-hseq", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load 30-FPS counterfactual action clauses (4,800 clips)
    splits, zones, mv9, sk7, cf_vec, cf_maps, frames_u8 = load_hseq6(Path(args.clause_bin))
    N_c = splits.size(0)
    disp_norm = torch.sqrt(cf_vec[:, 0].square() + cf_vec[:, 1].square())
    is_walk = (sk7 == 0) & (mv9 > 0)
    y_moved = ((disp_norm >= 0.010) | (cf_vec[:, 2] >= 0.010)).long()
    is_walk_moved = is_walk & (y_moved == 1)
    is_active = cf_vec[:, 2] >= 0.004

    hce1 = FrozenHCE1Encoder(Path(args.hce1), device)
    sents_c = [build_pure_physical_action_sentence(int(mv9[i]), int(sk7[i]), float(cf_vec[i, 0]), float(cf_vec[i, 1]), float(cf_vec[i, 2])) for i in range(N_c)]
    u_sents_c = sorted(set(sents_c))
    s2i_c = {s: i for i, s in enumerate(u_sents_c)}
    y_sent_c = torch.tensor([s2i_c[s] for s in sents_c], dtype=torch.long)
    emb_map_c = hce1.encode_queries(u_sents_c)
    u_embs_c = torch.stack([emb_map_c[s] for s in u_sents_c], dim=0).to(device)
    y_txt_c = torch.stack([emb_map_c[s] for s in sents_c], dim=0)

    tr_c = torch.nonzero(splits == 0, as_tuple=False).squeeze(-1)
    va_c = torch.nonzero(splits == 1, as_tuple=False).squeeze(-1)
    be_c = torch.nonzero(splits == 2, as_tuple=False).squeeze(-1)
    bh_c = torch.nonzero(splits == 3, as_tuple=False).squeeze(-1)

    # 2. Load Qwen4 Eagle-Eyed pure-visual commonsense pairs (3,249 + 78 online ASK_TEACHER!)
    qdir = Path(args.qwen4_dir)
    fdir = qdir / "frames"
    recs = [json.loads(l) for l in Path(args.qwen4_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if "qwen4" in r]
    recs.sort(key=lambda r: r["id"])
    for r in recs:
        r["_fdir"] = fdir; r["_is_ask"] = False
    n_ask = 0
    if args.extra_ask_jsonl and Path(args.extra_ask_jsonl).exists():
        efdir = Path(args.extra_frames_dir) if args.extra_frames_dir else Path(args.extra_ask_jsonl).parent
        extra = [json.loads(l) for l in Path(args.extra_ask_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
        extra = [r for r in extra if "qwen4" in r]
        for r in extra:
            r["_fdir"] = efdir; r["_is_ask"] = True
        recs.extend(extra)
        n_ask = len(extra)
    n_bs = 0
    if args.extra_blindspot_jsonl and Path(args.extra_blindspot_jsonl).exists():
        bfdir = Path(args.extra_blindspot_dir) if args.extra_blindspot_dir else Path(args.extra_blindspot_jsonl).parent / "frames"
        bs_recs = [json.loads(l) for l in Path(args.extra_blindspot_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
        bs_recs = [r for r in bs_recs if "qwen4" in r]
        for r in bs_recs:
            r["_fdir"] = bfdir; r["_is_ask"] = False
        recs.extend(bs_recs)
        n_bs = len(bs_recs)
    N_q = len(recs)
    print(f"[DUAL-DATA] 30-FPS clauses={N_c} | Qwen4 static pairs={N_q} (base={N_q-n_ask-n_bs}, ask={n_ask}, blindspot={n_bs})", flush=True)

    # Encode Qwen4 Chinese descriptions directly into the SAME frozen HCE1 v7 128D unit sphere!
    q_texts = [f"{r['qwen4']['scene_zh']} {r['qwen4']['consequence_zh']}" for r in recs]
    q_emb_map = hce1.encode_queries(q_texts)
    y_txt_q = torch.stack([q_emb_map[t] for t in q_texts], dim=0)
    del hce1

    t_ld = time.time()
    P0_q = torch.empty((N_q, 3, 120, 128), dtype=torch.uint8)
    P1_q = torch.empty((N_q, 3, 120, 128), dtype=torch.uint8)
    y_scene = torch.empty(N_q, dtype=torch.long)
    y_enemy = torch.empty(N_q, dtype=torch.long)
    y_lad = torch.empty(N_q, dtype=torch.long)
    y_cliff = torch.empty(N_q, dtype=torch.long)
    y_hp = torch.empty(N_q, dtype=torch.long)
    y_lives = torch.empty(N_q, dtype=torch.long)
    y_ev = torch.empty((N_q, 5), dtype=torch.float32)
    y_vloss = torch.empty(N_q, dtype=torch.float32)
    for i, r in enumerate(recs):
        fd = r["_fdir"]
        P0_q[i] = (load_image_tensor_128x120(fd / r["prev"]) * 255.0).round().to(torch.uint8)
        P1_q[i] = (load_image_tensor_128x120(fd / r["curr"]) * 255.0).round().to(torch.uint8)
        q = r["qwen4"]
        y_scene[i] = q["scene_type"]; y_enemy[i] = q["enemy_dir"]
        y_lad[i] = q["ladder_dir"]; y_cliff[i] = q["cliff_danger"]
        y_hp[i] = q["hud_hp"]; y_lives[i] = q["hud_lives"]
        y_ev[i] = torch.tensor([q["ev_hit"], q["ev_hurt"], q["ev_die"], q["ev_wall_stuck"], q["ev_climb"]], dtype=torch.float32)
        vl_raw = float(q["visual_loss"])
        if vl_raw < -10.0:
            y_vloss[i] = -99.0
        else:
            stall_l = float(r.get("stall_loss", 0.0)) if r["_is_ask"] else 0.0
            y_vloss[i] = max(-1.0, min(1.0, max(vl_raw, stall_l)))
    print(f"[DUAL-DATA] Loaded {N_q} Qwen4 frame pairs in {time.time()-t_ld:.1f}s", flush=True)

    # Strict temporal-block anti-leakage split for Qwen4 pairs! Original `te_q` is NEVER modified!
    by_src = {}
    for i, r in enumerate(recs):
        by_src.setdefault(r["src"], []).append(i)
    tr_q, va_q, te_q, va_bs = [], [], [], []
    for src, idxs in by_src.items():
        m = len(idxs)
        if src == "ask_teacher_online":
            cut = max(1, int(m * 0.85))
            tr_q.extend(idxs[:cut] * 3)
            va_q.extend(idxs[cut:])
        elif src == "eye_v2_blindspot":
            # Stratified-by-cat 85/15 split so every blind-spot category appears in both train and va_bs!
            by_cat = {}
            for ii in idxs:
                by_cat.setdefault(recs[ii].get("cat", "misc"), []).append(ii)
            for _, cidxs in by_cat.items():
                cut = max(1, int(len(cidxs) * 0.85))
                tr_q.extend(cidxs[:cut] * 2)
                va_bs.extend(cidxs[cut:])
        else:
            tr_q.extend(idxs[:int(m * 0.75)])
            va_q.extend(idxs[int(m * 0.75):int(m * 0.85)])
            te_q.extend(idxs[int(m * 0.85):])
    tr_q = torch.tensor(tr_q, dtype=torch.long)
    va_q = torch.tensor(va_q, dtype=torch.long)
    te_q = torch.tensor(te_q, dtype=torch.long)
    va_bs = torch.tensor(va_bs, dtype=torch.long)
    print(f"[SPLITS] clauses tr={len(tr_c)} va={len(va_c)} b_exp={len(be_c)} b_hum={len(bh_c)} | qwen4 tr={len(tr_q)} va={len(va_q)} blind_te={len(te_q)} bs_val={len(va_bs)}", flush=True)

    model = HCWClause30DualHippocampus().to(device)
    if args.init_dual_pt and Path(args.init_dual_pt).exists():
        ck = torch.load(args.init_dual_pt, map_location="cpu")
        sd = ck["state_dict"] if "state_dict" in ck else ck
        miss, unexp = model.load_state_dict(sd, strict=False)
        print(f"[WARM-START-DUAL] Loaded full dual weights from {args.init_dual_pt} (new_aux_keys={len(miss)}, unexp={len(unexp)})", flush=True)
    elif args.init_dyn_pt and Path(args.init_dyn_pt).exists():
        ck = torch.load(args.init_dyn_pt, map_location="cpu")
        sd = ck["state_dict"] if "state_dict" in ck else ck
        miss, unexp = model.load_state_dict(sd, strict=False)
        print(f"[WARM-START] Loaded dynamic stem/branch from {args.init_dyn_pt} (new_static_keys={len(miss)}, unexp={len(unexp)})", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL HCWClause30DualHippocampus] total_params={n_params:,} (~{n_params*2/1024:.1f} KB FP16 incl. train-only aux)", flush=True)

    # Gentle LR on warm-started stem/dynamic branch, full LR on static spatial-semantic branch + aux_senv!
    static_prefixes = ("sc4.", "sc5.", "env_", "head_scene", "head_enemy", "head_ladder", "head_cliff", "head_hp", "head_lives", "head_events", "head_vloss", "jepa_", "aux_senv_")
    dyn_params, sta_params = [], []
    for n, p in model.named_parameters():
        if n.startswith(static_prefixes):
            sta_params.append(p)
        else:
            dyn_params.append(p)
    dyn_mult = 0.20 if args.init_dual_pt else 0.35
    opt = torch.optim.AdamW([
        {"params": dyn_params, "lr": args.lr * dyn_mult},
        {"params": sta_params, "lr": args.lr},
    ], weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=4e-5)

    # Class balance weights for rare static concepts (hp<8, cliff danger, ladder, events)
    ev_pos_w = torch.tensor([3.0, 4.5, 6.0, 2.5, 3.0], device=device)

    @torch.no_grad()
    def eval_clauses(idxs: torch.Tensor):
        model.eval()
        tot = len(idxs)
        c_mv_wm = n_wm = c_sk_a = c_rev_a = n_act = c_blk = n_blk = c_tp = c_fp = c_fn = c_t1 = c_t3 = 0
        cos_s = cf_s = 0.0
        for st in range(0, tot, 64):
            bi = idxs[st : st + 64]
            fr = frames_u8[bi].to(device, dtype=torch.float32) / 255.0
            ym = mv9[bi].to(device); ys = sk7[bi].to(device); cfm = cf_maps[bi].to(device)
            yte = y_txt_c[bi].to(device); ysi = y_sent_c[bi].to(device)
            iw = is_walk[bi].to(device); iwm = is_walk_moved[bi].to(device)
            ymv = y_moved[bi].to(device); ia = is_active[bi].to(device)

            out = model.encode_clause(fr)
            out_rev = model.encode_clause(torch.flip(fr, dims=[1]))
            pm = out["inv_mv9"].argmax(-1); ps = out["inv_sk7"].argmax(-1)
            if iwm.any():
                n_wm += int(iwm.sum()); c_mv_wm += int((pm[iwm] == ym[iwm]).sum())
            if ia.any():
                n_act += int(ia.sum()); c_sk_a += int((ps[ia] == ys[ia]).sum())
                c_rev_a += int((out["rev_dir"][ia].argmax(-1) == 1).sum()) + int((out_rev["rev_dir"][ia].argmax(-1) == 0).sum())
            if iw.any():
                pb = out["walk_blk"][iw].argmax(-1); tb = ymv[iw]
                n_blk += int(iw.sum()); c_blk += int((pb == tb).sum())
                c_tp += int(((pb == 0) & (tb == 0)).sum()); c_fp += int(((pb == 0) & (tb == 1)).sum()); c_fn += int(((pb == 1) & (tb == 0)).sum())
            cf_s += float((out["cf_maps"] - cfm).abs().mean()) * len(bi)
            cos_s += float((out["z_dyn"] * yte).sum(-1).sum())
            top3 = torch.matmul(out["z_dyn"], u_embs_c.T).topk(min(3, u_embs_c.size(0)), dim=-1).indices
            c_t1 += int((top3[:, 0] == ysi).sum()); c_t3 += int((top3 == ysi.unsqueeze(1)).any(dim=-1).sum())
        return {
            "mv9_wm": c_mv_wm / max(1, n_wm), "sk7_act": c_sk_a / max(1, n_act),
            "rev_act": c_rev_a / max(1, 2 * n_act), "walk": c_blk / max(1, n_blk),
            "blk_f1": (2.0 * c_tp) / max(1, 2 * c_tp + c_fp + c_fn),
            "cf_mae": cf_s / tot, "hce1_cos": cos_s / tot, "txt1": c_t1 / tot, "txt3": c_t3 / tot,
        }

    @torch.no_grad()
    def eval_static(idxs: torch.Tensor):
        model.eval()
        tot = len(idxs)
        if tot == 0:
            return {"scene": 0.0, "enemy": 0.0, "ladder": 0.0, "cliff": 0.0, "hp": 0.0, "hp_low1": 0.0, "lives": 0.0, "vloss_mae": 0.0, "sem_cos": 0.0, "ev_f1": [0]*5, "senv_sc": 0.0, "senv_lad": 0.0}
        c_sc = c_en = n_en = c_la = c_cl = c_hp = n_hp = c_lv = n_lv = c_hpl = n_hpl = c_ssc = c_sla = 0
        vl_s = sem_s = 0.0; n_vl = 0
        ev_tp = torch.zeros(5); ev_fp = torch.zeros(5); ev_fn = torch.zeros(5)
        for st in range(0, tot, 64):
            bi = idxs[st : st + 64]
            p0 = P0_q[bi].to(device, dtype=torch.float32) / 255.0
            p1 = P1_q[bi].to(device, dtype=torch.float32) / 255.0
            out = model.encode_static_pair(p0, p1, run_jepa=False)
            c_sc += int((out["scene"].argmax(-1).cpu() == y_scene[bi]).sum())
            c_ssc += int((out["senv_scene"].argmax(-1).cpu() == y_scene[bi]).sum())
            c_sla += int((out["senv_ladder"].argmax(-1).cpu() == y_lad[bi]).sum())
            m_en = y_enemy[bi] >= 0
            if m_en.any():
                n_en += int(m_en.sum()); c_en += int((out["enemy"].argmax(-1).cpu()[m_en] == y_enemy[bi][m_en]).sum())
            c_la += int((out["ladder"].argmax(-1).cpu() == y_lad[bi]).sum())
            c_cl += int((out["cliff"].argmax(-1).cpu() == y_cliff[bi]).sum())
            m_hp = y_hp[bi] >= 0
            if m_hp.any():
                ph = out["hp"].argmax(-1).cpu()[m_hp]; th = y_hp[bi][m_hp]
                n_hp += int(m_hp.sum()); c_hp += int((ph == th).sum())
                low = th < 8
                if low.any():
                    n_hpl += int(low.sum()); c_hpl += int(((ph[low] - th[low]).abs() <= 1).sum())
            m_lv = y_lives[bi] >= 0
            if m_lv.any():
                n_lv += int(m_lv.sum()); c_lv += int((out["lives"].argmax(-1).cpu()[m_lv] == y_lives[bi][m_lv]).sum())
            m_vl = y_vloss[bi] > -50.0
            if m_vl.any():
                n_vl += int(m_vl.sum()); vl_s += float((out["vloss"].cpu()[m_vl] - y_vloss[bi][m_vl]).abs().sum())
            sem_s += float((out["z_static"].cpu() * y_txt_q[bi]).sum(-1).sum())
            pe = (out["events"].cpu() > 0.0).float(); te = y_ev[bi]
            m_ev = (te >= 0.0).float()
            te_c = te.clamp(min=0.0)
            ev_tp += (pe * te_c * m_ev).sum(0); ev_fp += (pe * (1 - te_c) * m_ev).sum(0); ev_fn += ((1 - pe) * te_c * m_ev).sum(0)
        ev_f1 = (2 * ev_tp / (2 * ev_tp + ev_fp + ev_fn + 1e-6)).tolist()
        return {
            "scene": c_sc / tot, "enemy": c_en / max(1, n_en), "ladder": c_la / tot, "cliff": c_cl / tot,
            "hp": c_hp / max(1, n_hp), "hp_low1": c_hpl / max(1, n_hpl), "lives": c_lv / max(1, n_lv),
            "vloss_mae": vl_s / max(1, n_vl), "sem_cos": sem_s / tot, "ev_f1": [round(x, 2) for x in ev_f1],
            "senv_sc": c_ssc / tot, "senv_lad": c_sla / tot,
        }

    best_score = -1e9
    best_state = None
    t0 = time.time()
    n_steps = max(len(tr_c), len(tr_q)) // args.batch_size

    for ep in range(1, args.epochs + 1):
        model.train()
        perm_c = tr_c[torch.randperm(len(tr_c))]
        perm_q = tr_q[torch.randperm(len(tr_q))]
        for step in range(n_steps):
            # --- Dynamic 30-FPS 6-frame clause batch ---
            ic0 = (step * args.batch_size) % len(perm_c)
            bi = perm_c[ic0 : ic0 + args.batch_size]
            if len(bi) < 4:
                bi = perm_c[:args.batch_size]
            fr = augment_frames_batch(frames_u8[bi].to(device, dtype=torch.float32) / 255.0)
            ym = mv9[bi].to(device); ys = sk7[bi].to(device)
            cfv = cf_vec[bi].to(device); cfm = cf_maps[bi].to(device)
            yte = y_txt_c[bi].to(device)
            iw = is_walk[bi].to(device); iwm = is_walk_moved[bi].to(device)
            ymv = y_moved[bi].to(device); ia = is_active[bi].to(device)

            out_c = model.encode_clause(fr)
            out_rev = model.encode_clause(torch.flip(fr, dims=[1]))

            w_mv = torch.where(iwm, 3.0, torch.where(ia, 1.0, 0.2))
            w_sk = torch.where(ia, 1.5, 0.4)
            l_inv = (w_mv * F.cross_entropy(out_c["inv_mv9"], ym, reduction="none")).mean() + (
                w_sk * 1.3 * F.cross_entropy(out_c["inv_sk7"], ys, reduction="none")
            ).mean()
            if ia.any():
                l_rev = 0.5 * (
                    F.cross_entropy(out_c["rev_dir"][ia], torch.ones_like(ym[ia]))
                    + F.cross_entropy(out_rev["rev_dir"][ia], torch.zeros_like(ym[ia]))
                )
                l_anti = F.relu((out_c["z_dyn"][ia] * out_rev["z_dyn"][ia]).sum(-1) + 0.15).square().mean()
            else:
                l_rev = l_anti = torch.tensor(0.0, device=device)

            l_disp = F.smooth_l1_loss(out_c["cf_disp"], cfv * 10.0)
            l_cf = F.l1_loss(out_c["cf_maps"], cfm) * 6.0 + F.l1_loss(out_c["fg_aux"], cfm) * 6.0
            l_blk = F.cross_entropy(out_c["walk_blk"][iw], ymv[iw]) if iw.any() else torch.tensor(0.0, device=device)
            a16 = torch.cat([F.one_hot(ym, 9).float(), F.one_hot(ys, 7).float()], dim=-1)
            l_fwd5 = F.l1_loss(model.forward_world_5step(out_c["u0"], out_c["cells0"], a16), cfm) * 6.0

            sim_c = torch.matmul(out_c["z_dyn"], yte.T)
            neg_c = (y_sent_c[bi].unsqueeze(1) != y_sent_c[bi].unsqueeze(0)).to(device).float()
            l_hce_dyn = 1.4 * (1.0 - (out_c["z_dyn"] * yte).sum(-1)).mean() + 2.2 * (neg_c * F.relu(sim_c - 0.25).square()).sum() / (neg_c.sum() + 1.0)
            loss_dyn = l_inv + 1.4 * l_rev + 0.5 * l_anti + 0.8 * l_disp + l_cf + 1.2 * l_blk + l_fwd5 + l_hce_dyn

            # --- Static Intra-Image Qwen4 Visual Commonsense + Masked-Cell JEPA batch ---
            iq0 = (step * args.batch_size) % len(perm_q)
            qi = perm_q[iq0 : iq0 + args.batch_size]
            if len(qi) < 4:
                qi = perm_q[:args.batch_size]
            p0, p1 = mild_static_aug(
                P0_q[qi].to(device, dtype=torch.float32) / 255.0,
                P1_q[qi].to(device, dtype=torch.float32) / 255.0,
            )
            out_q = model.encode_static_pair(p0, p1, run_jepa=True)
            t_sc = y_scene[qi].to(device); t_en = y_enemy[qi].to(device)
            t_la = y_lad[qi].to(device); t_cl = y_cliff[qi].to(device)
            t_hp = y_hp[qi].to(device); t_lv = y_lives[qi].to(device)
            t_ev = y_ev[qi].to(device); t_vl = y_vloss[qi].to(device)

            def masked_ce(logits, target):
                m = target >= 0
                return F.cross_entropy(logits[m], target[m]) if m.any() else logits.sum() * 0.0

            m_ev = (t_ev >= 0.0).float()
            bce_raw = F.binary_cross_entropy_with_logits(out_q["events"], t_ev.clamp(min=0.0), pos_weight=ev_pos_w, reduction="none")
            l_ev = (bce_raw * m_ev).sum() / (m_ev.sum() + 1e-5)
            m_vl = t_vl > -50.0
            l_vl = F.smooth_l1_loss(out_q["vloss"][m_vl], t_vl[m_vl]) if m_vl.any() else out_q["vloss"].sum() * 0.0

            # Training-only direct semantic supervision on s_env[0..3] (turns random slots into [Scene, Ladder, Cliff, Enemy]!)
            senv_u = F.normalize(out_q["s_env"], dim=-1)
            gram_s = torch.bmm(senv_u, senv_u.transpose(1, 2))
            off_diag = gram_s - torch.eye(4, device=device).unsqueeze(0)
            l_senv = (
                0.8 * F.cross_entropy(out_q["senv_scene"], t_sc)
                + 0.9 * F.cross_entropy(out_q["senv_ladder"], t_la)
                + 0.9 * F.cross_entropy(out_q["senv_cliff"], t_cl)
                + 0.7 * masked_ce(out_q["senv_enemy"], t_en)
                + 0.15 * F.relu(off_diag.abs() - 0.15).square().mean()
            )

            l_sta = (
                1.3 * F.cross_entropy(out_q["scene"], t_sc)
                + 1.2 * masked_ce(out_q["enemy"], t_en)
                + 1.5 * F.cross_entropy(out_q["ladder"], t_la)
                + 1.6 * F.cross_entropy(out_q["cliff"], t_cl)
                + 1.0 * masked_ce(out_q["hp"], t_hp)
                + 0.8 * masked_ce(out_q["lives"], t_lv)
                + 1.4 * l_ev
                + 1.6 * l_vl
                + 1.5 * (1.0 - (out_q["z_static"] * y_txt_q[qi].to(device)).sum(-1)).mean()
                + 0.8 * out_q["l_jepa"]
                + 0.75 * l_senv
            )

            loss = 0.85 * loss_dyn + 1.15 * l_sta
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            vc = eval_clauses(va_c)
            vq = eval_static(va_q)
            vbs = eval_static(va_bs) if len(va_bs) > 0 else None
            sc = (
                1.2 * vc["mv9_wm"] + 1.0 * vc["sk7_act"] + 1.0 * vc["rev_act"] + 0.8 * vc["walk"]
                + 1.4 * vq["scene"] + 1.4 * vq["ladder"] + 1.6 * vq["cliff"] + 1.2 * vq["enemy"]
                + 0.8 * vq["hp"] - 1.2 * vq["vloss_mae"]
                + 0.6 * (vq["senv_sc"] + vq["senv_lad"])
            )
            bs_str = ""
            if vbs is not None:
                sc += 1.5 * vbs["scene"] + 1.5 * vbs["ladder"] + 1.0 * vbs["cliff"] + 0.5 * (vbs["senv_sc"] + vbs["senv_lad"])
                bs_str = f" | BS sc={vbs['scene']*100:4.1f}% lad={vbs['ladder']*100:4.1f}% clf={vbs['cliff']*100:4.1f}% senv=({vbs['senv_sc']*100:4.1f}/{vbs['senv_lad']*100:4.1f}%)"
            mark = ""
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = " *"
            print(
                f"  [Ep {ep:2d}/{args.epochs}] DYN mv9={vc['mv9_wm']*100:4.1f}% sk7={vc['sk7_act']*100:4.1f}% rev={vc['rev_act']*100:4.1f}% walk={vc['walk']*100:4.1f}% | "
                f"STA sc={vq['scene']*100:4.1f}% lad={vq['ladder']*100:4.1f}% clf={vq['cliff']*100:4.1f}% en={vq['enemy']*100:4.1f}% hp={vq['hp']*100:4.1f}%(low={vq['hp_low1']*100:4.1f}%) vl={vq['vloss_mae']:.3f}{bs_str}{mark}",
                flush=True,
            )

    last_be, last_bh, last_te = eval_clauses(be_c), eval_clauses(bh_c), eval_static(te_q)
    last_bs = eval_static(va_bs) if len(va_bs) > 0 else None
    model.load_state_dict(best_state)
    best_be, best_bh, best_te = eval_clauses(be_c), eval_clauses(bh_c), eval_static(te_q)
    best_bs = eval_static(va_bs) if len(va_bs) > 0 else None

    print(f"\n=== FINAL DUAL STATIC+DYNAMIC 30-FPS HIPPOCAMPUS BLIND AUDIT (train={time.time()-t0:.1f}s) ===")
    for tag, m in [("BLIND_EXPLORE BEST", best_be), ("BLIND_EXPLORE LAST", last_be),
                   ("BLIND_HUMAN   BEST", best_bh), ("BLIND_HUMAN   LAST", last_bh)]:
        print(f"  [{tag}] mv9_wm={m['mv9_wm']*100:5.1f}% sk7_act={m['sk7_act']*100:5.1f}% rev_act={m['rev_act']*100:5.1f}% walk={m['walk']*100:5.1f}%(blkF1={m['blk_f1']:.2f}) cfMAE={m['cf_mae']:.3f} HCE1={m['hce1_cos']:.3f} txt@3={m['txt3']*100:4.1f}%")
    for tag, m in [("BLIND_STATIC  BEST", best_te), ("BLIND_STATIC  LAST", last_te)]:
        print(f"  [{tag}] scene={m['scene']*100:5.1f}% enemy={m['enemy']*100:5.1f}% ladder={m['ladder']*100:5.1f}% cliff={m['cliff']*100:5.1f}% hp={m['hp']*100:5.1f}%(low±1={m['hp_low1']*100:4.1f}%) lives={m['lives']*100:5.1f}% vlossMAE={m['vloss_mae']:.3f} HCE1={m['sem_cos']:.3f} senv=({m['senv_sc']*100:4.1f}/{m['senv_lad']*100:4.1f}%) evF1={m['ev_f1']}")
    if best_bs is not None:
        for tag, m in [("BLINDSPOT_VAL BEST", best_bs), ("BLINDSPOT_VAL LAST", last_bs)]:
            print(f"  [{tag}] scene={m['scene']*100:5.1f}% enemy={m['enemy']*100:5.1f}% ladder={m['ladder']*100:5.1f}% cliff={m['cliff']*100:5.1f}% senv=({m['senv_sc']*100:4.1f}/{m['senv_lad']*100:4.1f}%) HCE1={m['sem_cos']:.3f}")

    out_pt = Path(args.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "best_be": best_be, "last_be": last_be,
        "best_bh": best_bh, "last_bh": last_bh,
        "best_te": best_te, "last_te": last_te,
    }, out_pt)
    picks = [int(be_c[0]), int(be_c[len(be_c)//2]), int(bh_c[0]), int(bh_c[len(bh_c)//2])]
    export_hseq2_fp16_and_parity(model.cpu(), Path(args.out_hseq), frames_u8, picks)


if __name__ == "__main__":
    main()
