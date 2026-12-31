#!/usr/bin/env python3
"""HCW-Clause30 v3: Object-Centric 15x16 ReLU^2 Spatial-Attention Visual Hippocampus (`HSEQW003`, ~940 KB FP16).

100% Pure Pixels at runtime, ZERO WRAM, ZERO Softmax, ZERO Manual Cheats!
Key Upgrade over Eye v1/v2 (`HSEQW002`):
  - Preserves FULL `15x16` (8px) resolution for object localization instead of crushing to `4x4` global average!
  - Feeds `[f15 (80), xy_15x16 (2), fg_15x16 (1)]` (static + inter-frame "去成分找不同" motion!) into `obj_c1 (83->80)`
  - 4 Sparse `ReLU^2` Spatial Attention Heatmaps (`ZERO Softmax!`) extracting 4 explicit localized object slots:
      * Slot 0: Self (Billy) `(conf_0, cx_0, cy_0)`
      * Slot 1: Nearest Enemy `(conf_1, cx_1, cy_1)` + relative `(dx, dy)` to Billy!
      * Slot 2: Ladder `(conf_2, cx_2, cy_2)` + relative `(dx, dy)` to Billy!
      * Slot 3: Cliff / Hazard `(conf_3, cx_3, cy_3)` + relative `(dx, dy)` to Billy!
  - Outputs the EXACT same `[8, 64]` `rel_slots` (`[s_env_0..3, h_last, d_net, s_peak, m_slot]`) + `z_static/z_dyn/z_clause`
    expected by `HBRN0005` (`GramNestedV`), PLUS exact `obj_geo[4x3]` readout!
"""
import argparse
import gzip
import json
import math
import struct
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from train_dd2_visual_commonsense_a100 import load_image_tensor_128x120
from train_hcw_action_seq6 import (
    D, SEM_DIM,
    ConvRMSBlock, FastMultiScaleStem,
    soft_cap64, smooth_unit, mul_8x8_normed, local_dot_motion_13,
    load_hseq6, build_pure_physical_action_sentence, augment_frames_batch,
)
from train_vision_hippo_a100 import FrozenHCE1Encoder


def load_heye3001(path: Path):
    """Load compact binary `HEYE3001` (supports .bin or .bin.gz)."""
    t0 = time.time()
    raw = gzip.open(path, "rb").read() if str(path).endswith(".gz") else path.read_bytes()
    assert raw[:8] == b"HEYE3001", f"Bad magic: {raw[:8]!r}"
    n = struct.unpack_from("<I", raw, 8)[0]
    rec_bytes = 8 + 48 + 2 * (3 * 120 * 128)
    print(f"[HEYE3001] Loading {n} object-annotated pairs ({len(raw)/1e6:.1f} MB)...", flush=True)
    splits = torch.empty(n, dtype=torch.long)
    scene = torch.empty(n, dtype=torch.long)
    enemy = torch.empty(n, dtype=torch.long)
    ladder = torch.empty(n, dtype=torch.long)
    cliff = torch.empty(n, dtype=torch.long)
    hp = torch.empty(n, dtype=torch.long)
    lives = torch.empty(n, dtype=torch.long)
    ev_climb = torch.empty(n, dtype=torch.float32)
    obj_gt = torch.empty((n, 4, 3), dtype=torch.float32)
    p0 = torch.empty((n, 3, 120, 128), dtype=torch.uint8)
    p1 = torch.empty((n, 3, 120, 128), dtype=torch.uint8)

    img_sz = 3 * 120 * 128
    off = 12
    buf_u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    for i in range(n):
        sp, sc, en, la, cl, h, lv, ec = struct.unpack_from("<8B", raw, off)
        splits[i] = sp; scene[i] = sc; enemy[i] = en; ladder[i] = la
        cliff[i] = cl; hp[i] = h; lives[i] = lv; ev_climb[i] = float(ec)
        vals = struct.unpack_from("<12f", raw, off + 8)
        obj_gt[i] = torch.tensor(vals, dtype=torch.float32).view(4, 3)
        o0 = off + 56
        p0[i] = buf_u8[o0 : o0 + img_sz].view(3, 120, 128)
        p1[i] = buf_u8[o0 + img_sz : o0 + 2 * img_sz].view(3, 120, 128)
        off += rec_bytes
    print(f"[HEYE3001] Loaded {n} pairs in {time.time()-t0:.1f}s", flush=True)
    return {
        "split": splits, "scene": scene, "enemy": enemy, "ladder": ladder,
        "cliff": cliff, "hp": hp, "lives": lives, "ev_climb": ev_climb,
        "obj": obj_gt, "p0": p0, "p1": p1,
    }


class HCWClause30ObjSlotV3(nn.Module):
    """Unified Dynamic + 15x16 ReLU^2 Object-Slot Spatial Visual Hippocampus (`HSEQW003`, ZERO Softmax!)."""
    def __init__(self):
        super().__init__()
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
        # Training-only dynamic aux heads (NOT exported)
        self.head_cf_cell = nn.Linear(D * 2, 1)
        self.act_embed = nn.Linear(16, D)
        self.fwd_op_l = nn.Linear(D, D)
        self.fwd_op_r = nn.Linear(D, D)
        self.fwd_cell_map = nn.Linear(D * 2, 1)

        # --- Branch B: 15x16 ReLU^2 Object-Centric Spatial-Semantic Branch (HSEQW003!) ---
        self.sc4 = ConvRMSBlock(D + 2, 80, k=3, stride=2, pad=1)     # 30x32x66 -> 15x16x80
        self.sc5 = ConvRMSBlock(80, 96, k=3, stride=2, pad=1)        # 15x16x80 -> 8x8x96 -> avg2 -> 4x4x96
        self.obj_c1 = ConvRMSBlock(80 + 2 + 1, 80, k=3, stride=1, pad=1)  # 15x16x83 -> 15x16x80
        self.obj_attn = nn.Conv2d(80, 4, kernel_size=1)              # 4 sparse ReLU^2 spatial object maps!
        self.obj_slot_proj = nn.Linear(80 + 6, D)                    # [feat_k(80), conf, cx, cy, dx, dy, |dx|] -> 64D
        self.env_pos = nn.Parameter(torch.randn(4, D) * 0.08)

        # Global(96*3=288) + 4 object slots(256) + 4*6 relative geo(24) = 568 -> 160
        self.env_fc1 = nn.Linear(96 * 3 + 4 * D + 24, 160)
        self.env_sem = nn.Linear(160, SEM_DIM)
        self.head_scene = nn.Linear(160, 7)
        self.head_enemy = nn.Linear(160, 5)
        self.head_ladder = nn.Linear(160, 4)
        self.head_cliff = nn.Linear(160, 4)
        self.head_hp = nn.Linear(160, 9)
        self.head_lives = nn.Linear(160, 5)
        self.head_events = nn.Linear(160 + D, 5)
        self.head_vloss = nn.Linear(160 + D, 1)

        # Training-only auxiliary heads (NOT exported to HSEQW003!)
        self.jepa_nbr = nn.Conv2d(96, 96, kernel_size=3, padding=1)
        self.aux_senv_scene = nn.Linear(D, 7)
        self.aux_senv_enemy = nn.Linear(D, 5)
        self.aux_senv_ladder = nn.Linear(D, 4)
        self.aux_senv_cliff = nn.Linear(D, 4)

        ys30 = torch.linspace(-1.0, 1.0, 30).view(1, 1, 30, 1).expand(1, 1, 30, 32)
        xs30 = torch.linspace(-1.0, 1.0, 32).view(1, 1, 1, 32).expand(1, 1, 30, 32)
        self.register_buffer("grid_xy", torch.cat([xs30, ys30], dim=1), persistent=False)

        ys15 = torch.linspace(-1.0, 1.0, 15).view(1, 1, 15, 1).expand(1, 1, 15, 16)
        xs15 = torch.linspace(-1.0, 1.0, 16).view(1, 1, 1, 16).expand(1, 1, 15, 16)
        self.register_buffer("grid_xy15", torch.cat([xs15, ys15], dim=1), persistent=False)

    def encode_static_from_gmid(self, g_first: torch.Tensor, g_last: torch.Tensor, run_jepa: bool = False):
        B = g_last.size(0)
        xy30 = self.grid_xy.expand(B, -1, -1, -1)
        f15 = self.sc4(torch.cat([g_last, xy30], dim=1))                 # [B, 80, 15, 16]

        # Inter-frame "去成分找不同" foreground cue at 15x16 (consistent across 2-frame & 6-frame!)
        fg_30 = (g_last - g_first).abs().mean(dim=1, keepdim=True)       # [B, 1, 30, 32]
        fg_15 = F.avg_pool2d(fg_30, kernel_size=2, stride=2)             # [B, 1, 15, 16]
        xy15 = self.grid_xy15.expand(B, -1, -1, -1)
        f_obj = self.obj_c1(torch.cat([f15, xy15, fg_15], dim=1))        # [B, 80, 15, 16]

        # 4 Sparse ReLU^2 Object Attention Maps (ZERO Softmax!)
        raw_m = self.obj_attn(f_obj)                                     # [B, 4, 15, 16]
        m_sq = F.relu(raw_m).square()                                    # [B, 4, 15, 16]
        mass = m_sq.sum(dim=(2, 3))                                      # [B, 4]
        conf = mass / (mass + 1.0)                                       # [B, 4] in [0, 1)
        inv_m = 1.0 / (mass + 1e-4)                                      # [B, 4]

        xs15 = self.grid_xy15[:, 0]                                      # [1, 15, 16]
        ys15 = self.grid_xy15[:, 1]                                      # [1, 15, 16]
        cx = (m_sq * xs15.unsqueeze(1)).sum(dim=(2, 3)) * inv_m          # [B, 4] in [-1, 1]
        cy = (m_sq * ys15.unsqueeze(1)).sum(dim=(2, 3)) * inv_m          # [B, 4] in [-1, 1]
        # Pooled object appearance features: [B, 4, 80]
        feat = torch.einsum("bkhw,bchw->bkc", m_sq, f_obj) * inv_m.unsqueeze(-1)

        # Explicit relative coordinates to Self (slot 0 = Billy)!
        dx = cx - cx[:, 0:1]                                             # [B, 4]
        dy = cy - cy[:, 0:1]                                             # [B, 4]
        geo = torch.stack([conf, cx, cy, dx, dy, dx.abs()], dim=-1)      # [B, 4, 6]
        obj_geo = torch.stack([conf, cx, cy], dim=-1)                    # [B, 4, 3]

        s_env = soft_cap64(
            0.5 * F.relu(self.obj_slot_proj(torch.cat([feat, geo], dim=-1)) + self.env_pos.unsqueeze(0)).square(),
            2.0,
        )                                                                # [B, 4, 64]

        # Coarse global + bottom HUD context
        f8 = self.sc5(f15)                                               # [B, 96, 8, 8]
        f4 = F.avg_pool2d(f8, kernel_size=2, stride=2)                   # [B, 96, 4, 4]
        cells = f4.view(B, 96, 16).transpose(1, 2)                       # [B, 16, 96]
        g_mean = cells.mean(dim=1)                                       # [B, 96]
        g_max = cells.max(dim=1).values                                  # [B, 96]
        g_hud = f4[:, :, 3, :].mean(dim=-1)                              # [B, 96]

        h_env = F.relu(self.env_fc1(torch.cat([
            g_mean, g_max, g_hud, s_env.reshape(B, 4 * D), geo.reshape(B, 24)
        ], dim=-1)))                                                     # [B, 160]
        z_static = smooth_unit(self.env_sem(h_env))                      # [B, 128]

        diff_g = (g_last - g_first).mean(dim=(2, 3))                     # [B, 64]
        ev_in = torch.cat([h_env, diff_g], dim=-1)                       # [B, 224]
        vl_raw = self.head_vloss(ev_in).squeeze(-1)
        vloss = vl_raw / (1.0 + vl_raw.abs())

        l_jepa = None
        if run_jepa:
            mask = (torch.rand((B, 1, 4, 4), device=f4.device) > 0.25).float()
            f4_rec = F.relu(self.jepa_nbr(f4 * mask))
            inv_mk = 1.0 - mask
            l_jepa = ((f4_rec - f4.detach()).pow(2) * inv_mk).sum() / (inv_mk.sum() * 96.0 + 1e-5)

        return {
            "s_env": s_env,
            "obj_geo": obj_geo,
            "obj_mass": mass,
            "obj_m_norm": m_sq * inv_m.unsqueeze(-1).unsqueeze(-1),
            "senv_scene": self.aux_senv_scene(s_env[:, 0]),
            "senv_enemy": self.aux_senv_enemy(s_env[:, 1]),
            "senv_ladder": self.aux_senv_ladder(s_env[:, 2]),
            "senv_cliff": self.aux_senv_cliff(s_env[:, 3]),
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
        B = p0.size(0)
        both = torch.stack([p0, p1], dim=1).reshape(B * 2, 3, 120, 128)
        _, f2 = self.stem(both)
        gm = f2.view(B, 2, D, 30, 32)
        return self.encode_static_from_gmid(gm[:, 0], gm[:, 1], run_jepa=run_jepa)

    def encode_clause(self, frames: torch.Tensor):
        B, K, C, H, W = frames.shape
        f1_all, f2_all = self.stem(frames.reshape(B * K, C, H, W))
        g_fine = f1_all.view(B, K, 16, 60, 64)
        g_mid = f2_all.view(B, K, D, 30, 32)

        st_out = self.encode_static_from_gmid(g_mid[:, 0], g_mid[:, -1], run_jepa=False)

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

        dyn_4 = torch.stack([h_last, d_net, s_peak, m_slot], dim=1)
        rel_slots_8 = torch.cat([st_out["s_env"], dyn_4], dim=1)
        z_clause = smooth_unit(st_out["z_static"] + z_dyn)

        out = {
            "rel_slots": rel_slots_8,
            "obj_geo": st_out["obj_geo"],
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


def export_hseq3_fp16_and_parity(model: HCWClause30ObjSlotV3, out_hseq: Path, frames_u8: torch.Tensor, pick_idxs: list[int]):
    """Export `HCW-Clause30 v3` to FP16 binary `HSEQW003` + golden parity `HSEQP003`."""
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
        f.write(b"HSEQW003")
        # Stem + Dynamic Branch (exact order as HSEQW002)
        w_conv(f, m.stem.c1); w_conv(f, m.stem.c2); w_conv(f, m.stem.c3)
        w_lin(f, m.bg_op); w_lin(f, m.fg_gate)
        w_lin(f, m.step_proj); w_lin(f, m.anchor_proj)
        w_lin(f, m.fold_ml); w_lin(f, m.fold_mr); w_lin(f, m.fold_in); w_lin(f, m.temp_sal)
        w_lin(f, m.motion_fc); w_lin(f, m.sem_fc1); w_lin(f, m.sem_fc2)
        w_lin(f, m.head_inv_mv9); w_lin(f, m.head_inv_sk7)
        w_lin(f, m.head_rev_dir); w_lin(f, m.head_cf_disp); w_lin(f, m.head_walk_blk)
        # Object-Centric 15x16 Static Branch (HSEQW003)
        w_conv(f, m.sc4); w_conv(f, m.sc5)
        w_conv(f, m.obj_c1)
        wf16(f, m.obj_attn.weight); wf16(f, m.obj_attn.bias)
        w_lin(f, m.obj_slot_proj); wf16(f, m.env_pos)
        w_lin(f, m.env_fc1); w_lin(f, m.env_sem)
        w_lin(f, m.head_scene); w_lin(f, m.head_enemy); w_lin(f, m.head_ladder)
        w_lin(f, m.head_cliff); w_lin(f, m.head_hp); w_lin(f, m.head_lives)
        w_lin(f, m.head_events); w_lin(f, m.head_vloss)
    print(f"[EXPORT-HSEQW003] Wrote {out_hseq} ({out_hseq.stat().st_size/1024:.1f} KB FP16)", flush=True)

    par_p = out_hseq.with_suffix(".parity.bin")
    with par_p.open("wb") as f:
        f.write(b"HSEQP003")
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
                    out["obj_geo"][0].reshape(-1),    # 12
                ]:
                    vals = arr.detach().cpu().float().tolist()
                    f.write(struct.pack(f"<{len(vals)}f", *vals))
    print(f"[EXPORT-HSEQW003] Wrote golden parity {par_p} ({par_p.stat().st_size/1024:.1f} KB)", flush=True)


def aug_obj_pair(p0: torch.Tensor, p1: torch.Tensor, obj_gt: torch.Tensor):
    """Color-preserving brightness/contrast + synchronized +/-4px spatial shift (shifts GT centroids identically!)."""
    B = p0.size(0)
    dev = p0.device
    gain = 0.88 + 0.24 * torch.rand((B, 1, 1, 1), device=dev)
    bias = -0.05 + 0.10 * torch.rand((B, 1, 1, 1), device=dev)
    p0 = (p0 * gain + bias).clamp(0.0, 1.0)
    p1 = (p1 * gain + bias).clamp(0.0, 1.0)
    # Apply batch-uniform small shift (+/-3px on 128x120 = +/-6px on 256x240)
    sx = int(torch.randint(-3, 4, (1,)).item())
    sy = int(torch.randint(-2, 3, (1,)).item())
    obj_out = obj_gt.clone()
    if sx != 0 or sy != 0:
        p0 = torch.roll(p0, shifts=(sy, sx), dims=(2, 3))
        p1 = torch.roll(p1, shifts=(sy, sx), dims=(2, 3))
        obj_out[:, :, 1] = (obj_out[:, :, 1] + sx / 64.0).clamp(-1.0, 1.0)
        obj_out[:, :, 2] = (obj_out[:, :, 2] + sy / 60.0).clamp(-1.0, 1.0)
    return p0, p1, obj_out


def mild_static_aug(p0: torch.Tensor, p1: torch.Tensor):
    B = p0.size(0)
    gain = 0.90 + 0.20 * torch.rand((B, 1, 1, 1), device=p0.device)
    bias = -0.04 + 0.08 * torch.rand((B, 1, 1, 1), device=p0.device)
    return (p0 * gain + bias).clamp(0.0, 1.0), (p1 * gain + bias).clamp(0.0, 1.0)


def object_slot_loss(out, gt_obj: torch.Tensor, grid_xy15: torch.Tensor):
    """Supervise 4 sparse ReLU^2 object attention maps: conf + exact (cx, cy) + Gaussian spatial peak!"""
    pred_geo = out["obj_geo"]       # [B, 4, 3]
    pred_mass = out["obj_mass"]     # [B, 4]
    pred_mn = out["obj_m_norm"]     # [B, 4, 15, 16]

    gt_c = gt_obj[:, :, 0]          # [B, 4]
    gt_x = gt_obj[:, :, 1]          # [B, 4]
    gt_y = gt_obj[:, :, 2]          # [B, 4]

    # 1. Presence confidence + zero-mass penalty for absent slots
    l_conf = F.smooth_l1_loss(pred_geo[:, :, 0], gt_c) * 2.5 + 0.20 * (pred_mass * (1.0 - gt_c)).mean()

    # 2. Exact centroid regression on present slots (weighted higher for Self & Enemy!)
    slot_w = torch.tensor([1.5, 2.0, 1.6, 1.2], device=gt_obj.device).view(1, 4)
    m_pos = gt_c * slot_w
    err_xy = F.smooth_l1_loss(pred_geo[:, :, 1], gt_x, reduction="none") + F.smooth_l1_loss(pred_geo[:, :, 2], gt_y, reduction="none")
    l_xy = (err_xy * m_pos).sum() / (m_pos.sum() + 1e-4)

    # 3. Gaussian spatial attention peak guidance on 15x16 grid (prevents diffuse fake centroids!)
    xs = grid_xy15[:, 0].unsqueeze(1)  # [1, 1, 15, 16]
    ys = grid_xy15[:, 1].unsqueeze(1)  # [1, 1, 15, 16]
    d2 = (xs - gt_x.unsqueeze(-1).unsqueeze(-1)).square() + (ys - gt_y.unsqueeze(-1).unsqueeze(-1)).square()
    g_tgt = torch.exp(-d2 / (2.0 * 0.14 * 0.14))
    g_tgt = g_tgt / (g_tgt.sum(dim=(2, 3), keepdim=True) + 1e-5)
    map_l1 = (pred_mn - g_tgt).abs().sum(dim=(2, 3))  # [B, 4] in [0, 2]
    l_map = (map_l1 * m_pos).sum() / (m_pos.sum() + 1e-4)

    return l_conf + 3.0 * l_xy + 1.5 * l_map


def save_blind_pred_audits(model: HCWClause30ObjSlotV3, obj_data: dict, blind_idxs: torch.Tensor, out_dir: Path, device):
    """Save 6 strictly unseen blind frames with PREDICTED ReLU^2 object crosshairs (Cyan=Self, Red=Enemy, Yellow=Ladder, Magenta=Cliff)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    picked = {}
    for idx in blind_idxs.tolist():
        sc = int(obj_data["scene"][idx])
        if sc not in picked and (sc != 4 or int(obj_data["enemy"][idx]) > 0):
            picked[sc] = idx
        if len(picked) >= 6:
            break
    sc_names = ["street", "1f", "2f", "3f", "boss", "climb"]
    with torch.no_grad():
        for sc, idx in sorted(picked.items()):
            p0 = obj_data["p0"][idx : idx + 1].to(device, dtype=torch.float32) / 255.0
            p1 = obj_data["p1"][idx : idx + 1].to(device, dtype=torch.float32) / 255.0
            o = model.encode_static_pair(p0, p1, run_jepa=False)
            geo = o["obj_geo"][0].cpu()  # [4, 3]
            img = obj_data["p1"][idx].permute(1, 2, 0).clone().contiguous()  # [120, 128, 3] uint8
            colors = [torch.tensor([0, 255, 255], dtype=torch.uint8),
                      torch.tensor([255, 40, 40], dtype=torch.uint8),
                      torch.tensor([255, 255, 0], dtype=torch.uint8),
                      torch.tensor([255, 0, 255], dtype=torch.uint8)]
            for k in range(4):
                c, nx, ny = float(geo[k, 0]), float(geo[k, 1]), float(geo[k, 2])
                if c < 0.35:
                    continue
                px = max(0, min(127, int((nx + 1.0) * 64.0)))
                py = max(0, min(119, int((ny + 1.0) * 60.0)))
                for dd in range(-5, 6):
                    if 0 <= px + dd < 128: img[py, px + dd] = colors[k]
                    if 0 <= py + dd < 120: img[py + dd, px] = colors[k]
            nm = sc_names[sc] if sc < len(sc_names) else f"sc{sc}"
            raw_rgb = bytes(img.reshape(-1).tolist())
            Image.frombytes("RGB", (128, 120), raw_rgb).resize((256, 240), Image.NEAREST).save(
                out_dir / f"pred_blind_{nm}_p{int(o['scene'].argmax())}_en{int(o['enemy'].argmax())}_la{int(o['ladder'].argmax())}.png"
            )
    print(f"[AUDIT-PNG] Saved {len(picked)} unseen blind object-prediction overlays -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obj-bin", required=True)
    ap.add_argument("--clause-bin", required=True)
    ap.add_argument("--qwen4-dir", required=True)
    ap.add_argument("--qwen4-jsonl", required=True)
    ap.add_argument("--extra-ask-jsonl", default="")
    ap.add_argument("--extra-frames-dir", default="")
    ap.add_argument("--hce1", required=True)
    ap.add_argument("--init-v2-pt", default="")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=9.0e-4)
    ap.add_argument("--out-pt", required=True)
    ap.add_argument("--out-hseq", required=True)
    ap.add_argument("--audit-dir", default="checkpoints/nes_dd2_hermitcrab/eyev3_blind_audit")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Object-Annotated 15x16 Dataset (HEYE3001)
    od = load_heye3001(Path(args.obj_bin))
    tr_o = torch.nonzero(od["split"] == 0, as_tuple=False).squeeze(-1)
    va_o = torch.nonzero(od["split"] == 1, as_tuple=False).squeeze(-1)
    te_o = torch.nonzero(od["split"] == 2, as_tuple=False).squeeze(-1)

    # 2. Load 30-FPS Counterfactual Action Clauses (4,800 clips)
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

    # 3. Load Qwen4 Static Commonsense Pairs (keeping original frozen BLIND_STATIC `te_q` 100% untouched!)
    qdir = Path(args.qwen4_dir)
    fdir = qdir / "frames"
    recs = [json.loads(l) for l in Path(args.qwen4_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if "qwen4" in r]
    recs.sort(key=lambda r: r["id"])
    for r in recs:
        r["_fdir"] = fdir; r["_is_ask"] = False
    if args.extra_ask_jsonl and Path(args.extra_ask_jsonl).exists():
        efdir = Path(args.extra_frames_dir) if args.extra_frames_dir else Path(args.extra_ask_jsonl).parent
        extra = [json.loads(l) for l in Path(args.extra_ask_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
        extra = [r for r in extra if "qwen4" in r]
        for r in extra:
            r["_fdir"] = efdir; r["_is_ask"] = True
        recs.extend(extra)
    N_q = len(recs)
    q_texts = [f"{r['qwen4']['scene_zh']} {r['qwen4']['consequence_zh']}" for r in recs]
    q_emb_map = hce1.encode_queries(q_texts)
    y_txt_q = torch.stack([q_emb_map[t] for t in q_texts], dim=0)
    del hce1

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
        stall_l = float(r.get("stall_loss", 0.0)) if r["_is_ask"] else 0.0
        y_vloss[i] = max(-1.0, min(1.0, max(float(q["visual_loss"]), stall_l)))

    by_src = {}
    for i, r in enumerate(recs): by_src.setdefault(r["src"], []).append(i)
    tr_q, va_q, te_q = [], [], []
    for src, idxs in by_src.items():
        m = len(idxs)
        if src == "ask_teacher_online":
            cut = max(1, int(m * 0.85))
            tr_q.extend(idxs[:cut] * 2); va_q.extend(idxs[cut:])
        else:
            tr_q.extend(idxs[:int(m * 0.75)])
            va_q.extend(idxs[int(m * 0.75):int(m * 0.85)])
            te_q.extend(idxs[int(m * 0.85):])
    tr_q = torch.tensor(tr_q, dtype=torch.long)
    va_q = torch.tensor(va_q, dtype=torch.long)
    te_q = torch.tensor(te_q, dtype=torch.long)
    print(f"[SPLITS] obj tr={len(tr_o)} va={len(va_o)} blind={len(te_o)} | clauses tr={len(tr_c)} va={len(va_c)} | qwen4 tr={len(tr_q)} va={len(va_q)} blind_te={len(te_q)}", flush=True)

    model = HCWClause30ObjSlotV3().to(device)
    if args.init_v2_pt and Path(args.init_v2_pt).exists():
        ck = torch.load(args.init_v2_pt, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if "state_dict" in ck else ck
        cur = model.state_dict()
        matched = {k: v for k, v in sd.items() if k in cur and cur[k].shape == v.shape}
        miss, unexp = model.load_state_dict(matched, strict=False)
        print(f"[WARM-START-V2] Loaded {len(matched)}/{len(cur)} tensors from {args.init_v2_pt} (new_v3={len(miss)})", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL HCWClause30ObjSlotV3] total_params={n_params:,} (~{n_params*2/1024:.1f} KB FP16 incl. train-only aux)", flush=True)

    v3_prefixes = ("sc4.", "sc5.", "obj_", "env_", "head_scene", "head_enemy", "head_ladder", "head_cliff", "head_hp", "head_lives", "head_events", "head_vloss", "jepa_", "aux_senv_")
    dyn_p = [p for n, p in model.named_parameters() if not n.startswith(v3_prefixes)]
    obj_p = [p for n, p in model.named_parameters() if n.startswith(v3_prefixes)]
    opt = torch.optim.AdamW([
        {"params": dyn_p, "lr": args.lr * 0.25},
        {"params": obj_p, "lr": args.lr},
    ], weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)
    ev_pos_w = torch.tensor([3.0, 4.5, 6.0, 2.5, 3.0], device=device)

    @torch.no_grad()
    def eval_obj(idxs: torch.Tensor):
        model.eval()
        tot = len(idxs)
        c_sc = c_en = c_la = c_cl = c_hp = c_lv = c_hpl = n_hpl = c_sen = c_sla = 0
        px_err = torch.zeros(4); px_n = torch.zeros(4)
        conf_acc = torch.zeros(4)
        for st in range(0, tot, 64):
            bi = idxs[st : st + 64]
            p0 = od["p0"][bi].to(device, dtype=torch.float32) / 255.0
            p1 = od["p1"][bi].to(device, dtype=torch.float32) / 255.0
            out = model.encode_static_pair(p0, p1, run_jepa=False)
            c_sc += int((out["scene"].argmax(-1).cpu() == od["scene"][bi]).sum())
            c_en += int((out["enemy"].argmax(-1).cpu() == od["enemy"][bi]).sum())
            c_la += int((out["ladder"].argmax(-1).cpu() == od["ladder"][bi]).sum())
            c_cl += int((out["cliff"].argmax(-1).cpu() == od["cliff"][bi]).sum())
            c_sen += int((out["senv_enemy"].argmax(-1).cpu() == od["enemy"][bi]).sum())
            c_sla += int((out["senv_ladder"].argmax(-1).cpu() == od["ladder"][bi]).sum())
            ph = out["hp"].argmax(-1).cpu(); th = od["hp"][bi]
            c_hp += int((ph == th).sum())
            low = th < 8
            if low.any():
                n_hpl += int(low.sum()); c_hpl += int(((ph[low] - th[low]).abs() <= 1).sum())
            c_lv += int((out["lives"].argmax(-1).cpu() == od["lives"][bi]).sum())
            pg = out["obj_geo"].cpu(); tg = od["obj"][bi]
            conf_acc += ((pg[:, :, 0] > 0.45) == (tg[:, :, 0] > 0.5)).float().sum(0)
            for k in range(4):
                m = tg[:, k, 0] > 0.5
                if m.any():
                    dx_px = (pg[m, k, 1] - tg[m, k, 1]) * 128.0
                    dy_px = (pg[m, k, 2] - tg[m, k, 2]) * 120.0
                    px_err[k] += float(torch.sqrt(dx_px.square() + dy_px.square()).sum())
                    px_n[k] += float(m.sum())
        return {
            "scene": c_sc / tot, "enemy": c_en / tot, "ladder": c_la / tot, "cliff": c_cl / tot,
            "hp": c_hp / tot, "hp_low1": c_hpl / max(1, n_hpl), "lives": c_lv / tot,
            "senv_en": c_sen / tot, "senv_la": c_sla / tot,
            "px_err": [round(float(px_err[k] / max(1.0, float(px_n[k]))), 1) for k in range(4)],
            "conf_acc": [round(float(conf_acc[k] / tot) * 100.0, 1) for k in range(4)],
        }

    @torch.no_grad()
    def eval_clauses(idxs: torch.Tensor):
        model.eval()
        tot = len(idxs)
        c_mv_wm = n_wm = c_sk_a = c_rev_a = n_act = c_blk = n_blk = 0
        cos_s = 0.0
        for st in range(0, tot, 64):
            bi = idxs[st : st + 64]
            fr = frames_u8[bi].to(device, dtype=torch.float32) / 255.0
            ym = mv9[bi].to(device); ys = sk7[bi].to(device)
            yte = y_txt_c[bi].to(device)
            iw = is_walk[bi].to(device); iwm = is_walk_moved[bi].to(device)
            ymv = y_moved[bi].to(device); ia = is_active[bi].to(device)
            out = model.encode_clause(fr)
            out_rev = model.encode_clause(torch.flip(fr, dims=[1]))
            if iwm.any():
                n_wm += int(iwm.sum()); c_mv_wm += int((out["inv_mv9"].argmax(-1)[iwm] == ym[iwm]).sum())
            if ia.any():
                n_act += int(ia.sum()); c_sk_a += int((out["inv_sk7"].argmax(-1)[ia] == ys[ia]).sum())
                c_rev_a += int((out["rev_dir"][ia].argmax(-1) == 1).sum()) + int((out_rev["rev_dir"][ia].argmax(-1) == 0).sum())
            if iw.any():
                n_blk += int(iw.sum()); c_blk += int((out["walk_blk"][iw].argmax(-1) == ymv[iw]).sum())
            cos_s += float((out["z_dyn"] * yte).sum(-1).sum())
        return {
            "mv9_wm": c_mv_wm / max(1, n_wm), "sk7_act": c_sk_a / max(1, n_act),
            "rev_act": c_rev_a / max(1, 2 * n_act), "walk": c_blk / max(1, n_blk),
            "hce1_cos": cos_s / tot,
        }

    @torch.no_grad()
    def eval_qwen(idxs: torch.Tensor):
        model.eval()
        tot = len(idxs)
        c_sc = c_en = c_la = c_cl = c_hp = c_hpl = n_hpl = c_lv = 0
        vl_s = sem_s = 0.0
        for st in range(0, tot, 64):
            bi = idxs[st : st + 64]
            p0 = P0_q[bi].to(device, dtype=torch.float32) / 255.0
            p1 = P1_q[bi].to(device, dtype=torch.float32) / 255.0
            out = model.encode_static_pair(p0, p1, run_jepa=False)
            c_sc += int((out["scene"].argmax(-1).cpu() == y_scene[bi]).sum())
            c_en += int((out["enemy"].argmax(-1).cpu() == y_enemy[bi]).sum())
            c_la += int((out["ladder"].argmax(-1).cpu() == y_lad[bi]).sum())
            c_cl += int((out["cliff"].argmax(-1).cpu() == y_cliff[bi]).sum())
            ph = out["hp"].argmax(-1).cpu(); th = y_hp[bi]
            c_hp += int((ph == th).sum())
            low = th < 8
            if low.any():
                n_hpl += int(low.sum()); c_hpl += int(((ph[low] - th[low]).abs() <= 1).sum())
            c_lv += int((out["lives"].argmax(-1).cpu() == y_lives[bi]).sum())
            vl_s += float((out["vloss"].cpu() - y_vloss[bi]).abs().sum())
            sem_s += float((out["z_static"].cpu() * y_txt_q[bi]).sum(-1).sum())
        return {
            "scene": c_sc / tot, "enemy": c_en / tot, "ladder": c_la / tot, "cliff": c_cl / tot,
            "hp": c_hp / tot, "hp_low1": c_hpl / max(1, n_hpl), "lives": c_lv / tot,
            "vloss_mae": vl_s / tot, "sem_cos": sem_s / tot,
        }

    best_score = -1e9
    best_state = None
    t0 = time.time()
    n_steps = max(len(tr_o), len(tr_c), len(tr_q)) // args.batch_size

    for ep in range(1, args.epochs + 1):
        model.train()
        perm_o = tr_o[torch.randperm(len(tr_o))]
        perm_c = tr_c[torch.randperm(len(tr_c))]
        perm_q = tr_q[torch.randperm(len(tr_q))]
        for step in range(n_steps):
            # --- Stream 1: Object-Slot 15x16 Ground-Truth Batch (PRIMARY!) ---
            io0 = (step * args.batch_size) % len(perm_o)
            oi = perm_o[io0 : io0 + args.batch_size]
            if len(oi) < 8: oi = perm_o[:args.batch_size]
            op0, op1, ogt = aug_obj_pair(
                od["p0"][oi].to(device, dtype=torch.float32) / 255.0,
                od["p1"][oi].to(device, dtype=torch.float32) / 255.0,
                od["obj"][oi].to(device),
            )
            oo = model.encode_static_pair(op0, op1, run_jepa=True)
            l_geo = object_slot_loss(oo, ogt, model.grid_xy15)
            osc = od["scene"][oi].to(device); oen = od["enemy"][oi].to(device)
            ola = od["ladder"][oi].to(device); ocl = od["cliff"][oi].to(device)
            ohp = od["hp"][oi].to(device); olv = od["lives"][oi].to(device)
            l_obj_cls = (
                1.4 * F.cross_entropy(oo["scene"], osc)
                + 2.0 * F.cross_entropy(oo["enemy"], oen)
                + 1.6 * F.cross_entropy(oo["ladder"], ola)
                + 1.6 * F.cross_entropy(oo["cliff"], ocl)
                + 1.2 * F.cross_entropy(oo["hp"], ohp)
                + 0.8 * F.cross_entropy(oo["senv_scene"], osc)
                + 1.2 * F.cross_entropy(oo["senv_enemy"], oen)
                + 0.9 * F.cross_entropy(oo["senv_ladder"], ola)
                + 0.8 * F.cross_entropy(oo["senv_cliff"], ocl)
                + 0.5 * oo["l_jepa"]
            )
            loss_obj = 1.4 * l_geo + l_obj_cls

            # --- Stream 2: Qwen4 HCE1-Semantic + Events + VLoss + Lives Batch ---
            iq0 = (step * args.batch_size) % len(perm_q)
            qi = perm_q[iq0 : iq0 + args.batch_size]
            if len(qi) < 8: qi = perm_q[:args.batch_size]
            qp0, qp1 = mild_static_aug(
                P0_q[qi].to(device, dtype=torch.float32) / 255.0,
                P1_q[qi].to(device, dtype=torch.float32) / 255.0,
            )
            oq = model.encode_static_pair(qp0, qp1, run_jepa=False)
            loss_q = (
                0.4 * F.cross_entropy(oq["scene"], y_scene[qi].to(device))
                + 0.4 * F.cross_entropy(oq["ladder"], y_lad[qi].to(device))
                + 0.6 * F.cross_entropy(oq["cliff"], y_cliff[qi].to(device))
                + 0.9 * F.cross_entropy(oq["hp"], y_hp[qi].to(device))
                + 1.0 * F.cross_entropy(oq["lives"], y_lives[qi].to(device))
                + 1.3 * F.binary_cross_entropy_with_logits(oq["events"], y_ev[qi].to(device), pos_weight=ev_pos_w)
                + 1.5 * F.smooth_l1_loss(oq["vloss"], y_vloss[qi].to(device))
                + 1.8 * (1.0 - (oq["z_static"] * y_txt_q[qi].to(device)).sum(-1)).mean()
            )

            # --- Stream 3: Dynamic 30-FPS 6-frame Motion Clauses (every 2nd step for 2x A100 speed!) ---
            if step % 2 == 0:
                ic0 = ((step // 2) * args.batch_size) % len(perm_c)
                bi = perm_c[ic0 : ic0 + args.batch_size]
                if len(bi) < 8: bi = perm_c[:args.batch_size]
                fr = augment_frames_batch(frames_u8[bi].to(device, dtype=torch.float32) / 255.0)
                ym = mv9[bi].to(device); ys = sk7[bi].to(device)
                cfv = cf_vec[bi].to(device); cfm = cf_maps[bi].to(device)
                yte = y_txt_c[bi].to(device)
                iw = is_walk[bi].to(device); iwm = is_walk_moved[bi].to(device)
                ymv = y_moved[bi].to(device); ia = is_active[bi].to(device)
                oc = model.encode_clause(fr)
                oc_rev = model.encode_clause(torch.flip(fr, dims=[1]))
                w_mv = torch.where(iwm, 3.0, torch.where(ia, 1.0, 0.2))
                w_sk = torch.where(ia, 1.5, 0.4)
                l_inv = (w_mv * F.cross_entropy(oc["inv_mv9"], ym, reduction="none")).mean() + (
                    w_sk * 1.3 * F.cross_entropy(oc["inv_sk7"], ys, reduction="none")
                ).mean()
                if ia.any():
                    l_rev = 0.5 * (
                        F.cross_entropy(oc["rev_dir"][ia], torch.ones_like(ym[ia]))
                        + F.cross_entropy(oc_rev["rev_dir"][ia], torch.zeros_like(ym[ia]))
                    )
                    l_anti = F.relu((oc["z_dyn"][ia] * oc_rev["z_dyn"][ia]).sum(-1) + 0.15).square().mean()
                else:
                    l_rev = l_anti = torch.tensor(0.0, device=device)
                l_disp = F.smooth_l1_loss(oc["cf_disp"], cfv * 10.0)
                l_cf = F.l1_loss(oc["cf_maps"], cfm) * 6.0 + F.l1_loss(oc["fg_aux"], cfm) * 6.0
                l_blk = F.cross_entropy(oc["walk_blk"][iw], ymv[iw]) if iw.any() else torch.tensor(0.0, device=device)
                a16 = torch.cat([F.one_hot(ym, 9).float(), F.one_hot(ys, 7).float()], dim=-1)
                l_fwd5 = F.l1_loss(model.forward_world_5step(oc["u0"], oc["cells0"], a16), cfm) * 6.0
                sim_c = torch.matmul(oc["z_dyn"], yte.T)
                neg_c = (y_sent_c[bi].unsqueeze(1) != y_sent_c[bi].unsqueeze(0)).to(device).float()
                l_hce_dyn = 1.4 * (1.0 - (oc["z_dyn"] * yte).sum(-1)).mean() + 2.2 * (neg_c * F.relu(sim_c - 0.25).square()).sum() / (neg_c.sum() + 1.0)
                loss_dyn = l_inv + 1.4 * l_rev + 0.5 * l_anti + 0.8 * l_disp + l_cf + 1.2 * l_blk + l_fwd5 + l_hce_dyn
                loss = 1.25 * loss_obj + 0.70 * loss_q + 0.70 * loss_dyn
            else:
                loss = 1.35 * loss_obj + 0.75 * loss_q

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            vo = eval_obj(va_o)
            vc = eval_clauses(va_c)
            vq = eval_qwen(va_q)
            avg_px = sum(vo["px_err"]) / 4.0
            sc = (
                2.0 * vo["enemy"] + 1.8 * vo["scene"] + 1.8 * vo["ladder"] + 1.5 * vo["cliff"]
                + 1.0 * vo["hp_low1"] + 0.8 * (vo["senv_en"] + vo["senv_la"]) - 0.04 * avg_px
                + 0.8 * vc["mv9_wm"] + 0.6 * vc["rev_act"] + 0.8 * vq["cliff"] + 0.6 * vq["sem_cos"]
            )
            mark = ""
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = " *"
            print(
                f"  [Ep {ep:2d}/{args.epochs}] OBJ sc={vo['scene']*100:4.1f}% en={vo['enemy']*100:4.1f}% lad={vo['ladder']*100:4.1f}% clf={vo['cliff']*100:4.1f}% hpL={vo['hp_low1']*100:4.1f}% pxErr={vo['px_err']} | "
                f"DYN mv9={vc['mv9_wm']*100:4.1f}% rev={vc['rev_act']*100:4.1f}% | QW clf={vq['cliff']*100:4.1f}% cos={vq['sem_cos']:.3f}{mark}",
                flush=True,
            )

    last_bo, last_be, last_bh, last_te = eval_obj(te_o), eval_clauses(be_c), eval_clauses(bh_c), eval_qwen(te_q)
    model.load_state_dict(best_state)
    best_bo, best_be, best_bh, best_te = eval_obj(te_o), eval_clauses(be_c), eval_clauses(bh_c), eval_qwen(te_q)

    print(f"\n=== FINAL HCW-Clause30 v3 (15x16 ReLU^2 OBJECT-SLOT) BLIND AUDIT (train={time.time()-t0:.1f}s) ===")
    for tag, m in [("BLIND_OBJ     BEST", best_bo), ("BLIND_OBJ     LAST", last_bo)]:
        print(f"  [{tag}] scene={m['scene']*100:5.1f}% enemy={m['enemy']*100:5.1f}% ladder={m['ladder']*100:5.1f}% cliff={m['cliff']*100:5.1f}% hp={m['hp']*100:5.1f}%(low±1={m['hp_low1']*100:4.1f}%) lives={m['lives']*100:5.1f}% | s_env(en/la)=({m['senv_en']*100:4.1f}/{m['senv_la']*100:4.1f}%) | pxErr(S/E/L/C)={m['px_err']}px confAcc={m['conf_acc']}%")
    for tag, m in [("BLIND_EXPLORE BEST", best_be), ("BLIND_EXPLORE LAST", last_be),
                   ("BLIND_HUMAN   BEST", best_bh), ("BLIND_HUMAN   LAST", last_bh)]:
        print(f"  [{tag}] mv9_wm={m['mv9_wm']*100:5.1f}% sk7_act={m['sk7_act']*100:5.1f}% rev_act={m['rev_act']*100:5.1f}% walk={m['walk']*100:5.1f}% HCE1={m['hce1_cos']:.3f}")
    for tag, m in [("BLIND_QWEN    BEST", best_te), ("BLIND_QWEN    LAST", last_te)]:
        print(f"  [{tag}] scene={m['scene']*100:5.1f}% enemy={m['enemy']*100:5.1f}% ladder={m['ladder']*100:5.1f}% cliff={m['cliff']*100:5.1f}% hp={m['hp']*100:5.1f}%(low±1={m['hp_low1']*100:4.1f}%) lives={m['lives']*100:5.1f}% vlossMAE={m['vloss_mae']:.3f} HCE1={m['sem_cos']:.3f}")

    out_pt = Path(args.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "best_bo": best_bo, "last_bo": last_bo,
        "best_be": best_be, "best_bh": best_bh, "best_te": best_te,
    }, out_pt)
    save_blind_pred_audits(model, od, te_o, Path(args.audit_dir), device)
    picks = [int(be_c[0]), int(be_c[len(be_c)//2]), int(bh_c[0]), int(bh_c[len(bh_c)//2])]
    export_hseq3_fp16_and_parity(model.cpu(), Path(args.out_hseq), frames_u8, picks)


if __name__ == "__main__":
    main()
