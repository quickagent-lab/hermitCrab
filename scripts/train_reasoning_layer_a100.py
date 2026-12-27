#!/usr/bin/env python3
"""
Unified Cross-Modal Distilled Reasoning Layer (`HCRL1`) A100 Trainer & Exporter.

Matches `hermitcrab_rs/src/reasoning_layer.rs` BIT-FOR-BIT:
  - Unifies FROZEN Text Hippocampus #1 (`HCE1`) + FROZEN Vision Hippocampus #2 (`HCV1`) purely
    inside the shared unit sphere `S^{127}` (ZERO vocabulary binding inside the Reasoning Layer!).
  - ZERO Softmax inside the Reasoning Layer! Uses multi-head sparse centered `ReLU²` attention
    (`a = ReLU(dot / sqrt(hd) - 0.25)^2`, denom = `sum(a) + 1.0`) + explicit non-residual
    iterative `T = 3` thought hops `h_{t+1} = RMSNorm(Cell_t([h_t, rel_out_t, goal_proj]))`.
  - Trains on REAL `HCV1` encoded desktop screens + REAL `HCE1` encoded rules/facts/history across
    ALL 5 unified verdicts:
      0 = ACT_DIRECT      (target visible & safe -> click directly via HCV1)
      1 = ACT_PREREQ      (rule requires prereq/nav not yet in history -> click prereq via HCV1!)
      2 = BLOCK_CONFLICT  (rule forbids risky action -> block & redirect to safe fallback via HCV1!)
      3 = ANSWER_TEXT     (multi-hop textual causal chain -> select exact hops + conclusion for Mouth!)
      4 = ASK_TEACHER     (target absent & no rule/nav -> honest abstention, ask teacher!)

Usage (on 201 idle GPU 1):
  CUDA_VISIBLE_DEVICES=1 python3 -u scripts/train_reasoning_layer_a100.py \
      --hce1 checkpoints/hippo1_clause_256d_v2/hippo1_clause_256d_v2.hce1 \
      --hcv1 checkpoints/hippo2_vision_ui_256d_v2/hippo2_vision_ui.hcv1 \
      --data-dir data/reasoning_distill \
      --out-dir checkpoints/reasoning_layer_v1 \
      --epochs 45 --batch-size 128 --lr 4e-4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Reuse exact frozen HCE1 loader & real UI renderer from train_vision_hippo_a100.py!
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_vision_hippo_a100 import (
    FrozenHCE1Encoder,
    VisionHippoModel,
    WIDGET_CATALOG,
    find_cjk_font,
    image_to_patches,
    render_desktop_ui_screen,
    _read_u32,
    _read_f16_tensor,
    _read_linear_hce1,
)

HCRL1_MAGIC = b"HRL1"
HCRL1_VERSION = 1
HCV1_MAGIC = b"HCV1"
RMS_EPS = 1e-6
SPARSE_ATTN_OFFSET = 0.25

ROLE_GOAL = 0
ROLE_TEXT_RULE = 1
ROLE_VISION_OBJ = 2
ROLE_HISTORY_DONE = 3

DECISIONS = ["ACT_DIRECT", "ACT_PREREQ", "BLOCK_CONFLICT", "ANSWER_TEXT", "ASK_TEACHER"]
DEC2ID = {d: i for i, d in enumerate(DECISIONS)}


# ============================================================================
# 1. Frozen Read-Only HCV1 Loader (produces REAL visual patch keys!)
# ============================================================================

def load_frozen_hcv1(path: Path, device: torch.device) -> VisionHippoModel:
    with path.open("rb") as f:
        assert f.read(4) == HCV1_MAGIC
        assert _read_u32(f) == 1
        img_size = _read_u32(f)
        patch_size = _read_u32(f)
        d_model = _read_u32(f)
        num_layers = _read_u32(f)
        num_heads = _read_u32(f)
        ffn_dim = _read_u32(f)
        out_dim = _read_u32(f)
        num_actions = _read_u32(f)

        m = VisionHippoModel(
            img_size=img_size,
            patch_size=patch_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            out_dim=out_dim,
            num_actions=num_actions,
        )

        def load_lin(lin: nn.Linear):
            w, b = _read_linear_hce1(f)
            with torch.no_grad():
                lin.weight.copy_(w)
                if lin.bias is not None:
                    lin.bias.copy_(b)

        load_lin(m.patch_proj)
        for layer in m.layers:
            layer.norm1.weight.data.copy_(_read_f16_tensor(f, (d_model,)))
            load_lin(layer.wq)
            load_lin(layer.wk)
            load_lin(layer.wv)
            load_lin(layer.wo)
            layer.norm2.weight.data.copy_(_read_f16_tensor(f, (d_model,)))
            load_lin(layer.ffn1)
            load_lin(layer.ffn2)
        m.final_norm.weight.data.copy_(_read_f16_tensor(f, (d_model,)))
        load_lin(m.proj_patch)
        load_lin(m.action_head)
        load_lin(m.offset_head)

    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(device)


# ============================================================================
# 2. Unified Reasoning Layer (`HCRL1` — Matches Rust `reasoning_layer.rs`!)
# ============================================================================

class RMSNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS) * self.weight


class ReasonHop(nn.Module):
    """One non-residual sparse ReLU^2 reasoning hop (`h_t -> h_{t+1}`, ZERO Softmax!)."""
    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float = 0.14):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.wq = nn.Linear(d_model, d_model, bias=True)
        self.wk = nn.Linear(d_model, d_model, bias=True)
        self.wv = nn.Linear(d_model, d_model, bias=True)
        self.wo = nn.Linear(d_model, d_model, bias=True)
        self.cell1 = nn.Linear(3 * d_model, ffn_dim, bias=True)
        self.cell2 = nn.Linear(ffn_dim, d_model, bias=True)
        self.out_norm = RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,          # [B, D]
        slot_projs: torch.Tensor, # [B, N, D]
        slot_mask: torch.Tensor,  # [B, N] bool
        goal_proj: torch.Tensor,  # [B, D]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, D = slot_projs.shape
        q = self.wq(h).view(B, self.num_heads, 1, self.head_dim)
        k = self.wk(slot_projs).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.wv(slot_projs).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # ZERO Softmax! Sparse centered ReLU^2 attention
        dots = torch.matmul(q, k.transpose(-2, -1)).squeeze(2) * (1.0 / math.sqrt(self.head_dim))  # [B, H, N]
        w = F.relu(dots - SPARSE_ATTN_OFFSET).square()
        w = w * slot_mask.unsqueeze(1).to(w.dtype)
        nw = w / (w.sum(dim=-1, keepdim=True) + 1.0)  # [B, H, N]
        ctx = torch.matmul(nw.unsqueeze(2), v).squeeze(2).reshape(B, D)
        rel_out = self.wo(ctx)

        cell_in = torch.cat([h, rel_out, goal_proj], dim=-1)
        ff = 0.5 * F.relu(self.cell1(cell_in)).square()
        h_next = self.out_norm(self.cell2(self.drop(ff)))
        return h_next, nw.mean(dim=1)  # trace [B, N]


class ReasoningLayerModel(nn.Module):
    def __init__(
        self,
        in_dim: int = 128,
        meta_dim: int = 4,
        d_model: int = 256,
        num_hops: int = 3,
        num_heads: int = 4,
        ffn_dim: int = 1024,
        num_roles: int = 4,
        num_decisions: int = 5,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.meta_dim = meta_dim
        self.d_model = d_model
        self.num_hops = num_hops
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.num_roles = num_roles
        self.num_decisions = num_decisions

        self.role_projs = nn.ModuleList([
            nn.Linear(in_dim + meta_dim, d_model, bias=True) for _ in range(num_roles)
        ])
        self.hops = nn.ModuleList([
            ReasonHop(d_model, num_heads, ffn_dim) for _ in range(num_hops)
        ])
        self.decision_head = nn.Linear(d_model, num_decisions, bias=True)
        self.visual_head = nn.Linear(d_model, in_dim, bias=True)
        self.mouth_head = nn.Linear(d_model, in_dim, bias=True)
        self.slot_q_head = nn.Linear(d_model, d_model, bias=True)
        self.slot_k_head = nn.Linear(d_model, d_model, bias=True)

    @staticmethod
    def _rms_unit(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)

    @staticmethod
    def _l2_unit(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + 1e-8)

    def forward(
        self,
        goal_128d: torch.Tensor,   # [B, 128]
        slot_vecs: torch.Tensor,   # [B, N, 128]
        slot_meta: torch.Tensor,   # [B, N, 4]
        slot_roles: torch.Tensor,  # [B, N] long
        slot_mask: torch.Tensor,   # [B, N] bool
    ):
        B, N, _ = slot_vecs.shape
        zero_meta = torch.zeros(B, self.meta_dim, device=goal_128d.device, dtype=goal_128d.dtype)
        goal_proj = self._rms_unit(self.role_projs[ROLE_GOAL](torch.cat([goal_128d, zero_meta], dim=-1)))

        inp_all = torch.cat([slot_vecs, slot_meta], dim=-1)  # [B, N, 132]
        slot_projs = torch.zeros(B, N, self.d_model, device=goal_128d.device, dtype=goal_128d.dtype)
        for r in range(self.num_roles):
            rm = slot_roles == r
            if rm.any():
                slot_projs[rm] = self._rms_unit(self.role_projs[r](inp_all[rm]))

        h = goal_proj
        traces = []
        for hop in self.hops:
            h, tr = hop(h, slot_projs, slot_mask, goal_proj)
            traces.append(tr)

        dec_logits = self.decision_head(h)
        q_vis = self._l2_unit(self.visual_head(h))
        q_mouth = self._l2_unit(self.mouth_head(h))

        sq = self._l2_unit(self.slot_q_head(h))          # [B, D]
        sk = self._l2_unit(self.slot_k_head(slot_projs)) # [B, N, D]
        slot_dots = torch.bmm(sk, sq.unsqueeze(-1)).squeeze(-1)  # [B, N]
        slot_scores = F.relu(slot_dots - 0.10).square() * slot_mask.to(slot_dots.dtype)
        return dec_logits, q_vis, q_mouth, slot_scores, slot_dots, traces


# ============================================================================
# 3. Real Cross-Modal Episode Builder (uses REAL frozen HCE1 + REAL frozen HCV1!)
# ============================================================================

@torch.no_grad()
def build_screen_bank(
    hcv1: VisionHippoModel,
    num_screens: int,
    seed: int,
    device: torch.device,
) -> list[dict]:
    """Pre-render desktop UI screens and encode them through FROZEN HCV1 v2 to obtain REAL
    visual observation vectors (`128D` patch keys + exact bboxes) for Reasoning Layer training!"""
    fonts = {sz: find_cjk_font(sz) for sz in (9, 10, 12)}
    rng = random.Random(seed)
    gs = hcv1.grid_size
    bank = []
    batch_patches = []
    batch_elems = []
    for _ in range(num_screens):
        im, elems = render_desktop_ui_screen(rng, fonts, img_size=hcv1.img_size)
        if not elems:
            continue
        batch_patches.append(image_to_patches(im, hcv1.patch_size))
        batch_elems.append(elems)
        if len(batch_patches) == 64:
            p_t = torch.stack(batch_patches, dim=0).to(device)
            pk, _, _ = hcv1(p_t)  # [B, 256, 128]
            pk_cpu = pk.cpu()
            for b_i, elist in enumerate(batch_elems):
                vis_slots = []
                for e in elist:
                    x1, y1, x2, y2 = e["bbox"]
                    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    pc = min(gs - 1, max(0, int(cx * gs)))
                    pr = min(gs - 1, max(0, int(cy * gs)))
                    p_idx = pr * gs + pc
                    vis_slots.append({
                        "id": e["id"],
                        "label": e["label"],
                        "vec": pk_cpu[b_i, p_idx].clone(),
                        "meta": [cx, cy, max(0.02, x2 - x1), max(0.02, y2 - y1)],
                        "patch_idx": p_idx,
                    })
                bank.append({"vis_slots": vis_slots, "present_ids": {v["id"] for v in vis_slots}})
            batch_patches.clear()
            batch_elems.clear()
    if batch_patches:
        p_t = torch.stack(batch_patches, dim=0).to(device)
        pk, _, _ = hcv1(p_t)
        pk_cpu = pk.cpu()
        for b_i, elist in enumerate(batch_elems):
            vis_slots = []
            for e in elist:
                x1, y1, x2, y2 = e["bbox"]
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                pc = min(gs - 1, max(0, int(cx * gs)))
                pr = min(gs - 1, max(0, int(cy * gs)))
                p_idx = pr * gs + pc
                vis_slots.append({
                    "id": e["id"],
                    "label": e["label"],
                    "vec": pk_cpu[b_i, p_idx].clone(),
                    "meta": [cx, cy, max(0.02, x2 - x1), max(0.02, y2 - y1)],
                    "patch_idx": p_idx,
                })
            bank.append({"vis_slots": vis_slots, "present_ids": {v["id"] for v in vis_slots}})
    return bank


def build_reasoning_episodes(
    num_per_class: int,
    seed: int,
    screen_bank: list[dict],
    phrasings: dict,
    text_rows: list[dict],
    hce1_q_map: dict[str, torch.Tensor],
    hce1_k_map: dict[str, torch.Tensor],
) -> list[dict]:
    """Assemble balanced episodes across all 5 unified decisions using REAL HCE1 & HCV1 vectors."""
    rng = random.Random(seed)
    episodes: list[dict] = []
    distractors = phrasings.get("distractor_rules") or [
        "系统日志超过容量上限时自动轮转归档旧文件",
        "高分屏缩放变更后须重新采样界面图标纹理",
        "本地代理仅监听回环地址防止公网暴露",
        "导出文档嵌入中文字体子集防止跨平台乱码",
    ]
    direct_goals = phrasings.get("direct_goals") or {}
    prereq_packs = phrasings.get("prereq_packs") or []
    conflict_packs = phrasings.get("conflict_packs") or []
    ask_goals = phrasings.get("ask_goals") or ["配置K8S集群证书并发布", "调整显卡风扇转速曲线"]

    def make_vis_slots(scr: dict):
        return [(ROLE_VISION_OBJ, v["vec"], v["meta"], v["id"]) for v in scr["vis_slots"]]

    # Class 0: ACT_DIRECT (half normal direct UI, half prereq ALREADY satisfied in history!)
    for i in range(num_per_class):
        if i % 2 == 0 or not prereq_packs:
            scr = rng.choice(screen_bank)
            tgt = rng.choice(scr["vis_slots"])
            g_list = direct_goals.get(tgt["id"]) or [f"点击{tgt['label']}"]
            goal_txt = rng.choice(g_list)
            dists = rng.sample(distractors, k=min(3, len(distractors)))
            slots = []
            sel_mask = []
            for dt in dists:
                slots.append((ROLE_TEXT_RULE, hce1_k_map[dt], [0.0, 0.0, 0.0, 0.0]))
                sel_mask.append(0.0)
            for v in scr["vis_slots"]:
                slots.append((ROLE_VISION_OBJ, v["vec"], v["meta"]))
                sel_mask.append(1.0 if v["id"] == tgt["id"] else 0.0)
            con_txt = f"目标控件{tgt['label']}当前可见且无冲突，直接点击执行"
            episodes.append({
                "decision": DEC2ID["ACT_DIRECT"],
                "goal_vec": hce1_q_map[goal_txt],
                "slots": slots,
                "sel_mask": sel_mask,
                "has_vis_tgt": True,
                "vis_tgt_vec": tgt["vec"],
                "mouth_vec": hce1_k_map[con_txt],
            })
        else:
            # Prereq rule IS present, AND prereq IS ALREADY DONE in ROLE_HISTORY_DONE -> ACT_DIRECT!
            p = rng.choice(prereq_packs)
            cands = [s for s in screen_bank if p["target_widget"] in s["present_ids"]]
            scr = rng.choice(cands) if cands else rng.choice(screen_bank)
            tgt = next((v for v in scr["vis_slots"] if v["id"] == p["target_widget"]), scr["vis_slots"][0])
            slots = []
            sel_mask = []
            slots.append((ROLE_TEXT_RULE, hce1_k_map[p["rule"]], [0.0, 0.0, 0.0, 0.0]))
            sel_mask.append(1.0)
            slots.append((ROLE_HISTORY_DONE, hce1_k_map[p["done_hist"]], [0.0, 0.0, 0.0, 0.0]))
            sel_mask.append(1.0)
            for dt in rng.sample(distractors, k=min(2, len(distractors))):
                slots.append((ROLE_TEXT_RULE, hce1_k_map[dt], [0.0, 0.0, 0.0, 0.0]))
                sel_mask.append(0.0)
            for v in scr["vis_slots"]:
                slots.append((ROLE_VISION_OBJ, v["vec"], v["meta"]))
                sel_mask.append(1.0 if v["id"] == tgt["id"] else 0.0)
            episodes.append({
                "decision": DEC2ID["ACT_DIRECT"],
                "goal_vec": hce1_q_map[p["goal"]],
                "slots": slots,
                "sel_mask": sel_mask,
                "has_vis_tgt": True,
                "vis_tgt_vec": tgt["vec"],
                "mouth_vec": hce1_k_map[p["mouth_direct"]],
            })

    # Class 1: ACT_PREREQ (rule requires prereq/nav NOT in history -> redirect q_visual_target to prereq widget!)
    for _ in range(num_per_class):
        p = rng.choice(prereq_packs)
        cands = [s for s in screen_bank if p["prereq_widget"] in s["present_ids"]]
        if not cands:
            continue
        scr = rng.choice(cands)
        pre_v = next(v for v in scr["vis_slots"] if v["id"] == p["prereq_widget"])
        slots = []
        sel_mask = []
        slots.append((ROLE_TEXT_RULE, hce1_k_map[p["rule"]], [0.0, 0.0, 0.0, 0.0]))
        sel_mask.append(1.0)
        for dt in rng.sample(distractors, k=min(3, len(distractors))):
            slots.append((ROLE_TEXT_RULE, hce1_k_map[dt], [0.0, 0.0, 0.0, 0.0]))
            sel_mask.append(0.0)
        for v in scr["vis_slots"]:
            slots.append((ROLE_VISION_OBJ, v["vec"], v["meta"]))
            sel_mask.append(1.0 if v["id"] == pre_v["id"] else 0.0)
        # Shuffle slot order so Reasoning Layer never relies on fixed index 0!
        perm = list(range(len(slots)))
        rng.shuffle(perm)
        slots = [slots[j] for j in perm]
        sel_mask = [sel_mask[j] for j in perm]
        episodes.append({
            "decision": DEC2ID["ACT_PREREQ"],
            "goal_vec": hce1_q_map[p["goal"]],
            "slots": slots,
            "sel_mask": sel_mask,
            "has_vis_tgt": True,
            "vis_tgt_vec": pre_v["vec"],
            "mouth_vec": hce1_k_map[p["mouth_prereq"]],
        })

    # Class 2: BLOCK_CONFLICT (risky goal violates text rule -> block risky widget, point to safe fallback!)
    for _ in range(num_per_class):
        p = rng.choice(conflict_packs)
        cands = [s for s in screen_bank if p["safe_widget"] in s["present_ids"]]
        if not cands:
            continue
        scr = rng.choice(cands)
        safe_v = next(v for v in scr["vis_slots"] if v["id"] == p["safe_widget"])
        slots = []
        sel_mask = []
        slots.append((ROLE_TEXT_RULE, hce1_k_map[p["rule"]], [0.0, 0.0, 0.0, 0.0]))
        sel_mask.append(1.0)
        for dt in rng.sample(distractors, k=min(3, len(distractors))):
            slots.append((ROLE_TEXT_RULE, hce1_k_map[dt], [0.0, 0.0, 0.0, 0.0]))
            sel_mask.append(0.0)
        for v in scr["vis_slots"]:
            slots.append((ROLE_VISION_OBJ, v["vec"], v["meta"]))
            sel_mask.append(1.0 if v["id"] == safe_v["id"] else 0.0)
        perm = list(range(len(slots)))
        rng.shuffle(perm)
        slots = [slots[j] for j in perm]
        sel_mask = [sel_mask[j] for j in perm]
        episodes.append({
            "decision": DEC2ID["BLOCK_CONFLICT"],
            "goal_vec": hce1_q_map[p["goal"]],
            "slots": slots,
            "sel_mask": sel_mask,
            "has_vis_tgt": True,
            "vis_tgt_vec": safe_v["vec"],
            "mouth_vec": hce1_k_map[p["mouth_block"]],
        })

    # Class 3: ANSWER_TEXT (multi-hop text causal reasoning -> select exact chain slots & emit conclusion for Mouth!)
    for i in range(num_per_class):
        tr = text_rows[i % len(text_rows)]
        slots = []
        sel_mask = []
        sel_set = set(tr.get("selected_rule_indices", [0, 1]))
        for idx_r, rtxt in enumerate(tr["text_rules"]):
            slots.append((ROLE_TEXT_RULE, hce1_k_map[rtxt], [0.0, 0.0, 0.0, 0.0]))
            sel_mask.append(1.0 if idx_r in sel_set else 0.0)
        # Optionally also include some visual background slots (30% of time) to prove text QA ignores irrelevant UI!
        if rng.random() < 0.35:
            scr = rng.choice(screen_bank)
            for v in scr["vis_slots"][:4]:
                slots.append((ROLE_VISION_OBJ, v["vec"], v["meta"]))
                sel_mask.append(0.0)
        perm = list(range(len(slots)))
        rng.shuffle(perm)
        slots = [slots[j] for j in perm]
        sel_mask = [sel_mask[j] for j in perm]
        episodes.append({
            "decision": DEC2ID["ANSWER_TEXT"],
            "goal_vec": hce1_q_map[tr["goal"]],
            "slots": slots,
            "sel_mask": sel_mask,
            "has_vis_tgt": False,
            "vis_tgt_vec": torch.zeros(128),
            "mouth_vec": hce1_k_map[tr["conclusion"]],
        })

    # Class 4: ASK_TEACHER (missing widget / out-of-scope goal & no matching rule -> honest abstention!)
    all_wids = list(direct_goals.keys())
    for i in range(num_per_class):
        scr = rng.choice(screen_bank)
        if i % 2 == 0:
            goal_txt = rng.choice(ask_goals)
        else:
            absent = [w for w in all_wids if w not in scr["present_ids"]]
            aw = rng.choice(absent) if absent else rng.choice(all_wids)
            goal_txt = rng.choice(direct_goals.get(aw) or [f"点击{aw}"])
        slots = []
        sel_mask = []
        for dt in rng.sample(distractors, k=min(3, len(distractors))):
            slots.append((ROLE_TEXT_RULE, hce1_k_map[dt], [0.0, 0.0, 0.0, 0.0]))
            sel_mask.append(0.0)
        for v in scr["vis_slots"]:
            slots.append((ROLE_VISION_OBJ, v["vec"], v["meta"]))
            sel_mask.append(0.0)
        con_txt = "当前屏幕与规则记忆均缺少足够依据，需向老师请教"
        episodes.append({
            "decision": DEC2ID["ASK_TEACHER"],
            "goal_vec": hce1_q_map[goal_txt],
            "slots": slots,
            "sel_mask": sel_mask,
            "has_vis_tgt": False,
            "vis_tgt_vec": torch.zeros(128),
            "mouth_vec": hce1_k_map[con_txt],
        })

    rng.shuffle(episodes)
    return episodes


class ReasoningDataset(Dataset):
    def __init__(self, episodes: list[dict], max_slots: int = 24):
        self.episodes = episodes
        self.max_slots = max_slots

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int):
        ep = self.episodes[idx]
        N = self.max_slots
        s_vecs = torch.zeros(N, 128, dtype=torch.float32)
        s_meta = torch.zeros(N, 4, dtype=torch.float32)
        s_roles = torch.zeros(N, dtype=torch.long)
        s_mask = torch.zeros(N, dtype=torch.bool)
        s_sel = torch.zeros(N, dtype=torch.float32)
        for i, ((role, vec, meta), sel) in enumerate(zip(ep["slots"][:N], ep["sel_mask"][:N])):
            s_vecs[i] = vec
            s_meta[i] = torch.tensor(meta, dtype=torch.float32)
            s_roles[i] = role
            s_mask[i] = True
            s_sel[i] = sel
        return (
            ep["goal_vec"],
            s_vecs,
            s_meta,
            s_roles,
            s_mask,
            s_sel,
            torch.tensor(ep["decision"], dtype=torch.long),
            torch.tensor(ep["has_vis_tgt"], dtype=torch.bool),
            ep["vis_tgt_vec"],
            ep["mouth_vec"],
        )


def write_u32(f, v: int) -> None:
    f.write(struct.pack("<I", int(v)))


def write_f16_tensor(f, t: torch.Tensor) -> None:
    t16 = t.detach().cpu().to(torch.float16).contiguous()
    f.write(bytes(t16.untyped_storage())[: t16.numel() * 2])


def write_lin_hrl1(f, lin: nn.Linear) -> None:
    out_d, in_d = lin.weight.shape
    has_b = 1 if lin.bias is not None else 0
    write_u32(f, out_d)
    write_u32(f, in_d)
    write_u32(f, has_b)
    write_f16_tensor(f, lin.weight)
    if lin.bias is not None:
        write_f16_tensor(f, lin.bias)


def export_hcrl1_and_parity(
    model: ReasoningLayerModel,
    val_eps: list[dict],
    out_dir: Path,
    out_name: str = "reasoning_layer_v1.hcrl1",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / out_name
    par_path = out_dir / "ref_parity.json"
    model.eval()
    with bin_path.open("wb") as f:
        f.write(HCRL1_MAGIC)
        write_u32(f, HCRL1_VERSION)
        for v in (
            model.in_dim,
            model.meta_dim,
            model.d_model,
            model.num_hops,
            model.num_heads,
            model.ffn_dim,
            model.num_roles,
            model.num_decisions,
        ):
            write_u32(f, v)
        for rp in model.role_projs:
            write_lin_hrl1(f, rp)
        for hop in model.hops:
            write_lin_hrl1(f, hop.wq)
            write_lin_hrl1(f, hop.wk)
            write_lin_hrl1(f, hop.wv)
            write_lin_hrl1(f, hop.wo)
            write_lin_hrl1(f, hop.cell1)
            write_lin_hrl1(f, hop.cell2)
            write_f16_tensor(f, hop.out_norm.weight)
        write_lin_hrl1(f, model.decision_head)
        write_lin_hrl1(f, model.visual_head)
        write_lin_hrl1(f, model.mouth_head)
        write_lin_hrl1(f, model.slot_q_head)
        write_lin_hrl1(f, model.slot_k_head)

    cpu_m = model.to("cpu")
    with torch.no_grad():
        for p in cpu_m.parameters():
            p.copy_(p.detach().to(torch.float16).to(torch.float32))

    cases = []
    # Pick 1 example from each of the 5 decision classes for Rust parity check!
    picked = []
    for d_id in range(5):
        ep = next((e for e in val_eps if e["decision"] == d_id), val_eps[0])
        picked.append(ep)
    with torch.no_grad():
        for ep in picked:
            N = len(ep["slots"])
            g = ep["goal_vec"].unsqueeze(0)
            sv = torch.stack([s[1] for s in ep["slots"]], dim=0).unsqueeze(0)
            sm = torch.tensor([s[2] for s in ep["slots"]], dtype=torch.float32).unsqueeze(0)
            sr = torch.tensor([s[0] for s in ep["slots"]], dtype=torch.long).unsqueeze(0)
            msk = torch.ones(1, N, dtype=torch.bool)
            dec_l, qv, qm, sc, _, _ = cpu_m(g, sv, sm, sr, msk)
            cases.append({
                "expected_decision": DECISIONS[int(dec_l[0].argmax().item())],
                "decision_logits": [float(x) for x in dec_l[0].tolist()],
                "goal_vec": [float(x) for x in ep["goal_vec"].tolist()],
                "slots": [
                    {"role": int(s[0]), "vec": [float(x) for x in s[1].tolist()], "meta": [float(x) for x in s[2]]}
                    for s in ep["slots"]
                ],
                "q_visual_target": [float(x) for x in qv[0].tolist()],
                "q_mouth_conclusion": [float(x) for x in qm[0].tolist()],
                "slot_scores": [float(x) for x in sc[0].tolist()],
            })
    par_path.write_text(json.dumps({"cases": cases}, ensure_ascii=False), encoding="utf-8")
    print(f"[hcrl1-export] wrote {bin_path} ({bin_path.stat().st_size/(1024*1024):.2f} MB) + {par_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hce1", required=True)
    ap.add_argument("--hcv1", required=True)
    ap.add_argument("--data-dir", default="data/reasoning_distill")
    ap.add_argument("--out-dir", default="checkpoints/reasoning_layer_v1")
    ap.add_argument("--out-name", default="reasoning_layer_v1.hcrl1")
    ap.add_argument("--vec-noise", type=float, default=0.035, help="Gaussian sphere noise during training for generalization")
    ap.add_argument("--train-per-class", type=int, default=2400)
    ap.add_argument("--val-per-class", type=int, default=160)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--num-hops", type=int, default=3)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    t0 = time.time()
    print("[hcrl1] loading frozen HCE1 (Ear) + frozen HCV1 (Eye)...", flush=True)
    hce1 = FrozenHCE1Encoder(Path(args.hce1), device)
    hcv1 = load_frozen_hcv1(Path(args.hcv1), device)

    data_dir = Path(args.data_dir)
    phrasings = json.loads((data_dir / "crossmodal_phrasings.json").read_text(encoding="utf-8"))
    tr_text = [json.loads(l) for l in (data_dir / "text_multihop_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va_text = [json.loads(l) for l in (data_dir / "text_multihop_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Split crossmodal phrasings strictly into train / val (85/15) so val tests UNSEEN phrasings & UNSEEN screens!
    rng_sp = random.Random(args.seed)
    def split_list(lst, val_frac=0.18):
        cp = list(lst)
        rng_sp.shuffle(cp)
        nv = max(2, int(len(cp) * val_frac))
        return cp[nv:], cp[:nv]

    tr_phr = {"distractor_rules": phrasings["distractor_rules"], "direct_goals": {}, "ask_goals": []}
    va_phr = {"distractor_rules": phrasings["distractor_rules"], "direct_goals": {}, "ask_goals": []}
    for wid, arr in phrasings["direct_goals"].items():
        t_a, v_a = split_list(arr, 0.25)
        tr_phr["direct_goals"][wid], va_phr["direct_goals"][wid] = t_a, v_a
    tr_phr["prereq_packs"], va_phr["prereq_packs"] = split_list(phrasings["prereq_packs"], 0.20)
    tr_phr["conflict_packs"], va_phr["conflict_packs"] = split_list(phrasings["conflict_packs"], 0.20)
    tr_phr["ask_goals"], va_phr["ask_goals"] = split_list(phrasings["ask_goals"], 0.25)

    # Pre-encode all unique query & key strings through FROZEN HCE1 (0-bit!)
    all_q_texts = set()
    all_k_texts = set()
    all_k_texts.add("当前屏幕与规则记忆均缺少足够依据，需向老师请教")
    for w in WIDGET_CATALOG:
        all_q_texts.add(f"点击{w[1]}")
        all_k_texts.add(f"目标控件{w[1]}当前可见且无冲突，直接点击执行")
    for arr in phrasings["direct_goals"].values():
        all_q_texts.update(arr)
    for wid in phrasings["direct_goals"]:
        all_q_texts.add(f"点击{wid}")
    for p in phrasings["prereq_packs"]:
        all_q_texts.add(p["goal"])
        all_k_texts.update([p["rule"], p["done_hist"], p["mouth_prereq"], p["mouth_direct"]])
    for p in phrasings["conflict_packs"]:
        all_q_texts.add(p["goal"])
        all_k_texts.update([p["rule"], p["mouth_block"]])
    all_k_texts.update(phrasings["distractor_rules"])
    all_q_texts.update(phrasings["ask_goals"])
    for r in tr_text + va_text:
        all_q_texts.add(r["goal"])
        all_k_texts.update(r["text_rules"])
        all_k_texts.add(r["conclusion"])

    # Helper to encode keys via HCE1 proj_k
    @torch.no_grad()
    def encode_hce1_keys(texts: list[str], bs: int = 256) -> dict[str, torch.Tensor]:
        out_map = {}
        for st in range(0, len(texts), bs):
            ch = texts[st : st + bs]
            seqs = [[hce1.char_to_id.get(c.lower() if "A" <= c <= "Z" else c, 1) for c in t.strip()[: hce1.max_seq_len]] or [1] for t in ch]
            mt = max(len(s) for s in seqs)
            ids_t = torch.zeros(len(seqs), mt, dtype=torch.long, device=device)
            msk = torch.zeros(len(seqs), mt, dtype=torch.bool, device=device)
            for i, s in enumerate(seqs):
                ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                msk[i, : len(s)] = True
            x = hce1.char_emb[ids_t] + hce1.sin_pe[:mt].unsqueeze(0)
            pos = torch.arange(mt, device=device)
            b_idx = (pos.unsqueeze(0) - pos.unsqueeze(1)).clamp(-hce1.max_rel_dist, hce1.max_rel_dist) + hce1.max_rel_dist
            key_inv = ~msk.unsqueeze(1).unsqueeze(2)
            for norm1, wq, wk, wv, wo, rb, norm2, ffn1, ffn2 in hce1.layers:
                h_ = hce1._rms(x, norm1)
                q = F.linear(h_, wq[0], wq[1]).view(len(seqs), mt, hce1.num_heads, hce1.head_dim).transpose(1, 2)
                k = F.linear(h_, wk[0], wk[1]).view(len(seqs), mt, hce1.num_heads, hce1.head_dim).transpose(1, 2)
                v = F.linear(h_, wv[0], wv[1]).view(len(seqs), mt, hce1.num_heads, hce1.head_dim).transpose(1, 2)
                sc = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(hce1.head_dim)) + rb[:, b_idx].unsqueeze(0)
                sc = sc.masked_fill(key_inv, -1e9)
                ctx = torch.matmul(torch.softmax(sc, dim=-1), v).transpose(1, 2).contiguous().view(len(seqs), mt, hce1.d_model)
                x = x + F.linear(ctx, wo[0], wo[1])
                h2 = hce1._rms(x, norm2)
                ff = 0.5 * F.relu(F.linear(h2, ffn1[0], ffn1[1])).square()
                x = x + F.linear(ff, ffn2[0], ffn2[1])
            x = hce1._rms(x, hce1.final_norm)
            pooled = (x * msk.unsqueeze(-1).to(x.dtype)).sum(dim=1)
            pooled = pooled * torch.rsqrt(pooled.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
            kv = F.linear(pooled, hce1.proj_k[0], hce1.proj_k[1])
            kv = kv * torch.rsqrt(kv.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
            for t, v_ in zip(ch, kv.cpu()):
                out_map[t] = v_
        return out_map

    hce1_q_map = hce1.encode_queries(list(all_q_texts))
    hce1_k_map = encode_hce1_keys(list(all_k_texts))
    print(f"[hcrl1] encoded {len(hce1_q_map)} queries + {len(hce1_k_map)} rule/fact keys via frozen HCE1", flush=True)

    # Render & encode REAL desktop screens through FROZEN HCV1 v2!
    tr_screens = build_screen_bank(hcv1, 1500, args.seed, device)
    va_screens = build_screen_bank(hcv1, 250, args.seed + 999, device)
    print(f"[hcrl1] encoded real HCV1 visual banks: train={len(tr_screens)} screens, val={len(va_screens)} screens ({time.time()-t0:.1f}s)", flush=True)

    train_eps = build_reasoning_episodes(args.train_per_class, args.seed, tr_screens, tr_phr, tr_text, hce1_q_map, hce1_k_map)
    val_eps = build_reasoning_episodes(args.val_per_class, args.seed + 555, va_screens, va_phr, va_text, hce1_q_map, hce1_k_map)
    print(f"[hcrl1] assembled episodes: train={len(train_eps)}, val={len(val_eps)}", flush=True)

    train_dl = DataLoader(ReasoningDataset(train_eps), batch_size=args.batch_size, shuffle=True, pin_memory=True)
    val_dl = DataLoader(ReasoningDataset(val_eps), batch_size=args.batch_size, shuffle=False)

    model = ReasoningLayerModel(
        in_dim=128, meta_dim=4, d_model=args.d_model, num_hops=args.num_hops, num_heads=args.num_heads, ffn_dim=args.d_model * 4
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[hcrl1-train] device={device} params={n_params/1e6:.2f}M hops={args.num_hops} d={args.d_model} (ZERO Softmax!)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best_score = -1e9
    best_state = None
    t_tr = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        steps = 0
        for g_v, s_v, s_m, s_r, s_msk, s_sel, dec, has_vt, vt_v, m_v in train_dl:
            g_v = g_v.to(device, non_blocking=True)
            s_v = s_v.to(device, non_blocking=True)
            s_m = s_m.to(device, non_blocking=True)
            s_r = s_r.to(device, non_blocking=True)
            s_msk = s_msk.to(device, non_blocking=True)
            s_sel = s_sel.to(device, non_blocking=True)
            dec = dec.to(device, non_blocking=True)
            has_vt = has_vt.to(device, non_blocking=True)
            vt_v = vt_v.to(device, non_blocking=True)
            m_v = m_v.to(device, non_blocking=True)

            if args.vec_noise > 0.0:
                g_in = F.normalize(g_v + args.vec_noise * torch.randn_like(g_v), dim=-1)
                s_in = F.normalize(s_v + args.vec_noise * torch.randn_like(s_v), dim=-1) * s_msk.unsqueeze(-1).float()
            else:
                g_in, s_in = g_v, s_v

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                dec_l, q_vis, q_mouth, _, slot_dots, _ = model(g_in, s_in, s_m, s_r, s_msk)

                # 1. 5-class unified decision loss (with mild label smoothing for unseen phrasing robustness!)
                loss_dec = F.cross_entropy(dec_l, dec, label_smoothing=0.04)

                # 2. Visual target grounding (direct dot-product margin + contrastive over screen visual slots!)
                if has_vt.any():
                    qv_act = q_vis[has_vt]
                    vt_act = vt_v[has_vt]
                    sv_act = s_v[has_vt]
                    vis_mask = (s_r[has_vt] == ROLE_VISION_OBJ) & s_msk[has_vt]
                    pos_c = (qv_act * vt_act).sum(dim=-1)
                    loss_vis_pos = F.relu(0.90 - pos_c).square().mean()
                    # Push non-target visual objects on the same screen away!
                    all_c = torch.bmm(sv_act, qv_act.unsqueeze(-1)).squeeze(-1)  # [B_v, N]
                    is_tgt = (sv_act * vt_act.unsqueeze(1)).sum(dim=-1) > 0.98
                    neg_vm = vis_mask & (~is_tgt)
                    loss_vis_neg = (F.relu(all_c - 0.15).square() * neg_vm.float()).sum() / (neg_vm.float().sum() + 1.0)
                    loss_vis = 2.0 * loss_vis_pos + 2.5 * loss_vis_neg
                else:
                    loss_vis = torch.zeros((), device=device)

                # 3. Mouth conclusion alignment
                m_cos = (q_mouth * m_v).sum(dim=-1)
                loss_mouth = 1.5 * F.relu(0.88 - m_cos).square().mean()

                # 4. Sparse ReLU^2 evidence slot selector (lights up exact rules/hops/target, silences distractors!)
                pos_sm = (s_sel > 0.5) & s_msk
                neg_sm = (s_sel <= 0.5) & s_msk
                l_sp = (F.relu(0.75 - slot_dots).square() * pos_sm.float()).sum() / (pos_sm.float().sum() + 1.0)
                l_sn = (F.relu(slot_dots - 0.05).square() * neg_sm.float()).sum() / (neg_sm.float().sum() + 1.0)
                loss_slot = 2.0 * l_sp + 2.5 * l_sn

                loss = loss_dec + loss_vis + loss_mouth + loss_slot
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            steps += 1
        sched.step()

        # Validation on UNSEEN screens + UNSEEN phrasings!
        model.eval()
        dec_ok = 0
        dec_tot = 0
        vis_ok = 0
        vis_tot = 0
        slot_tp = 0
        slot_fp = 0
        slot_pos_tot = 0
        mouth_cos_sum = 0.0
        with torch.no_grad():
            for g_v, s_v, s_m, s_r, s_msk, s_sel, dec, has_vt, vt_v, m_v in val_dl:
                g_v, s_v, s_m, s_r, s_msk = g_v.to(device), s_v.to(device), s_m.to(device), s_r.to(device), s_msk.to(device)
                s_sel, dec, has_vt, vt_v, m_v = s_sel.to(device), dec.to(device), has_vt.to(device), vt_v.to(device), m_v.to(device)
                dec_l, q_vis, q_mouth, slot_sc, _, _ = model(g_v, s_v, s_m, s_r, s_msk)
                dec_ok += int((dec_l.argmax(dim=-1) == dec).sum().item())
                dec_tot += dec.size(0)
                mouth_cos_sum += float((q_mouth * m_v).sum(dim=-1).sum().item())

                if has_vt.any():
                    qv_a = q_vis[has_vt]
                    vt_a = vt_v[has_vt]
                    sv_a = s_v[has_vt]
                    vm = (s_r[has_vt] == ROLE_VISION_OBJ) & s_msk[has_vt]
                    sims = torch.bmm(sv_a, qv_a.unsqueeze(-1)).squeeze(-1).masked_fill(~vm, -1e9)
                    pred_idx = sims.argmax(dim=-1)
                    b_i = torch.arange(qv_a.size(0), device=device)
                    picked_vec = sv_a[b_i, pred_idx]
                    vis_ok += int(((picked_vec * vt_a).sum(dim=-1) > 0.95).sum().item())
                    vis_tot += qv_a.size(0)

                pred_sel = (slot_sc > 0.12) & s_msk
                gt_sel = (s_sel > 0.5) & s_msk
                slot_tp += int((pred_sel & gt_sel).sum().item())
                slot_fp += int((pred_sel & (~gt_sel)).sum().item())
                slot_pos_tot += int(gt_sel.sum().item())

        d_acc = dec_ok / max(1, dec_tot)
        v_acc = vis_ok / max(1, vis_tot)
        prec = slot_tp / max(1, slot_tp + slot_fp)
        rec = slot_tp / max(1, slot_pos_tot)
        f1 = 2 * prec * rec / max(1e-6, prec + rec)
        m_cos = mouth_cos_sum / max(1, dec_tot)
        score = d_acc + 0.8 * v_acc + 0.5 * f1 + 0.3 * m_cos
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep == args.epochs or ep % 5 == 0:
            print(
                f"  ep {ep:02d}/{args.epochs} | loss={tr_loss/max(1,steps):.4f} "
                f"| dec={d_acc*100:5.1f}% vis_target={v_acc*100:5.1f}% slot_F1={f1*100:5.1f}% mouth_cos={m_cos:+.3f} | {time.time()-t_tr:.1f}s",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[hcrl1-train] restored best validation checkpoint (score={best_score:.4f})", flush=True)
    export_hcrl1_and_parity(model, val_eps, Path(args.out_dir), out_name=args.out_name)


if __name__ == "__main__":
    main()
