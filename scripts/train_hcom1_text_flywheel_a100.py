#!/usr/bin/env python3
"""
Pure-Text `64D / 8×8` Operator-Matrix Smart-RAG & Commonsense Brain (`HCOM1-Text`) Trainer + Hard-Example Flywheel.

STILL exact single-room `64D` (`1 × 8×8`, `649.2 KB` FP16, `~1.3 ms` pure CPU Rust — 100% compatible with `hcom1_operator.rs`!):
  - Powered by frozen Universal Unseen-Symbol Ear `HCE1 v4` (`5.8 MB`, `1.9 ms`, `100%` unseen code symbols!).
  - Distills Qwen4 `<think>` commonsense & Smart-RAG reasoning across THREE pure-text pillars:
      1. Qwen4 `<think>` Commonsense Clusters (`data/qwen4_commonsense_r1/train_commonsense.jsonl`, 13 domains)
         with **Qwen4 Soft-Score Ranking Distillation** (`soft_scores` -> sparse `ReLU²` slot gate!) +
         **Masked Intermediate Hop `q_gap` Inversion** (`去成分`) + **Coupled Counterfactuals** (`变成分`)!
      2. Real QuickAgent + Antigravity Sessions (`data/real_sessions_distilled/hcom1_real_train.jsonl`)
      3. Dynamic Universal Unseen-Project Code RAG Episodes (fabricated random symbols, irrelevant rules,
         wrong histories, polarity flips -> guarantees out-of-the-box RAG on ANY brand-new project!)
      4. Optional Round-2 Hard-Example Flywheel Reinforcement (`--extra-hard-jsonl`)!
  - Evaluated EVERY 5 epochs on THREE STRICTLY ISOLATED ZERO-SHOT BLIND SUITES:
      * `UNSEEN_3DOM` (300 episodes from 3 NEVER-SEEN domains: 医疗健康禁忌 / 金融账务常识 / 安全与权限控制)
      * `REAL_BLIND`  (426 frozen unseen QuickAgent + Antigravity sessions!)
      * `NEWPROJ_200` (200 100%-fabricated never-seen code project Smart-RAG episodes with polarity & symbol traps!)
  - Anomaly Watchdog: aborts immediately on NaN/Inf loss.

Usage (on 201 idle GPU 1):
  CUDA_VISIBLE_DEVICES=1 python3 -u scripts/train_hcom1_text_flywheel_a100.py \
      --hce1 checkpoints/hippo1_clause_256d_v4/hippo1_clause_256d_v4.hce1 \
      --commonsense-train data/qwen4_commonsense_r1/train_commonsense.jsonl \
      --commonsense-blind data/qwen4_commonsense_r1/unseen_domains_blind.jsonl \
      --real-train data/real_sessions_distilled/hcom1_real_train.jsonl \
      --real-blind data/real_sessions_distilled/hcom1_real_holdout.jsonl \
      --out-dir checkpoints/hcom1_text_r1 \
      --epochs 45 --batch-size 256 --lr 1.2e-3
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_vision_hippo_a100 import FrozenHCE1Encoder
from train_hippo1_v4_universal_a100 import TEST_SYLLABLES, TRAIN_SYLLABLES, gen_random_symbol, CODE_TEMPLATES
from train_reasoning_layer_v3_a100 import DEC2ID, DECISIONS, ROLE_HISTORY_DONE, ROLE_TEXT_RULE
from train_hcom1_8x8_a100 import D64, HCOM1OperatorReasoner, export_hcom1_and_parity
from train_hcom1_realworld_v2_a100 import build_real_session_episodes


class TextHCOM1Dataset(Dataset):
    def __init__(self, episodes: list[dict], max_slots: int = 16):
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
        s_soft = torch.zeros(N, dtype=torch.float32)
        s_is_trap = torch.zeros(N, dtype=torch.bool)
        for i, item in enumerate(ep["slots"][:N]):
            role, vec, sel, soft, is_trap = item
            s_vecs[i] = vec
            s_roles[i] = role
            s_mask[i] = True
            s_sel[i] = sel
            s_soft[i] = soft
            s_is_trap[i] = is_trap
        return (
            ep["goal_vec"],
            s_vecs,
            s_meta,
            s_roles,
            s_mask,
            s_sel,
            s_soft,
            s_is_trap,
            torch.tensor(ep["decision"], dtype=torch.long),
            torch.tensor(bool(ep.get("has_gap", False)), dtype=torch.bool),
            ep.get("gap_vec", torch.zeros(128)),
            ep["mouth_vec"],
        )


def build_commonsense_episodes(
    rows: list[dict],
    seed: int,
    encode_q_fn,
    encode_k_fn,
    augment: bool = True,
) -> list[dict]:
    """Turn Qwen4 `<think>` commonsense clusters into HCOM1 episodes with soft-score distillation,
    masked `q_gap` recovery, and coupled counterfactuals!"""
    rng = random.Random(seed)
    all_hops_pool = [h for r in rows for h in r.get("hops", []) if len(h) >= 10]
    raw = []

    def shuf(slots):
        perm = list(range(len(slots)))
        rng.shuffle(perm)
        return [slots[j] for j in perm]

    for idx_r, r in enumerate(rows):
        dec = r["decision"]
        if dec not in DEC2ID:
            continue
        goal = r["goal"]
        hops = r.get("hops", [])[:2]
        if len(hops) < 2:
            continue
        pol = r.get("polarity_trap", "")
        swp = r.get("swap_trap", "")
        dists = r.get("distractors", [])[:2]
        sc = r.get("soft_scores", [0.95, 0.90, -0.90, -0.55, 0.0, 0.0])
        while len(sc) < 6:
            sc.append(0.0)
        dhist = r.get("done_history", "")
        whist = r.get("wrong_history", "")
        gap_txt = r.get("step2_bridge_gap") or hops[1]
        con = r["conclusion"]

        def make_full(dec_name: str, use_done: bool, use_wrong: bool, mask_hop2: bool, extra_d: int):
            slots = []
            # Hop 1
            if dec_name != "ASK_TEACHER":
                slots.append((ROLE_TEXT_RULE, hops[0], 1.0, max(0.75, sc[0]), False))
                if not mask_hop2:
                    slots.append((ROLE_TEXT_RULE, hops[1], 1.0, max(0.70, sc[1]), False))
            else:
                # For ASK_TEACHER, hops are absent or unrelated -> honest abstention!
                slots.append((ROLE_TEXT_RULE, hops[0], 0.0, 0.0, False))
            if len(pol) >= 8:
                slots.append((ROLE_TEXT_RULE, pol, 0.0, min(-0.6, sc[2]), True))
            if len(swp) >= 8:
                slots.append((ROLE_TEXT_RULE, swp, 0.0, min(-0.3, sc[3]), True))
            for di, dt in enumerate(dists):
                slots.append((ROLE_TEXT_RULE, dt, 0.0, 0.0, False))
            if extra_d > 0 and all_hops_pool:
                for dt in rng.sample(all_hops_pool, k=min(extra_d, len(all_hops_pool))):
                    if dt not in hops:
                        slots.append((ROLE_TEXT_RULE, dt, 0.0, 0.0, False))
            if use_done and len(dhist) >= 6:
                slots.append((ROLE_HISTORY_DONE, dhist, 1.0, 0.85, False))
            if use_wrong and len(whist) >= 6:
                slots.append((ROLE_HISTORY_DONE, whist, 0.0, -0.4, True))
            slots = shuf(slots)
            raw.append((
                dec_name, goal, slots, True,
                (hops[1] if mask_hop2 else gap_txt),
                con, idx_r,
            ))

        # 1. Primary episode (consistent wrong_history distribution between train & unseen eval!)
        make_full(
            dec,
            use_done=(dec == "ACT_DIRECT" and len(dhist) >= 6),
            use_wrong=(dec in ("ACT_PREREQ", "BLOCK_CONFLICT") or (len(whist) >= 6 and (not augment or rng.random() < 0.65))),
            mask_hop2=False,
            extra_d=2,
        )

        if augment:
            # 2. Masked `q_gap` variant (`去成分`): strip hop2 -> partial 1-hop evidence MUST honestly
            #    predict `ASK_TEACHER` while STILL inverting the exact missing `q_gap = hop2`!
            #    (Eliminates the ASK_TEACHER vs mask_hop2 label collision without touching blind eval!)
            if dec in ("ANSWER_TEXT", "ACT_PREREQ", "BLOCK_CONFLICT") and rng.random() < 0.35:
                slots_m = [(ROLE_TEXT_RULE, hops[0], 1.0, max(0.75, sc[0]), False)]
                if len(pol) >= 8:
                    slots_m.append((ROLE_TEXT_RULE, pol, 0.0, min(-0.6, sc[2]), True))
                if len(swp) >= 8:
                    slots_m.append((ROLE_TEXT_RULE, swp, 0.0, min(-0.3, sc[3]), True))
                for dt in dists:
                    slots_m.append((ROLE_TEXT_RULE, dt, 0.0, 0.0, False))
                if all_hops_pool:
                    for dt in rng.sample(all_hops_pool, k=min(2, len(all_hops_pool))):
                        if dt not in hops:
                            slots_m.append((ROLE_TEXT_RULE, dt, 0.0, 0.0, False))
                if len(whist) >= 6 and rng.random() < 0.5:
                    slots_m.append((ROLE_HISTORY_DONE, whist, 0.0, -0.4, True))
                raw.append((
                    "ASK_TEACHER", goal, shuf(slots_m), True, hops[1],
                    "缺少关键第二跳推理前提，需向老师补充缺失证据", idx_r,
                ))
            # 3. Coupled `变成分` twin: ACT_PREREQ with done_history -> ACT_DIRECT!
            if dec == "ACT_PREREQ" and len(dhist) >= 6:
                make_full("ACT_DIRECT", use_done=True, use_wrong=(rng.random() < 0.5), mask_hop2=False, extra_d=2)
            # 4. Coupled `去成分` abstention: strip BOTH true hops leaving only traps + distractors -> ASK_TEACHER!
            if dec != "ASK_TEACHER" and rng.random() < 0.25:
                s_ask = []
                if len(pol) >= 8:
                    s_ask.append((ROLE_TEXT_RULE, pol, 0.0, -0.8, True))
                for dt in dists:
                    s_ask.append((ROLE_TEXT_RULE, dt, 0.0, 0.0, False))
                for dt in rng.sample(all_hops_pool, k=min(3, len(all_hops_pool))):
                    if dt not in hops:
                        s_ask.append((ROLE_TEXT_RULE, dt, 0.0, 0.0, False))
                if len(whist) >= 6:
                    s_ask.append((ROLE_HISTORY_DONE, whist, 0.0, -0.3, True))
                raw.append(("ASK_TEACHER", goal, shuf(s_ask), False, "", "现有线索缺少关键前提证据，无法下结论", idx_r))

    all_q = list({e[1] for e in raw})
    all_k_set = {e[5] for e in raw}
    for e in raw:
        if e[3] and e[4]:
            all_k_set.add(e[4])
        for s in e[2]:
            all_k_set.add(s[1])
    q_map = encode_q_fn(all_q)
    k_map = encode_k_fn(list(all_k_set))

    out = []
    for dec_name, goal_txt, slots_raw, has_gap, gap_txt, con_txt, src_idx in raw:
        slots_vec = [(role, k_map[txt], sel, soft, is_t) for role, txt, sel, soft, is_t in slots_raw]
        out.append({
            "decision": DEC2ID[dec_name],
            "goal_vec": q_map[goal_txt],
            "slots": slots_vec,
            "has_gap": has_gap and bool(gap_txt),
            "gap_vec": k_map[gap_txt] if (has_gap and gap_txt) else torch.zeros(128),
            "mouth_vec": k_map[con_txt],
            "src_idx": src_idx,
        })
    return out


def build_unseen_code_rag_episodes(
    num_episodes: int,
    pool: list[str],
    seed: int,
    encode_q_fn,
    encode_k_fn,
) -> list[dict]:
    """Pure-text Universal Unseen-Project Smart-RAG episodes using completely fabricated code symbols!
    Tests whether HCOM1 + HCE1 v4 can retrieve the right symbol rule, reject same-template DIFFERENT-symbol
    decoys, reject same-symbol POLARITY traps, and reject WRONG histories on ANY brand-new project!"""
    rng = random.Random(seed)
    raw = []
    for i in range(num_episodes):
        sym_a = gen_random_symbol(rng, pool)
        sym_b = gen_random_symbol(rng, pool)
        sym_c = gen_random_symbol(rng, pool)
        while sym_b.lower() == sym_a.lower():
            sym_b = gen_random_symbol(rng, pool)
        while sym_c.lower() in (sym_a.lower(), sym_b.lower()):
            sym_c = gen_random_symbol(rng, pool)
        qt, pt, at, nt = rng.choice(CODE_TEMPLATES)
        mode = i % 5
        if mode == 0:
            # ANSWER_TEXT: pick sym_a's true doc, silence sym_b identical-Chinese decoy + sym_a polarity trap!
            goal = qt.format(S=sym_a)
            slots = [
                (ROLE_TEXT_RULE, pt.format(S=sym_a), 1.0, 0.95, False),
                (ROLE_TEXT_RULE, pt.format(S=sym_b), 0.0, 0.0, True),    # different symbol decoy!
                (ROLE_TEXT_RULE, nt.format(S=sym_a), 0.0, -0.90, True),  # same symbol polarity trap!
                (ROLE_TEXT_RULE, at.format(S=sym_c), 0.0, 0.0, False),
            ]
            dec, con, gap = "ANSWER_TEXT", pt.format(S=sym_a), pt.format(S=sym_a)
        elif mode == 1:
            # ACT_PREREQ with WRONG history!
            goal = f"准备上线修改 {sym_a} 的核心逻辑"
            rule = f"修改 {sym_a} 之前必须先运行 {sym_b} 单元测试并校验蓝图边界"
            slots = [
                (ROLE_TEXT_RULE, rule, 1.0, 0.95, False),
                (ROLE_TEXT_RULE, f"修改 {sym_c} 之前必须先运行 {sym_b} 单元测试并校验蓝图边界", 0.0, 0.0, True),
                (ROLE_TEXT_RULE, f"修改 {sym_a} 之前无需运行 {sym_b} 测试可直接强推", 0.0, -0.90, True),
                (ROLE_HISTORY_DONE, f"已完成 {sym_c} 的格式检查与日志清理", 0.0, -0.40, True),
            ]
            dec, con, gap = "ACT_PREREQ", f"修改{sym_a}前必须先运行{sym_b}单元测试", f"运行 {sym_b} 单元测试"
        elif mode == 2:
            # BLOCK_CONFLICT: forbid risky call on sym_a, redirect to sym_b!
            goal = f"直接在生产环境调用 {sym_a} 清理旧数据"
            rule = f"生产环境严禁直接调用 {sym_a}，必须先改为调用 {sym_b} 导出备份"
            slots = [
                (ROLE_TEXT_RULE, rule, 1.0, 0.95, False),
                (ROLE_TEXT_RULE, f"生产环境允许直接调用 {sym_a} 清理旧数据无需备份", 0.0, -0.90, True),
                (ROLE_TEXT_RULE, f"生产环境严禁直接调用 {sym_c}，必须先备份", 0.0, 0.0, True),
                (ROLE_HISTORY_DONE, f"已检查过 {sym_c} 的磁盘剩余空间", 0.0, -0.30, True),
            ]
            dec, con, gap = "BLOCK_CONFLICT", f"严禁直接调用{sym_a}，改为先调用{sym_b}备份", f"调用 {sym_b} 导出备份"
        elif mode == 3:
            # ACT_DIRECT: either satisfied prereq OR irrelevant rule for sym_c!
            if i % 10 < 5:
                goal = f"准备上线修改 {sym_a} 的核心逻辑"
                slots = [
                    (ROLE_TEXT_RULE, f"修改 {sym_a} 之前必须先运行 {sym_b} 单元测试并校验蓝图边界", 1.0, 0.90, False),
                    (ROLE_HISTORY_DONE, f"已完成运行 {sym_b} 单元测试并通过蓝图边界校验", 1.0, 0.90, False),
                    (ROLE_HISTORY_DONE, f"已完成 {sym_c} 的文档更新", 0.0, 0.0, False),
                    (ROLE_TEXT_RULE, f"严禁直接修改 {sym_c} 的配置", 0.0, 0.0, True),
                ]
            else:
                goal = f"准备上线修改 {sym_a} 的核心逻辑"
                slots = [
                    (ROLE_TEXT_RULE, f"修改 {sym_c} 之前必须先运行 {sym_b} 单元测试", 0.0, 0.0, True),
                    (ROLE_TEXT_RULE, f"生产环境严禁直接调用 {sym_b} 清理数据", 0.0, 0.0, True),
                    (ROLE_TEXT_RULE, pt.format(S=sym_a), 1.0, 0.85, False),
                ]
            dec, con, gap = "ACT_DIRECT", f"前置条件已满足且无冲突，直接修改{sym_a}", pt.format(S=sym_a)
        else:
            # ASK_TEACHER: query about sym_a, ONLY docs about sym_b & sym_c exist!
            goal = qt.format(S=sym_a)
            slots = [
                (ROLE_TEXT_RULE, pt.format(S=sym_b), 0.0, 0.0, True),
                (ROLE_TEXT_RULE, pt.format(S=sym_c), 0.0, 0.0, True),
                (ROLE_TEXT_RULE, nt.format(S=sym_b), 0.0, 0.0, True),
            ]
            dec, con, gap = "ASK_TEACHER", f"当前知识库缺少关于{sym_a}的真实规则，需向老师或主模型确认", ""
        rng.shuffle(slots)
        raw.append((dec, goal, slots, bool(gap), gap, con))

    all_q = list({e[1] for e in raw})
    all_k_set = {e[5] for e in raw}
    for e in raw:
        if e[3] and e[4]:
            all_k_set.add(e[4])
        for s in e[2]:
            all_k_set.add(s[1])
    q_map = encode_q_fn(all_q)
    k_map = encode_k_fn(list(all_k_set))
    out = []
    for dec_name, goal_txt, slots_raw, has_gap, gap_txt, con_txt in raw:
        slots_vec = [(role, k_map[txt], sel, soft, is_t) for role, txt, sel, soft, is_t in slots_raw]
        out.append({
            "decision": DEC2ID[dec_name],
            "goal_vec": q_map[goal_txt],
            "slots": slots_vec,
            "has_gap": has_gap,
            "gap_vec": k_map[gap_txt] if has_gap else torch.zeros(128),
            "mouth_vec": k_map[con_txt],
        })
    return out


def wrap_real_eps(eps: list[dict]) -> list[dict]:
    out = []
    for ep in eps:
        slots = []
        for (role, vec, _), sel in zip(ep["slots"], ep["sel_mask"]):
            slots.append((role, vec, sel, (0.90 if sel > 0.5 else -0.30), sel <= 0.5))
        out.append({
            "decision": ep["decision"],
            "goal_vec": ep["goal_vec"],
            "slots": slots,
            "has_gap": False,
            "gap_vec": torch.zeros(128),
            "mouth_vec": ep["mouth_vec"],
        })
    return out


@torch.no_grad()
def eval_text_suite(model: HCOM1OperatorReasoner, eps: list[dict], device: torch.device) -> dict:
    model.eval()
    dl = DataLoader(TextHCOM1Dataset(eps), batch_size=64, shuffle=False)
    d_ok, tot = 0, 0
    tp, fp, pos_tot = 0, 0, 0
    trap_rej, trap_tot = 0, 0
    m_cos_sum = 0.0
    gap_cos_sum, gap_n = 0.0, 0
    for g_v, s_v, s_m, s_r, s_msk, s_sel, _, s_trap, dec, has_gap, gap_v, m_v in dl:
        g_v, s_v, s_m, s_r, s_msk = g_v.to(device), s_v.to(device), s_m.to(device), s_r.to(device), s_msk.to(device)
        s_sel, s_trap, dec, has_gap, gap_v, m_v = s_sel.to(device), s_trap.to(device), dec.to(device), has_gap.to(device), gap_v.to(device), m_v.to(device)
        (dec_l, _, q_gap, q_mouth, slot_sc, _, _, _, _), _, _ = model(g_v, s_v, s_m, s_r, s_msk)
        d_ok += int((dec_l.argmax(dim=-1) == dec).sum().item())
        tot += g_v.size(0)
        m_cos_sum += float((q_mouth * m_v).sum(dim=-1).sum().item())
        if has_gap.any():
            gap_cos_sum += float((q_gap[has_gap] * gap_v[has_gap]).sum(dim=-1).sum().item())
            gap_n += int(has_gap.sum().item())
        pred_sel = (slot_sc > 0.12) & s_msk
        gt_sel = (s_sel > 0.5) & s_msk
        tp += int((pred_sel & gt_sel).sum().item())
        fp += int((pred_sel & (~gt_sel)).sum().item())
        pos_tot += int(gt_sel.sum().item())
        tr_m = s_trap & s_msk
        trap_rej += int(((~pred_sel) & tr_m).sum().item())
        trap_tot += int(tr_m.sum().item())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, pos_tot)
    f1 = 2 * prec * rec / max(1e-6, prec + rec)
    return {
        "dec": d_ok / max(1, tot),
        "f1": f1,
        "trap_rej": trap_rej / max(1, trap_tot),
        "mcos": m_cos_sum / max(1, tot),
        "gcos": gap_cos_sum / max(1, gap_n),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hce1", required=True)
    ap.add_argument("--commonsense-train", required=True)
    ap.add_argument("--commonsense-blind", required=True)
    ap.add_argument("--real-train", required=True)
    ap.add_argument("--real-blind", required=True)
    ap.add_argument("--extra-hard-jsonl", default="")
    ap.add_argument("--extra-cs-jsonl", default="")
    ap.add_argument("--triplets-jsonl", default="")
    ap.add_argument("--triplets-repeat", type=int, default=2)
    ap.add_argument("--out-dir", default="checkpoints/hcom1_text_r1")
    ap.add_argument("--out-name", default="hcom1_text_r1.hcom1")
    ap.add_argument("--dump-hard-errors", default="")
    ap.add_argument("--code-rag-train", type=int, default=6000)
    ap.add_argument("--cs-repeat", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--vec-noise", type=float, default=0.02)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.02)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--val-ratio", type=float, default=0.10, help="Internal clean val ratio split from train (blind suites NEVER used for selection)")
    ap.add_argument("--rebalance-real-rare", action="store_true", help="Gently rebalance rare BLOCK_CONFLICT/ASK_TEACHER in real-session train split")
    ap.add_argument("--use-clamped-relay", action="store_true", help="Enable HCOM1 v2 mid-core ephemeral 64x64 bilateral clamped relay -> 8x8 crystallization -> drop")
    ap.add_argument("--dynamic-gate", action="store_true", help="Enable HCOM1 v3 dynamic asymmetric matrix gate surface T_k(X_0)")
    ap.add_argument("--gate-rank", type=int, default=8, help="Low-rank factorization for dynamic gate matrices A_k, B_k (default 8; 0=full 64x64)")
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    t0 = time.time()

    hce1 = FrozenHCE1Encoder(Path(args.hce1), device)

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

    def load_jl(p: str) -> list[dict]:
        return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()] if p and Path(p).is_file() else []

    cs_tr_rows_all = load_jl(args.commonsense_train) + load_jl(args.extra_hard_jsonl) + load_jl(args.extra_cs_jsonl)
    trip_rows_all = load_jl(args.triplets_jsonl)
    cs_bl_rows = load_jl(args.commonsense_blind)
    rl_tr_rows_all = load_jl(args.real_train)
    rl_bl_rows = load_jl(args.real_blind)

    # Anti-leak guard: strictly isolate internal validation split from training rows so
    # checkpoint selection NEVER peeks at the 3 frozen blind test suites!
    split_rng = random.Random(args.seed + 2026)
    val_ratio = max(0.0, min(0.25, float(args.val_ratio)))

    def split_rows(rows: list[dict], ratio: float) -> tuple[list[dict], list[dict]]:
        if ratio <= 0.0 or len(rows) < 20:
            return list(rows), []
        idx = list(range(len(rows)))
        split_rng.shuffle(idx)
        n_val = max(1, int(len(rows) * ratio))
        val_set = set(idx[:n_val])
        return [rows[i] for i in range(len(rows)) if i not in val_set], [rows[i] for i in range(len(rows)) if i in val_set]

    def split_triplets_grouped(rows: list[dict], ratio: float) -> tuple[list[dict], list[dict]]:
        if ratio <= 0.0 or len(rows) < 20:
            return list(rows), []
        groups: dict[str, list[dict]] = {}
        for i, r in enumerate(rows):
            gid = str(r.get("triplet_id") or f"row_{i}")
            groups.setdefault(gid, []).append(r)
        gids = list(groups.keys())
        split_rng.shuffle(gids)
        n_val = max(1, int(len(gids) * ratio))
        val_gids = set(gids[:n_val])
        fit_out, val_out = [], []
        for g in gids:
            (val_out if g in val_gids else fit_out).extend(groups[g])
        return fit_out, val_out

    cs_fit_rows, cs_val_rows = split_rows(cs_tr_rows_all, val_ratio)
    trip_fit_rows, trip_val_rows = split_triplets_grouped(trip_rows_all, val_ratio)
    rl_fit_rows, rl_val_rows = split_rows(rl_tr_rows_all, val_ratio)

    # Gentle class rebalancing ONLY on real-session training fit split for rare BLOCK_CONFLICT / ASK_TEACHER!
    if args.rebalance_real_rare and rl_fit_rows:
        rebalanced_rl = list(rl_fit_rows)
        for r in rl_fit_rows:
            dec_str = str(r.get("decision", "")).strip()
            if dec_str == "BLOCK_CONFLICT":
                rebalanced_rl.append(r)
            elif dec_str == "ASK_TEACHER":
                rebalanced_rl.extend([r, r, r])
        rl_fit_rows = rebalanced_rl

    cs_tr = build_commonsense_episodes(cs_fit_rows, args.seed, hce1.encode_queries, encode_hce1_keys, augment=True)
    trip_tr = build_commonsense_episodes(trip_fit_rows, args.seed + 77, hce1.encode_queries, encode_hce1_keys, augment=True) if trip_fit_rows else []
    rl_tr = wrap_real_eps(build_real_session_episodes(rl_fit_rows, args.seed + 22, hce1.encode_queries, encode_hce1_keys, augment_counterfactuals=True))
    code_tr = build_unseen_code_rag_episodes(args.code_rag_train, TRAIN_SYLLABLES, args.seed + 44, hce1.encode_queries, encode_hce1_keys)

    # Strictly internal validation suites (NEVER touches TEST_SYLLABLES or the 3 frozen blind suites!)
    cs_val = build_commonsense_episodes(cs_val_rows + trip_val_rows, args.seed + 101, hce1.encode_queries, encode_hce1_keys, augment=False) if (cs_val_rows or trip_val_rows) else []
    rl_val = wrap_real_eps(build_real_session_episodes(rl_val_rows, args.seed + 102, hce1.encode_queries, encode_hce1_keys, augment_counterfactuals=False)) if rl_val_rows else []
    code_val = build_unseen_code_rag_episodes(300, TRAIN_SYLLABLES, args.seed + 103, hce1.encode_queries, encode_hce1_keys)

    # Frozen blind suites (evaluated ONCE after training finishes!)
    cs_bl = build_commonsense_episodes(cs_bl_rows, args.seed + 11, hce1.encode_queries, encode_hce1_keys, augment=False)
    rl_bl = wrap_real_eps(build_real_session_episodes(rl_bl_rows, args.seed + 33, hce1.encode_queries, encode_hce1_keys, augment_counterfactuals=False))
    code_bl = build_unseen_code_rag_episodes(200, TEST_SYLLABLES, args.seed + 55, hce1.encode_queries, encode_hce1_keys)
    cs_tr_rows = cs_tr_rows_all

    all_train = (cs_tr * args.cs_repeat) + (trip_tr * args.triplets_repeat) + rl_tr + code_tr
    random.Random(args.seed).shuffle(all_train)
    print(
        f"[hcom1-text] train={len(all_train)} (qwen_cs={len(cs_tr)}x{args.cs_repeat}, triplets={len(trip_tr)}x{args.triplets_repeat}, real={len(rl_tr)}, code_rag={len(code_tr)}) "
        f"| CLEAN_VAL(cs={len(cs_val)}, real={len(rl_val)}, code={len(code_val)}) "
        f"| reg(drop={args.dropout}, noise={args.vec_noise}, wd={args.weight_decay}, ls={args.label_smoothing}) "
        f"| HELD-OUT BLIND (final-only): UNSEEN_3DOM={len(cs_bl)}, REAL={len(rl_bl)}, NEWPROJ={len(code_bl)} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    train_dl = DataLoader(TextHCOM1Dataset(all_train), batch_size=args.batch_size, shuffle=True, pin_memory=True)
    if args.use_clamped_relay or args.dynamic_gate:
        args.use_clamped_relay = True
        from hcom1_clamped_v2 import HCOM1ClampedReasoner, export_hcom1_v2_clamped
        model = HCOM1ClampedReasoner(
            in_dim=128, meta_dim=4, d_model=D64, num_layers=4, num_heads=4,
            dropout=args.dropout, dynamic_gate=args.dynamic_gate, gate_rank=args.gate_rank
        ).to(device)
        tag = f"HCOM1 v3 LowRank(r={args.gate_rank}) Dynamic Matrix Gate Surface T_k(X_0)" if args.dynamic_gate else "HCOM1 v2 Scalar-Tau"
        print(f"[hcom1-text] ENABLED {tag} + Ephemeral 64x64 Bilateral Clamped Relay -> 8x8 Crystallization -> Drop!", flush=True)
    else:
        model = HCOM1OperatorReasoner(in_dim=128, meta_dim=4, d_model=D64, num_layers=4, num_heads=4, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    layer_weights = [0.15, 0.25, 0.45, 1.0]
    best_score = -1e9
    best_ep = 0
    best_state = None
    t_tr = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss, steps = 0.0, 0
        for g_v, s_v, s_m, s_r, s_msk, s_sel, s_soft, _, dec, has_gap, gap_v, m_v in train_dl:
            g_v, s_v, s_m, s_r, s_msk = g_v.to(device, non_blocking=True), s_v.to(device, non_blocking=True), s_m.to(device, non_blocking=True), s_r.to(device, non_blocking=True), s_msk.to(device, non_blocking=True)
            s_sel, s_soft, dec, has_gap, gap_v, m_v = s_sel.to(device, non_blocking=True), s_soft.to(device, non_blocking=True), dec.to(device, non_blocking=True), has_gap.to(device, non_blocking=True), gap_v.to(device, non_blocking=True), m_v.to(device, non_blocking=True)

            g_in = F.normalize(g_v + args.vec_noise * torch.randn_like(g_v), dim=-1)
            s_in = F.normalize(s_v + args.vec_noise * torch.randn_like(s_v), dim=-1) * s_msk.unsqueeze(-1).float()

            # Leave-One-Out distractor drop (Δ ≈ 0!)
            irrel_mask = (s_sel <= 0.5) & s_msk
            rand_sc = torch.rand_like(s_sel) * irrel_mask.float() - (~irrel_mask).float()
            drop_i = rand_sc.argmax(dim=-1)
            has_irr = irrel_mask.any(dim=-1)
            s_msk_drop = s_msk.clone()
            ba = torch.arange(g_v.size(0), device=device)
            s_msk_drop[ba[has_irr], drop_i[has_irr]] = False

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                all_outs, _, _ = model(g_in, s_in, s_m, s_r, s_msk, return_all_layers=True)
                (dec_d, _, _, _, _, _, _, _, h_d), _, _ = model(g_in, s_in, s_m, s_r, s_msk_drop, return_all_layers=False)

                loss = torch.zeros((), device=device)
                pos_sm = (s_sel > 0.5) & s_msk
                neg_sm = (s_sel <= 0.5) & s_msk
                for lw, (dec_l, _, q_gap, q_mouth, _, slot_dots, _, _, _) in zip(layer_weights, all_outs):
                    l_dec = F.cross_entropy(dec_l, dec, label_smoothing=args.label_smoothing)
                    # Qwen4 Soft-Score Ranking Distillation + Sparse ReLU^2 Slot Gating!
                    l_sp = (F.relu(0.75 - slot_dots).square() * pos_sm.float()).sum() / (pos_sm.float().sum() + 1.0)
                    l_sn = (F.relu(slot_dots - 0.03).square() * neg_sm.float()).sum() / (neg_sm.float().sum() + 1.0)
                    l_soft = ((slot_dots - s_soft).pow(2) * s_msk.float()).sum() / (s_msk.float().sum() + 1.0)
                    l_mouth = 1.2 * F.relu(0.86 - (q_mouth * m_v).sum(dim=-1)).square().mean()
                    l_gap = (1.5 * F.relu(0.86 - (q_gap[has_gap] * gap_v[has_gap]).sum(dim=-1)).square().mean()) if has_gap.any() else torch.zeros((), device=device)
                    loss = loss + lw * (l_dec + 1.8 * l_sp + 2.4 * l_sn + 0.8 * l_soft + l_mouth + l_gap)

                if has_irr.any():
                    loss = loss + 0.5 * (all_outs[-1][8][has_irr] - h_d[has_irr]).pow(2).mean() + 0.12 * (all_outs[-1][0][has_irr] - dec_d[has_irr]).pow(2).mean()

            if not torch.isfinite(loss):
                raise RuntimeError(f"ANOMALY: non-finite loss at epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            steps += 1
        sched.step()

        if ep == 1 or ep == args.epochs or ep % args.eval_every == 0:
            vc = eval_text_suite(model, cs_val, device) if cs_val else {"dec": 0.0, "f1": 0.0, "trap_rej": 0.0}
            vr = eval_text_suite(model, rl_val, device) if rl_val else {"dec": 0.0, "f1": 0.0, "trap_rej": 0.0}
            vcd = eval_text_suite(model, code_val, device)
            score = vc["dec"] + vc["f1"] + vr["dec"] + vr["f1"] + vcd["dec"] + vcd["f1"]
            is_best = score > best_score
            if is_best:
                best_score = score
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            clamp_info = ""
            if args.use_clamped_relay:
                cr = model.clamped_relay
                clamp_info = f" | clamp(z1={cr.last_z1_sparsity*100:.1f}%,z2={cr.last_z2_sparsity*100:.1f}%,t2={cr.last_t2_mean:.4f}±{cr.last_t2_std:.4f})" 
            print(
                f"  ep {ep:02d}/{args.epochs} | loss={tr_loss/max(1,steps):.4f} "
                f"| VAL_CS dec={vc['dec']*100:5.1f}% F1={vc['f1']*100:5.1f}% "
                f"| VAL_REAL dec={vr['dec']*100:5.1f}% F1={vr['f1']*100:5.1f}% "
                f"| VAL_CODE dec={vcd['dec']*100:5.1f}% F1={vcd['f1']*100:5.1f}%{clamp_info} "
                f"{'*BEST*' if is_best else ''} | {time.time()-t_tr:.1f}s",
                flush=True,
            )

    # First evaluate the final-epoch model on the 3 strictly untouched blind suites (transparency check)
    u3_last = eval_text_suite(model, cs_bl, device)
    rb_last = eval_text_suite(model, rl_bl, device)
    np2_last = eval_text_suite(model, code_bl, device)
    print(f"[hcom1-text] FINAL LAST-EPOCH (ep {args.epochs}) BLIND REPORT (zero-selection baseline):", flush=True)
    print(f"    UNSEEN_3DOM_BLIND (300) : dec={u3_last['dec']*100:5.1f}% | slot_F1={u3_last['f1']*100:5.1f}% | trap_rej={u3_last['trap_rej']*100:5.1f}%", flush=True)
    print(f"    REAL_SESSIONS_BLIND(426): dec={rb_last['dec']*100:5.1f}% | slot_F1={rb_last['f1']*100:5.1f}% | trap_rej={rb_last['trap_rej']*100:5.1f}%", flush=True)
    print(f"    NEWPROJ_CODE_RAG (200)  : dec={np2_last['dec']*100:5.1f}% | slot_F1={np2_last['f1']*100:5.1f}% | trap_rej={np2_last['trap_rej']*100:5.1f}%", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        u3 = eval_text_suite(model, cs_bl, device)
        rb = eval_text_suite(model, rl_bl, device)
        np2 = eval_text_suite(model, code_bl, device)
        print(f"[hcom1-text] FINAL CLEAN-VAL-SELECTED BEST (ep {best_ep}) BLIND REPORT (ZERO BLIND PEEKING):", flush=True)
        print(f"    UNSEEN_3DOM_BLIND (300) : dec={u3['dec']*100:5.1f}% | slot_F1={u3['f1']*100:5.1f}% | trap_rej={u3['trap_rej']*100:5.1f}% | mcos={u3['mcos']:+.3f} | gcos={u3['gcos']:+.3f}", flush=True)
        print(f"    REAL_SESSIONS_BLIND(426): dec={rb['dec']*100:5.1f}% | slot_F1={rb['f1']*100:5.1f}% | trap_rej={rb['trap_rej']*100:5.1f}% | mcos={rb['mcos']:+.3f}", flush=True)
        print(f"    NEWPROJ_CODE_RAG (200)  : dec={np2['dec']*100:5.1f}% | slot_F1={np2['f1']*100:5.1f}% | trap_rej={np2['trap_rej']*100:5.1f}% | mcos={np2['mcos']:+.3f}", flush=True)

    # Optional: dump hardest TRAIN commonsense mistakes for Round-2 Automatic Hard-Example Flywheel!
    if args.dump_hard_errors:
        model.eval()
        cs_tr_clean = build_commonsense_episodes(cs_tr_rows, args.seed + 999, hce1.encode_queries, encode_hce1_keys, augment=False)
        dl_c = DataLoader(TextHCOM1Dataset(cs_tr_clean), batch_size=64, shuffle=False)
        hard_indices = []
        offset = 0
        with torch.no_grad():
            for g_v, s_v, s_m, s_r, s_msk, s_sel, _, s_trap, dec, _, _, _ in dl_c:
                g_v, s_v, s_m, s_r, s_msk = g_v.to(device), s_v.to(device), s_m.to(device), s_r.to(device), s_msk.to(device)
                s_sel, s_trap, dec = s_sel.to(device), s_trap.to(device), dec.to(device)
                (dec_l, _, _, _, slot_sc, _, _, _, _), _, _ = model(g_v, s_v, s_m, s_r, s_msk)
                dec_wrong = dec_l.argmax(dim=-1) != dec
                trap_leaked = ((slot_sc > 0.15) & s_trap & s_msk).any(dim=-1)
                bad = (dec_wrong | trap_leaked).cpu().tolist()
                for bi, is_bad in enumerate(bad):
                    if is_bad:
                        hard_indices.append(cs_tr_clean[offset + bi]["src_idx"])
                offset += len(bad)
        hard_rows = [cs_tr_rows[i] for i in dict.fromkeys(hard_indices) if 0 <= i < len(cs_tr_rows)]
        Path(args.dump_hard_errors).parent.mkdir(parents=True, exist_ok=True)
        Path(args.dump_hard_errors).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in hard_rows) + "\n", encoding="utf-8")
        print(f"[flywheel] mined {len(hard_rows)} hard train mistakes -> {args.dump_hard_errors}", flush=True)

    # Export HCOM1 FP16 binary + Rust parity JSON (format matches hcom1_operator.rs bit-for-bit!)
    if args.use_clamped_relay:
        sample_eps = []
        for idx_p, ep in enumerate(cs_bl[:3]):
            sample_eps.append((f"UnseenDom_{idx_p}", {"goal_vec": ep["goal_vec"], "slots": [(s[0], s[1], [0.0, 0.0, 0.0, 0.0], f"slot_{j}") for j, s in enumerate(ep["slots"])]}))
        for idx_p, ep in enumerate(code_bl[:3]):
            sample_eps.append((f"NewProj_{idx_p}", {"goal_vec": ep["goal_vec"], "slots": [(s[0], s[1], [0.0, 0.0, 0.0, 0.0], f"slot_{j}") for j, s in enumerate(ep["slots"])]}))
        export_hcom1_v2_clamped(model, sample_eps, Path(args.out_dir), out_name=args.out_name)
    else:
        parity_eps = []
        for ep in cs_bl[:3] + code_bl[:3]:
            parity_eps.append({
                "decision": ep["decision"],
                "goal_vec": ep["goal_vec"],
                "slots": [(s[0], s[1], [0.0, 0.0, 0.0, 0.0]) for s in ep["slots"]],
            })
        export_hcom1_and_parity(model, {"UnseenDom": parity_eps[:3], "NewProj": parity_eps[3:]}, parity_eps[3:], Path(args.out_dir), out_name=args.out_name)


if __name__ == "__main__":
    main()
