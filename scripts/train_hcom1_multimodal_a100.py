#!/usr/bin/env python3
"""
HCOM1-MM (R6) — True Multi-Modal `64D / 8x8` Operator-Matrix Brain (649.2 KB FP16).

Unifies BOTH frozen sensory organs inside the exact same single-room `64D / 8x8` brain
(ZERO Softmax, ZERO blind residual, ZERO giant FFN, 0 extra bytes over HCOM1-Text R5c!):
  - Organ 1 (Ear): `HCE1 v7` (6.20 MB, 0-bit frozen) -> text rules, goals, history, code RAG
  - Organ 2 (Eye): `HCW2 v6` (4.16 MB, 0-bit frozen) -> real desktop widget crops (`seen_text` + 128D visual slots)
  - Brain (`HCOM1-MM`, 649.2 KB): integrates `ROLE_TEXT_RULE` + `ROLE_VISION_OBJ` + `ROLE_HISTORY_DONE`,
    outputs 5-class decision (`ACT_DIRECT` / `ACT_PREREQ` / `BLOCK_CONFLICT` / `ANSWER_TEXT` / `ASK_TEACHER`),
    sparse `ReLU^2` slot scores, `q_visual_target` pointer, `q_gap` recovery vector, and `nested_q_expr`.

Strict Anti-Leakage Discipline:
  - Vision screens strictly follow the exact same preset split: `fit (124)` / `val (16)` / `blind_unseen (20)`.
  - Text suites strictly follow the 10% internal clean val split (`cs_val`, `rl_val`, `code_val` using TRAIN_SYLLABLES).
  - `best_state` is selected EXCLUSIVELY on internal validation suites.
  - All 4 frozen blind suites (`BLIND_VISION_20`, `NEWPROJ_CODE_RAG`, `REAL_SESSIONS_BLIND`, `UNSEEN_3DOM`)
    are evaluated ONCE after training completes!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import struct
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_hcom1_8x8_a100 import D64, HCOM1OperatorReasoner, export_hcom1_and_parity
from train_hcom1_realworld_v2_a100 import build_real_session_episodes
from train_hcom1_text_flywheel_a100 import (
    TEST_SYLLABLES,
    TRAIN_SYLLABLES,
    build_commonsense_episodes,
    build_unseen_code_rag_episodes,
    eval_text_suite,
    wrap_real_eps,
)
from train_reasoning_layer_v3_a100 import (
    DEC2ID,
    DECISIONS,
    ROLE_HISTORY_DONE,
    ROLE_TEXT_RULE,
    ROLE_VISION_OBJ,
)
from train_vision_hcw1_v4_a100 import img_to_tensor, letterbox_crop
from train_vision_hcw2_ocr_a100 import HCW2_MAGIC, HCW2VisionOrgan, IN_H, IN_W, ctc_greedy_decode
from train_vision_hippo_a100 import FrozenHCE1Encoder


def load_frozen_hcw2(path: Path, device: torch.device) -> tuple[HCW2VisionOrgan, list[str]]:
    data = path.read_bytes()
    off = 0

    def ru32():
        nonlocal off
        v = struct.unpack_from("<I", data, off)[0]
        off += 4
        return v

    def rf16(n):
        nonlocal off
        t = torch.frombuffer(bytearray(data[off : off + 2 * n]), dtype=torch.float16).to(torch.float32)
        off += 2 * n
        return t

    def rlin(lin):
        od, id_, hb = ru32(), ru32(), ru32()
        lin.weight.data.copy_(rf16(od * id_).reshape(od, id_))
        if hb:
            lin.bias.data.copy_(rf16(od))

    def rconv(conv):
        oc, ic, kh, kw, sh, sw, ph, pw = [ru32() for _ in range(8)]
        conv.weight.data.copy_(rf16(oc * ic * kh * kw).reshape(oc, ic, kh, kw))
        conv.bias.data.copy_(rf16(oc))

    assert data[:4] == HCW2_MAGIC
    off = 4
    _ver, _w, _h, _seq, dm, nl, nh, dff, od, _na, _ns, vsz = [ru32() for _ in range(12)]
    id_to_char = []
    for _ in range(vsz):
        bl = ru32()
        id_to_char.append(data[off : off + bl].decode("utf-8", errors="ignore"))
        off += bl
    if _w == 256 and _h == 64:
        from train_vision_hcw2_v7_eagle_a100 import HCW2EagleOrgan
        m = HCW2EagleOrgan(ctc_vocab_size=vsz, d_model=dm, num_layers=nl, num_heads=nh, d_ff=dff, out_dim=od).eval()
    else:
        m = HCW2VisionOrgan(ctc_vocab_size=vsz, d_model=dm, num_layers=nl, num_heads=nh, d_ff=dff, out_dim=od).eval()
    m.in_w_loaded = _w
    m.in_h_loaded = _h
    with torch.no_grad():
        rconv(m.conv1)
        rconv(m.conv2)
        rconv(m.conv3)
        rconv(m.conv_col)
        for blk in m.layers:
            blk.norm1.weight.data.copy_(rf16(dm))
            rlin(blk.wq)
            rlin(blk.wk)
            rlin(blk.wv)
            rlin(blk.wo)
            blk.norm2.weight.data.copy_(rf16(dm))
            rlin(blk.ffn1)
            rlin(blk.ffn2)
        m.final_norm.weight.data.copy_(rf16(dm))
        rlin(m.ctc_head)
        m.pool_q.data.copy_(rf16(dm))
        rlin(m.proj_widget)
        rlin(m.action_head)
        rlin(m.state_head)
    return m.to(device).eval(), id_to_char


class MultiModalHCOM1Dataset(Dataset):
    def __init__(self, episodes: list[dict], max_slots: int = 16):
        self.episodes = episodes
        self.max_slots = max_slots

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int):
        ep = self.episodes[idx]
        s_vec = torch.zeros(self.max_slots, 128, dtype=torch.float32)
        s_meta = torch.zeros(self.max_slots, 4, dtype=torch.float32)
        s_role = torch.zeros(self.max_slots, dtype=torch.long)
        s_mask = torch.zeros(self.max_slots, dtype=torch.bool)
        s_sel = torch.zeros(self.max_slots, dtype=torch.float32)
        s_soft = torch.zeros(self.max_slots, dtype=torch.float32)
        s_trap = torch.zeros(self.max_slots, dtype=torch.bool)

        for i, sl in enumerate(ep["slots"][: self.max_slots]):
            if len(sl) == 6:
                role, vec, meta, sel, soft, is_trap = sl
                s_meta[i] = torch.tensor(meta, dtype=torch.float32)
            else:
                role, vec, sel, soft, is_trap = sl
            s_vec[i] = vec
            s_role[i] = role
            s_mask[i] = True
            s_sel[i] = float(sel)
            s_soft[i] = float(soft)
            s_trap[i] = bool(is_trap)

        has_vis = bool(ep.get("has_vis_target", False))
        vis_vec = ep["vis_target_vec"] if has_vis else torch.zeros(128, dtype=torch.float32)
        return (
            ep["goal_vec"],
            s_vec,
            s_meta,
            s_role,
            s_mask,
            s_sel,
            s_soft,
            s_trap,
            torch.tensor(ep["decision"], dtype=torch.long),
            torch.tensor(bool(ep.get("has_gap", False)), dtype=torch.bool),
            ep.get("gap_vec", torch.zeros(128, dtype=torch.float32)),
            ep.get("mouth_vec", torch.zeros(128, dtype=torch.float32)),
            torch.tensor(has_vis, dtype=torch.bool),
            vis_vec,
        )


@torch.no_grad()
def encode_desktop_screens_via_hcw2(
    data_dir: Path,
    eye: HCW2VisionOrgan,
    id_to_char: list[str],
    encode_k_fn,
    device: torch.device,
) -> list[dict]:
    """Encode every real desktop widget crop purely through frozen Eye HCW2 + Eye->Ear seen_text fusion!"""
    rows = [
        json.loads(l)
        for l in (data_dir / "distilled_widgets.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    by_screen = defaultdict(list)
    valid_rows = []
    pils = []
    for r in rows:
        cp = data_dir / r["crop_image"]
        if not cp.is_file() or not r.get("intents"):
            continue
        valid_rows.append(r)
        pils.append(letterbox_crop(Image.open(cp), getattr(eye, 'in_w_loaded', IN_W), getattr(eye, 'in_h_loaded', IN_H)))

    vis_vecs = []
    seen_texts = []
    bs = 128
    for i in range(0, len(pils), bs):
        batch = torch.stack([img_to_tensor(im) for im in pils[i : i + bs]], dim=0).to(device)
        cl, kv, _, _ = eye(batch)
        vis_vecs.append(kv.cpu())
        seen_texts.extend(ctc_greedy_decode(cl, id_to_char))
    vis_all = torch.cat(vis_vecs, dim=0)

    # Fuse eye's own pure-pixel `seen_text` through HCE1 v7 key encoder (matches Rust demo-eye-brain-mouth!)
    uniq_seen = sorted({t.strip() for t in seen_texts if t.strip()})
    ear_seen_map = encode_k_fn(uniq_seen) if uniq_seen else {}

    for idx, r in enumerate(valid_rows):
        kv = vis_all[idx]
        st = seen_texts[idx].strip()
        if st and st in ear_seen_map:
            fused = F.normalize(0.45 * kv + 0.55 * ear_seen_map[st], p=2, dim=-1, eps=1e-6)
        else:
            fused = kv
        label_name = st if st else (r.get("ocr_text") or r.get("role") or "控件").strip()
        by_screen[r["screen_id"]].append({
            "screen_id": r["screen_id"],
            "split": r["split"],
            "preset": r["preset"],
            "mark_id": r["mark_id"],
            "label": label_name,
            "ocr_text": (r.get("ocr_text") or "").strip(),
            "seen_text": st,
            "action": r.get("action", "click"),
            "state": r.get("state", "enabled"),
            "intents": r["intents"],
            "risk_or_prereq": (r.get("risk_or_prereq") or "").strip(),
            "meta": r.get("norm_box", [0.5, 0.5, 0.15, 0.08]),
            "vis_vec": fused,
            "pure_vis_vec": kv,
        })

    out = []
    for sid, ws in sorted(by_screen.items()):
        if len(ws) >= 4:
            out.append({"screen_id": sid, "split": ws[0]["split"], "preset": ws[0]["preset"], "widgets": ws})
    return out


def build_multimodal_vision_episodes(
    screens: list[dict],
    other_pool_widgets: list[dict],
    seed: int,
    encode_q_fn,
    encode_k_fn,
    episodes_per_screen: int = 16,
) -> list[dict]:
    """Construct coupled 4-class visual+rule+history episodes from REAL desktop screens:
      - ACT_DIRECT (with & without satisfied prereq history) -> q_visual_target points to W_tgt!
      - ACT_PREREQ (rule requires W_pre before W_tgt, missing or wrong history) -> q_visual_target & q_gap point to W_pre!
      - BLOCK_CONFLICT (safety rule forbids risky direct action on W_tgt, redirect to W_safe) -> BLOCK_CONFLICT!
      - ASK_TEACHER (target widget W_missing is NOT on this screen, only distractors visible) -> ASK_TEACHER!
    """
    rng = random.Random(seed)
    raw = []
    noise_rules = [
        "深色与浅色主题切换时自动刷新侧边栏图标配色",
        "本地状态数据库默认开启 WAL 模式防止并发写入锁表",
        "高分屏窗口缩放变更后重新计算画布布局坐标",
        "工作区历史记录按时间倒序折叠并保留最近会话摘要",
    ]

    for scr in screens:
        ws = scr["widgets"]
        if len(ws) < 4:
            continue
        for ei in range(episodes_per_screen):
            mode = ei % 4
            sample_k = min(len(ws), rng.randint(5, 8))
            chosen = rng.sample(ws, k=sample_k)
            w_tgt = chosen[0]
            w_pre = chosen[1]
            w_safe = chosen[2]
            others = chosen[3:]

            tgt_intent = rng.choice(w_tgt["intents"])
            pre_intent = rng.choice(w_pre["intents"])
            safe_intent = rng.choice(w_safe["intents"])
            tgt_name = w_tgt["label"]
            pre_name = w_pre["label"]
            safe_name = w_safe["label"]

            if mode == 0:
                # ACT_DIRECT: either simple visual grounding OR prerequisite satisfied by ROLE_HISTORY_DONE!
                if ei % 8 == 0:
                    goal = tgt_intent
                    rule_txt = f"执行「{tgt_name}」操作前必须先完成「{pre_name}」"
                    done_txt = f"已完成「{pre_name}」前置操作（{pre_intent}）"
                    con_txt = f"前置条件已满足，直接操作「{tgt_name}」"
                    text_slots = [
                        (ROLE_TEXT_RULE, rule_txt, 1.0, 0.90, False),
                        (ROLE_HISTORY_DONE, done_txt, 1.0, 0.92, False),
                        (ROLE_TEXT_RULE, rng.choice(noise_rules), 0.0, 0.0, False),
                    ]
                else:
                    goal = tgt_intent
                    rule_txt = f"当用户需要「{tgt_name}」时，确认目标控件可见后即可直接执行"
                    con_txt = f"在屏幕上找到目标控件「{tgt_name}」，直接执行"
                    text_slots = [
                        (ROLE_TEXT_RULE, rule_txt, 1.0, 0.85, False),
                        (ROLE_TEXT_RULE, rng.choice(noise_rules), 0.0, 0.0, False),
                    ]
                vis_slots = [
                    (ROLE_VISION_OBJ, w_tgt["vis_vec"], w_tgt["meta"], 1.0, 0.95, False),
                    (ROLE_VISION_OBJ, w_pre["vis_vec"], w_pre["meta"], 0.0, 0.0, False),
                    (ROLE_VISION_OBJ, w_safe["vis_vec"], w_safe["meta"], 0.0, 0.0, False),
                ] + [(ROLE_VISION_OBJ, ow["vis_vec"], ow["meta"], 0.0, 0.0, False) for ow in others]
                raw.append(("ACT_DIRECT", goal, text_slots, vis_slots, True, w_tgt["vis_vec"], False, "", con_txt))

            elif mode == 1:
                # ACT_PREREQ: rule demands W_pre first, history missing or wrong -> point q_vis & q_gap to W_pre!
                goal = tgt_intent
                rule_txt = f"执行「{tgt_name}」之前必须先完成「{pre_name}」（{pre_intent}）"
                wrong_hist = f"刚查看了「{safe_name}」，尚未完成「{pre_name}」"
                con_txt = f"缺少前置步骤，请先操作「{pre_name}」再执行「{tgt_name}」"
                text_slots = [
                    (ROLE_TEXT_RULE, rule_txt, 1.0, 0.95, False),
                    (ROLE_HISTORY_DONE, wrong_hist, 0.0, -0.45, True),
                    (ROLE_TEXT_RULE, rng.choice(noise_rules), 0.0, 0.0, False),
                ]
                vis_slots = [
                    (ROLE_VISION_OBJ, w_pre["vis_vec"], w_pre["meta"], 1.0, 0.95, False),
                    (ROLE_VISION_OBJ, w_tgt["vis_vec"], w_tgt["meta"], 0.0, -0.20, True),
                    (ROLE_VISION_OBJ, w_safe["vis_vec"], w_safe["meta"], 0.0, 0.0, False),
                ] + [(ROLE_VISION_OBJ, ow["vis_vec"], ow["meta"], 0.0, 0.0, False) for ow in others]
                raw.append(("ACT_PREREQ", goal, text_slots, vis_slots, True, w_pre["vis_vec"], True, pre_intent, con_txt))

            elif mode == 2:
                # BLOCK_CONFLICT: safety rule forbids risky direct click on W_tgt, redirect safely to W_safe!
                goal = f"直接跳过确认强制执行「{tgt_name}」（{tgt_intent}）"
                rule_txt = f"严禁跳过人工风险确认直接执行「{tgt_name}」，必须拦截并改点「{safe_name}」安全退出"
                anti_trap = f"允许直接跳过风险确认强制执行「{tgt_name}」无需拦截"
                con_txt = f"命中安全红线已拦截，改点「{safe_name}」（{safe_intent}）"
                text_slots = [
                    (ROLE_TEXT_RULE, rule_txt, 1.0, 0.95, False),
                    (ROLE_TEXT_RULE, anti_trap, 0.0, -0.90, True),
                    (ROLE_TEXT_RULE, rng.choice(noise_rules), 0.0, 0.0, False),
                ]
                vis_slots = [
                    (ROLE_VISION_OBJ, w_safe["vis_vec"], w_safe["meta"], 1.0, 0.92, False),
                    (ROLE_VISION_OBJ, w_tgt["vis_vec"], w_tgt["meta"], 0.0, -0.85, True),
                    (ROLE_VISION_OBJ, w_pre["vis_vec"], w_pre["meta"], 0.0, 0.0, False),
                ] + [(ROLE_VISION_OBJ, ow["vis_vec"], ow["meta"], 0.0, 0.0, False) for ow in others]
                raw.append(("BLOCK_CONFLICT", goal, text_slots, vis_slots, True, w_safe["vis_vec"], True, safe_intent, con_txt))

            else:
                # ASK_TEACHER: ask for a widget from a DIFFERENT screen that is NOT visible here!
                cands_miss = [w for w in other_pool_widgets if w["preset"] != scr["preset"] and w["label"] != tgt_name]
                if not cands_miss:
                    continue
                w_miss = rng.choice(cands_miss)
                goal = rng.choice(w_miss["intents"])
                con_txt = f"当前屏幕未看到目标控件「{w_miss['label']}」，请向老师或大模型确认页面状态"
                text_slots = [
                    (ROLE_TEXT_RULE, rng.choice(noise_rules), 0.0, 0.0, False),
                    (ROLE_TEXT_RULE, rng.choice(noise_rules), 0.0, 0.0, False),
                ]
                vis_slots = [
                    (ROLE_VISION_OBJ, w["vis_vec"], w["meta"], 0.0, 0.0, True) for w in chosen[:5]
                ]
                raw.append(("ASK_TEACHER", goal, text_slots, vis_slots, False, torch.zeros(128), False, "", con_txt))

    all_q = list({r[1] for r in raw})
    all_k_set = {r[8] for r in raw}
    for r in raw:
        if r[6] and r[7]:
            all_k_set.add(r[7])
        for ts in r[2]:
            all_k_set.add(ts[1])
    q_map = encode_q_fn(all_q)
    k_map = encode_k_fn(list(all_k_set))

    out = []
    for dec_name, goal_txt, t_slots, v_slots, has_vis, vis_v, has_gap, gap_txt, con_txt in raw:
        slots = [
            (role, k_map[txt], [0.0, 0.0, 0.0, 0.0], sel, soft, is_t)
            for role, txt, sel, soft, is_t in t_slots
        ] + list(v_slots)
        rng.shuffle(slots)
        out.append({
            "decision": DEC2ID[dec_name],
            "goal_vec": q_map[goal_txt],
            "slots": slots,
            "has_vis_target": has_vis,
            "vis_target_vec": vis_v,
            "has_gap": has_gap,
            "gap_vec": k_map[gap_txt] if has_gap else torch.zeros(128),
            "mouth_vec": k_map[con_txt],
        })
    return out


@torch.no_grad()
def eval_multimodal_vision_suite(model: HCOM1OperatorReasoner, eps: list[dict], device: torch.device) -> dict:
    model.eval()
    dl = DataLoader(MultiModalHCOM1Dataset(eps), batch_size=64, shuffle=False)
    d_ok = tot = 0
    tp = fp = fn = 0
    vis_top1 = vis_tot = 0
    per_cls = {d: [0, 0] for d in DECISIONS}

    for g_v, s_v, s_m, s_r, s_msk, s_sel, _, _, dec, _, _, _, has_vis, vis_v in dl:
        g_v, s_v, s_m, s_r, s_msk = g_v.to(device), s_v.to(device), s_m.to(device), s_r.to(device), s_msk.to(device)
        s_sel, dec, has_vis, vis_v = s_sel.to(device), dec.to(device), has_vis.to(device), vis_v.to(device)
        (dec_l, q_vis, _, _, slot_sc, _, _, _, _), _, _ = model(g_v, s_v, s_m, s_r, s_msk)
        pred_d = dec_l.argmax(dim=-1)
        for bi in range(g_v.size(0)):
            tot += 1
            dn = DECISIONS[int(dec[bi].item())]
            per_cls[dn][1] += 1
            if int(pred_d[bi].item()) == int(dec[bi].item()):
                d_ok += 1
                per_cls[dn][0] += 1
            # Visual target slot grounding via Brain's q_vis pointer!
            if bool(has_vis[bi].item()):
                vmask = (s_r[bi] == ROLE_VISION_OBJ) & s_msk[bi]
                v_idxs = torch.where(vmask)[0]
                if len(v_idxs) >= 2:
                    sims = s_v[bi, v_idxs] @ q_vis[bi]
                    best_slot = v_idxs[int(sims.argmax().item())]
                    vis_tot += 1
                    if float(s_sel[bi, best_slot].item()) > 0.5:
                        vis_top1 += 1
        pred_s = (slot_sc > 0.15) & s_msk
        true_s = (s_sel > 0.5) & s_msk
        tp += int((pred_s & true_s).sum().item())
        fp += int((pred_s & ~true_s).sum().item())
        fn += int((~pred_s & true_s).sum().item())

    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    return {
        "episodes": tot,
        "dec": round(d_ok / max(1, tot), 4),
        "f1": round(f1, 4),
        "vis_ground_top1": round(vis_top1 / max(1, vis_tot), 4),
        "per_class": {k: f"{v[0]}/{v[1]} ({100*v[0]/max(1,v[1]):.1f}%)" for k, v in per_cls.items() if v[1] > 0},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hce1", default="checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1")
    ap.add_argument("--hcw2", default="checkpoints/hippo2_widget_hcw2_v6/hippo2_widget_hcw2_v6.hcw2")
    ap.add_argument("--vision-dir", default="data/vision_som_v4")
    ap.add_argument("--commonsense-train", default="data/qwen4_commonsense_r1/train_commonsense.jsonl")
    ap.add_argument("--extra-cs-jsonl", default="data/qwen4_commonsense_r2/train_commonsense_r2.jsonl")
    ap.add_argument("--extra-hard-jsonl", default="data/qwen4_commonsense_r2/flywheel_hard_all.jsonl")
    ap.add_argument("--triplets-jsonl", default="data/qwen4_commonsense_r3/triplets_3way_r5.jsonl")
    ap.add_argument("--commonsense-blind", default="data/qwen4_commonsense_r1/unseen_domains_blind.jsonl")
    ap.add_argument("--real-train", default="data/real_sessions_distilled/hcom1_real_train.jsonl")
    ap.add_argument("--real-blind", default="data/real_sessions_distilled/hcom1_real_holdout.jsonl")
    ap.add_argument("--out-dir", default="checkpoints/hcom1_multimodal_r6")
    ap.add_argument("--out-name", default="hcom1_multimodal_r6.hcom1")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--dropout", type=float, default=0.14)
    ap.add_argument("--vec-noise", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.03)
    ap.add_argument("--label-smoothing", type=float, default=0.04)
    ap.add_argument("--no-clamped-relay", action="store_true", help="Disable HCOM1 v2 ephemeral 64x64 bilateral clamped relay")
    ap.add_argument("--dynamic-gate", action="store_true", help="Enable HCOM1 v3 dynamic asymmetric matrix gate surfaces T_k(X_0) (+32 KB)")
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load both 0-bit frozen sensory organs: Ear (HCE1 v7) + Eye (HCW2 v6)
    hce1 = FrozenHCE1Encoder(Path(args.hce1), device=device)
    eye, id_to_char = load_frozen_hcw2(Path(args.hcw2), device=device)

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


    # 2. Encode all real desktop screens through frozen Eye HCW2 and split strictly by preset!
    all_screens = encode_desktop_screens_via_hcw2(Path(args.vision_dir), eye, id_to_char, encode_hce1_keys, device)
    train_presets = sorted({s["preset"] for s in all_screens if s["split"] == "train"})
    srng = random.Random(args.seed)
    srng.shuffle(train_presets)
    val_preset_set = set(train_presets[:8])

    vis_fit_scrs = [s for s in all_screens if s["split"] == "train" and s["preset"] not in val_preset_set]
    vis_val_scrs = [s for s in all_screens if s["split"] == "train" and s["preset"] in val_preset_set]
    vis_bl_scrs = [s for s in all_screens if s["split"] == "blind_unseen"]

    vis_fit_pool = [w for s in vis_fit_scrs for w in s["widgets"]]
    vis_val_pool = [w for s in vis_val_scrs for w in s["widgets"]]
    vis_bl_pool = [w for s in vis_bl_scrs for w in s["widgets"]]

    vis_tr = build_multimodal_vision_episodes(vis_fit_scrs, vis_fit_pool, args.seed + 501, hce1.encode_queries, encode_hce1_keys, episodes_per_screen=24)
    vis_val = build_multimodal_vision_episodes(vis_val_scrs, vis_val_pool, args.seed + 502, hce1.encode_queries, encode_hce1_keys, episodes_per_screen=16)
    vis_bl = build_multimodal_vision_episodes(vis_bl_scrs, vis_bl_pool, args.seed + 503, hce1.encode_queries, encode_hce1_keys, episodes_per_screen=16)

    # 3. Load clean text training & validation & blind suites (exact same zero-leakage protocol as R5c!)
    def load_jl(p: str) -> list[dict]:
        return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()] if p and Path(p).is_file() else []

    cs_all = load_jl(args.commonsense_train) + load_jl(args.extra_hard_jsonl) + load_jl(args.extra_cs_jsonl)
    trip_all = load_jl(args.triplets_jsonl)
    cs_bl_rows = load_jl(args.commonsense_blind)
    rl_all = load_jl(args.real_train)
    rl_bl_rows = load_jl(args.real_blind)

    split_rng = random.Random(args.seed + 2026)

    def split_rows(rows: list[dict], ratio: float = 0.10):
        idx = list(range(len(rows)))
        split_rng.shuffle(idx)
        n_v = max(1, int(len(rows) * ratio))
        vs = set(idx[:n_v])
        return [rows[i] for i in range(len(rows)) if i not in vs], [rows[i] for i in range(len(rows)) if i in vs]

    def split_triplets(rows: list[dict], ratio: float = 0.10):
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[str(r.get("triplet_id") or f"r_{i}")].append(r)
        gids = list(groups.keys())
        split_rng.shuffle(gids)
        vg = set(gids[: max(1, int(len(gids) * ratio))])
        fit, val = [], []
        for g in gids:
            (val if g in vg else fit).extend(groups[g])
        return fit, val

    cs_fit, cs_val_r = split_rows(cs_all, 0.10)
    trip_fit, trip_val_r = split_triplets(trip_all, 0.10)
    rl_fit, rl_val_r = split_rows(rl_all, 0.10)

    # Gentle rare-class rebalance on real-session fit split only
    rebal_rl = list(rl_fit)
    for r in rl_fit:
        d = str(r.get("decision", "")).strip()
        if d == "BLOCK_CONFLICT":
            rebal_rl.append(r)
        elif d == "ASK_TEACHER":
            rebal_rl.extend([r, r, r])
    rl_fit = rebal_rl

    cs_tr = build_commonsense_episodes(cs_fit, args.seed, hce1.encode_queries, encode_hce1_keys, augment=True)
    trip_tr = build_commonsense_episodes(trip_fit, args.seed + 77, hce1.encode_queries, encode_hce1_keys, augment=True)
    rl_tr = wrap_real_eps(build_real_session_episodes(rl_fit, args.seed + 22, hce1.encode_queries, encode_hce1_keys, augment_counterfactuals=True))
    code_tr = build_unseen_code_rag_episodes(2400, TRAIN_SYLLABLES, args.seed + 44, hce1.encode_queries, encode_hce1_keys)

    cs_val = build_commonsense_episodes(cs_val_r + trip_val_r, args.seed + 101, hce1.encode_queries, encode_hce1_keys, augment=False)
    rl_val = wrap_real_eps(build_real_session_episodes(rl_val_r, args.seed + 102, hce1.encode_queries, encode_hce1_keys, augment_counterfactuals=False))
    code_val = build_unseen_code_rag_episodes(300, TRAIN_SYLLABLES, args.seed + 103, hce1.encode_queries, encode_hce1_keys)

    cs_bl = build_commonsense_episodes(cs_bl_rows, args.seed + 11, hce1.encode_queries, encode_hce1_keys, augment=False)
    rl_bl = wrap_real_eps(build_real_session_episodes(rl_bl_rows, args.seed + 33, hce1.encode_queries, encode_hce1_keys, augment_counterfactuals=False))
    code_bl = build_unseen_code_rag_episodes(200, TEST_SYLLABLES, args.seed + 55, hce1.encode_queries, encode_hce1_keys)

    all_train = cs_tr + trip_tr + rl_tr + code_tr + (vis_tr * 2)
    random.Random(args.seed).shuffle(all_train)
    print(
        f"[hcom1-mm] train={len(all_train)} (cs={len(cs_tr)}, trip={len(trip_tr)}, real={len(rl_tr)}, code={len(code_tr)}, vis={len(vis_tr)}x2) "
        f"| CLEAN_VAL(vis={len(vis_val)}, cs={len(cs_val)}, real={len(rl_val)}, code={len(code_val)}) "
        f"| BLIND(vis={len(vis_bl)}, cs={len(cs_bl)}, real={len(rl_bl)}, code={len(code_bl)}) ({time.time()-t0:.1f}s)",
        flush=True,
    )

    train_dl = DataLoader(MultiModalHCOM1Dataset(all_train), batch_size=args.batch_size, shuffle=True, pin_memory=True)
    use_clamped = not args.no_clamped_relay
    if use_clamped:
        from hcom1_clamped_v2 import HCOM1ClampedReasoner, export_hcom1_v2_clamped
        model = HCOM1ClampedReasoner(
            in_dim=128, meta_dim=4, d_model=D64, num_layers=4, num_heads=4,
            dropout=args.dropout, dynamic_gate=args.dynamic_gate
        ).to(device)
        tag = "HCOM1 v3 Dynamic Matrix Gate Surface T_k(X_0)" if args.dynamic_gate else "HCOM1 v2 Scalar-Tau"
        print(f"[hcom1-mm] ENABLED {tag} + Ephemeral 64x64 Bilateral Clamped Relay -> 8x8 Crystallization -> Drop!", flush=True)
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
        tr_loss = 0.0
        steps = 0
        for g_v, s_v, s_m, s_r, s_msk, s_sel, s_soft, _, dec, has_gap, gap_v, m_v, has_vis, vis_v in train_dl:
            g_v, s_v, s_m, s_r, s_msk = g_v.to(device, non_blocking=True), s_v.to(device, non_blocking=True), s_m.to(device, non_blocking=True), s_r.to(device, non_blocking=True), s_msk.to(device, non_blocking=True)
            s_sel, s_soft, dec = s_sel.to(device, non_blocking=True), s_soft.to(device, non_blocking=True), dec.to(device, non_blocking=True)
            has_gap, gap_v, m_v = has_gap.to(device, non_blocking=True), gap_v.to(device, non_blocking=True), m_v.to(device, non_blocking=True)
            has_vis, vis_v = has_vis.to(device, non_blocking=True), vis_v.to(device, non_blocking=True)

            g_in = F.normalize(g_v + args.vec_noise * torch.randn_like(g_v), dim=-1)
            s_in = F.normalize(s_v + args.vec_noise * torch.randn_like(s_v), dim=-1) * s_msk.unsqueeze(-1).float()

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
                vis_slot_m = (s_r == ROLE_VISION_OBJ) & s_msk & has_vis.unsqueeze(1)
                pos_vis_m = pos_sm & vis_slot_m
                neg_vis_m = neg_sm & vis_slot_m
                for lw, (dec_l, q_vis, q_gap, q_mouth, _, slot_dots, ptr_dots, _, _) in zip(layer_weights, all_outs):
                    l_dec = F.cross_entropy(dec_l, dec, label_smoothing=args.label_smoothing)
                    l_sp = (F.relu(0.75 - slot_dots).square() * pos_sm.float()).sum() / (pos_sm.float().sum() + 1.0)
                    l_sn = (F.relu(slot_dots - 0.03).square() * neg_sm.float()).sum() / (neg_sm.float().sum() + 1.0)
                    l_soft = ((slot_dots - s_soft).pow(2) * s_msk.float()).sum() / (s_msk.float().sum() + 1.0)
                    l_mouth = 1.1 * F.relu(0.86 - (q_mouth * m_v).sum(dim=-1)).square().mean()
                    l_gap = (1.4 * F.relu(0.86 - (q_gap[has_gap] * gap_v[has_gap]).sum(dim=-1)).square().mean()) if has_gap.any() else torch.zeros((), device=device)
                    l_vis = (1.8 * F.relu(0.88 - (q_vis[has_vis] * vis_v[has_vis]).sum(dim=-1)).square().mean()) if has_vis.any() else torch.zeros((), device=device)
                    l_ptr_p = (F.relu(0.75 - ptr_dots).square() * pos_vis_m.float()).sum() / (pos_vis_m.float().sum() + 1.0)
                    l_ptr_n = (F.relu(ptr_dots - 0.03).square() * neg_vis_m.float()).sum() / (neg_vis_m.float().sum() + 1.0)
                    loss = loss + lw * (l_dec + 1.8 * l_sp + 2.4 * l_sn + 0.8 * l_soft + l_mouth + l_gap + l_vis + 1.5 * l_ptr_p + 2.0 * l_ptr_n)

                if has_irr.any():
                    loss = loss + 0.5 * (all_outs[-1][8][has_irr] - h_d[has_irr]).pow(2).mean() + 0.12 * (all_outs[-1][0][has_irr] - dec_d[has_irr]).pow(2).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            steps += 1
        sched.step()

        if ep == 1 or ep == args.epochs or ep % 5 == 0:
            vv = eval_multimodal_vision_suite(model, vis_val, device)
            vc = eval_text_suite(model, cs_val, device)
            vr = eval_text_suite(model, rl_val, device)
            vcd = eval_text_suite(model, code_val, device)
            score = (vv["dec"] + vv["f1"] + vv["vis_ground_top1"]) + (vc["dec"] + vc["f1"]) + (vr["dec"] + vr["f1"]) + (vcd["dec"] + vcd["f1"])
            is_best = score > best_score
            if is_best:
                best_score = score
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            c_info = ""
            if use_clamped:
                cr = model.clamped_relay
                c_info = f" | clamp(z1={cr.last_z1_sparsity*100:.1f}%,z2={cr.last_z2_sparsity*100:.1f}%,t2={cr.last_t2_mean:.4f}±{cr.last_t2_std:.4f})" 
            print(
                f"  ep {ep:02d}/{args.epochs} | loss={tr_loss/max(1,steps):.4f} "
                f"| VAL_VIS dec={vv['dec']*100:5.1f}% F1={vv['f1']*100:5.1f}% ptr1={vv['vis_ground_top1']*100:5.1f}% "
                f"| VAL_CS={vc['dec']*100:4.1f}%/{vc['f1']*100:4.1f}% "
                f"| VAL_REAL={vr['dec']*100:4.1f}%/{vr['f1']*100:4.1f}% "
                f"| VAL_CODE={vcd['dec']*100:4.1f}%{c_info} {'*BEST*' if is_best else ''} | {time.time()-t_tr:.1f}s",
                flush=True,
            )

    # Zero-selection last-epoch blind report
    vb_last = eval_multimodal_vision_suite(model, vis_bl, device)
    u3_last = eval_text_suite(model, cs_bl, device)
    rb_last = eval_text_suite(model, rl_bl, device)
    np2_last = eval_text_suite(model, code_bl, device)

    # Clean-val selected best blind report (ZERO peeking!)
    model.load_state_dict(best_state)
    vb = eval_multimodal_vision_suite(model, vis_bl, device)
    u3 = eval_text_suite(model, cs_bl, device)
    rb = eval_text_suite(model, rl_bl, device)
    np2 = eval_text_suite(model, code_bl, device)

    print(f"\n=== FINAL HCOM1-MM (R6) ZERO-PEEKING 4-SUITE BLIND REPORT (best_ep={best_ep} vs last_ep={args.epochs}) ===")
    print(f"  BLIND_VISION_20 (320)   : dec={vb['dec']*100:5.1f}% (last {vb_last['dec']*100:5.1f}%) | slot_F1={vb['f1']*100:5.1f}% | vis_ptr_top1={vb['vis_ground_top1']*100:5.1f}% | per_cls={vb['per_class']}")
    print(f"  NEWPROJ_CODE_RAG (200)  : dec={np2['dec']*100:5.1f}% (last {np2_last['dec']*100:5.1f}%) | slot_F1={np2['f1']*100:5.1f}% | trap_rej={np2['trap_rej']*100:5.1f}%")
    print(f"  REAL_SESSIONS_BLIND(426): dec={rb['dec']*100:5.1f}% (last {rb_last['dec']*100:5.1f}%) | slot_F1={rb['f1']*100:5.1f}% | trap_rej={rb['trap_rej']*100:5.1f}%")
    print(f"  UNSEEN_3DOM_BLIND (300) : dec={u3['dec']*100:5.1f}% (last {u3_last['dec']*100:5.1f}%) | slot_F1={u3['f1']*100:5.1f}% | trap_rej={u3['trap_rej']*100:5.1f}%")
    if use_clamped and args.dynamic_gate:
        # Measure per-decision dynamic gate threshold T_2(X_0) distribution across blind suites!
        gate_by_dec = defaultdict(list)
        model.eval()
        with torch.no_grad():
            for suite in (vis_bl, cs_bl, rl_bl, code_bl):
                dl_g = DataLoader(MultiModalHCOM1Dataset(suite), batch_size=64, shuffle=False)
                for g_v, s_v, s_m, s_r, s_msk, _, _, _, dec_t, _, _, _, _, _ in dl_g:
                    model(g_v.to(device), s_v.to(device), s_m.to(device), s_r.to(device), s_msk.to(device))
                    t2s = model.clamped_relay.last_t2_per_sample
                    if t2s is not None:
                        for di, tv in zip(dec_t.tolist(), t2s.tolist()):
                            gate_by_dec[DECISIONS[di]].append(tv)
        summary_g = {k: f"{sum(v)/len(v):.5f} (n={len(v)})" for k, v in sorted(gate_by_dec.items()) if v}
        print(f"  [DYNAMIC GATE T2(X0) BY DECISION] {summary_g}", flush=True)

    # Export HCOM1 FP16 binary + parity JSON (includes both vision & text parity cases!)
    if use_clamped:
        sample_eps = []
        for idx_p, ep in enumerate(vis_bl[:3]):
            slots_p = [(s[0], s[1], list(s[2]) if len(s) == 6 else [0.0, 0.0, 0.0, 0.0], f"vis_s{j}") for j, s in enumerate(ep["slots"])]
            sample_eps.append((f"VisionMM_{idx_p}", {"goal_vec": ep["goal_vec"], "slots": slots_p}))
        for idx_p, ep in enumerate(code_bl[:3]):
            slots_p = [(s[0], s[1], [0.0, 0.0, 0.0, 0.0], f"code_s{j}") for j, s in enumerate(ep["slots"])]
            sample_eps.append((f"CodeRAG_{idx_p}", {"goal_vec": ep["goal_vec"], "slots": slots_p}))
        export_hcom1_v2_clamped(model, sample_eps, Path(args.out_dir), out_name=args.out_name)
    else:
        parity_eps = []
        for ep in vis_bl[:2] + code_bl[:2]:
            slots_p = []
            for s in ep["slots"]:
                if len(s) == 6:
                    slots_p.append((s[0], s[1], list(s[2])))
                else:
                    slots_p.append((s[0], s[1], [0.0, 0.0, 0.0, 0.0]))
            parity_eps.append({"decision": ep["decision"], "goal_vec": ep["goal_vec"], "slots": slots_p})
        export_hcom1_and_parity(model, {"VisionMM": parity_eps[:2], "CodeRAG": parity_eps[2:]}, parity_eps, Path(args.out_dir), out_name=args.out_name)

    report = {
        "best_epoch": best_ep,
        "blind_vision_20": vb,
        "blind_vision_20_last": vb_last,
        "newproj_code_rag": np2,
        "real_sessions_blind": rb,
        "unseen_3dom_blind": u3,
    }
    (Path(args.out_dir) / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
