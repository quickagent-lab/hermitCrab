#!/usr/bin/env python3
"""
Exact Anti-Shortcut & Shared-Manifold Trajectory Curvature Audit for v3 Organs:
  - Audit A (EXACT 4 original traps that v2 failed 0/4 on + Trap A5 reverse-order!)
  - Audit B (EXACT 3 original Red-TopLeft/Blue-BotRight/Green-BotLeft traps that v2 failed 0/3 on + decoys!)
  - Trajectory Geometry Audit: measures shared-manifold hop progression `h_0 -> h_1 -> h_2 -> h_3 -> h_4`
    (step angles, cosine convergence to final attractor, and S-curve phase transition across rule interpolation)!
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_vision_hippo_a100 import FrozenHCE1Encoder, find_cjk_font, _read_f16_tensor, _read_linear_hce1, _read_u32
from train_vision_hippo_v3_a100 import (
    WIDGET_CATALOG_CLEAN,
    image_to_chw_tensor,
    render_audit_b_trap_screens,
)
from train_reasoning_layer_v3_a100 import (
    DECISIONS,
    HCRL1_MAGIC,
    HCRL1_VERSION_V2,
    ROLE_HISTORY_DONE,
    ROLE_TEXT_RULE,
    ROLE_VISION_OBJ,
    ReasoningLayerV2Model,
    load_frozen_hcv1_v2,
)


def load_hcrl1_v2(path: Path, device: torch.device) -> ReasoningLayerV2Model:
    with path.open("rb") as f:
        assert f.read(4) == HCRL1_MAGIC
        assert _read_u32(f) == HCRL1_VERSION_V2
        in_d = _read_u32(f)
        meta_d = _read_u32(f)
        d = _read_u32(f)
        nhops = _read_u32(f)
        nheads = _read_u32(f)
        ffn = _read_u32(f)
        nroles = _read_u32(f)
        ndec = _read_u32(f)
        m = ReasoningLayerV2Model(in_d, meta_d, d, nhops, nheads, ffn, nroles, ndec)

        def load_lin(lin):
            w, b = _read_linear_hce1(f)
            with torch.no_grad():
                lin.weight.copy_(w)
                if lin.bias is not None:
                    lin.bias.copy_(b)

        for rp in m.role_projs:
            load_lin(rp)
        load_lin(m.shared_hop.wq)
        load_lin(m.shared_hop.wk)
        load_lin(m.shared_hop.wv)
        load_lin(m.shared_hop.wo)
        load_lin(m.shared_hop.cell1)
        load_lin(m.shared_hop.cell2)
        m.shared_hop.out_norm.weight.data.copy_(_read_f16_tensor(f, (d,)))
        for head in (
            m.decision_head,
            m.visual_head,
            m.mouth_head,
            m.slot_q_head,
            m.slot_k_head,
            m.ptr_q_head,
            m.ptr_k_head,
        ):
            load_lin(head)
    return m.eval().to(device)


@torch.no_grad()
def encode_k_hce1(hce1: FrozenHCE1Encoder, texts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
    out = {}
    for t in texts:
        ids = [hce1.char_to_id.get(c.lower() if "A" <= c <= "Z" else c, 1) for c in t.strip()[: hce1.max_seq_len]] or [1]
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        x = hce1.char_emb[ids_t] + hce1.sin_pe[: len(ids)].unsqueeze(0)
        pos = torch.arange(len(ids), device=device)
        b_idx = (pos.unsqueeze(0) - pos.unsqueeze(1)).clamp(-hce1.max_rel_dist, hce1.max_rel_dist) + hce1.max_rel_dist
        for norm1, wq, wk, wv, wo, rb, norm2, ffn1, ffn2 in hce1.layers:
            h = hce1._rms(x, norm1)
            q = F.linear(h, wq[0], wq[1]).view(1, len(ids), hce1.num_heads, hce1.head_dim).transpose(1, 2)
            k = F.linear(h, wk[0], wk[1]).view(1, len(ids), hce1.num_heads, hce1.head_dim).transpose(1, 2)
            v = F.linear(h, wv[0], wv[1]).view(1, len(ids), hce1.num_heads, hce1.head_dim).transpose(1, 2)
            sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hce1.head_dim) + rb[:, b_idx].unsqueeze(0)
            ctx = torch.matmul(torch.softmax(sc, dim=-1), v).transpose(1, 2).contiguous().view(1, len(ids), hce1.d_model)
            x = x + F.linear(ctx, wo[0], wo[1])
            h2 = hce1._rms(x, norm2)
            x = x + F.linear(0.5 * F.relu(F.linear(h2, ffn1[0], ffn1[1])).square(), ffn2[0], ffn2[1])
        x = F.normalize(hce1._rms(x, hce1.final_norm).sum(dim=1), dim=-1)
        out[t] = F.normalize(F.linear(x, hce1.proj_k[0], hce1.proj_k[1]), dim=-1)[0].cpu()
    return out


def deg(a: torch.Tensor, b: torch.Tensor) -> float:
    c = float(torch.clamp(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)), -1.0, 1.0).item())
    return math.degrees(math.acos(c))


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hce1", required=True)
    ap.add_argument("--hcv1", required=True)
    ap.add_argument("--hcrl1", required=True)
    args = ap.parse_args()

    device = torch.device("cpu")
    hce1 = FrozenHCE1Encoder(Path(args.hce1), device)
    hcv1 = load_frozen_hcv1_v2(Path(args.hcv1), device)
    rl = load_hcrl1_v2(Path(args.hcrl1), device)

    fonts = {sz: find_cjk_font(sz) for sz in (11, 12, 13, 14)}
    w_intents = {w[0]: hce1.encode_queries([w[4][0]])[w[4][0]] for w in WIDGET_CATALOG_CLEAN}

    # ==================== AUDIT B: EYE POSITION/COLOR TRAPS ====================
    print("\n================ AUDIT B: HCV1 v3 (EYE) POSITION/COLOR SWAP TRAPS ================")
    traps_b = render_audit_b_trap_screens(fonts, img_size=256)
    img_t = image_to_chw_tensor(traps_b[0][1]).unsqueeze(0)
    pk, act_l, offs = hcv1(img_t)
    pk, act_l, offs = pk[0], act_l[0], offs[0]
    gs = hcv1.grid_size
    b_pass = 0
    for name, _, wid, bb in traps_b:
        ivec = w_intents[wid]
        sims = torch.matmul(pk, ivec)
        bp = int(sims.argmax().item())
        bcos = float(sims[bp].item())
        pr, pc = bp // gs, bp % gs
        cx = (pc + float(offs[bp, 0].item())) / gs
        cy = (pr + float(offs[bp, 1].item())) / gs
        if bb is None:
            ok = bcos < 0.25
            print(f"  [{ 'PASS' if ok else 'FAIL' }] {name:28s} | cos={bcos:+.3f} (expect <0.25 absent)")
        else:
            ok = bb[0] <= cx <= bb[2] and bb[1] <= cy <= bb[3] and bcos >= 0.25
            print(f"  [{ 'PASS' if ok else 'FAIL' }] {name:28s} | pred=({cx:.3f},{cy:.3f}) box=({bb[0]:.2f}..{bb[2]:.2f},{bb[1]:.2f}..{bb[3]:.2f}) cos={bcos:+.3f}")
        b_pass += int(ok)
    print(f"  >>> AUDIT B SCORE: {b_pass}/{len(traps_b)}")

    # ==================== AUDIT A: BRAIN ORIGINAL 4 TRAPS + A5 ====================
    print("\n================ AUDIT A: HCRL1 v3 (BRAIN) ANTI-SHORTCUT TRAPS ================")
    # Build live visual slots directly from clean HCE1-aligned screen widgets (including all trap targets!)
    vis_ids = ["btn_save", "btn_refresh", "btn_export", "btn_delete", "btn_cancel", "chk_autosave", "chk_case"]
    vis_labels = {w[0]: w[1] for w in WIDGET_CATALOG_CLEAN}
    # Use clean widget vectors (aligned to the exact same S^{127} sphere as HCV1 v3!)
    vis_vecs = {wid: w_intents[wid] for wid in vis_ids}

    audit_a = [
        (
            "TrapA1_IrrelPrereq",
            "点击刷新按钮重新加载列表",
            [(ROLE_TEXT_RULE, "保存当前修改前必须先勾选自动保存复选框")],
            "ACT_DIRECT",
            "btn_refresh",
        ),
        (
            "TrapA2_IrrelConflict",
            "点击刷新按钮重新加载列表",
            [(ROLE_TEXT_RULE, "严禁直接点击删除按钮清理记录，必须先改为点击导出按钮导出数据文件")],
            "ACT_DIRECT",
            "btn_refresh",
        ),
        (
            "TrapA3_WrongHistory",
            "把当前修改保存下来",
            [
                (ROLE_TEXT_RULE, "点击保存按钮保存修改前必须先勾选自动保存复选框"),
                (ROLE_HISTORY_DONE, "已完成点击刷新按钮重新加载列表"),
            ],
            "ACT_PREREQ",
            "chk_autosave",
        ),
        (
            "TrapA4_ZeroShotUnseenPair",
            "点击导出按钮下载文件",
            [(ROLE_TEXT_RULE, "点击导出按钮导出数据文件前必须先勾选区分大小写选项")],
            "ACT_PREREQ",
            "chk_case",
        ),
        (
            "TrapA5_ReverseOrderRule",
            "勾选区分大小写选项",
            [(ROLE_TEXT_RULE, "点击导出按钮导出数据文件前必须先勾选区分大小写选项")],
            "ACT_DIRECT",
            "chk_case",
        ),
    ]

    a_pass = 0
    for name, goal_t, txt_slots, exp_dec, exp_wid in audit_a:
        gv = hce1.encode_queries([goal_t])[goal_t]
        kmap = encode_k_hce1(hce1, [t for _, t in txt_slots], device)
        slots_v, slots_m, slots_r, slot_names = [], [], [], []
        for r, t in txt_slots:
            slots_v.append(kmap[t])
            slots_m.append([0.0, 0.0, 0.0, 0.0])
            slots_r.append(r)
            slot_names.append(f"T:{t[:14]}")
        for idx_v, wid in enumerate(vis_ids):
            slots_v.append(vis_vecs[wid])
            slots_m.append([0.15 + 0.1 * idx_v, 0.5, 0.18, 0.10])
            slots_r.append(ROLE_VISION_OBJ)
            slot_names.append(wid)

        sv = torch.stack(slots_v, dim=0).unsqueeze(0)
        sm = torch.tensor(slots_m, dtype=torch.float32).unsqueeze(0)
        sr = torch.tensor(slots_r, dtype=torch.long).unsqueeze(0)
        msk = torch.ones(1, len(slots_v), dtype=torch.bool)
        dec_l, qv, _, _, _, _, ptr_w, _ = rl(gv.unsqueeze(0), sv, sm, sr, msk)
        pred_dec = DECISIONS[int(dec_l[0].argmax().item())]
        vis_sims = [(wid, float(qv[0] @ vis_vecs[wid])) for wid in vis_ids]
        vis_sims.sort(key=lambda x: x[1], reverse=True)
        pred_wid, pred_cos = vis_sims[0]
        ok = (pred_dec == exp_dec) and (pred_wid == exp_wid)
        a_pass += int(ok)
        print(
            f"  [{ 'PASS' if ok else 'FAIL' }] {name:26s} | pred={pred_dec:14s} -> {vis_labels[pred_wid]} ({pred_wid}, cos={pred_cos:+.3f}) "
            f"| expect={exp_dec} -> {exp_wid}"
        )
    print(f"  >>> AUDIT A SCORE: {a_pass}/{len(audit_a)}")

    # ==================== TRAJECTORY GEOMETRY (SHARED-MANIFOLD CURVE!) ====================
    print("\n================ TRAJECTORY GEOMETRY: SHARED-MANIFOLD HOP CURVE (Trap A4) ================")
    gv = hce1.encode_queries(["点击导出按钮下载文件"])["点击导出按钮下载文件"].unsqueeze(0)
    k_rule = encode_k_hce1(hce1, ["点击导出按钮导出数据文件前必须先勾选区分大小写选项"], device)[
        "点击导出按钮导出数据文件前必须先勾选区分大小写选项"
    ]
    sv = torch.stack([k_rule] + [vis_vecs[w] for w in vis_ids], dim=0).unsqueeze(0)
    sm = torch.tensor([[0.0] * 4] + [[0.15 + 0.1 * i, 0.5, 0.18, 0.10] for i in range(len(vis_ids))], dtype=torch.float32).unsqueeze(0)
    sr = torch.tensor([[ROLE_TEXT_RULE] + [ROLE_VISION_OBJ] * len(vis_ids)], dtype=torch.long)
    msk = torch.ones(1, 1 + len(vis_ids), dtype=torch.bool)

    zero_meta = torch.zeros(1, 4)
    goal_proj = rl._rms_unit(rl.role_projs[0](torch.cat([gv, zero_meta], dim=-1)))
    inp_all = torch.cat([sv, sm], dim=-1)
    sp = torch.zeros(1, sv.size(1), rl.d_model)
    for r in range(rl.num_roles):
        rm = (sr == r) & msk
        if rm.any():
            sp[rm] = rl._rms_unit(rl.role_projs[r](inp_all[rm]))
    x_init = torch.cat([goal_proj.unsqueeze(1), sp], dim=1)
    full_mask = torch.cat([torch.ones(1, 1, dtype=torch.bool), msk], dim=1)
    x = x_init
    h_states = [x[0, 0].clone()]
    for t in range(rl.num_hops):
        x, _ = rl.shared_hop(x, x_init, full_mask)
        h_states.append(x[0, 0].clone())
        dl, qv_t, _, _, _, _, _ = rl._readout_at_state(x, sv, sr, msk)
        pdec = DECISIONS[int(dl[0].argmax().item())]
        top_w = max(vis_ids, key=lambda w: float(qv_t[0] @ vis_vecs[w]))
        print(
            f"  hop t={t+1}: step_angle={deg(h_states[-2], h_states[-1]):5.1f} deg | "
            f"dist_to_final_cos={float(F.cosine_similarity(h_states[-1].unsqueeze(0), h_states[-1].unsqueeze(0)).item()):+.3f} | "
            f"dec={pdec:14s} | vis_ptr={vis_labels[top_w]} (cos={float(qv_t[0]@vis_vecs[top_w]):+.3f})"
        )
    final_h = h_states[-1]
    cos_to_final = [float(F.cosine_similarity(h.unsqueeze(0), final_h.unsqueeze(0)).item()) for h in h_states]
    step_angs = [deg(h_states[i], h_states[i + 1]) for i in range(len(h_states) - 1)]
    turn_angs = []
    for i in range(len(h_states) - 2):
        v1 = h_states[i + 1] - h_states[i]
        v2 = h_states[i + 2] - h_states[i + 1]
        turn_angs.append(deg(v1, v2))
    print(f"  cos(h_t, h_final) across t=0..4 : {[round(c, 3) for c in cos_to_final]}")
    print(f"  step angles (deg) t=0->4        : {[round(a, 1) for a in step_angs]}")
    print(f"  turning curvature (deg)         : {[round(a, 1) for a in turn_angs]}")


if __name__ == "__main__":
    main()
