#!/usr/bin/env python3
"""
HBRN0015 v5 Fast-Navigation Alignment (100% Frozen Factorized Nesting + 100% Frozen WorldOp!)

Root cause proven by pure-fast-brain (`pw=100`) ablation:
  - HBRN0014 v6 pure fast brain blasts 1F -> 2F -> 3F -> 4F -> Boss Burnov in < 2,500 clauses.
  - HBRN0015 v4's `nest_*` (92.2% D2 unbinding) + `WorldOp` (80.9% blind CF-Rank, 91.6% blind life,
    0.970 2-step term AUROC, 11/12 ZERO Game Over) is the strongest survival brain in project history,
    BUT Phase A shifted `ctx_raw` while `act_layer` was frozen, slowing the fast brain on 1F/2F.

Surgical zero-degradation fix:
  - Keep `think_layer`, `act_layer`, `nest_*`, `router_q`, `cluster_keys`, `cluster_bias`, `wm_*`
    100.000% BIT-IDENTICALLY FROZEN (so `sit_in` and `v4`'s 80.9%/91.6% WorldOp are mathematically unchanged!).
  - Unfreeze ONLY downstream action experts (`cl_w1, cl_b1, cl_w2, cl_mv, cl_sk, head_mv9, head_sk7`).
  - Distill `HBRN0014 v6`'s safe fast-navigation logits (`t_mv9, t_sk7`) into HBRN0015's factorized
    `feat = [x_think, x_act]`, while overriding `v6`'s lethal mistakes with `v4`'s 91.6% 2-step WorldOp
    upgrades + `multiweight_zero_loss_{v8,v15}.bin` golden zero-life-loss runs!
  - Strictly evaluate navigation agreement on FROZEN BLIND `cluster30_s1_it241.bin` (never trained on!).
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from train_hcom1_cluster_a100 import (
    D,
    PureHCOM1ClusterBrain,
    export_hbrn15_fp16_and_parity,
    load_hrld30,
    load_parity_inputs,
)
from train_hbrn12_world_reason_a100 import build_causal_kv_tensors
from train_hbrn14_cluster_nest_a100 import (
    load_compat_sd,
    precompute_cluster_nest_dag,
    replay_cluster_nest_dag_gpu,
    wm_forward_v14_from_sitin,
)
from train_hbrn15_factorized_nest_a100 import (
    precompute_factorized_nest_dag,
    replay_factorized_nest_dag_gpu,
)


def sc64(t: torch.Tensor) -> torch.Tensor:
    r = torch.sqrt((t * t).sum(dim=-1, keepdim=True) + 1e-8)
    return t * (2.0 / (r + 2.0))


@torch.no_grad()
def extract_paired_nav_features(
    paths: list[Path],
    student: PureHCOM1ClusterBrain,
    teacher: PureHCOM1ClusterBrain,
    device: torch.device,
    tag: str = "TRAJ",
    exclude_camping: bool = False,
):
    """Extract exact frozen HBRN0015 student pre-expert inputs + HBRN0014 v6 teacher logits on identical spans."""
    student.eval()
    teacher.eval()
    buf_feat, buf_wcl, buf_vsub, buf_hm, buf_hs = [], [], [], [], []
    buf_sit, buf_gap = [], []
    buf_tmv, buf_tsk, buf_smv, buf_ssk = [], [], [], []
    buf_mv_gt, buf_sk_gt, buf_rew = [], [], []

    w_hm_s, w_hs_s = student.eff_hab_weights()
    w_hm_t, w_hs_t = teacher.eff_hab_weights()

    for p in paths:
        d = load_hrld30([p])
        N = d["mv"].size(0)
        if N < 4:
            continue
        tok_s, _, _, _, _, _, _, xa_s, _, _ = build_causal_kv_tensors(d, student, device)
        tok_t, _, _, _, _, _, _, xa_t, _, _ = build_causal_kv_tensors(d, teacher, device)

        ep_l = d["ep"].tolist()
        st_l = d["step"].tolist()
        spans = []
        s0 = 0
        for i in range(1, N):
            if ep_l[i] != ep_l[i - 1] or st_l[i] <= st_l[i - 1]:
                spans.append((s0, i))
                s0 = i
        spans.append((s0, N))

        gb_s_l, gb_t_l = [], []
        for st in range(0, N, 512):
            ed = min(st + 512, N)
            gb_s_l.append(student.goal_step_op(xa_s[st:ed].to(device)).cpu())
            gb_t_l.append(teacher.goal_step_op(xa_t[st:ed].to(device)).cpu())
        gb_s_all = torch.cat(gb_s_l, dim=0)
        ggap_s_all = gb_s_all - xa_s
        gb_t_all = torch.cat(gb_t_l, dim=0)
        ggap_t_all = gb_t_all - xa_t

        def run_brain_span(br: PureHCOM1ClusterBrain, tok_all, xa_all, gb_all, ggap_all, w_hm, w_hs, is_v15: bool, a: int, b: int):
            L = b - a
            rel_s = d["rel"][a:b].to(device)
            zs_s = d["zs"][a:b].to(device)
            zd_s = d["zd"][a:b].to(device)
            a16_s = d["a16"][a:b].to(device)
            qin_s = d["qin"][a:b].to(device)
            s_sem = sc64(br.vis_sta_proj(zs_s) + br.vis_dyn_proj(zd_s))
            s_hist = sc64(br.act_in_proj(a16_s.clamp(0.0, 1.0)) + br.q_in_proj(qin_s))
            slots10 = torch.cat([rel_s, s_sem.unsqueeze(1), s_hist.unsqueeze(1)], dim=1)
            g0 = sc64(br.goal_init.expand(L, -1) + qin_s)
            x_think = br.think_layer(g0, slots10)
            gx_a = xa_all[a:b].to(device)
            gx_b = gb_all[a:b].to(device)
            gx_gap = ggap_all[a:b].to(device)

            q_ctx = br.router_q(x_think)
            q_ctx = q_ctx / torch.sqrt((q_ctx * q_ctx).sum(dim=-1, keepdim=True) + 1e-6)
            kn = br.cluster_keys / torch.sqrt((br.cluster_keys * br.cluster_keys).sum(dim=-1, keepdim=True) + 1e-6)
            c_acts = F.relu(q_ctx @ kn.t() + br.cluster_bias.unsqueeze(0)).square()
            w_cl = c_acts / (c_acts.sum(dim=-1, keepdim=True) + 1e-4)

            if is_v15:
                dag = precompute_factorized_nest_dag(w_cl.cpu())
                ctx_raw, _ = replay_factorized_nest_dag_gpu(br, tok_all[a:b].to(device), x_think, gx_a, dag)
            else:
                dag = precompute_cluster_nest_dag(w_cl.cpu())
                ctx_raw, _ = replay_cluster_nest_dag_gpu(br, tok_all[a:b].to(device), x_think, gx_a, dag)

            ds = w_cl @ br.cluster_slot_focus
            g_slot = 1.0 + ds / (1.0 + ds.abs())
            slots_vis_foc = rel_s * g_slot.unsqueeze(-1)
            z_v = br.v_basis_in(slots_vis_foc)
            zu_v = z_v / torch.sqrt((z_v * z_v).sum(dim=-1, keepdim=True) + 1e-6)
            gram = torch.matmul(zu_v, zu_v.transpose(1, 2))
            pair_g = F.relu(gram[:, br.v_pair_i, br.v_pair_j]).square()
            qk_v = F.relu((br.v_k_gate(slots_vis_foc) * br.v_q_gate(x_think).unsqueeze(1)).sum(-1) / math.sqrt(D))
            pw_raw = pair_g * (0.25 + qk_v[:, br.v_pair_i] * qk_v[:, br.v_pair_j])
            pw = pw_raw / (pw_raw.sum(dim=-1, keepdim=True) + 1e-6)
            zi = z_v[:, br.v_pair_i, :]
            zj = z_v[:, br.v_pair_j, :]
            ap, an = F.relu(zi), F.relu(-zi)
            cp, cn = F.relu(zj), F.relu(-zj)
            ip = (2.0 * ap * cp) / (ap + cp + 1e-4)
            in_ = (2.0 * an * cn) / (an + cn + 1e-4)
            z_inter = ip - in_
            z_diff = (F.relu(ap - ip) + F.relu(cp - ip)) - (F.relu(an - in_) + F.relu(cn - in_))
            z_b = (z_inter * pw.unsqueeze(-1)).sum(dim=1)
            z_d = ((z_diff - F.relu(br.v_repel_b) * z_inter) * pw.unsqueeze(-1)).sum(dim=1)
            z_all_b = z_inter.max(dim=1).values
            z_pur = (
                F.relu(F.relu(z_v) - F.relu(z_all_b).unsqueeze(1))
                - F.relu(F.relu(-z_v) - F.relu(-z_all_b).unsqueeze(1))
            ).sum(dim=1)
            e_b = sc64(br.v_basis_out(z_b))
            e_d = sc64(br.v_basis_out(z_d))
            e_pur = sc64(br.v_basis_out(z_pur))
            g_sub = br.v_sub_gate / (1.0 + br.v_sub_gate.abs())
            sub_slots = torch.stack([g_sub[0] * e_b, g_sub[1] * e_d, g_sub[2] * e_pur], dim=1)
            g_ltm = br.ltm_ctx_gate / (1.0 + br.ltm_ctx_gate.abs())
            s_ltm = g_ltm * sc64(br.ltm_slot_proj(torch.zeros((L, 32), device=device)))
            g_goal = br.goal_slot_gate / (1.0 + br.goal_slot_gate.abs())
            s_goal_b = g_goal[0] * sc64(br.goal_b_proj(gx_b))
            s_goal_gap = g_goal[1] * sc64(br.goal_gap_proj(gx_gap))
            g_kv = br.ctx_kv_gate / (1.0 + br.ctx_kv_gate.abs())
            s_ctx_kv = g_kv * ctx_raw
            slots_foc = torch.cat([
                slots_vis_foc, s_sem.unsqueeze(1), s_hist.unsqueeze(1), sub_slots,
                s_ltm.unsqueeze(1), s_goal_b.unsqueeze(1), s_goal_gap.unsqueeze(1), s_ctx_kv.unsqueeze(1),
            ], dim=1)
            x_act = br.act_layer(x_think, slots_foc)
            feat = torch.cat([x_think, x_act], dim=-1)
            vsub_out = br.v_sub_out(torch.cat([e_b, e_d, e_pur], dim=-1))
            h_raw = torch.einsum("bd,krd->bkr", feat, br.cl_w1) + br.cl_b1.unsqueeze(0)
            h_w = (0.5 * F.relu(h_raw).square()) * w_cl.unsqueeze(-1)
            feat_out = feat + torch.einsum("bkr,kdr->bd", h_w, br.cl_w2) + vsub_out
            hab16 = F.relu(a16_s - 1.0)
            hm = F.linear(hab16, w_hm)
            hs = F.linear(hab16, w_hs)
            mv9 = br.head_mv9(feat_out) + torch.einsum("bkr,kor->bo", h_w, br.cl_mv) + hm
            sk7 = br.head_sk7(feat_out) + torch.einsum("bkr,kor->bo", h_w, br.cl_sk) + hs
            sit_sp = torch.cat([x_think, x_act, ctx_raw, gx_a], dim=-1)
            return feat.cpu(), w_cl.cpu(), vsub_out.cpu(), hm.cpu(), hs.cpu(), sit_sp.cpu(), gx_gap.cpu(), mv9.cpu(), sk7.cpu()

        kept_spans = 0
        for a, b in spans:
            if b - a < 2:
                continue
            if exclude_camping and ((b - a) >= 4150 or (b - a) == 1000 or (b - a) == 800):
                # Skip MAX_CLAUSES camping spans (4200 / 1000 / 800) so only genuine S2=1 clears & active wins teach the fast brain!
                if (b - a) >= 4150 or ((b - a) == 1000 and float(d["rew"][a:b].mean()) > 0.99):
                    continue
            kept_spans += 1
            s_feat, s_wcl, s_vsub, s_hm, s_hs, s_sit, s_gap, s_mv9, s_sk7 = run_brain_span(
                student, tok_s, xa_s, gb_s_all, ggap_s_all, w_hm_s, w_hs_s, True, a, b
            )
            _, _, _, _, _, _, _, t_mv9, t_sk7 = run_brain_span(
                teacher, tok_t, xa_t, gb_t_all, ggap_t_all, w_hm_t, w_hs_t, False, a, b
            )
            buf_feat.append(s_feat); buf_wcl.append(s_wcl); buf_vsub.append(s_vsub)
            buf_hm.append(s_hm); buf_hs.append(s_hs); buf_sit.append(s_sit); buf_gap.append(s_gap)
            buf_tmv.append(t_mv9); buf_tsk.append(t_sk7); buf_smv.append(s_mv9); buf_ssk.append(s_sk7)
            buf_mv_gt.append(d["mv"][a:b].long()); buf_sk_gt.append(d["sk"][a:b].long()); buf_rew.append(d["rew"][a:b].float())

        mv_agree = float((torch.cat(buf_smv[-kept_spans:], dim=0).argmax(-1) == torch.cat(buf_tmv[-kept_spans:], dim=0).argmax(-1)).float().mean().item()) * 100.0
        sk_agree = float((torch.cat(buf_ssk[-kept_spans:], dim=0).argmax(-1) == torch.cat(buf_tsk[-kept_spans:], dim=0).argmax(-1)).float().mean().item()) * 100.0
        print(f"  [LOAD {tag}] {p.name}: N={N} spans={kept_spans}/{len(spans)} | PRE-ALIGN v15-vs-v6 agree: mv={mv_agree:.1f}% sk={sk_agree:.1f}%", flush=True)

    return {
        "feat": torch.cat(buf_feat, dim=0), "wcl": torch.cat(buf_wcl, dim=0), "vsub": torch.cat(buf_vsub, dim=0),
        "hm": torch.cat(buf_hm, dim=0), "hs": torch.cat(buf_hs, dim=0),
        "sit": torch.cat(buf_sit, dim=0), "gap": torch.cat(buf_gap, dim=0),
        "tmv": torch.cat(buf_tmv, dim=0), "tsk": torch.cat(buf_tsk, dim=0),
        "smv": torch.cat(buf_smv, dim=0), "ssk": torch.cat(buf_ssk, dim=0),
        "mv_gt": torch.cat(buf_mv_gt, dim=0), "sk_gt": torch.cat(buf_sk_gt, dim=0), "rew": torch.cat(buf_rew, dim=0),
    }


def forward_experts(brain: PureHCOM1ClusterBrain, feat, wcl, vsub, hm, hs):
    h_raw = torch.einsum("bd,krd->bkr", feat, brain.cl_w1) + brain.cl_b1.unsqueeze(0)
    h_w = (0.5 * F.relu(h_raw).square()) * wcl.unsqueeze(-1)
    feat_out = feat + torch.einsum("bkr,kdr->bd", h_w, brain.cl_w2) + vsub
    mv9 = brain.head_mv9(feat_out) + torch.einsum("bkr,kor->bo", h_w, brain.cl_mv) + hm
    sk7 = brain.head_sk7(feat_out) + torch.einsum("bkr,kor->bo", h_w, brain.cl_sk) + hs
    return mv9, sk7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-pt", type=Path, required=True)
    ap.add_argument("--teacher-pt", type=Path, required=True)
    ap.add_argument("--traj", type=Path, nargs="+", required=True)
    ap.add_argument("--golden-pack", type=Path, nargs="+", required=True)
    ap.add_argument("--blind-traj", type=Path, nargs="+", required=True)
    ap.add_argument("--parity-ref", type=Path, required=True)
    ap.add_argument("--out-pt", type=Path, required=True)
    ap.add_argument("--out-hbrn", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--lr", type=float, default=8.0e-4)
    ap.add_argument("--gold-w", type=float, default=0.35)
    ap.add_argument("--veto-w", type=float, default=0.80)
    ap.add_argument("--exclude-camping", action="store_true")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20270108)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[HBRN0015-V5-NAV-ALIGN] device={device} student={args.student_pt} teacher={args.teacher_pt}", flush=True)

    student = PureHCOM1ClusterBrain(k_clusters=16).to(device)
    sd_s = torch.load(args.student_pt, map_location="cpu", weights_only=True)
    sd_s = sd_s.get("state_dict", sd_s.get("model", sd_s))
    load_compat_sd(student, sd_s)
    student.to(device)

    teacher = PureHCOM1ClusterBrain(k_clusters=16).to(device)
    sd_t = torch.load(args.teacher_pt, map_location="cpu", weights_only=True)
    sd_t = sd_t.get("state_dict", sd_t.get("model", sd_t))
    load_compat_sd(teacher, sd_t)
    teacher.to(device)

    t0 = time.time()
    ds_tr = extract_paired_nav_features(args.traj, student, teacher, device, tag="TRAJ")
    ds_gd = extract_paired_nav_features(args.golden_pack, student, teacher, device, tag="GOLD", exclude_camping=args.exclude_camping)
    ds_bl = extract_paired_nav_features(args.blind_traj, student, teacher, device, tag="BLIND")
    print(f"  [ALIGN FEATURES READY in {time.time()-t0:.1f}s]", flush=True)

    # Audit teacher's navigation actions with student's FROZEN v4 2-step WorldOp (80.9% blind CF-Rank, 91.6% blind life!)
    cand_pairs = [(m, 0) for m in range(9)] + [(m, s) for m in (3, 4) for s in (1, 2, 3, 4)] + [(0, 1), (0, 2), (0, 3)]
    C = len(cand_pairs)
    cand_a16 = torch.zeros((C, 16), device=device)
    for ci, (m, s) in enumerate(cand_pairs):
        cand_a16[ci, m] = 1.0
        cand_a16[ci, 9 + s] = 1.0
    cand_mv = torch.tensor([m for m, _ in cand_pairs], dtype=torch.long, device=device)
    cand_sk = torch.tensor([s for _, s in cand_pairs], dtype=torch.long, device=device)

    N_tr = ds_tr["feat"].size(0)
    opt_mv = torch.zeros(N_tr, dtype=torch.long)
    opt_sk = torch.zeros(N_tr, dtype=torch.long)
    is_veto = torch.zeros(N_tr, dtype=torch.bool)

    student.eval()
    with torch.no_grad():
        for st in range(0, N_tr, 512):
            ed = min(st + 512, N_tr)
            B = ed - st
            si = ds_tr["sit"][st:ed].to(device)
            gp = ds_tr["gap"][st:ed].to(device)
            mv_f = ds_tr["tmv"][st:ed].to(device).argmax(dim=-1)
            sk_f = ds_tr["tsk"][st:ed].to(device).argmax(dim=-1)
            a16_f = torch.zeros((B, 16), device=device)
            a16_f.scatter_(1, mv_f.unsqueeze(1), 1.0)
            a16_f.scatter_(1, (9 + sk_f).unsqueeze(1), 1.0)
            (_, _, p_fast, _, hsn_f), _ = wm_forward_v14_from_sitin(student, si, gp, a16_f)
            _, _, p_fast2, _, _ = student.world_predict_v14(hsn_f, gp, a16_f)

            si_c = si.unsqueeze(1).expand(B, C, D * 4).reshape(B * C, D * 4)
            gp_c = gp.unsqueeze(1).expand(B, C, D).reshape(B * C, D)
            a_c = cand_a16.unsqueeze(0).expand(B, C, 16).reshape(B * C, 16)
            (_, _, p_c, _, hsn_c), _ = wm_forward_v14_from_sitin(student, si_c, gp_c, a_c)
            _, _, p_c2, _, _ = student.world_predict_v14(hsn_c, gp_c, a_c)
            p_c = p_c.view(B, C, 8)
            p_c2 = p_c2.view(B, C, 8)

            min_life = p_c[:, :, 0].min(dim=1, keepdim=True).values
            min_go = p_c[:, :, 1].min(dim=1, keepdim=True).values
            u_c = (
                -14.0 * F.relu(p_c[:, :, 0] - (min_life + 0.06))
                - 8.0 * F.relu(p_c[:, :, 1] - (min_go + 0.08))
                - 3.8 * p_c[:, :, 0] - 2.2 * p_c[:, :, 1] - 2.0 * p_c2[:, :, 0]
                - 2.0 * p_c[:, :, 3] - 0.9 * p_c[:, :, 2] - 1.4 * p_c[:, :, 6]
                + 1.8 * p_c[:, :, 4] + 2.4 * p_c[:, :, 5] + 2.2 * p_c[:, :, 7]
            )
            best_ci = u_c.argmax(dim=1)
            p_best = p_c[torch.arange(B, device=device), best_ci]
            p_best2 = p_c2[torch.arange(B, device=device), best_ci]
            # Surgical high-confidence lethal-only override (avoids false-alarm drift on safe 1F/2F walks!)
            deadly_v = (
                ((p_fast[:, 0] >= 0.34) & (p_fast[:, 0] > p_best[:, 0] + 0.20))
                | ((p_fast2[:, 0] >= 0.40) & (p_fast2[:, 0] > p_best2[:, 0] + 0.20))
            )
            hurt_v = (p_fast[:, 3] >= 0.58) & (p_fast[:, 3] > p_best[:, 3] + 0.22)
            veto_m = deadly_v | hurt_v
            opt_mv[st:ed] = torch.where(veto_m, cand_mv[best_ci], mv_f).cpu()
            opt_sk[st:ed] = torch.where(veto_m, cand_sk[best_ci], sk_f).cpu()
            is_veto[st:ed] = veto_m.cpu()

    print(f"  [WORLDOP-AUDIT ON V6 TEACHER] {int(is_veto.sum())}/{N_tr} ({100.0*float(is_veto.float().mean()):.1f}%) lethal/sandwich states upgraded by frozen v4 WorldOp!", flush=True)

    # Unfreeze ONLY downstream experts + action heads (100.000% ZERO change to sit_in, nest_*, or wm_*!)
    exp_params = [student.cl_w1, student.cl_b1, student.cl_w2, student.cl_mv, student.cl_sk]
    hd_params = [student.head_mv9.weight, student.head_mv9.bias, student.head_sk7.weight, student.head_sk7.bias]
    for p in student.parameters():
        p.requires_grad_(False)
    for p in exp_params + hd_params:
        p.requires_grad_(True)

    opt = torch.optim.AdamW([
        {"params": exp_params, "lr": args.lr},
        {"params": hd_params, "lr": args.lr * 0.50},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    tr_g = {k: ds_tr[k].to(device) for k in ("feat", "wcl", "vsub", "hm", "hs", "tmv", "tsk")}
    omv_g = opt_mv.to(device); osk_g = opt_sk.to(device); vet_g = is_veto.to(device)

    gold_mask = ds_gd["rew"] > 0.5
    gi = torch.where(gold_mask)[0]
    gd_g = {k: ds_gd[k][gi].to(device) for k in ("feat", "wcl", "vsub", "hm", "hs", "tmv", "tsk", "mv_gt", "sk_gt")}
    N_gd = gi.numel()

    bl_g = {k: ds_bl[k].to(device) for k in ("feat", "wcl", "vsub", "hm", "hs", "tmv", "tsk")}

    @torch.no_grad()
    def eval_blind(label: str):
        student.eval()
        mv_p, sk_p = forward_experts(student, bl_g["feat"], bl_g["wcl"], bl_g["vsub"], bl_g["hm"], bl_g["hs"])
        mv_acc = float((mv_p.argmax(-1) == bl_g["tmv"].argmax(-1)).float().mean().item()) * 100.0
        sk_acc = float((sk_p.argmax(-1) == bl_g["tsk"].argmax(-1)).float().mean().item()) * 100.0
        mse_m = float(F.mse_loss(mv_p, bl_g["tmv"]).item())
        mse_s = float(F.mse_loss(sk_p, bl_g["tsk"]).item())
        print(f"  [BLIND-it241 {label}] v15-vs-v6 agree: mv={mv_acc:.1f}% sk={sk_acc:.1f}% | logit_mse=({mse_m:.4f}, {mse_s:.4f})", flush=True)

    eval_blind("BEFORE")

    for ep in range(1, args.epochs + 1):
        student.train()
        perm = torch.randperm(N_tr, device=device)
        s_nav = s_up = s_gd = 0.0
        nb = 0
        for st in range(0, N_tr, 512):
            bi = perm[st : st + 512]
            if bi.numel() < 32:
                continue
            mv9, sk7 = forward_experts(student, tr_g["feat"][bi], tr_g["wcl"][bi], tr_g["vsub"][bi], tr_g["hm"][bi], tr_g["hs"][bi])
            vm = vet_g[bi]
            if (~vm).any():
                l_nav = (
                    F.mse_loss(mv9[~vm], tr_g["tmv"][bi][~vm])
                    + F.mse_loss(sk7[~vm], tr_g["tsk"][bi][~vm])
                    + 0.30 * (F.cross_entropy(mv9[~vm], tr_g["tmv"][bi][~vm].argmax(-1)) + F.cross_entropy(sk7[~vm], tr_g["tsk"][bi][~vm].argmax(-1)))
                )
            else:
                l_nav = torch.tensor(0.0, device=device)
            if vm.any():
                l_up = F.cross_entropy(mv9[vm], omv_g[bi][vm]) + F.cross_entropy(sk7[vm], osk_g[bi][vm])
            else:
                l_up = torch.tensor(0.0, device=device)

            gb = torch.randint(0, N_gd, (384,), device=device)
            gmv, gsk = forward_experts(student, gd_g["feat"][gb], gd_g["wcl"][gb], gd_g["vsub"][gb], gd_g["hm"][gb], gd_g["hs"][gb])
            l_gd = (
                0.55 * (F.cross_entropy(gmv, gd_g["mv_gt"][gb]) + F.cross_entropy(gsk, gd_g["sk_gt"][gb]))
                + 0.45 * (F.mse_loss(gmv, gd_g["tmv"][gb]) + F.mse_loss(gsk, gd_g["tsk"][gb]))
            )

            loss = 1.50 * l_nav + args.veto_w * l_up + args.gold_w * l_gd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(exp_params + hd_params, 1.5)
            opt.step()
            s_nav += float(l_nav); s_up += float(l_up); s_gd += float(l_gd); nb += 1
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(f"  [ALIGN EP {ep:02d}/{args.epochs}] nav={s_nav/nb:.4f} up={s_up/nb:.4f} gold={s_gd/nb:.4f}", flush=True)
            eval_blind(f"EP{ep:02d}")

    s_rel, s_zs, s_zd, s_a16, s_txt, s_q = load_parity_inputs(args.parity_ref)
    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in student.state_dict().items()}, "k_clusters": 16, "magic": "HBRN0015"}, args.out_pt)
    export_hbrn15_fp16_and_parity(student, args.out_hbrn, s_rel, s_zs, s_zd, s_a16, s_txt, s_q)
    print(f"[DONE] Saved {args.out_pt} & {args.out_hbrn}", flush=True)


if __name__ == "__main__":
    main()
