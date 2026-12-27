#!/usr/bin/env python3
"""
Hippocampus #1 v7 (`HCE1` 256D x 3L -> 128D) — Orthogonal-Distractor Universal Smart-RAG Ear.

Matches `hermitcrab_rs/src/hippocampus_v2/clause_hippo_256.rs` BIT-FOR-BIT (`HCE1_VERSION = 1`, zero Rust changes!).
Fixes the exact root cause of `HCE1 v6`'s short zero-lexical recall drop (`60.0% -> 37.5%`):
  - In `v6`, same-domain irrelevant `distractors` were stuffed into `neg_swap` and concatenated into
    global InfoNCE `all_keys`, pushing benign same-domain clauses to `-0.41` (fake antipodal polarity)
    and shattering the 128D unit sphere used by short zero-lexical colloquial queries.
  - In `v7`, we cleanly separate THREE negative geometries:
      1. `neg_polarity` (true contradiction): antipodal repulsion `cos <= -0.72` + InfoNCE hard negative.
      2. `neg_swap` (true subject-object / causal reversal / swapped unseen code symbol): InfoNCE + swap margin.
      3. `neg_distr` (same-domain irrelevant distractor): NOT stuffed into InfoNCE `all_keys`; instead given a
         gentle orthogonal hinge `0.9 * ReLU(cos(q, d) - 0.05)^2 + 0.4 * ReLU(cos(pk, d) - 0.12)^2` so once
         `cos <= 0.05` its gradient is strictly ZERO — keeping `pos (+0.55) >> distr (~0.00)` without warping
         the semantic sphere!
  - Furthermore, each commonsense episode produces ONE row (dynamically picking `pos_key`/`pos_key_alt` across
    `hops` and sampling a distractor per epoch), eliminating same-episode self-collision in InfoNCE mini-batches.
  - Model selection (`best_score`) uses ONLY `UnseenSym_200 + GenVal + RealHoldout` (never peeking at frozen
    `UNSEEN_3DOM_BLIND` or `hard_eval_100.json`!).

Usage (on 201 idle GPU 1):
  CUDA_VISIBLE_DEVICES=1 python3 -u scripts/train_hippo1_v7_orth_a100.py \
      --train-jsonl data/hippo1_distill_v3/train.jsonl \
      --val-jsonl data/hippo1_distill_v3/val.jsonl \
      --real-train data/real_sessions_distilled/hce1_real_train.jsonl \
      --real-holdout data/real_sessions_distilled/hce1_real_holdout.jsonl \
      --commonsense-episodes data/qwen4_commonsense_r1/train_commonsense.jsonl \
                             data/qwen4_commonsense_r2/train_commonsense_r2.jsonl \
                             data/qwen4_commonsense_r2/flywheel_hard_all.jsonl \
                             data/qwen4_commonsense_r3/triplets_3way_r5.jsonl \
      --obs-blind-3dom data/qwen4_commonsense_r1/unseen_domains_blind.jsonl \
      --obs-hard-bench data/hippo1_hard_bench/hard_eval_100.json \
      --out-dir checkpoints/hippo1_clause_256d_v7 \
      --out-name hippo1_clause_256d_v7.hce1 \
      --epochs 28 --batch-size 256 --lr 5e-4
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_hippo1_256d_a100 import (
    ClauseHippo256Model,
    build_vocab,
    encode_text_ids,
    export_hce1_and_parity,
    pad_batch,
)
from train_hippo1_v4_universal_a100 import (
    TRAIN_SYLLABLES,
    build_frozen_unseen_symbol_bench,
    eval_unseen_symbols,
    make_symbol_row,
    normalize_real_ear_row,
)

# Permanent anti-leak guard: strictly exclude the 3 frozen zero-shot blind domains!
FORBIDDEN_BLIND_DOMAINS = {"医疗健康禁忌", "金融账务常识", "安全与权限控制"}


def normalize_episode_row(r: dict) -> dict | None:
    dom = str(r.get("domain", "")).strip()
    if dom in FORBIDDEN_BLIND_DOMAINS:
        return None
    q = str(r.get("goal", "")).strip()
    hops = [str(h).strip() for h in (r.get("hops") or []) if len(str(h).strip()) >= 8]
    neg_p = str(r.get("polarity_trap", "")).strip()
    neg_s = str(r.get("swap_trap", "")).strip()
    distrs = [str(d).strip() for d in (r.get("distractors") or []) if len(str(d).strip()) >= 8]
    if len(q) < 6 or not hops or len(neg_p) < 8:
        return None
    pos = hops[0]
    pos_alt = hops[1] if len(hops) >= 2 else (str(r.get("conclusion", "")).strip() or pos)
    if len(pos_alt) < 8:
        pos_alt = pos
    return {
        "query": q,
        "pos_key": pos,
        "pos_key_alt": pos_alt,
        "neg_polarity": neg_p,
        "neg_swap": neg_s if len(neg_s) >= 8 else "",
        "distractors": distrs,
    }


def collate_fn_v7(batch):
    qs, pks, pkas, nps, nss, has_sw, nds, has_d = zip(*batch)
    return (
        *pad_batch(list(qs)),
        *pad_batch(list(pks)),
        *pad_batch(list(pkas)),
        *pad_batch(list(nps)),
        *pad_batch(list(nss)),
        torch.tensor(has_sw, dtype=torch.bool),
        *pad_batch(list(nds)),
        torch.tensor(has_d, dtype=torch.bool),
    )


def compute_loss_v7(
    model: ClauseHippo256Model,
    batch,
    pol_margin: float = 0.72,
    distr_q_thr: float = 0.05,
    distr_k_thr: float = 0.12,
    distr_weight: float = 1.0,
):
    (
        q_ids, q_m,
        pk_ids, pk_m,
        pka_ids, pka_m,
        np_ids, np_m,
        ns_ids, ns_m, has_sw,
        nd_ids, nd_m, has_d,
    ) = batch

    q_vec = model.encode_query(q_ids, q_m)
    pk_vec = model.encode_key(pk_ids, pk_m)
    pka_q_vec = model.encode_query(pka_ids, pka_m)
    pka_k_vec = model.encode_key(pka_ids, pka_m)
    np_vec = model.encode_key(np_ids, np_m)
    ns_vec = model.encode_key(ns_ids, ns_m)

    scale = model.logit_scale.exp().clamp(2.0, 30.0)
    B = q_vec.size(0)
    labels = torch.arange(B, device=q_vec.device)

    # 1. Symmetric InfoNCE over in-batch keys + true polarity + true swap negatives (NEVER distractors!)
    sw_keys = ns_vec[has_sw] if has_sw.any() else ns_vec[:0]
    all_keys = torch.cat([pk_vec, np_vec, sw_keys], dim=0)
    logits_q2k = torch.matmul(q_vec, all_keys.t()) * scale
    logits_k2q = torch.matmul(pk_vec, q_vec.t()) * scale
    logits_alt2k = torch.matmul(pka_q_vec, all_keys.t()) * scale
    logits_kalt2k = torch.matmul(pka_k_vec, all_keys.t()) * scale

    loss_nce = (
        0.5 * (F.cross_entropy(logits_q2k, labels) + F.cross_entropy(logits_k2q, labels))
        + 0.35 * F.cross_entropy(logits_alt2k, labels)
        + 0.35 * F.cross_entropy(logits_kalt2k, labels)
    )

    # 2. Sparse ReLU^2 positive margin
    pos_cos = (q_vec * pk_vec).sum(dim=-1)
    alt_q_cos = (pka_q_vec * pk_vec).sum(dim=-1)
    alt_k_cos = (pka_k_vec * pk_vec).sum(dim=-1)
    loss_pos = (
        F.relu(0.85 - pos_cos).square().mean()
        + 0.4 * F.relu(0.85 - alt_q_cos).square().mean()
        + 0.4 * F.relu(0.85 - alt_k_cos).square().mean()
    )

    # 3. Strong Antipodal Polarity Repulsion (cos <= -0.72)
    neg_q_cos = (q_vec * np_vec).sum(dim=-1)
    neg_k_cos = (pk_vec * np_vec).sum(dim=-1)
    neg_altk_cos = (pka_k_vec * np_vec).sum(dim=-1)
    loss_pol = (
        1.2 * F.relu(neg_q_cos + pol_margin).square().mean()
        + 1.8 * F.relu(neg_k_cos + pol_margin).square().mean()
        + 1.0 * F.relu(neg_altk_cos + pol_margin).square().mean()
    )

    # 4. True Swap / Direction / Unseen-Symbol Separation
    if has_sw.any():
        sw_q_cos = (q_vec[has_sw] * ns_vec[has_sw]).sum(dim=-1)
        sw_k_cos = (pk_vec[has_sw] * ns_vec[has_sw]).sum(dim=-1)
        loss_swap = (
            1.4 * F.relu(sw_q_cos - 0.05).square().mean()
            + 1.6 * F.relu(sw_k_cos - 0.12).square().mean()
        )
        sw_sep = float(((pos_cos[has_sw] - sw_q_cos) > 0.20).float().mean().item())
        sw_k_val = float(sw_k_cos.mean().item())
    else:
        loss_swap = torch.zeros((), device=q_vec.device)
        sw_sep = 0.0
        sw_k_val = 0.0

    # 5. Gentle Orthogonal Distractor Hinge (ZERO gradient once cos <= 0.05; never pushes to -0.41!)
    if has_d.any():
        nd_vec = model.encode_key(nd_ids[has_d], nd_m[has_d])
        dq_cos = (q_vec[has_d] * nd_vec).sum(dim=-1)
        dk_cos = (pk_vec[has_d] * nd_vec).sum(dim=-1)
        # Also discourage pushing distractors artificially below -0.15 so the antipodal hemisphere stays pure for polarity!
        loss_distr = (
            0.9 * F.relu(dq_cos - distr_q_thr).square().mean()
            + 0.4 * F.relu(dk_cos - distr_k_thr).square().mean()
            + 0.25 * F.relu(-0.15 - dq_cos).square().mean()
        )
        d_q_val = float(dq_cos.mean().item())
    else:
        loss_distr = torch.zeros((), device=q_vec.device)
        d_q_val = 0.0

    loss = loss_nce + 1.5 * loss_pos + 2.8 * loss_pol + 1.8 * loss_swap + distr_weight * loss_distr
    pol_split = ((pos_cos > 0.25) & (neg_q_cos < -0.25) & (neg_k_cos < -0.25)).float().mean()
    metrics = {
        "pos_cos": float(pos_cos.mean().item()),
        "neg_q_cos": float(neg_q_cos.mean().item()),
        "neg_k_cos": float(neg_k_cos.mean().item()),
        "pol_split": float(pol_split.item()),
        "sw_sep": sw_sep,
        "sw_k_cos": sw_k_val,
        "distr_q_cos": d_q_val,
        "top1": float((logits_q2k.argmax(dim=-1) == labels).float().mean().item()),
    }
    return loss, metrics


class UniversalEarV7Dataset(Dataset):
    """Combines fixed general + real rows + episode rows (with dynamic distractor sampling & hop swap)
    + on-the-fly random unseen code symbol rows every epoch."""

    def __init__(
        self,
        static_rows: list[dict],
        episode_rows: list[dict],
        num_dynamic_sym: int,
        char_to_id: dict[str, int],
        max_seq_len: int,
        seed: int = 20261229,
    ):
        self.char_to_id = char_to_id
        self.max_seq_len = max_seq_len
        self.num_dynamic_sym = num_dynamic_sym
        self.seed = seed
        self.epoch = 0

        self.static_encoded = [self._encode_static(r) for r in static_rows]
        self.episode_encoded = [self._encode_episode(r) for r in episode_rows]

    def _encode_static(self, r: dict):
        q = encode_text_ids(r["query"], self.char_to_id, self.max_seq_len)
        pk = encode_text_ids(r["pos_key"], self.char_to_id, self.max_seq_len)
        pka = encode_text_ids(r.get("pos_key_alt") or r["pos_key"], self.char_to_id, self.max_seq_len)
        np_ = encode_text_ids(r["neg_polarity"], self.char_to_id, self.max_seq_len)
        ns_raw = (r.get("neg_swap") or "").strip()
        has_sw = len(ns_raw) >= 6
        ns = encode_text_ids(ns_raw if has_sw else r["neg_polarity"], self.char_to_id, self.max_seq_len)
        dummy_d = [1]
        return (q, pk, pka, np_, ns, has_sw, dummy_d, False)

    def _encode_episode(self, r: dict):
        q = encode_text_ids(r["query"], self.char_to_id, self.max_seq_len)
        pk = encode_text_ids(r["pos_key"], self.char_to_id, self.max_seq_len)
        pka = encode_text_ids(r["pos_key_alt"], self.char_to_id, self.max_seq_len)
        np_ = encode_text_ids(r["neg_polarity"], self.char_to_id, self.max_seq_len)
        ns_raw = (r.get("neg_swap") or "").strip()
        has_sw = len(ns_raw) >= 6
        ns = encode_text_ids(ns_raw if has_sw else r["neg_polarity"], self.char_to_id, self.max_seq_len)
        ds = [encode_text_ids(d, self.char_to_id, self.max_seq_len) for d in r.get("distractors", [])]
        return (q, pk, pka, np_, ns, has_sw, ds)

    def __len__(self) -> int:
        return len(self.static_encoded) + len(self.episode_encoded) + self.num_dynamic_sym

    def __getitem__(self, idx: int):
        n_st = len(self.static_encoded)
        if idx < n_st:
            return self.static_encoded[idx]
        idx2 = idx - n_st
        n_ep = len(self.episode_encoded)
        if idx2 < n_ep:
            q, pk, pka, np_, ns, has_sw, ds = self.episode_encoded[idx2]
            rng = random.Random(self.seed + self.epoch * 999_983 + idx2)
            # Flip hop1/hop2 randomly each epoch so both hops align with query without in-batch collision!
            if rng.random() < 0.5:
                pk, pka = pka, pk
            if ds:
                nd = ds[rng.randrange(len(ds))]
                return (q, pk, pka, np_, ns, has_sw, nd, True)
            return (q, pk, pka, np_, ns, has_sw, [1], False)
        rng = random.Random(self.seed + self.epoch * 1_000_003 + idx)
        return self._encode_static(make_symbol_row(rng, TRAIN_SYLLABLES))


@torch.no_grad()
def _enc_texts(model: ClauseHippo256Model, texts: list[str], is_q: bool, char_to_id: dict[str, int], device: torch.device) -> torch.Tensor:
    seqs = [encode_text_ids(t, char_to_id, model.max_seq_len) for t in texts]
    mt = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), mt, dtype=torch.long, device=device)
    msk = torch.zeros(len(seqs), mt, dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        msk[i, : len(s)] = True
    return model.encode_query(ids, msk) if is_q else model.encode_key(ids, msk)


@torch.no_grad()
def observe_blind_metrics(
    model: ClauseHippo256Model,
    char_to_id: dict[str, int],
    device: torch.device,
    blind_3dom_rows: list[dict],
    hard_bench: dict | None,
) -> str:
    """Read-only observation logger (NEVER used for checkpoint selection!)."""
    model.eval()
    parts = []
    if blind_3dom_rows:
        qs = [r["goal"] for r in blind_3dom_rows]
        h1 = [r["hops"][0] for r in blind_3dom_rows]
        h2 = [r["hops"][1] if len(r["hops"]) > 1 else r["hops"][0] for r in blind_3dom_rows]
        d1 = [r["distractors"][0] for r in blind_3dom_rows]
        qv = _enc_texts(model, qs, True, char_to_id, device)
        v1 = _enc_texts(model, h1, False, char_to_id, device)
        v2 = _enc_texts(model, h2, False, char_to_id, device)
        vd = _enc_texts(model, d1, False, char_to_id, device)
        c1 = (qv * v1).sum(dim=-1)
        c2 = (qv * v2).sum(dim=-1)
        cd = (qv * vd).sum(dim=-1)
        pos_gt_d = (torch.minimum(c1, c2) > cd).float().mean().item()
        pos_max_gt_d = (torch.maximum(c1, c2) > cd).float().mean().item()
        parts.append(
            f"OBS_3DOM(min>d={pos_gt_d*100:4.1f}% max>d={pos_max_gt_d*100:4.1f}% h1={c1.mean().item():+.2f} d={cd.mean().item():+.2f})"
        )
    if hard_bench:
        zl = hard_bench.get("zero_lex_recall", [])
        if zl:
            qv = _enc_texts(model, [x["query"] for x in zl], True, char_to_id, device)
            kv = _enc_texts(model, [x["key"] for x in zl], False, char_to_id, device)
            sim = torch.matmul(qv, kv.t())
            top1 = (sim.argmax(dim=-1) == torch.arange(len(zl), device=device)).float().mean().item()
            parts.append(f"OBS_HARD40(top1={top1*100:4.1f}%)")
        pp = hard_bench.get("polarity_pairs", [])
        if pp:
            p1 = _enc_texts(model, [x["pos"] for x in pp], False, char_to_id, device)
            p2 = _enc_texts(model, [x["neg"] for x in pp], False, char_to_id, device)
            pol_cos = (p1 * p2).sum(dim=-1).mean().item()
            parts.append(f"pol={pol_cos:+.2f}")
    return " | ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--real-train", default="")
    ap.add_argument("--real-holdout", default="")
    ap.add_argument("--commonsense-episodes", nargs="*", default=[])
    ap.add_argument("--obs-blind-3dom", default="")
    ap.add_argument("--obs-hard-bench", default="")
    ap.add_argument("--out-dir", default="checkpoints/hippo1_clause_256d_v7")
    ap.add_argument("--out-name", default="hippo1_clause_256d_v7.hce1")
    ap.add_argument("--dynamic-sym-per-ep", type=int, default=18000)
    ap.add_argument("--distr-weight", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    def load_jl(p: str) -> list[dict]:
        return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()] if p and Path(p).is_file() else []

    gen_train = load_jl(args.train_jsonl)
    gen_val = load_jl(args.val_jsonl)
    real_tr = [x for x in (normalize_real_ear_row(r) for r in load_jl(args.real_train)) if x is not None]
    real_ho = [x for x in (normalize_real_ear_row(r) for r in load_jl(args.real_holdout)) if x is not None]

    ep_rows: list[dict] = []
    seen_ep_key = set()
    skipped_blind = 0
    for ep_path in args.commonsense_episodes:
        for r in load_jl(ep_path):
            if str(r.get("domain", "")).strip() in FORBIDDEN_BLIND_DOMAINS:
                skipped_blind += 1
                continue
            norm = normalize_episode_row(r)
            if norm is None:
                continue
            dedup_k = (norm["query"], norm["pos_key"])
            if dedup_k in seen_ep_key:
                continue
            seen_ep_key.add(dedup_k)
            ep_rows.append(norm)

    assert skipped_blind == 0, f"LEAK GUARD TRIGGERED: {skipped_blind} blind-domain rows found in training inputs!"

    blind_3dom_rows = load_jl(args.obs_blind_3dom) if args.obs_blind_3dom else []
    hard_bench = json.loads(Path(args.obs_hard_bench).read_text(encoding="utf-8")) if args.obs_hard_bench and Path(args.obs_hard_bench).is_file() else None

    static_train = gen_train + real_tr
    # Build vocab across static + episodes + gen_val (including distractor text so no <UNK> on common chars)
    vocab_rows = list(static_train) + list(gen_val)
    for e in ep_rows:
        vocab_rows.append({
            "query": e["query"],
            "pos_key": e["pos_key"],
            "pos_key_alt": e["pos_key_alt"],
            "neg_polarity": e["neg_polarity"],
            "neg_swap": e["neg_swap"] + " " + " ".join(e.get("distractors", [])),
        })
    vocab, char_to_id = build_vocab(vocab_rows, max_vocab=8192)
    unseen_bench = build_frozen_unseen_symbol_bench(seed=99999, n=200)

    train_ds = UniversalEarV7Dataset(static_train, ep_rows, args.dynamic_sym_per_ep, char_to_id, max_seq_len=96, seed=args.seed)
    val_ds = UniversalEarV7Dataset(gen_val, [], 0, char_to_id, max_seq_len=96, seed=args.seed + 1)
    real_ho_ds = UniversalEarV7Dataset(real_ho, [], 0, char_to_id, max_seq_len=96, seed=args.seed + 2) if real_ho else None

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn_v7, num_workers=2, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=256, shuffle=False, collate_fn=collate_fn_v7)
    real_ho_dl = DataLoader(real_ho_ds, batch_size=256, shuffle=False, collate_fn=collate_fn_v7) if real_ho_ds else None

    model = ClauseHippo256Model(
        vocab_size=len(vocab), d_model=256, num_layers=3, num_heads=4, ffn_dim=1024, out_dim=128, max_rel_dist=16, max_seq_len=96
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[hce1-v7] device={device} params={n_params/1e6:.2f}M vocab={len(vocab)} "
        f"| gen={len(gen_train)} real={len(real_tr)} cs_ep={len(ep_rows)} (orth_distr_w={args.distr_weight}) + dyn_sym={args.dynamic_sym_per_ep}/ep",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best_score = -1e9
    best_state = None
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        train_ds.epoch = ep
        model.train()
        tr_loss, tr_dcos, steps = 0.0, 0.0, 0
        for batch in train_dl:
            batch = tuple(x.to(device, non_blocking=True) for x in batch)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, m_tr = compute_loss_v7(model, batch, pol_margin=0.72, distr_weight=args.distr_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f"ANOMALY: non-finite loss at epoch {ep} step {steps}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            tr_dcos += m_tr["distr_q_cos"]
            steps += 1
        sched.step()

        if ep == 1 or ep == args.epochs or ep % 4 == 0:
            model.eval()
            v_top1, v_pol, v_sw, v_n = 0.0, 0.0, 0.0, 0
            with torch.no_grad():
                for batch in val_dl:
                    batch = tuple(x.to(device) for x in batch)
                    _, m = compute_loss_v7(model, batch, pol_margin=0.72, distr_weight=args.distr_weight)
                    v_top1 += m["top1"]
                    v_pol += m["pol_split"]
                    v_sw += m["sw_sep"]
                    v_n += 1
            v_top1 /= max(1, v_n)
            v_pol /= max(1, v_n)
            v_sw /= max(1, v_n)

            r_top1, r_pol = 0.0, 0.0
            if real_ho_dl is not None:
                rn = 0
                with torch.no_grad():
                    for batch in real_ho_dl:
                        batch = tuple(x.to(device) for x in batch)
                        _, m = compute_loss_v7(model, batch, pol_margin=0.72, distr_weight=args.distr_weight)
                        r_top1 += m["top1"]
                        r_pol += m["pol_split"]
                        rn += 1
                r_top1 /= max(1, rn)
                r_pol /= max(1, rn)

            u = eval_unseen_symbols(model, unseen_bench, char_to_id, device)
            # Clean selection score (identical to v4/v5/v6 — NEVER touches frozen blind sets!)
            score = u["pair_acc"] + u["pol_acc"] + 0.8 * v_top1 + 0.8 * v_pol + 0.6 * r_top1
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            obs_str = observe_blind_metrics(model, char_to_id, device, blind_3dom_rows, hard_bench)
            print(
                f"  ep {ep:02d}/{args.epochs} | loss={tr_loss/max(1,steps):.4f} dcos={tr_dcos/max(1,steps):+.2f} "
                f"| GenVal top1={v_top1*100:5.1f}% pol={v_pol*100:5.1f}% sw={v_sw*100:5.1f}% "
                f"| RealHo top1={r_top1*100:5.1f}% "
                f"| UNSEEN_SYM200 top1={u['top1_200']*100:5.1f}% pair={u['pair_acc']*100:5.1f}% pol={u['pol_acc']*100:5.1f}% "
                f"(same={u['c_same']:+.2f} diff={u['c_diff']:+.2f} pol={u['c_pol']:+.2f}) "
                f"| {obs_str} | {time.time()-t0:.1f}s",
                flush=True,
            )
            if ep >= 8 and u["pair_acc"] < 0.50:
                raise RuntimeError(f"ANOMALY: UnseenSym pair_acc stalled at {u['pair_acc']*100:.1f}% by epoch {ep}")

    if best_state is not None:
        model.load_state_dict(best_state)
        u = eval_unseen_symbols(model, unseen_bench, char_to_id, device)
        obs_final = observe_blind_metrics(model, char_to_id, device, blind_3dom_rows, hard_bench)
        print(
            f"[hce1-v7] FINAL BEST: zeta_same={u['zeta_same']:+.3f} vs diff={u['zeta_diff']:+.3f} "
            f"| billing_same={u['billing_same']:+.3f} vs diff={u['billing_diff']:+.3f} | drop_pol={u['drop_pol']:+.3f} "
            f"| {obs_final}",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab}, out_dir / "best_hce1_v7.pt")
    probe_texts = [
        ("query", "修改 zeta_flux_guard 的超时重试逻辑"),
        ("key", "zeta_flux_guard 负责控制请求超时与自动重试"),
        ("key", "omega_cache_pool 负责控制请求超时与自动重试"),
        ("query", "为什么 BillingRetryQueue 会丢单"),
        ("key", "BillingRetryQueue 在队列满时直接丢弃旧任务导致丢单"),
        ("query", "允许在生产环境直接调用 drop_old_ledger"),
        ("key", "严禁在生产环境直接调用 drop_old_ledger"),
        ("query", "防止弹窗闪黑框怎么配"),
    ]
    export_hce1_and_parity(model, vocab, char_to_id, out_dir, probe_texts, out_name=args.out_name)


if __name__ == "__main__":
    main()
