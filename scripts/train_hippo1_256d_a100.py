#!/usr/bin/env python3
"""
Hippocampus #1 (`HCE1` 256D x 3L x 4H -> 128D Q/K) Polarity-Split Distillation Trainer & Exporter.

Matches `hermitcrab_rs/src/hippocampus_v2/clause_hippo_256.rs` BIT-FOR-BIT:
  - Input: UTF-8 char sequence (ASCII upper -> lower, max_seq_len=96, id=0 PAD, id=1 UNK)
  - Embedding: char_emb[vocab_size, d_model] + sinusoidal PE
  - Backbone: num_layers Pre-RMSNorm Transformer blocks with:
      * Multi-head relative-position-biased attention (max_rel_dist=16 -> 33 buckets/head)
      * Squared-ReLU FFN: 0.5 * ReLU(x)^2 (ffn_dim = 4 * d_model)
  - Pooling: final RMSNorm -> masked sum -> unit L2 norm (1 / sqrt(sum^2 + 1e-8))
  - Dual heads: unit-norm `proj_q` (128D) for user queries and `proj_k` (128D) for clause keys!
  - Training objective (ZERO hardcoded antonym/synonym tables!):
      1. Symmetric InfoNCE + sparse ReLU^2 margin over `(query, pos_key)` and `(pos_key_alt, pos_key)`
      2. Explicit Antipodal Polarity Repulsion:
           ReLU^2(cos(q, k_neg_pol) + 0.70) + ReLU^2(cos(k_pos, k_neg_pol) + 0.70)
         pushes opposite-polarity clauses (`禁止` vs `允许`, `升高` vs `降低`, etc.) cleanly into
         the negative hemisphere (`cos <= -0.70`) so downstream `ReLU^2` readout stays 0.000!
  - Exports:
      * `<out_dir>/hippo1_clause_256d.hce1` (IEEE-754 FP16 binary, ~12-18 MB for 256D x 3L!)
      * `<out_dir>/ref_parity.json` (FP16-quantized Python reference vectors for Rust parity verification)

Usage (CPU smoke test):
  python scripts/train_hippo1_256d_a100.py --smoke --out-dir target/hippo1_smoke

Usage (201 8xA100 full training, single GPU or DDP via torchrun):
  torchrun --nproc_per_node=8 scripts/train_hippo1_256d_a100.py \
      --train-jsonl data/hippo1_distill/train.jsonl \
      --val-jsonl data/hippo1_distill/val.jsonl \
      --out-dir checkpoints/hippo1_clause_256d \
      --d-model 256 --num-layers 3 --num-heads 4 --out-dim 128 \
      --epochs 25 --batch-size 128 --lr 3e-4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

HCE1_MAGIC = b"HCE1"
HCE1_VERSION = 1
RMS_EPS = 1e-6


def build_sin_pe(max_seq_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(max_seq_len, d_model, dtype=torch.float32)
    pos = torch.arange(0, max_seq_len, dtype=torch.float64).unsqueeze(1)
    idx = torch.arange(0, d_model // 2, dtype=torch.float64).unsqueeze(0)
    div = torch.exp(-(2.0 * idx) * math.log(10000.0) / float(d_model))
    ang = pos * div
    pe[:, 0::2] = torch.sin(ang).to(torch.float32)
    pe[:, 1::2] = torch.cos(ang).to(torch.float32)
    return pe


class RMSNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
        return x * inv * self.weight


class RelEncBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, max_rel_dist: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.max_rel_dist = max_rel_dist
        self.rel_buckets = 2 * max_rel_dist + 1

        self.norm1 = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=True)
        self.wk = nn.Linear(d_model, d_model, bias=True)
        self.wv = nn.Linear(d_model, d_model, bias=True)
        self.wo = nn.Linear(d_model, d_model, bias=True)
        self.rel_bias = nn.Parameter(torch.zeros(num_heads, self.rel_buckets))
        self.drop = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.ffn1 = nn.Linear(d_model, ffn_dim, bias=True)
        self.ffn2 = nn.Linear(ffn_dim, d_model, bias=True)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T, D], pad_mask: [B, T] bool (True = valid token, False = pad)
        B, T, D = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, T, hd]
        k = self.wk(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))  # [B, H, T, T]
        pos = torch.arange(T, device=x.device)
        diff = (pos.unsqueeze(0) - pos.unsqueeze(1)).clamp(-self.max_rel_dist, self.max_rel_dist)
        b_idx = diff + self.max_rel_dist  # [T, T]
        rb = self.rel_bias[:, b_idx]  # [H, T, T]
        scores = scores + rb.unsqueeze(0)

        if pad_mask is not None:
            # Mask padded keys
            key_invalid = ~pad_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            scores = scores.masked_fill(key_invalid, -1e9)

        attn = self.drop(torch.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.wo(ctx))

        h2 = self.norm2(x)
        ff = 0.5 * F.relu(self.ffn1(h2)).square()
        x = x + self.drop(self.ffn2(self.drop(ff)))
        return x


class ClauseHippo256Model(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        ffn_dim: int = 1024,
        out_dim: int = 128,
        max_rel_dist: int = 16,
        max_seq_len: int = 96,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.out_dim = out_dim
        self.max_rel_dist = max_rel_dist
        self.max_seq_len = max_seq_len

        self.char_emb = nn.Embedding(vocab_size, d_model)
        self.register_buffer("sin_pe", build_sin_pe(max_seq_len, d_model), persistent=False)
        self.layers = nn.ModuleList([
            RelEncBlock(d_model, num_heads, ffn_dim, max_rel_dist, dropout=dropout) for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.proj_q = nn.Linear(d_model, out_dim, bias=True)
        self.proj_k = nn.Linear(d_model, out_dim, bias=True)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def encode_backbone(self, ids: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        x = self.char_emb(ids) + self.sin_pe[:T].unsqueeze(0)
        for layer in self.layers:
            x = layer(x, pad_mask=pad_mask)
        x = self.final_norm(x)
        # Sum valid tokens & unit-normalize (matches Rust `encode_backbone` verbatim!)
        mask_f = pad_mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * mask_f).sum(dim=1)
        inv = torch.rsqrt(pooled.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
        return pooled * inv

    @staticmethod
    def _project_unit(lin: nn.Linear, pooled: torch.Tensor) -> torch.Tensor:
        out = lin(pooled)
        inv = torch.rsqrt(out.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
        return out * inv

    def encode_query(self, ids: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        return self._project_unit(self.proj_q, self.encode_backbone(ids, pad_mask))

    def encode_key(self, ids: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        return self._project_unit(self.proj_k, self.encode_backbone(ids, pad_mask))


def encode_text_ids(text: str, char_to_id: dict[str, int], max_seq_len: int) -> list[int]:
    ids: list[int] = []
    for ch in text.strip()[:max_seq_len]:
        c = ch.lower() if ("A" <= ch <= "Z") else ch
        ids.append(char_to_id.get(c, 1))
    if not ids:
        ids.append(1)
    return ids


def build_vocab(rows: list[dict], max_vocab: int = 8192) -> tuple[list[str], dict[str, int]]:
    cnt: Counter[str] = Counter()
    # Always seed printable ASCII lowercase + digits + common code punctuation
    for code in range(32, 127):
        ch = chr(code)
        if not ("A" <= ch <= "Z"):
            cnt[ch] += 1000
    for r in rows:
        for k in ("query", "pos_key", "pos_key_alt", "neg_polarity", "neg_swap"):
            for ch in str(r.get(k, "")):
                c = ch.lower() if ("A" <= ch <= "Z") else ch
                cnt[c] += 1
    vocab = ["<PAD>", "<UNK>"]
    for ch, _ in cnt.most_common(max_vocab - 2):
        if ch not in ("<PAD>", "<UNK>"):
            vocab.append(ch)
    char_to_id = {ch: i for i, ch in enumerate(vocab) if i >= 2}
    return vocab, char_to_id


class DistillDataset(Dataset):
    def __init__(self, rows: list[dict], char_to_id: dict[str, int], max_seq_len: int):
        self.samples = []
        for r in rows:
            q = encode_text_ids(r["query"], char_to_id, max_seq_len)
            pk = encode_text_ids(r["pos_key"], char_to_id, max_seq_len)
            pka = encode_text_ids(r.get("pos_key_alt") or r["pos_key"], char_to_id, max_seq_len)
            np_ = encode_text_ids(r["neg_polarity"], char_to_id, max_seq_len)
            ns_raw = (r.get("neg_swap") or "").strip()
            has_swap = len(ns_raw) >= 6
            ns = encode_text_ids(ns_raw if has_swap else r["neg_polarity"], char_to_id, max_seq_len)
            self.samples.append((q, pk, pka, np_, ns, has_swap))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def pad_batch(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    max_t = max(len(s) for s in seqs)
    B = len(seqs)
    ids = torch.zeros(B, max_t, dtype=torch.long)
    mask = torch.zeros(B, max_t, dtype=torch.bool)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = True
    return ids, mask


def collate_fn(batch):
    qs, pks, pkas, nps, nss, has_sw = zip(*batch)
    return (
        *pad_batch(list(qs)),
        *pad_batch(list(pks)),
        *pad_batch(list(pkas)),
        *pad_batch(list(nps)),
        *pad_batch(list(nss)),
        torch.tensor(has_sw, dtype=torch.bool),
    )


def compute_loss(model: ClauseHippo256Model, batch, pol_margin: float = 0.72):
    q_ids, q_m, pk_ids, pk_m, pka_ids, pka_m, np_ids, np_m, ns_ids, ns_m, has_sw = batch
    q_vec = model.encode_query(q_ids, q_m)           # [B, out_dim]
    pk_vec = model.encode_key(pk_ids, pk_m)          # [B, out_dim]
    pka_q_vec = model.encode_query(pka_ids, pka_m)   # [B, out_dim]
    pka_k_vec = model.encode_key(pka_ids, pka_m)     # [B, out_dim]
    np_vec = model.encode_key(np_ids, np_m)          # [B, out_dim]
    ns_vec = model.encode_key(ns_ids, ns_m)          # [B, out_dim]

    scale = model.logit_scale.exp().clamp(2.0, 30.0)
    B = q_vec.size(0)
    labels = torch.arange(B, device=q_vec.device)

    # 1. Symmetric InfoNCE over in-batch keys + hard polarity + hard swap negatives appended!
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

    # 2. Sparse ReLU^2 positive margin (pull query <-> pos_key & key_alt <-> pos_key >= 0.85)
    pos_cos = (q_vec * pk_vec).sum(dim=-1)
    alt_q_cos = (pka_q_vec * pk_vec).sum(dim=-1)
    alt_k_cos = (pka_k_vec * pk_vec).sum(dim=-1)
    loss_pos = (
        F.relu(0.85 - pos_cos).square().mean()
        + 0.4 * F.relu(0.85 - alt_q_cos).square().mean()
        + 0.4 * F.relu(0.85 - alt_k_cos).square().mean()
    )

    # 3. Strong Antipodal Polarity Repulsion (push BOTH query-vs-neg AND pos_key-vs-neg <= -0.72!)
    neg_q_cos = (q_vec * np_vec).sum(dim=-1)
    neg_k_cos = (pk_vec * np_vec).sum(dim=-1)
    neg_altk_cos = (pka_k_vec * np_vec).sum(dim=-1)
    loss_pol = (
        1.2 * F.relu(neg_q_cos + pol_margin).square().mean()
        + 1.8 * F.relu(neg_k_cos + pol_margin).square().mean()
        + 1.0 * F.relu(neg_altk_cos + pol_margin).square().mean()
    )

    # 4. Subject-Object / Causal-Direction Swap Separation (pushes swapped phrasing cleanly below 0.10!)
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

    loss = loss_nce + 1.5 * loss_pos + 2.8 * loss_pol + 1.8 * loss_swap
    pol_split = ((pos_cos > 0.25) & (neg_q_cos < -0.25) & (neg_k_cos < -0.25)).float().mean()
    metrics = {
        "pos_cos": float(pos_cos.mean().item()),
        "neg_q_cos": float(neg_q_cos.mean().item()),
        "neg_k_cos": float(neg_k_cos.mean().item()),
        "pol_split": float(pol_split.item()),
        "sw_sep": sw_sep,
        "sw_k_cos": sw_k_val,
        "top1": float((logits_q2k.argmax(dim=-1) == labels).float().mean().item()),
    }
    return loss, metrics


def write_u32(f, v: int) -> None:
    f.write(struct.pack("<I", int(v)))


def write_f16_tensor(f, t: torch.Tensor) -> None:
    t16 = t.detach().cpu().to(torch.float16).contiguous()
    # Pure PyTorch byte extraction (little-endian IEEE-754 float16, zero NumPy dependency!)
    raw = bytes(t16.untyped_storage())[: t16.numel() * 2]
    f.write(raw)


def write_linear_hce1(f, lin: nn.Linear) -> None:
    out_d, in_d = lin.weight.shape
    has_b = 1 if lin.bias is not None else 0
    write_u32(f, out_d)
    write_u32(f, in_d)
    write_u32(f, has_b)
    write_f16_tensor(f, lin.weight)
    if lin.bias is not None:
        write_f16_tensor(f, lin.bias)


def quantize_model_fp16_in_place(model: ClauseHippo256Model) -> None:
    """Round-trip every exported weight through IEEE-754 float16 -> float32 so Python parity
    reference matches Rust `load_hce1` bit-for-bit!"""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name == "logit_scale":
                continue
            p.copy_(p.detach().to(torch.float16).to(torch.float32))


def export_hce1_and_parity(
    model: ClauseHippo256Model,
    vocab: list[str],
    char_to_id: dict[str, int],
    out_dir: Path,
    probe_texts: list[tuple[str, str]],
    out_name: str = "hippo1_clause_256d.hce1",
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    hce1_path = out_dir / out_name
    parity_path = out_dir / "ref_parity.json"

    model.eval()
    with hce1_path.open("wb") as f:
        f.write(HCE1_MAGIC)
        write_u32(f, HCE1_VERSION)
        write_u32(f, model.d_model)
        write_u32(f, model.num_layers)
        write_u32(f, model.num_heads)
        write_u32(f, model.ffn_dim)
        write_u32(f, model.out_dim)
        write_u32(f, model.max_rel_dist)
        write_u32(f, model.max_seq_len)
        write_u32(f, len(vocab))
        for tok in vocab:
            b = tok.encode("utf-8")
            write_u32(f, len(b))
            f.write(b)
        write_f16_tensor(f, model.char_emb.weight)
        for layer in model.layers:
            write_f16_tensor(f, layer.norm1.weight)
            write_linear_hce1(f, layer.wq)
            write_linear_hce1(f, layer.wk)
            write_linear_hce1(f, layer.wv)
            write_linear_hce1(f, layer.wo)
            write_f16_tensor(f, layer.rel_bias)
            write_f16_tensor(f, layer.norm2.weight)
            write_linear_hce1(f, layer.ffn1)
            write_linear_hce1(f, layer.ffn2)
        write_f16_tensor(f, model.final_norm.weight)
        write_linear_hce1(f, model.proj_q)
        write_linear_hce1(f, model.proj_k)

    # Round-trip weights to FP16->FP32 in memory for exact Rust parity reference
    cpu_model = model.to("cpu")
    quantize_model_fp16_in_place(cpu_model)
    cases = []
    with torch.no_grad():
        for kind, text in probe_texts:
            ids_list = encode_text_ids(text, char_to_id, cpu_model.max_seq_len)
            ids_t = torch.tensor([ids_list], dtype=torch.long)
            mask_t = torch.ones_like(ids_t, dtype=torch.bool)
            vec = cpu_model.encode_key(ids_t, mask_t) if kind == "key" else cpu_model.encode_query(ids_t, mask_t)
            cases.append({
                "kind": kind,
                "text": text,
                "vec": [float(v) for v in vec[0].tolist()],
            })
    parity_path.write_text(json.dumps({"cases": cases}, ensure_ascii=False, indent=2), encoding="utf-8")
    size_mb = hce1_path.stat().st_size / (1024 * 1024)
    print(f"[export] wrote {hce1_path} ({size_mb:.2f} MB) + {parity_path} ({len(cases)} parity cases)")
    return hce1_path, parity_path


def make_smoke_rows() -> list[dict]:
    return [
        {"query": "没有独显的电脑怎么降级显示雨滴特效", "pos_key": "WindowsGpuGuard 无独立GPU时自动降级关闭天气粒子动画", "pos_key_alt": "无GPU环境禁用高开销天气动效改用静态降级", "neg_polarity": "WindowsGpuGuard 无独立GPU时强制开启高帧率天气粒子动画"},
        {"query": "怎么拦住越过工作区目录读取本地图片", "pos_key": "MarkdownImagePathGuard 禁止读取工作区之外的本地图片路径", "pos_key_alt": "拦截项目目录外本地图片访问确保路径安全", "neg_polarity": "MarkdownImagePathGuard 允许读取工作区之外的任意本地图片路径"},
        {"query": "子进程启动怎么防止屏幕闪黑框", "pos_key": "Windows子进程必须启用CREATE_NO_WINDOW隐藏标志防止闪黑框", "pos_key_alt": "设置0x08000000隐藏控制台窗口标志消除黑框闪烁", "neg_polarity": "Windows子进程禁用CREATE_NO_WINDOW隐藏标志导致闪黑框"},
        {"query": "手写SQL改库是不是只能最后兜底", "pos_key": "DatabaseCapabilityPrinciple 禁止默认手写SQL修改数据库仅作最后兜底", "pos_key_alt": "数据库变更优先走结构化工具手写SQL仅兜底", "neg_polarity": "DatabaseCapabilityPrinciple 允许直接手写SQL修改数据库无需审批"},
        {"query": "禁止覆盖旧表以保障数据安全", "pos_key": "旧表数据禁止直接覆盖必须先备份确保数据安全", "pos_key_alt": "历史数据表严禁原地覆盖写入", "neg_polarity": "旧表数据允许直接覆盖写入会导致数据丢失"},
        {"query": "冰块加热之后会变成什么状态", "pos_key": "冰块受热温度升高发生融化变成液态流水", "pos_key_alt": "固态冰吸收热量融化转化为水", "neg_polarity": "冰块降温冷冻保持凝固不会融化成流水"},
        {"query": "高压锅为什么煮东西更快", "pos_key": "高压锅密封导致气压升高从而水的沸点升高", "pos_key_alt": "增大锅内压强提高沸腾温度加快熟化", "neg_polarity": "高压锅漏气导致气压降低从而水的沸点降低"},
        {"query": "远程插件调用必须校验访问令牌吗", "pos_key": "远程插件接口必须校验访问令牌拒绝未授权请求", "pos_key_alt": "强制验证插件API token保障调用鉴权", "neg_polarity": "远程插件接口跳过访问令牌校验允许匿名执行"},
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", default="data/hippo1_distill/train.jsonl")
    ap.add_argument("--val-jsonl", default="data/hippo1_distill/val.jsonl")
    ap.add_argument("--out-dir", default="checkpoints/hippo1_clause_256d")
    ap.add_argument("--out-name", default="hippo1_clause_256d.hce1")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--ffn-mult", type=int, default=4)
    ap.add_argument("--out-dim", type=int, default=128)
    ap.add_argument("--max-rel-dist", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=96)
    ap.add_argument("--max-vocab", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--smoke", action="store_true", help="Fast CPU smoke test + Rust parity export")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = local_rank >= 0 and world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        rank = dist.get_rank()
    else:
        device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
        rank = 0

    torch.manual_seed(args.seed + rank)

    if args.smoke:
        args.d_model = 64
        args.num_layers = 2
        args.num_heads = 4
        args.out_dim = 128
        args.epochs = 12
        args.batch_size = 8
        train_rows = make_smoke_rows() * 4
        val_rows = make_smoke_rows()
    else:
        train_rows = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
        val_rows = [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]

    vocab, char_to_id = build_vocab(train_rows + val_rows, max_vocab=args.max_vocab)
    train_ds = DistillDataset(train_rows, char_to_id, args.max_seq_len)
    val_ds = DistillDataset(val_rows, char_to_id, args.max_seq_len)

    sampler = DistributedSampler(train_ds, shuffle=True) if is_ddp else None
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=collate_fn,
        drop_last=False,
    )
    val_dl = DataLoader(val_ds, batch_size=min(args.batch_size, len(val_ds)), shuffle=False, collate_fn=collate_fn)

    model = ClauseHippo256Model(
        vocab_size=len(vocab),
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ffn_dim=args.d_model * args.ffn_mult,
        out_dim=args.out_dim,
        max_rel_dist=args.max_rel_dist,
        max_seq_len=args.max_seq_len,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(
            f"[hippo1-train] device={device} ddp={is_ddp} params={n_params/1e6:.2f}M "
            f"d={args.d_model} L={args.num_layers} H={args.num_heads} out={args.out_dim} "
            f"vocab={len(vocab)} train={len(train_ds)} val={len(val_ds)}"
        )

    train_mod = DDP(model, device_ids=[local_rank]) if is_ddp else model
    opt = torch.optim.AdamW(train_mod.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best_score = -1e9
    best_state = None

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
        train_mod.train()
        tr_loss = 0.0
        tr_steps = 0
        for batch in train_dl:
            batch = tuple(t.to(device) for t in batch)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, _ = compute_loss(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_mod.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            tr_steps += 1
        sched.step()

        if rank == 0:
            model.eval()
            val_m = {"pos_cos": 0.0, "neg_q_cos": 0.0, "neg_k_cos": 0.0, "pol_split": 0.0, "sw_sep": 0.0, "sw_k_cos": 0.0, "top1": 0.0}
            v_steps = 0
            with torch.no_grad():
                for batch in val_dl:
                    batch = tuple(t.to(device) for t in batch)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        _, m = compute_loss(model, batch)
                    for k in val_m:
                        val_m[k] += m[k]
                    v_steps += 1
            for k in val_m:
                val_m[k] /= max(1, v_steps)
            score = (
                val_m["top1"]
                + 0.30 * val_m["pol_split"]
                + 0.20 * val_m["sw_sep"]
                + 0.25 * (val_m["pos_cos"] - 0.5 * (val_m["neg_q_cos"] + val_m["neg_k_cos"]))
            )
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep == 1 or ep == args.epochs or ep % max(1, args.epochs // 8) == 0:
                print(
                    f"  ep {ep:02d}/{args.epochs} | loss={tr_loss/max(1,tr_steps):.4f} "
                    f"| val top1={val_m['top1']*100:5.1f}% pol={val_m['pol_split']*100:5.1f}% sw={val_m['sw_sep']*100:5.1f}% "
                    f"pos={val_m['pos_cos']:+.3f} neg_q={val_m['neg_q_cos']:+.3f} neg_k={val_m['neg_k_cos']:+.3f} sw_k={val_m['sw_k_cos']:+.3f} | {time.time()-t0:.1f}s",
                    flush=True,
                )

    if rank == 0:
        if best_state is not None:
            model.load_state_dict(best_state)
            print(f"[hippo1-train] restored best validation checkpoint (score={best_score:.4f})", flush=True)
        probes = [
            ("query", val_rows[0]["query"]),
            ("key", val_rows[0]["pos_key"]),
            ("key", val_rows[0]["neg_polarity"]),
            ("query", val_rows[min(1, len(val_rows) - 1)]["query"]),
            ("key", val_rows[min(1, len(val_rows) - 1)]["pos_key"]),
            ("key", val_rows[min(1, len(val_rows) - 1)]["neg_polarity"]),
        ]
        export_hce1_and_parity(model, vocab, char_to_id, Path(args.out_dir), probes, out_name=args.out_name)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
