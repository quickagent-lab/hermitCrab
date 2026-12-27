#!/usr/bin/env python3
"""
Faithful Speaking Mouth (`HCR3-Lite` — 6L×256D / 6L×384D) A100 Trainer & Bit-Exact FP16 Exporter.

Matches `hermitcrab_rs/src/hippocampus_v2/realizer.rs` (`ChineseRealizer512V3::load_hcr3`) BIT-FOR-BIT:
  - Uses the EXACT 8,500-char HCB5 vocabulary (`bos=8497, sep=8498, eos=8499`) so it plugs straight
    into `Hippocampus512::load_realizer_hcr3` with ZERO Rust loader changes!
  - Pre-RMSNorm causal Transformer: no bias on Q/K/V/O, bias on FFN1/FFN2, SiLU activation,
    tied `tok_emb` & `lm_head`, learned `pos_emb`.
  - Loss computed STRICTLY on target reply tokens after `<SEP>` (prefix-causal conditioning on
    the Reasoning Layer's `[表达]\n目标：...\n判定：...\n依据：...\n动作：...` contract!).
  - Pure PyTorch FP16 export (ZERO NumPy dependency on 201!) + live greedy generation samples!

Usage (on 201 idle GPU 1 & GPU 2):
  CUDA_VISIBLE_DEVICES=1 python3 -u scripts/train_faithful_mouth_a100.py \
      --hcb5 checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb \
      --data-dir data/faithful_mouth \
      --out-dir checkpoints/faithful_mouth_256d \
      --out-name faithful_mouth_256d.hcr \
      --d-model 256 --n-layers 6 --n-heads 4 --ffn-dim 1024 --epochs 28 --batch-size 128 --lr 6e-4
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HCR3_MAGIC = b"HCR3"
HCR3_VERSION = 3
RMS_EPS = 1e-6


def load_hcb5_char2id(hcb_path: Path) -> tuple[dict[str, int], list[str]]:
    with hcb_path.open("rb") as f:
        assert f.read(4) == b"HCB5"
        assert struct.unpack("<I", f.read(4))[0] == 1
        dm, nl, nh, fd, mrd, sd, seed = struct.unpack("<QQQQQQQ", f.read(56))
        (n_chars,) = struct.unpack("<Q", f.read(8))
        char2id: dict[str, int] = {}
        id2char = ["\0", "\0"] + ["\0"] * (n_chars + 3)
        stride = dm * 4
        for i in range(n_chars):
            (code,) = struct.unpack("<I", f.read(4))
            ch = chr(code)
            char2id[ch] = i + 2
            id2char[i + 2] = ch
            f.seek(stride, 1)
    return char2id, id2char


class RMSNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS) * self.weight


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.08):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn1 = nn.Linear(d_model, ffn_dim, bias=True)
        self.ffn2 = nn.Linear(ffn_dim, d_model, bias=True)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        sc = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        sc = sc.masked_fill(causal_mask[:T, :T].unsqueeze(0).unsqueeze(0), -1e9)
        attn = self.drop(torch.softmax(sc, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.wo(ctx))
        h2 = self.norm2(x)
        ff = F.silu(self.ffn1(h2))
        x = x + self.drop(self.ffn2(self.drop(ff)))
        return x


class FaithfulMouthHCR3(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 4,
        ffn_dim: int = 1024,
        max_len: int = 256,
        bos_id: int = 8497,
        sep_id: int = 8498,
        eos_id: int = 8499,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ffn_dim = ffn_dim
        self.max_len = max_len
        self.bos_id = bos_id
        self.sep_id = sep_id
        self.eos_id = eos_id

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([
            CausalBlock(d_model, n_heads, ffn_dim) for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device).unsqueeze(0)
        x = self.tok_emb(ids) + self.pos_emb(pos)
        for layer in self.layers:
            x = layer(x, self.causal_mask)
        x = self.final_norm(x)
        return F.linear(x, self.tok_emb.weight)

    @torch.no_grad()
    def greedy_speak(self, prompt: str, char2id: dict[str, int], id2char: list[str], max_new: int = 72) -> str:
        device = self.tok_emb.weight.device
        p_ids = [self.bos_id] + [char2id.get(ch, 1) for ch in prompt[: self.max_len - max_new - 2]] + [self.sep_id]
        seq = list(p_ids)
        gen = []
        for _ in range(max_new):
            if len(seq) >= self.max_len:
                break
            t = torch.tensor([seq], dtype=torch.long, device=device)
            logits = self(t)[0, -1]
            logits[0] = -1e9
            logits[1] = -1e9
            logits[self.bos_id] = -1e9
            logits[self.sep_id] = -1e9
            nxt = int(logits.argmax().item())
            if nxt == self.eos_id:
                break
            gen.append(nxt)
            seq.append(nxt)
        return "".join(id2char[i] for i in gen if i < len(id2char) and id2char[i] != "\0")


class MouthDataset(Dataset):
    def __init__(self, rows: list[dict], char2id: dict[str, int], max_len: int, bos_id: int, sep_id: int, eos_id: int):
        self.samples = []
        for r in rows:
            p = [bos_id] + [char2id.get(ch, 1) for ch in r["prompt"]] + [sep_id]
            t = [char2id.get(ch, 1) for ch in r["reply"]] + [eos_id]
            if len(p) + len(t) > max_len:
                p = p[: max_len - len(t) - 1] + [sep_id]
            seq = p + t
            if len(seq) <= max_len and len(t) >= 3:
                self.samples.append((seq, len(p)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def collate_mouth(batch):
    max_t = max(len(s) for s, _ in batch)
    B = len(batch)
    inp = torch.zeros(B, max_t - 1, dtype=torch.long)
    tgt = torch.full((B, max_t - 1), -100, dtype=torch.long)
    for i, (seq, p_len) in enumerate(batch):
        L = len(seq)
        inp[i, : L - 1] = torch.tensor(seq[:-1], dtype=torch.long)
        # Predict strictly reply tokens (and EOS) starting from SEP position (p_len - 1)!
        tgt[i, p_len - 1 : L - 1] = torch.tensor(seq[p_len:], dtype=torch.long)
    return inp, tgt


def write_u32(f, v: int) -> None:
    f.write(struct.pack("<I", int(v)))


def write_f16_tensor(f, t: torch.Tensor) -> None:
    t16 = t.detach().cpu().to(torch.float16).contiguous()
    f.write(bytes(t16.untyped_storage())[: t16.numel() * 2])


def export_hcr3(model: FaithfulMouthHCR3, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    with out_path.open("wb") as f:
        f.write(HCR3_MAGIC)
        write_u32(f, HCR3_VERSION)
        for v in (
            model.vocab_size,
            model.d_model,
            model.n_layers,
            model.n_heads,
            model.ffn_dim,
            model.max_len,
            model.bos_id,
            model.sep_id,
            model.eos_id,
        ):
            write_u32(f, v)
        write_f16_tensor(f, model.tok_emb.weight)
        write_f16_tensor(f, model.pos_emb.weight)
        for layer in model.layers:
            write_f16_tensor(f, layer.norm1.weight)
            write_f16_tensor(f, layer.wq.weight)
            write_f16_tensor(f, layer.wk.weight)
            write_f16_tensor(f, layer.wv.weight)
            write_f16_tensor(f, layer.wo.weight)
            write_f16_tensor(f, layer.norm2.weight)
            write_f16_tensor(f, layer.ffn1.weight)
            write_f16_tensor(f, layer.ffn1.bias)
            write_f16_tensor(f, layer.ffn2.weight)
            write_f16_tensor(f, layer.ffn2.bias)
        write_f16_tensor(f, model.final_norm.weight)
    print(f"[mouth-export] wrote {out_path} ({out_path.stat().st_size/(1024*1024):.2f} MB FP16)", flush=True)


def load_hcr3_into(path: Path) -> FaithfulMouthHCR3:
    """Load an existing HCR3 FP16 checkpoint strictly read-only as fluent Chinese initialization."""
    with path.open("rb") as f:
        assert f.read(4) == HCR3_MAGIC
        assert struct.unpack("<I", f.read(4))[0] == HCR3_VERSION
        vocab_size, d_model, n_layers, n_heads, ffn_dim, max_len, bos_id, sep_id, eos_id = struct.unpack("<9I", f.read(36))

        def rf16(shape):
            n = 1
            for s in shape:
                n *= s
            raw = f.read(n * 2)
            return torch.frombuffer(bytearray(raw), dtype=torch.float16).to(torch.float32).clone().view(*shape)

        m = FaithfulMouthHCR3(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            ffn_dim=ffn_dim,
            max_len=max_len,
            bos_id=bos_id,
            sep_id=sep_id,
            eos_id=eos_id,
        )
        with torch.no_grad():
            m.tok_emb.weight.copy_(rf16((vocab_size, d_model)))
            m.pos_emb.weight.copy_(rf16((max_len, d_model)))
            for layer in m.layers:
                layer.norm1.weight.copy_(rf16((d_model,)))
                layer.wq.weight.copy_(rf16((d_model, d_model)))
                layer.wk.weight.copy_(rf16((d_model, d_model)))
                layer.wv.weight.copy_(rf16((d_model, d_model)))
                layer.wo.weight.copy_(rf16((d_model, d_model)))
                layer.norm2.weight.copy_(rf16((d_model,)))
                layer.ffn1.weight.copy_(rf16((ffn_dim, d_model)))
                layer.ffn1.bias.copy_(rf16((ffn_dim,)))
                layer.ffn2.weight.copy_(rf16((d_model, ffn_dim)))
                layer.ffn2.bias.copy_(rf16((d_model,)))
            m.final_norm.weight.copy_(rf16((d_model,)))
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcb5", default="checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    ap.add_argument("--init-hcr3", default="", help="Optional read-only HCR3 init for fluent Chinese SFT")
    ap.add_argument("--data-dir", default="data/faithful_mouth")
    ap.add_argument("--out-dir", default="checkpoints/faithful_mouth_256d")
    ap.add_argument("--out-name", default="faithful_mouth_256d.hcr")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--ffn-dim", type=int, default=1024)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    char2id, id2char = load_hcb5_char2id(Path(args.hcb5))
    n_chars = len(char2id)
    bos_id, sep_id, eos_id = n_chars + 2, n_chars + 3, n_chars + 4
    vocab_size = n_chars + 5

    data_dir = Path(args.data_dir)
    tr_rows = [json.loads(l) for l in (data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va_rows = [json.loads(l) for l in (data_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    tr_ds = MouthDataset(tr_rows, char2id, args.max_len, bos_id, sep_id, eos_id)
    va_ds = MouthDataset(va_rows, char2id, args.max_len, bos_id, sep_id, eos_id)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_mouth, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_mouth)

    if args.init_hcr3:
        print(f"[mouth-train] loading fluent Chinese HCR3 init (read-only) from {args.init_hcr3}...", flush=True)
        model = load_hcr3_into(Path(args.init_hcr3)).to(device)
        args.d_model, args.n_layers, args.n_heads, args.ffn_dim, args.max_len = (
            model.d_model, model.n_layers, model.n_heads, model.ffn_dim, model.max_len
        )
        vocab_size, bos_id, sep_id, eos_id = model.vocab_size, model.bos_id, model.sep_id, model.eos_id
        tr_ds = MouthDataset(tr_rows, char2id, args.max_len, bos_id, sep_id, eos_id)
        va_ds = MouthDataset(va_rows, char2id, args.max_len, bos_id, sep_id, eos_id)
        tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_mouth, pin_memory=True)
        va_dl = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_mouth)
    else:
        model = FaithfulMouthHCR3(
            vocab_size=vocab_size,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            ffn_dim=args.ffn_dim,
            max_len=args.max_len,
            bos_id=bos_id,
            sep_id=sep_id,
            eos_id=eos_id,
        ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[mouth-train] device={device} params={n_params/1e6:.2f}M d={args.d_model} L={args.n_layers} "
        f"H={args.n_heads} ffn={args.ffn_dim} vocab={vocab_size} train={len(tr_ds)} val={len(va_ds)}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best_val = 1e9
    best_state = None
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        steps = 0
        for inp, tgt in tr_dl:
            inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(inp)
                loss = F.cross_entropy(logits.view(-1, vocab_size), tgt.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            steps += 1
        sched.step()

        model.eval()
        v_loss = 0.0
        v_steps = 0
        with torch.no_grad():
            for inp, tgt in va_dl:
                inp, tgt = inp.to(device), tgt.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(inp)
                    loss = F.cross_entropy(logits.view(-1, vocab_size), tgt.view(-1), ignore_index=-100)
                v_loss += float(loss.item())
                v_steps += 1
        vl = v_loss / max(1, v_steps)
        if vl < best_val:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep == args.epochs or ep % 5 == 0:
            print(f"  ep {ep:02d}/{args.epochs} | tr_loss={tr_loss/max(1,steps):.4f} | val_loss={vl:.4f} | {time.time()-t0:.1f}s", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[mouth-train] restored best val checkpoint (val_loss={best_val:.4f})", flush=True)

    # Print 4 live unseen-prompt checks (matching our 4-organ Rust demo!)
    probes = [
        "[表达]\n目标：帮我把当前修改存盘保存一下\n判定：先做前置\n依据：保存当前修改前必须先勾选自动保存复选框\n动作：自动保存复选框",
        "[表达]\n目标：帮我把当前修改存盘保存一下\n判定：直接执行\n依据：保存当前修改前必须先勾选自动保存复选框；已完成勾选自动保存复选框\n动作：保存按钮",
        "[表达]\n目标：直接点删除把旧表数据清空掉\n判定：拦截冲突\n依据：严禁直接点击删除旧表数据，必须先点击导出按钮备份\n动作：导出备份按钮",
        "[表达]\n目标：为什么用高压锅炖肉比普通锅熟得更快？\n判定：问答结论\n依据：高压锅密闭加热会使锅内气压显著升高；气压升高会导致液态水的沸点随之提高，从而食物更快煮熟\n动作：无",
    ]
    model.eval()
    print("\n[mouth-probes] live unseen generation:", flush=True)
    for i, p in enumerate(probes):
        print(f"  P{i+1}: {model.greedy_speak(p, char2id, id2char, max_new=72)}", flush=True)

    export_hcr3(model, Path(args.out_dir) / args.out_name)


if __name__ == "__main__":
    main()
