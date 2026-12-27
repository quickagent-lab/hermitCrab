#!/usr/bin/env python3
"""
HermitCrab V2 · Hot-Start Spine-Anchored Grounded Realizer Fine-Tuner (`8L×512D`)
===================================================================================
Loads the clean pure-human Stage-A+B FP16 `HCR3` (`pure_writer_human_512d_8l.hcr`,
Stage A loss=3.2570) straight into PyTorch, then fine-tunes ONLY on zero-hallucination
spine-grounded tasks (`[事实成文]`, `[关系成文]`, `[对话成文]`, `[忠实摘要]`).

Exports isolated `checkpoints/exp_spine_grounded_512d_8l/spine_grounded_512d_8l.hcr`
WITHOUT touching `v4.10`, `nli_cross`, `.hcv2`, or prior `exp_pure_writer_*` weights.
"""

import argparse
import gzip
import json
import math
import random
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_hippo_chinese_realizer_v3_a100 import ChineseRealizer512V3, export_hcr3_fp16
from train_hippo_chinese_realizer_v45_a100 import generate_no_repeat
from train_pure_writer_a100 import batch_sft, encode_chars, eval_loss, load_hcb5_char2id


def load_hcr3_to_model(hcr_path: Path, device: torch.device) -> ChineseRealizer512V3:
    with hcr_path.open("rb") as f:
        magic = f.read(4)
        assert magic == b"HCR3", f"Invalid HCR3 magic: {magic!r}"
        (ver, vocab_size, d_model, n_layers, n_heads, ffn_dim, max_len, bos_id, sep_id, eos_id) = struct.unpack(
            "<IIIIIIIIII", f.read(40)
        )
        assert ver == 3, f"Unsupported HCR3 version: {ver}"
        model = ChineseRealizer512V3(
            vocab_size=vocab_size,
            bos_id=bos_id,
            sep_id=sep_id,
            eos_id=eos_id,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            ffn_dim=ffn_dim,
            max_len=max_len,
        )

        def read_into(param: torch.Tensor):
            n = param.numel()
            raw = f.read(n * 2)
            assert len(raw) == n * 2, f"Truncated HCR3 tensor: expected {n*2}, got {len(raw)}"
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(param.shape)
            with torch.no_grad():
                param.copy_(torch.from_numpy(arr))

        read_into(model.tok_emb.weight)
        read_into(model.pos_emb.weight)
        for blk in model.blocks:
            read_into(blk.norm1.weight)
            read_into(blk.self_q.weight)
            read_into(blk.self_k.weight)
            read_into(blk.self_v.weight)
            read_into(blk.self_o.weight)
            read_into(blk.norm2.weight)
            read_into(blk.ffn1.weight)
            read_into(blk.ffn1.bias)
            read_into(blk.ffn2.weight)
            read_into(blk.ffn2.bias)
        read_into(model.final_norm.weight)
        rem = f.read()
        assert len(rem) == 0, f"Unexpected trailing bytes in HCR3: {len(rem)}"
    return model.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcb", type=str, default="checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    ap.add_argument("--init-hcr", type=str, default="checkpoints/exp_pure_writer_human_512d_8l/pure_writer_512d_8l.hcr")
    ap.add_argument("--corpus-dir", type=str, default="checkpoints/spine_grounded_corpus")
    ap.add_argument("--out-dir", type=str, default="checkpoints/exp_spine_grounded_512d_8l")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    t0_all = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")

    char2id = load_hcb5_char2id(Path(args.hcb))
    id2char = {v: k for k, v in char2id.items()}

    model = load_hcr3_to_model(Path(args.init_hcr), device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Hot-started from {args.init_hcr} ({model.n_layers}L×{model.d_model}D, {n_params/1e6:.2f}M) on {device}"
    )

    cdir = Path(args.corpus_dir)
    tr_txt, va_txt = [], []
    with gzip.open(cdir / "spine_sft_train.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            tr_txt.append((r["src"], r["tgt"]))
    with gzip.open(cdir / "spine_sft_valid.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            va_txt.append((r["src"], r["tgt"]))
    print(f"Loaded spine-grounded SFT: train={len(tr_txt)} | valid={len(va_txt)}")

    tr_pairs = [(encode_chars(s, char2id), encode_chars(t, char2id)) for s, t in tr_txt]
    va_pairs = [(encode_chars(s, char2id), encode_chars(t, char2id)) for s, t in va_txt]

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    steps = args.epochs * max(1, math.ceil(len(tr_pairs) / args.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=args.lr * 0.08)

    best_val = float("inf")
    best_state = None
    hist = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        ls, nb = 0.0, 0
        for inp, lab in batch_sft(
            tr_pairs, model.bos_id, model.sep_id, model.eos_id, model.max_len, args.batch_size, device, True, rng
        ):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inp)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), lab.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ls += float(loss.item())
            nb += 1
        tr_l = ls / max(1, nb)
        va_l = eval_loss(model, va_pairs, model.bos_id, model.sep_id, model.eos_id, model.max_len, args.batch_size, device, rng)
        hist.append({"ep": ep, "tr_loss": round(tr_l, 4), "val_loss": round(va_l, 4), "sec": round(time.time() - t0, 1)})
        print(f"  [Spine SFT] ep={ep}/{args.epochs} tr={tr_l:.4f} val={va_l:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if va_l < best_val:
            best_val = va_l
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    out_hcr = out_dir / "spine_grounded_512d_8l.hcr"
    nb_out = export_hcr3_fp16(model, out_hcr)
    print(f"Exported {out_hcr} ({nb_out/1e6:.2f} MB FP16)")

    probes = [
        "[事实成文] 主题:减少浪费与保护环境 | 事实:日常生活产生大量浪费；节约资源能降低环境消耗；从随手关灯和少用一次性用品做起；共同守护清新环境",
        "[事实成文] 主题:防汛抢排 | 事实:连续三天的强降雨导致城东多处低洼道路积水严重；市政部门连夜出动抽水泵车抢排，截至清晨主干道已经基本恢复通行；交警清晨仍在路口疏导早高峰车流，保障市民出行安全",
        "[关系成文] 主题:曹仁南郡决策 | 主干:曹洪说：“彝陵失守，我军守不住南郡，不如弃城撤退。” → 曹仁答：“我宁死不弃南郡。” → 曹仁估量固守待援也无救兵可盼 → 曹仁最终拍板弃城撤退 | 关系:1→2[转折]，2→3[转折]，3→4[因果]",
        "[关系成文] 主干:他明知前方山路险峻且天色已晚 → 依然背着药品坚持赶往村里 | 关系:1→2[转折]",
        "[总结]基于给定的文本，生成一个短文本摘要。\n连续三天的强降雨让城东多处低洼道路积水严重，市政部门连夜出动抽水泵车抢排，截至清晨主干道已经基本恢复通行，交警仍在路口疏导早高峰车流。",
        "[总结]基于给定的文本，生成一个短文本摘要。\n城郊湿地公园改造时保留了原有的芦苇荡和浅滩，为迁徙水鸟留出了栖息空间。三年下来，观测到的候鸟种类从二十多种增加到四十多种，市民也多了一处亲近自然的地方。",
    ]
    samples = []
    for p in probes:
        out = generate_no_repeat(
            model, encode_chars(p, char2id), id2char, device,
            max_new_tokens=220, repetition_penalty=1.12, no_repeat_ngram=5,
        )
        print(f"  PROBE: {p[:58]}...\n    => {out}", flush=True)
        samples.append({"prompt": p, "output": out})

    report = {
        "init_hcr": args.init_hcr,
        "train": len(tr_txt),
        "valid": len(va_txt),
        "best_val_loss": round(best_val, 4),
        "hcr_bytes": nb_out,
        "total_sec": round(time.time() - t0_all, 1),
        "hist": hist,
        "samples": samples,
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done in {report['total_sec']}s -> {out_dir}")


if __name__ == "__main__":
    main()
