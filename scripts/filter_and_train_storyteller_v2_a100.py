#!/usr/bin/env python3
"""
Step 3 of Route B: Hard-filter `Qwen3-32B` storyteller retellings with HermitCrab's own
`nli_cross_512d_best.pt` semantic eye, then hot-start fine-tune `8L×512D` (`storyteller_v2`).
"""
import gzip
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_hippo_chinese_realizer_v3_a100 import export_hcr3_fp16
from train_hippo_chinese_realizer_v45_a100 import generate_no_repeat
from train_nli_cross_512d_a100 import NliCrossEncoder512, encode_pair
from train_pure_writer_a100 import batch_sft, encode_chars, eval_loss, load_hcb5_char2id
from train_spine_grounded_512d_a100 import load_hcr3_to_model

SENT_RE = re.compile(r"(?<=[。！？；])")


@torch.no_grad()
def score_nli_batch(model, char2id, pairs: List[Tuple[str, str]], device, bs: int = 256):
    out = []
    for i in range(0, len(pairs), bs):
        chunk = pairs[i : i + bs]
        enc = [encode_pair(p, h, char2id, 96, 64) for p, h in chunk]
        ml = max(len(x[0]) for x in enc)
        B = len(enc)
        ids = torch.zeros((B, ml), dtype=torch.long, device=device)
        seg = torch.zeros((B, ml), dtype=torch.long, device=device)
        msk = torch.zeros((B, ml), dtype=torch.bool, device=device)
        for j, (si, sg, _) in enumerate(enc):
            L = len(si)
            ids[j, :L] = torch.tensor(si, dtype=torch.long, device=device)
            seg[j, :L] = torch.tensor(sg, dtype=torch.long, device=device)
            msk[j, :L] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(ids, seg, msk)
        out.extend(lg.float().cpu().tolist())
    return out


def main():
    t_all = time.time()
    seed = 20261225
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = torch.device("cuda:1")

    hcb = Path("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    nli_pt = Path("checkpoints/exp_nli_cross_512d/nli_cross_512d_best.pt")
    raw_jsonl = Path("checkpoints/storyteller_v2/raw_generated.jsonl")
    init_hcr = Path("checkpoints/exp_pure_writer_human_512d_8l/pure_writer_512d_8l.hcr")
    out_dir = Path("checkpoints/exp_storyteller_v2_512d_8l")
    out_dir.mkdir(parents=True, exist_ok=True)

    c2i = load_hcb5_char2id(hcb)
    i2c = {v: k for k, v in c2i.items()}
    vocab_chars = set(c2i.keys())

    raw_rows = [json.loads(ln) for ln in raw_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[1/3] Loaded {len(raw_rows)} raw Qwen3-32B storyteller retellings")

    # 1. Hard surface + NLI contradiction filtering
    nli_ckpt = torch.load(nli_pt, map_location="cpu", weights_only=False)
    nli_c2i = nli_ckpt["char2id"]
    nli_vocab = nli_ckpt["model"]["backbone.char_emb.weight"].shape[0]
    nli = NliCrossEncoder512(vocab_size=nli_vocab, dropout=0.0)
    nli.load_state_dict(nli_ckpt["model"], strict=True)
    nli.to(device).eval()

    pre_ok = []
    drop_surf = 0
    for r in raw_rows:
        src = r["source"].strip()
        ret = r["retell"].strip()
        if not (30 <= len(ret) <= 200):
            drop_surf += 1
            continue
        if "人物1" in ret or "人物2" in ret or "#" in ret or "<think>" in ret:
            drop_surf += 1
            continue
        # Reject verbatim dialogue copying (more than 1 quoted span inside retell)
        if ret.count("“") >= 2:
            drop_surf += 1
            continue
        if sum(1 for ch in ret if ch in vocab_chars) / max(1, len(ret)) < 0.96:
            drop_surf += 1
            continue
        pre_ok.append(r)

    # Check sentence-level contradictions against the raw source
    check_pairs, owners = [], []
    for idx, r in enumerate(pre_ok):
        src_clean = r["source"].replace(" / ", "。")[:280]
        sents = [s.strip() for s in SENT_RE.split(r["retell"]) if len(s.strip()) >= 8]
        if not sents:
            sents = [r["retell"]]
        for s in sents:
            check_pairs.append((src_clean, s))
            owners.append(idx)
    scores = score_nli_batch(nli, nli_c2i, check_pairs, device)
    bad_idx = set()
    for owner, sc in zip(owners, scores):
        n_l, e_l, c_l = sc
        # Hard drop clear factual contradiction between source and storyteller retelling!
        if c_l > 0.6 and c_l > n_l + 0.3 and c_l > e_l + 0.3:
            bad_idx.add(owner)

    kept = [r for idx, r in enumerate(pre_ok) if idx not in bad_idx]
    print(f"      Surface filter: {len(pre_ok)}/{len(raw_rows)} kept (dropped {drop_surf})")
    print(f"      NLI contradiction filter: {len(kept)}/{len(pre_ok)} kept (dropped {len(bad_idx)})")
    del nli, nli_ckpt
    torch.cuda.empty_cache()

    # Format clean `[说书]` prompt! (Works uniformly on dialogue, narrative quotes, & history!)
    formatted = []
    for r in kept:
        topic_part = f"主题:{r['topic']} | " if r.get("topic") else ""
        src_p = f"[说书] {topic_part}材料:{r['source']}"
        formatted.append((src_p, r["retell"]))

    rng.shuffle(formatted)
    n_val = max(200, len(formatted) // 12)
    va_txt = formatted[:n_val]
    tr_story = formatted[n_val:]

    # Save curated dataset for full reproducibility
    with gzip.open(out_dir / "storyteller_v2_curated.jsonl.gz", "wt", encoding="utf-8") as f:
        for s, t in formatted:
            f.write(json.dumps({"src": s, "tgt": t}, ensure_ascii=False) + "\n")

    # Mix 3x curated storyteller + 4,000 `[关系成文]` clause pivots (keeps natural connectors!)
    tr_txt = tr_story * 3
    sp_tr = Path("checkpoints/spine_grounded_corpus/spine_sft_train.jsonl.gz")
    if sp_tr.exists():
        rel_pool = []
        with gzip.open(sp_tr, "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                if r.get("task") == "relation_weave_clause":
                    rel_pool.append((r["src"], r["tgt"]))
        rng.shuffle(rel_pool)
        tr_txt.extend(rel_pool[:4000])
    rng.shuffle(tr_txt)
    print(f"[2/3] Training set: {len(tr_txt)} (story {len(tr_story)}×3 + aux rel) | valid={len(va_txt)}")

    # 2. Hot-start fine-tune 8L×512D pure-human base -> Storyteller v2
    model = load_hcr3_to_model(init_hcr, device)
    tr_p = [(encode_chars(s, c2i), encode_chars(t, c2i)) for s, t in tr_txt]
    va_p = [(encode_chars(s, c2i), encode_chars(t, c2i)) for s, t in va_txt]

    epochs, bs, lr = 4, 64, 1.5e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * math.ceil(len(tr_p) / bs), eta_min=lr * 0.08)

    best_val, best_sd, hist = float("inf"), None, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        ls, nb = 0.0, 0
        for inp, lab in batch_sft(tr_p, model.bos_id, model.sep_id, model.eos_id, model.max_len, bs, device, True, rng):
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
        va_l = eval_loss(model, va_p, model.bos_id, model.sep_id, model.eos_id, model.max_len, bs, device, rng)
        hist.append({"ep": ep, "tr": round(tr_l, 4), "val": round(va_l, 4), "sec": round(time.time() - t0, 1)})
        print(f"  [Storyteller v2] ep={ep}/{epochs} tr={tr_l:.4f} val={va_l:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if va_l < best_val:
            best_val = va_l
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)

    out_hcr = out_dir / "storyteller_v2_512d_8l.hcr"
    nb_bytes = export_hcr3_fp16(model, out_hcr)
    print(f"[3/3] Exported {out_hcr} ({nb_bytes/1e6:.2f} MB FP16) in {time.time()-t_all:.1f}s")

    probes = [
        "[说书] 主题:曹仁南郡决策 | 材料:曹洪：彝陵失守后我军无法据守南郡，那我们是不是弃城撤退。 / 曹仁：失了南郡连荆州都难保，不，我宁死不弃南郡。 / 曹仁：守是守不住了，我估计丞相也发不出救兵来。 / 曹仁：弃城。",
        "[说书] 主题:项目上线决策 | 材料:小李：核心支付接口还在报错，我们不如推迟一周上线。 / 老张：错过这次大促损失太大，我们绝不推迟上线。 / 老张：测试组说今晚肯定修不完报错，强上会出事故。 / 老张：推迟一周上线。",
        "[说书] 主题:借伞 | 材料:阿明：外面下这么大的雨，你没带伞怎么回家？ / 小华：我以为下午就会放晴，谁知道越来越大了。 / 阿明：我包里有把备用的折叠伞，你先拿去用吧。 / 小华：太谢谢你了，明天一早我还给你。",
        "[关系成文] 主干:他明知前方山路险峻且天色已晚 → 依然背着药品坚持赶往村里 | 关系:1→2[转折]",
    ]
    samples = []
    for p in probes:
        out = generate_no_repeat(
            model, encode_chars(p, c2i), i2c, device,
            max_new_tokens=200, repetition_penalty=1.08, no_repeat_ngram=8,
        )
        print(f"  PROBE: {p[:55]}...\n    => {out}", flush=True)
        samples.append({"prompt": p, "output": out})

    (out_dir / "report.json").write_text(
        json.dumps(
            {
                "raw_generated": len(raw_rows),
                "surface_kept": len(pre_ok),
                "nli_dropped": len(bad_idx),
                "curated_total": len(kept),
                "best_val": round(best_val, 4),
                "hist": hist,
                "samples": samples,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
