#!/usr/bin/env python3
"""
Route B v4.1 · Supplemental diverse-opener & short-decisive beats (`逐拍说书人 v4.1`):
  - Fixes v4's 3 honest flaws without touching formal weights or test cases:
      1. Adds real 2-9 char decisive turns (`好。`/`不行。`/`算了。`/`同意。`)
      2. Forbids overused clichés (`一开口便` / `话锋一转`) in Qwen4 prompt AND
         caps `一开口便` in merged v4 data so openers become naturally varied
      3. Preserves exact `spk in retell`, zero-quote, and `nli_cross` non-contradiction gates
"""
from __future__ import annotations

import concurrent.futures
import gzip
import json
import math
import random
import re
import sys
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gen_and_filter_beat_v4 import assign_rel, load_nli, score_nli
from train_hippo_chinese_realizer_v3_a100 import export_hcr3_fp16
from train_hippo_chinese_realizer_v45_a100 import generate_no_repeat
from train_pure_writer_a100 import batch_sft, encode_chars, eval_loss, load_hcb5_char2id
from train_spine_grounded_512d_a100 import load_hcr3_to_model

API_URL = "http://127.0.0.1:12891/v1/chat/completions"
MODEL_NAME = "qwen4-35b-a3b"
BASE_DIR = Path("checkpoints/storyteller_v4_beat")
SUPP_DIR = Path("checkpoints/storyteller_v41_supp")
OUT_DIR = Path("checkpoints/exp_beat_v41_512d_8l")

SYSTEM_PROMPT = (
    "你是中文说书人。请把给出的一句角色原话改写成一句自然的第三人称转述。\n"
    "严格要求：\n"
    "1. 必须保留给出的说话人姓名，不要改名，也不要编造其他人名。\n"
    "2. 不要出现双引号；第一人称（我/我们）改为第三人称（他/自己/他们），第二人称（你/你们）改为对方。\n"
    "3. 忠实原话意思，不要扩写原话里没有的事实。如果原话很短（2到8字），转述也要利落简短（8到24字），绝不凑字数！\n"
    "4. 禁用口头禅“一开口便”“话锋一转”“言语间满是”；请根据【关系】标签自然变换起手（例如：率先提到、主动问起、当即反对、却转念表示、随后拍板、点头应下、无奈改口、最终还是决定等）。\n"
    "5. 只输出这一句转述本身，不要加任何解释或标号。"
)


def call_qwen4(rel: str, spk: str, utt: str) -> str:
    user = f"关系：{rel}\n说话人：{spk}\n原话：{utt}"
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        "temperature": 0.55,
        "max_tokens": 90,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data["choices"][0]["message"]["content"].strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    return txt.replace("\n", "").replace("“", "").replace("”", "").replace('"', "").strip()


def main():
    rng = random.Random(20261227)
    torch.manual_seed(20261227)
    np.random.seed(20261227)
    device = torch.device("cuda:1")
    SUPP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Label supplemental beats via live nli_cross_512d
    src_rows = [json.loads(l) for l in (SUPP_DIR / "src.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    nli, nc2i = load_nli(device)
    prev_sc = score_nli(nli, nc2i, [(r["prev_utt"] or r["utt"], r["utt"]) for r in src_rows], device)
    t0_sc = score_nli(nli, nc2i, [(r["t0_utt"] or r["utt"], r["utt"]) for r in src_rows], device)
    cnt = Counter()
    for r, pl, tl in zip(src_rows, prev_sc, t0_sc):
        r["rel"] = assign_rel(r["turn_idx"], r["n_turns"], r["spk"] == r["prev_spk"], pl, tl)
        cnt[r["rel"]] += 1
    print(f"SUPP LABELED {len(src_rows)} beats -> {dict(cnt)}", flush=True)

    # 2. Generate via qwen4-35b-a3b (16 workers)
    t0 = time.time()
    ok = fail = 0
    raw_out = []
    lock = threading.Lock()

    def worker(r):
        for att in range(3):
            try:
                ret = call_qwen4(r["rel"], r["spk"], r["utt"])
                if ret:
                    rec = dict(r)
                    rec["retell"] = ret
                    return rec
            except Exception:
                time.sleep(0.3 * (att + 1))
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(worker, r) for r in src_rows]
        for i, fu in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fu.result()
            with lock:
                if res is not None:
                    raw_out.append(res)
                    ok += 1
                else:
                    fail += 1
                if i % 800 == 0 or i == len(src_rows):
                    print(f"  GEN [{i}/{len(src_rows)}] ok={ok} fail={fail} rate={i/max(0.1,time.time()-t0):.1f}/s", flush=True)

    # 3. Hard filter (allows crisp short retells down to 6 chars!)
    c2i = load_hcb5_char2id(Path("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb"))
    i2c = {v: k for k, v in c2i.items()}
    vchars = set(c2i.keys())

    pre = []
    for r in raw_out:
        ret = r["retell"].strip()
        if r["spk"] not in ret:
            continue
        if not (6 <= len(ret) <= 95):
            continue
        if "“" in ret or "”" in ret or "#" in ret or "<think>" in ret:
            continue
        if sum(1 for ch in ret if ch in vchars) / max(1, len(ret)) < 0.96:
            continue
        if "一开口便" in ret or "话锋一转" in ret:
            continue
        pre.append(r)

    sc = score_nli(nli, nc2i, [(r["utt"], r["retell"]) for r in pre], device)
    supp_kept = []
    d_nli = 0
    for r, (nl, el, cl) in zip(pre, sc):
        if cl > 0.6 and cl > nl + 0.3 and cl > el + 0.3:
            d_nli += 1
            continue
        supp_kept.append((f"[转述拍] 关系:{r['rel']} | 说话人:{r['spk']} | 原话:{r['utt']}", r["retell"]))
    print(f"SUPP FILTER: raw={len(raw_out)} pre={len(pre)} nli_drop={d_nli} kept={len(supp_kept)}", flush=True)

    # Free NLI GPU mem before training
    del nli
    torch.cuda.empty_cache()

    # 4. Merge v4 beats (cap overused cliché phrases `一开口便` / `话锋一转` to <=100 each!) + v4.1 supp + 2.5k relation_weave
    with gzip.open(BASE_DIR / "curated_train.jsonl.gz", "rt", encoding="utf-8") as f:
        v4_tr = [json.loads(l) for l in f]
    with gzip.open(BASE_DIR / "curated_valid.jsonl.gz", "rt", encoding="utf-8") as f:
        v4_va = [(json.loads(l)["src"], json.loads(l)["tgt"]) for l in f]

    rng.shuffle(v4_tr)
    kept_v4 = []
    n_ykk = n_hf = 0
    for x in v4_tr:
        t = x["tgt"]
        if "一开口便" in t:
            if n_ykk >= 80:
                continue
            n_ykk += 1
        if "话锋一转" in t:
            if n_hf >= 40:
                continue
            n_hf += 1
        kept_v4.append((x["src"], t))

    rng.shuffle(supp_kept)
    va_supp = supp_kept[:150]
    tr_supp = supp_kept[150:]

    tr_txt = kept_v4 + tr_supp
    sp_tr = Path("checkpoints/spine_grounded_corpus/spine_sft_train.jsonl.gz")
    if sp_tr.exists():
        rel = []
        with gzip.open(sp_tr, "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                if r.get("task") == "relation_weave_clause":
                    rel.append((r["src"], r["tgt"]))
        rng.shuffle(rel)
        tr_txt.extend(rel[:2500])
    rng.shuffle(tr_txt)
    va_txt = v4_va + va_supp

    # 5. Hot-start train 8L×512D
    init_hcr = Path("checkpoints/exp_pure_writer_human_512d_8l/pure_writer_512d_8l.hcr")
    model = load_hcr3_to_model(init_hcr, device)
    print(f"TRAIN v4.1 512D: tr={len(tr_txt)} (v4={len(kept_v4)} supp={len(tr_supp)}) | va={len(va_txt)} | ykk={n_ykk} hf={n_hf}", flush=True)
    tr_p = [(encode_chars(s, c2i), encode_chars(t, c2i)) for s, t in tr_txt]
    va_p = [(encode_chars(s, c2i), encode_chars(t, c2i)) for s, t in va_txt]

    epochs, lr, bs = 4, 1.5e-4, 96
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * math.ceil(len(tr_p) / bs), eta_min=lr * 0.08)

    best_val, best_sd, hist = float("inf"), None, []
    t_tr = time.time()
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        ls = nb = 0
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
        hist.append({"ep": ep, "tr": round(tr_l, 4), "val": round(va_l, 4), "sec": round(time.time() - t_ep, 1)})
        print(f"  [Beat v4.1] ep={ep}/{epochs} tr={tr_l:.4f} val={va_l:.4f} ({time.time()-t_ep:.1f}s)", flush=True)
        if va_l < best_val:
            best_val = va_l
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    out_hcr = OUT_DIR / "beat_v41_512d_8l.hcr"
    nb_bytes = export_hcr3_fp16(model, out_hcr)
    print(f"Exported {out_hcr} ({nb_bytes/1e6:.2f} MB) in {time.time()-t_tr:.1f}s", flush=True)

    (OUT_DIR / "report.json").write_text(
        json.dumps({"best_val": round(best_val, 4), "hist": hist, "kept_v4": len(kept_v4), "supp_kept": len(tr_supp), "va": len(va_txt)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
