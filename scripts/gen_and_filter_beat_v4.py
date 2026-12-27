#!/usr/bin/env python3
"""
Route B v4 · Single-Beat Relation-Bound Storyteller (`逐拍说书人`):
  Modes:
    - label : assign dynamic `rel` tags using live `nli_cross_512d_best.pt` + speaker equality
    - gen   : rewrite each beat into 1 crisp 3rd-person storyteller sentence via local qwen4-35b-a3b
    - filter: enforce `spk in retell`, zero quotes, HCB5 coverage, and `nli_cross` non-contradiction
    - train : hot-start 8L×512D or 12L×768D from pure-human writer (+2k relation_weave_clause)
"""
from __future__ import annotations

import argparse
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
from pathlib import Path
from typing import Dict, List, Tuple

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

API_URL = "http://127.0.0.1:12891/v1/chat/completions"
MODEL_NAME = "qwen4-35b-a3b"
DATA_DIR = Path("checkpoints/storyteller_v4_beat")

SYSTEM_PROMPT = (
    "你是中文说书人。请把给出的一句角色原话改写成一句自然的第三人称转述（18到60字）。\n"
    "严格要求：\n"
    "1. 必须保留给出的说话人姓名，不要改名，也不要凭空编造其他人名。\n"
    "2. 原话里的第一人称（我/我们）改成第三人称（他/自己/他们），第二人称（你/你们）改成对方或自然转述，不要出现双引号。\n"
    "3. 根据给定的【关系】标签自然带出语气过渡（例如“反驳对方”用可/却/不认同，“自转矛盾”用转念/话锋一转/无奈，“回扣开场”用最终还是/兜了一圈）。\n"
    "4. 忠实原话意思，不要编造原话里没有的事实，只输出这一句转述本身，不要加解释或标号。"
)


def load_nli(device):
    ckpt = torch.load("checkpoints/exp_nli_cross_512d/nli_cross_512d_best.pt", map_location="cpu", weights_only=False)
    c2i = ckpt["char2id"]
    vocab = ckpt["model"]["backbone.char_emb.weight"].shape[0]
    m = NliCrossEncoder512(vocab_size=vocab, dropout=0.0)
    m.load_state_dict(ckpt["model"], strict=True)
    m.to(device).eval()
    return m, c2i


@torch.no_grad()
def score_nli(model, char2id, pairs: List[Tuple[str, str]], device, bs: int = 256):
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


def assign_rel(turn_idx: int, n_turns: int, same_spk: bool, prev_lg, t0_lg) -> str:
    if turn_idx == 0:
        return "开场"
    pn, pe, pc = prev_lg
    t0n, t0e, t0c = t0_lg
    if n_turns >= 3 and turn_idx == n_turns - 1 and t0e > 0.35 and t0e > t0c + 0.25 and t0e > t0n + 0.15:
        return "回扣开场"
    if same_spk:
        if pc > 0.35 and pc > pe + 0.15:
            return "自转矛盾"
        return "继续补充"
    if pc > 0.35 and pc > pe + 0.15:
        return "反驳对方"
    if pe > 0.35 and pe > pc + 0.15:
        return "回应赞同"
    return "回应接话"


def call_qwen4(rel: str, spk: str, utt: str) -> str:
    user = f"关系：{rel}\n说话人：{spk}\n原话：{utt}"
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        "temperature": 0.4,
        "max_tokens": 110,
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
    txt = txt.replace("\n", "").strip()
    txt = txt.replace("“", "").replace("”", "").replace('"', "").strip()
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["label", "gen", "filter", "train"], required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--init-hcr", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--out-name", default="")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == "label":
        t0 = time.time()
        device = torch.device(f"cuda:{args.gpu}")
        rows = [json.loads(l) for l in (DATA_DIR / "src.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        nli, nc2i = load_nli(device)
        prev_pairs = [(r["prev_utt"] or r["utt"], r["utt"]) for r in rows]
        t0_pairs = [(r["t0_utt"] or r["utt"], r["utt"]) for r in rows]
        prev_sc = score_nli(nli, nc2i, prev_pairs, device)
        t0_sc = score_nli(nli, nc2i, t0_pairs, device)
        from collections import Counter
        cnt = Counter()
        out_p = DATA_DIR / "labeled.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r, pl, tl in zip(rows, prev_sc, t0_sc):
                same = (r["spk"] == r["prev_spk"])
                rel = assign_rel(r["turn_idx"], r["n_turns"], same, pl, tl)
                r["rel"] = rel
                r["prev_nli"] = [round(x, 3) for x in pl]
                r["t0_nli"] = [round(x, 3) for x in tl]
                cnt[rel] += 1
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"LABELED {len(rows)} beats in {time.time()-t0:.1f}s -> {dict(cnt)}")
        return

    if args.mode == "gen":
        rows = [json.loads(l) for l in (DATA_DIR / "labeled.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        out_p = DATA_DIR / "raw_gen.jsonl"
        done = set()
        if out_p.exists():
            for l in out_p.read_text(encoding="utf-8").splitlines():
                try:
                    x = json.loads(l)
                    done.add((x["dlg_id"], x["turn_idx"], x["spk"], x["utt"][:20]))
                except Exception:
                    pass
        todo = [r for r in rows if (r["dlg_id"], r["turn_idx"], r["spk"], r["utt"][:20]) not in done]
        print(f"GEN start: total={len(rows)} done={len(done)} todo={len(todo)} workers={args.workers}", flush=True)
        lock = threading.Lock()
        ok = fail = 0
        t0 = time.time()
        f_out = out_p.open("a", encoding="utf-8")

        def worker(r):
            for att in range(3):
                try:
                    ret = call_qwen4(r["rel"], r["spk"], r["utt"])
                    if ret:
                        rec = dict(r)
                        rec["retell"] = ret
                        return rec
                except Exception:
                    time.sleep(0.4 * (att + 1))
            return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(worker, r) for r in todo]
            for i, fu in enumerate(concurrent.futures.as_completed(futs), 1):
                res = fu.result()
                with lock:
                    if res is not None:
                        f_out.write(json.dumps(res, ensure_ascii=False) + "\n")
                        ok += 1
                    else:
                        fail += 1
                    if i % 500 == 0 or i == len(todo):
                        f_out.flush()
                        dt = max(0.01, time.time() - t0)
                        rate = i / dt
                        eta = (len(todo) - i) / max(0.1, rate)
                        print(f"  [{i}/{len(todo)}] ok={ok} fail={fail} rate={rate:.1f}/s eta={eta:.0f}s", flush=True)
        f_out.close()
        print(f"GEN DONE: ok={ok} fail={fail} sec={time.time()-t0:.1f}s")
        return

    c2i = load_hcb5_char2id(Path("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb"))
    i2c = {v: k for k, v in c2i.items()}
    vocab_chars = set(c2i.keys())

    if args.mode == "filter":
        t0 = time.time()
        device = torch.device(f"cuda:{args.gpu}")
        raw = [json.loads(l) for l in (DATA_DIR / "raw_gen.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        pre = []
        d_spk = d_len = d_oov = d_q = 0
        for r in raw:
            ret = r["retell"].strip()
            spk = r["spk"].strip()
            if spk not in ret:
                d_spk += 1
                continue
            if not (10 <= len(ret) <= 95):
                d_len += 1
                continue
            if "“" in ret or "”" in ret or "#" in ret or "<think>" in ret:
                d_q += 1
                continue
            if sum(1 for ch in ret if ch in vocab_chars) / max(1, len(ret)) < 0.96:
                d_oov += 1
                continue
            pre.append(r)

        nli, nc2i = load_nli(device)
        sc = score_nli(nli, nc2i, [(r["utt"], r["retell"]) for r in pre], device)
        kept = []
        d_nli = 0
        for r, (nl, el, cl) in zip(pre, sc):
            if cl > 0.6 and cl > nl + 0.3 and cl > el + 0.3:
                d_nli += 1
                continue
            kept.append({
                "src": f"[转述拍] 关系:{r['rel']} | 说话人:{r['spk']} | 原话:{r['utt']}",
                "tgt": r["retell"],
                "rel": r["rel"],
                "kind": r["kind"],
            })
        rng.shuffle(kept)
        nv = max(300, len(kept) // 20)
        va, tr = kept[:nv], kept[nv:]
        with gzip.open(DATA_DIR / "curated_train.jsonl.gz", "wt", encoding="utf-8") as f:
            for x in tr:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        with gzip.open(DATA_DIR / "curated_valid.jsonl.gz", "wt", encoding="utf-8") as f:
            for x in va:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"FILTER DONE in {time.time()-t0:.1f}s: raw={len(raw)} drop_spk={d_spk} drop_len={d_len} drop_q={d_q} drop_oov={d_oov} drop_nli={d_nli} kept={len(kept)} (tr={len(tr)}, va={len(va)})")
        return

    # --- Train mode ---
    t_all = time.time()
    device = torch.device(f"cuda:{args.gpu}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(DATA_DIR / "curated_train.jsonl.gz", "rt", encoding="utf-8") as f:
        tr_beats = [(json.loads(l)["src"], json.loads(l)["tgt"]) for l in f]
    with gzip.open(DATA_DIR / "curated_valid.jsonl.gz", "rt", encoding="utf-8") as f:
        va_beats = [(json.loads(l)["src"], json.loads(l)["tgt"]) for l in f]

    tr_txt = list(tr_beats)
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

    model = load_hcr3_to_model(Path(args.init_hcr), device)
    print(f"Hot-started {args.init_hcr} ({model.n_layers}L×{model.d_model}D) | tr={len(tr_txt)} (beats={len(tr_beats)}) | va={len(va_beats)} | {device}")
    tr_p = [(encode_chars(s, c2i), encode_chars(t, c2i)) for s, t in tr_txt]
    va_p = [(encode_chars(s, c2i), encode_chars(t, c2i)) for s, t in va_beats]

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * math.ceil(len(tr_p) / args.bs), eta_min=args.lr * 0.08)

    best_val, best_sd, hist = float("inf"), None, []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        ls, nb = 0.0, 0
        for inp, lab in batch_sft(tr_p, model.bos_id, model.sep_id, model.eos_id, model.max_len, args.bs, device, True, rng):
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
        va_l = eval_loss(model, va_p, model.bos_id, model.sep_id, model.eos_id, model.max_len, args.bs, device, rng)
        hist.append({"ep": ep, "tr": round(tr_l, 4), "val": round(va_l, 4), "sec": round(time.time() - t0, 1)})
        print(f"  [Beat v4] ep={ep}/{args.epochs} tr={tr_l:.4f} val={va_l:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if va_l < best_val:
            best_val = va_l
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    out_hcr = out_dir / args.out_name
    nb_bytes = export_hcr3_fp16(model, out_hcr)
    print(f"Exported {out_hcr} ({nb_bytes/1e6:.2f} MB FP16) in {time.time()-t_all:.1f}s")

    # End-to-end 4-beat storyteller probes (exact same format as Rust!)
    stories = {
        "曹仁曹洪": [
            ("开场", "曹洪", "彝陵失守后我军无法据守南郡，那我们是不是弃城撤退。"),
            ("反驳对方", "曹仁", "失了南郡连荆州都难保，不，我宁死不弃南郡。"),
            ("自转矛盾", "曹仁", "守是守不住了，我估计丞相也发不出救兵来。"),
            ("回扣开场", "曹仁", "弃城。"),
        ],
        "小李老张": [
            ("开场", "小李", "核心支付接口还在报错，我们不如推迟一周上线。"),
            ("反驳对方", "老张", "错过这次大促损失太大，我们绝不推迟上线。"),
            ("自转矛盾", "老张", "测试组说今晚肯定修不完报错，强上会出事故。"),
            ("回扣开场", "老张", "推迟一周上线。"),
        ],
        "借伞": [
            ("开场", "阿明", "外面下这么大的雨，你没带伞怎么回家？"),
            ("回应接话", "小华", "我以为下午就会放晴，谁知道越来越大了。"),
            ("回应接话", "阿明", "我包里有把备用的折叠伞，你先拿去用吧。"),
            ("回应赞同", "小华", "太谢谢你了，明天一早我还给你。"),
        ],
    }
    out_stories = {}
    for name, beats in stories.items():
        print(f"\n=== STORY PROBE: {name} ===")
        sents = []
        for rel, spk, utt in beats:
            p = f"[转述拍] 关系:{rel} | 说话人:{spk} | 原话:{utt}"
            s = generate_no_repeat(model, encode_chars(p, c2i), i2c, device, max_new_tokens=96, repetition_penalty=1.0, no_repeat_ngram=0)
            print(f"  [{rel}|{spk}] => {s}")
            sents.append(s)
        out_stories[name] = sents

    p_rel = "[关系成文] 主干:他明知前方山路险峻且天色已晚 → 依然背着药品坚持赶往村里 | 关系:1→2[转折]"
    s_rel = generate_no_repeat(model, encode_chars(p_rel, c2i), i2c, device, max_new_tokens=96, repetition_penalty=1.0, no_repeat_ngram=0)
    print(f"\n=== REL WEAVE ===\n  => {s_rel}")

    (out_dir / "report.json").write_text(
        json.dumps({"best_val": round(best_val, 4), "hist": hist, "stories": out_stories, "rel_weave": s_rel, "tr_beats": len(tr_beats), "va_beats": len(va_beats)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
