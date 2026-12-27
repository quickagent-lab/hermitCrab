#!/usr/bin/env python3
"""
HermitCrab V2 · 100% Pure-Human (Pre-LLM) Chinese Writing Corpus Builder
========================================================================
Eliminates Wikipedia fragments (`对日本的影响`), `coig_cqia` AI clichés (`重构价值坐标系`),
`chinese_reasoning_1` synthetic text, and `baike_qa` chatter completely.

Sources (ALL 100% pre-LLM human-authored Chinese):
  1. `cnunlp/pretrain_essays.json` (EMNLP 2020, grades 7–12; ONLY rating >= 2 "good/excellent")
     -> 6 genres: 写人 / 写事 / 写景 / 状物 / 议论 / 散文; preserves real human titles!
  2. `seamew/THUCNewsText` (`thuc_news_text-train.arrow`, 50k classic Sina News articles)
     -> formal human reporting & expository prose (strips datelines/byline clutter).
  3. `hugcyp/LCSTS` (`lcsts_train_120mb.jsonl` + `lcsts_valid.jsonl`, 2015 human summaries)
     -> crisp human-written `[总结]` pairs (strictly filters Weibo noise / `@` / `#` / URLs).
  4. `data/chinese_open/qg_datasets/c3_reasoning_qa.jsonl` (deduplicated by context)
     -> clean textbook/exam narrative passages.

Outputs (isolated dir, never overwrites prior corpora):
  - `stage_a_prose.txt.gz`
  - `stage_b_sft_train.jsonl.gz`
  - `stage_b_sft_valid.jsonl.gz`
  - `corpus_stats.json`
"""

import argparse
import gzip
import json
import random
import re
import struct
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pyarrow as pa
import pyarrow.ipc as ipc

SENT_SPLIT_RE = re.compile(r"(?<=[。！？；])")
MULTISPACE_RE = re.compile(r"\s+")
BYLINE_RE = re.compile(
    r"^(?:本报讯|本报记者|记者|通讯员|实习生|实习记者|特约记者|据|新华社|中新网|中新社|人民网|新华网|光明网|央视网|新浪\S+讯)[^。！？，,:：]{0,28}[，,:：、\s]*"
)
WEIBO_NOISE_RE = re.compile(r"(https?://|www\.|@[\w\u4e00-\u9fff]|#[^#]{1,20}#|\[\S{1,6}\])")
ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
LATIN_RE = re.compile(r"[A-Za-z]")

BAD_SUBSTRINGS = (
    "人工智能", "大模型", "神经网络", "深度学习", "机器学习", "自然语言处理",
    "人类文明向善", "重构价值", "价值坐标", "综上所述", "总而言之", "值得注意的是",
    "作为一个", "当然可以", "请问", "谢谢", "关注", "点赞", "转发", "收藏", "评论区",
    "扫码", "二维码", "微信公众号", "公众号", "原标题", "图片来源", "责任编辑", "版权所有",
    "点击查看", "详情请", "网址", "链接", "客服", "电话", "QQ", "微信", "微博",
    "【", "】", ">>>", "<<<", "http", "www.", ".com", ".cn", "———", "---", "###", "**",
    "股票", "涨停", "跌停", "基金代码", "买入", "卖出", "开盘价", "收盘价", "成交额",
    "下载客户端", "免责声明", "仅供参考", "如有侵权", "联系删除", "未经授权",
)

# Strictly ban overlap with our blind essay & summarization eval probes + Shiji holdout
HELDOUT_GUARD = (
    "减少浪费与保护环境", "随手关灯和少用一次性用品", "坚持的力量", "阅读的意义",
    "城郊湿地公园", "防汛抢排", "低洼道路积水严重", "抽水泵车抢排",
    "曹仁", "南郡", "彝陵失守", "徐光启", "几何原本", "利玛窦",
    "司马迁", "史记", "刘邦", "项羽", "韩信",
)


def load_hcb5_char2id_safe(hcb_path: Path) -> Dict[str, int]:
    """Read exact `char2id` from `HCB5 v1` (matches `train_pure_writer_a100.py`)."""
    with hcb_path.open("rb") as f:
        magic = f.read(4)
        assert magic == b"HCB5", f"Invalid HCB5 magic: {magic!r}"
        (ver,) = struct.unpack("<I", f.read(4))
        assert ver == 1, f"Unsupported HCB5 version: {ver}"
        dm, _nl, _nh, _fd, _mrd, _sd, _seed = struct.unpack("<QQQQQQQ", f.read(56))
        (n_chars,) = struct.unpack("<Q", f.read(8))
        c2i: Dict[str, int] = {}
        stride = dm * 4
        for i in range(n_chars):
            (code,) = struct.unpack("<I", f.read(4))
            c2i[chr(code)] = i + 2
            f.seek(stride, 1)
        return c2i


def clean_text(s: str) -> str:
    s = s.replace("\u3000", "").replace("\xa0", "").replace("\r", "")
    # Normalize full-width digits/letters like ＴＡＬＦ / ２００
    s = s.translate(str.maketrans(
        "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
    ))
    s = MULTISPACE_RE.sub("", s).strip()
    s = re.sub(r"[，、；：]+([。！？])", r"\1", s)
    s = re.sub(r"([。！？])([。！？]+)", r"\1", s)
    s = s.replace("……。", "……").replace("…。", "……").replace("，……", "……")
    s = s.lstrip("”’」。！？，；：、")
    return s


def strip_news_dateline(s: str) -> str:
    prev = None
    cur = s.strip()
    while prev != cur:
        prev = cur
        cur = BYLINE_RE.sub("", cur).strip()
    return cur


def split_sents(text: str) -> List[str]:
    out = []
    for p in SENT_SPLIT_RE.split(text):
        p = p.strip()
        if p:
            out.append(p)
    return out


def is_clean_prose(s: str, char2id: Set[str], min_len: int = 65, max_len: int = 340) -> bool:
    if not (min_len <= len(s) <= max_len):
        return False
    if any(b in s for b in BAD_SUBSTRINGS):
        return False
    if any(g in s for g in HELDOUT_GUARD):
        return False
    if WEIBO_NOISE_RE.search(s):
        return False
    if len(LATIN_RE.findall(s)) > 4:
        return False
    zh_cnt = len(ZH_CHAR_RE.findall(s))
    if zh_cnt / max(1, len(s)) < 0.78:
        return False
    if s[-1] not in "。！？！”’":
        return False
    # High vocab coverage inside frozen HCB5 8,495-char vocab (avoid `<UNK>` soup!)
    in_vocab = sum(1 for ch in s if ch in char2id)
    if in_vocab / max(1, len(s)) < 0.985:
        return False
    # Extra check: reject mismatched leading closing quotes or obvious sentence fragments
    if s[0] in "”’』」）】、，。；：！？":
        return False
    if s.count("……") >= 3:
        return False
    # Reject degenerate repeated chars ("哈哈哈哈", "......")
    if re.search(r"(.)\1{4,}", s):
        return False
    return True


def extract_topic_from_title(title: str) -> str:
    t = clean_text(title).strip("。！？，、；：“”‘’《》（）()")
    t = re.sub(r"^关于", "", t)
    t = re.sub(r"的?(?:优秀|满分|高中|初中|高考|中考)?作文\d*$", "", t)
    t = re.sub(r"^\d+[、.．]", "", t).strip("，。：、 ")
    if 2 <= len(t) <= 14 and len(ZH_CHAR_RE.findall(t)) >= 2:
        return t
    return ""


def extract_topic_from_sent(sent: str) -> str:
    clause = re.split(r"[，。！？；：]", sent)[0].strip()
    for pfx in ("在", "当", "随着", "通过", "关于", "对于", "如果", "因为", "虽然"):
        if clause.startswith(pfx) and len(clause) > len(pfx) + 3:
            clause = clause[len(pfx):]
    if 3 <= len(clause) <= 14:
        return clause
    return clause[:10] if len(clause) >= 4 else ""


def extract_clause_outline(sents: List[str], max_pts: int = 4) -> List[str]:
    pts = []
    # Sample evenly across sentences to cover beginning -> middle -> end
    if len(sents) <= max_pts:
        chosen = sents
    else:
        idxs = sorted({round(i * (len(sents) - 1) / (max_pts - 1)) for i in range(max_pts)})
        chosen = [sents[i] for i in idxs]
    for s in chosen:
        clauses = [c.strip("“”‘’") for c in re.split(r"[，。！？；：]", s) if 5 <= len(c.strip()) <= 20]
        if clauses:
            pts.append(clauses[0])
    return pts


def chunk_essay_sentences(sents: List[str], min_len: int = 90, max_len: int = 310) -> List[str]:
    chunks: List[str] = []
    buf: List[str] = []
    cur_len = 0
    for s in sents:
        s = clean_text(s)
        if len(s) < 6:
            continue
        if cur_len + len(s) > max_len and buf:
            if cur_len >= min_len:
                chunks.append("".join(buf))
            buf = [s]
            cur_len = len(s)
        else:
            buf.append(s)
            cur_len += len(s)
    if cur_len >= min_len and len(buf) >= 2:
        chunks.append("".join(buf))
    return chunks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcb", type=str, default="checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    ap.add_argument("--out-dir", type=str, default="data/chinese_open/pure_human_writing")
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--max-stage-a", type=int, default=160000)
    ap.add_argument("--max-sft", type=int, default=120000)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    root = Path(__file__).resolve().parent.parent
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    c2i = load_hcb5_char2id_safe(root / args.hcb)
    vocab_chars = set(c2i.keys())
    print(f"[Vocab] Loaded HCB5 char vocab: {len(vocab_chars)} chars")

    stage_a_set: Set[str] = set()
    stage_a: List[str] = []
    src_counts: Counter = Counter()
    sft_rows: List[Dict[str, str]] = []
    task_counts: Counter = Counter()
    essay_outline_meta: List[Tuple[str, str, int]] = []  # (title, chunk, cat)

    def add_prose(raw: str, tag: str, min_len: int = 65, max_len: int = 330) -> bool:
        s = clean_text(raw)
        if s in stage_a_set:
            return False
        if not is_clean_prose(s, vocab_chars, min_len=min_len, max_len=max_len):
            return False
        if len(split_sents(s)) < 2:
            return False
        stage_a_set.add(s)
        stage_a.append(s)
        src_counts[tag] += 1
        return True

    def push_sft(task: str, src: str, tgt: str) -> None:
        sft_rows.append({"task": task, "src": src, "tgt": tgt})
        task_counts[task] += 1

    # ------------------------------------------------------------------
    # 1. cnunlp EMNLP 2020 Pure-Human Student Essays (ONLY rating >= 2!)
    # ------------------------------------------------------------------
    cnunlp_p = root / "data/chinese_open/human_essays/cnunlp/pretrain_essays.json"
    cn_kept_essays = 0
    if cnunlp_p.exists():
        with cnunlp_p.open("r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                d = json.loads(ln)
                rating = int(d.get("rating", 0))
                if rating < 2:
                    continue
                sents_raw = d.get("content", [])
                if not isinstance(sents_raw, list) or len(sents_raw) < 5:
                    continue
                title = extract_topic_from_title(sents_raw[0])
                body = [clean_text(x) for x in sents_raw[1:] if clean_text(x)]
                # Strip duplicated title prefix in first body sentence (very common in leleketang!)
                if title and body and body[0].startswith(title):
                    rest = body[0][len(title):].lstrip("，。：、 ")
                    if rest:
                        body[0] = rest
                    else:
                        body = body[1:]
                # Ensure sentence ending punctuation cleanly (no `，。`!)
                norm_body = []
                for s in body:
                    s = s.rstrip("，、；： ")
                    if len(s) >= 6 and s[-1] not in "。！？！”’":
                        s += "。"
                    norm_body.append(s)
                chunks = chunk_essay_sentences(norm_body, min_len=95, max_len=310)
                if not chunks:
                    continue
                added_any = False
                cat = int(d.get("category", -1))
                for ci, ch in enumerate(chunks):
                    if add_prose(ch, f"cnunlp_essay_r{rating}_c{cat}", min_len=90, max_len=320):
                        added_any = True
                        if title and (ci == 0 or ch[0] not in "因为所以但是虽然带"):
                            essay_outline_meta.append((title, ch, cat))
                if added_any:
                    cn_kept_essays += 1
        print(f"[1. cnunlp essays] kept={cn_kept_essays} essays | chunks={sum(v for k,v in src_counts.items() if k.startswith('cnunlp'))}")

    # ------------------------------------------------------------------
    # 2. THUCNews (pre-LLM Sina News articles, stripped of datelines)
    # ------------------------------------------------------------------
    thuc_p = root / "data/chinese_open/human_essays/news_summary/thuc_news_text-train.arrow"
    thuc_paras: List[str] = []
    if thuc_p.exists():
        with pa.memory_map(str(thuc_p), "r") as src:
            try:
                tbl = ipc.open_stream(src).read_all()
            except Exception:
                tbl = ipc.open_file(src).read_all()
        texts = tbl["text"]
        for i in range(tbl.num_rows):
            raw = strip_news_dateline(str(texts[i].as_py()))
            if not raw:
                continue
            sents = split_sents(clean_text(raw))
            chunks = chunk_essay_sentences(sents, min_len=90, max_len=310)
            for ch in chunks[:2]:  # cap 2 clean lead/body paragraphs per article for diversity
                if add_prose(ch, "thucnews", min_len=85, max_len=320):
                    thuc_paras.append(ch)
        print(f"[2. THUCNews] kept chunks={src_counts['thucnews']}")

    # ------------------------------------------------------------------
    # 3. C3 Narrative Reading Passages (deduplicated by context)
    # ------------------------------------------------------------------
    c3_p = root / "data/chinese_open/qg_datasets/c3_reasoning_qa.jsonl"
    seen_c3: Set[str] = set()
    c3_paras: List[str] = []
    if c3_p.exists():
        with c3_p.open("r", encoding="utf-8") as f:
            for ln in f:
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                ctx = d.get("context", "")
                if isinstance(ctx, list):
                    ctx = "".join(ctx)
                ctx = clean_text(str(ctx))
                if not ctx or ctx in seen_c3:
                    continue
                seen_c3.add(ctx)
                sents = split_sents(ctx)
                for ch in chunk_essay_sentences(sents, min_len=65, max_len=310):
                    if add_prose(ch, "c3_narrative", min_len=65, max_len=320):
                        c3_paras.append(ch)
        print(f"[3. C3 narrative] kept chunks={src_counts['c3_narrative']}")

    # ------------------------------------------------------------------
    # 4. LCSTS (2015 Human Short-Text Summarization Pairs)
    # ------------------------------------------------------------------
    lcsts_sum_pairs: List[Tuple[str, str]] = []
    seen_sum: Set[str] = set()
    for fn in ("lcsts_train_120mb.jsonl", "lcsts_valid.jsonl"):
        lp = root / "data/chinese_open/human_essays/news_summary" / fn
        if not lp.exists():
            continue
        with lp.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                body = clean_text(str(d.get("text", "")))
                summ = clean_text(str(d.get("summary", "")))
                if not body or not summ or body in seen_sum:
                    continue
                if not is_clean_prose(body, vocab_chars, min_len=65, max_len=260):
                    continue
                if any(b in summ for b in BAD_SUBSTRINGS) or any(g in summ for g in HELDOUT_GUARD):
                    continue
                if WEIBO_NOISE_RE.search(summ) or len(LATIN_RE.findall(summ)) > 2:
                    continue
                if not (8 <= len(summ) <= 40):
                    continue
                if len(ZH_CHAR_RE.findall(summ)) / max(1, len(summ)) < 0.80:
                    continue
                if sum(1 for c in summ if c in vocab_chars) / max(1, len(summ)) < 0.98:
                    continue
                ratio = len(summ) / max(1, len(body))
                if not (0.10 <= ratio <= 0.45):
                    continue
                if summ[-1] not in "。！？":
                    summ_tgt = summ + "。"
                else:
                    summ_tgt = summ
                seen_sum.add(body)
                lcsts_sum_pairs.append((body, summ_tgt))
                if rng.random() < 0.40:
                    add_prose(body, "lcsts_body", min_len=65, max_len=260)
    print(f"[4. LCSTS human summaries] kept pairs={len(lcsts_sum_pairs)} | stage_a_body={src_counts['lcsts_body']}")

    # Shuffle & cap Stage A
    rng.shuffle(stage_a)
    if len(stage_a) > args.max_stage_a:
        stage_a = stage_a[: args.max_stage_a]

    # ------------------------------------------------------------------
    # Build Stage B Pure-Writing SFT (ZERO rc_qa, ZERO rc_hard_abstain!)
    # ------------------------------------------------------------------
    # B1. Human-titled essay chunks -> `[提纲成文]` + `[续写]`
    rng.shuffle(essay_outline_meta)
    for title, ch, _cat in essay_outline_meta:
        sents = split_sents(ch)
        if len(sents) >= 3:
            pts = extract_clause_outline(sents, max_pts=4)
            if len(pts) >= 3:
                push_sft(
                    "outline_essay_cnunlp",
                    f"[提纲成文] 主题:{title} | 提纲:{' → '.join(pts)}",
                    ch,
                )
        if len(sents) >= 3 and rng.random() < 0.30:
            cut = len(sents) // 2
            head = "".join(sents[:cut])
            tail = "".join(sents[cut:])
            if len(head) >= 25 and len(tail) >= 35:
                push_sft("continuation_cnunlp", f"[续写]{head}", tail)

    # B2. Formal news reporting -> `[提纲成文]` + `[续写]` (grounds factual reporting tone!)
    rng.shuffle(thuc_paras)
    for ch in thuc_paras[:26000]:
        sents = split_sents(ch)
        if len(sents) >= 3:
            topic = extract_topic_from_sent(sents[0])
            pts = extract_clause_outline(sents, max_pts=4)
            if len(topic) >= 3 and len(pts) >= 3:
                push_sft(
                    "outline_essay_thuc",
                    f"[提纲成文] 主题:{topic} | 提纲:{' → '.join(pts)}",
                    ch,
                )
        if len(sents) >= 3 and rng.random() < 0.35:
            cut = len(sents) // 2
            head = "".join(sents[:cut])
            tail = "".join(sents[cut:])
            if len(head) >= 25 and len(tail) >= 35:
                push_sft("continuation_thuc", f"[续写]{head}", tail)

    # B3. C3 narrative passages -> upweight 2x for clean storytelling
    for ch in c3_paras * 2:
        sents = split_sents(ch)
        if len(sents) >= 3:
            topic = extract_topic_from_sent(sents[0])
            pts = extract_clause_outline(sents, max_pts=4)
            if len(topic) >= 3 and len(pts) >= 3:
                push_sft(
                    "outline_essay_c3",
                    f"[提纲成文] 主题:{topic} | 提纲:{' → '.join(pts)}",
                    ch,
                )
        if len(sents) >= 2 and rng.random() < 0.50:
            cut = len(sents) // 2
            head = "".join(sents[:cut])
            tail = "".join(sents[cut:])
            if len(head) >= 20 and len(tail) >= 25:
                push_sft("continuation_c3", f"[续写]{head}", tail)

    # B4. Human LCSTS summaries -> `[总结]` (genuine human compression, NOT naive lead-sentence copy!)
    rng.shuffle(lcsts_sum_pairs)
    for body, summ_tgt in lcsts_sum_pairs[:28000]:
        push_sft(
            "summary_lcsts_human",
            f"[总结]基于给定的文本，生成一个短文本摘要。\n{body}",
            summ_tgt,
        )

    rng.shuffle(sft_rows)
    n_val = min(1500, max(500, len(sft_rows) // 60))
    val_rows = sft_rows[:n_val]
    train_rows = sft_rows[n_val:]
    if len(train_rows) > args.max_sft:
        train_rows = train_rows[: args.max_sft]

    # Save compressed artifacts
    with gzip.open(out_dir / "stage_a_prose.txt.gz", "wt", encoding="utf-8") as f:
        for s in stage_a:
            f.write(s + "\n")
    with gzip.open(out_dir / "stage_b_sft_train.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with gzip.open(out_dir / "stage_b_sft_valid.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "sources": "100% pre-LLM human (cnunlp EMNLP 2020 r>=2 + THUCNews + C3 + LCSTS 2015)",
        "excluded_dirty_sources": ["wikipedia_cn", "coig_cqia", "chinese_reasoning_1", "baike_qa", "belle_1m"],
        "stage_a_total": len(stage_a),
        "stage_a_chars": sum(len(s) for s in stage_a),
        "stage_a_sources_raw": dict(src_counts.most_common()),
        "stage_b_train": len(train_rows),
        "stage_b_valid": len(val_rows),
        "stage_b_tasks_raw": dict(task_counts.most_common()),
        "sample_stage_a": stage_a[:5],
        "sample_sft": train_rows[:5],
    }
    (out_dir / "corpus_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== PURE-HUMAN CORPUS BUILD COMPLETE ===")
    print(f"Stage A: {stats['stage_a_total']} paras ({stats['stage_a_chars']:,} chars)")
    print(f"Stage B: train={stats['stage_b_train']} | valid={stats['stage_b_valid']}")
    print("Tasks:", dict(task_counts.most_common()))
    print(f"Saved -> {out_dir}")


if __name__ == "__main__":
    main()
