#!/usr/bin/env python3
"""
HermitCrab V2 · Storyteller (`说书人`) Dialogue-Retelling Corpus Builder
======================================================================
Replaces copy-heavy `fact_weave` with TRUE heterogeneous `Direct Multi-Turn Dialogue ->
Natural Third-Person Retelling` pairs from open datasets (`DialogSum-zh` + `VCSum`),
mixed with a clean slice of `relation_weave_clause` (so the storyteller weaves inferred
relations like `转折 / 因果 / 对比` naturally instead of reciting quoted transcripts!).

Strictly isolated output -> `data/chinese_open/storyteller_corpus/`.
"""

import argparse
import gzip
import json
import random
import re
import struct
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

import pyarrow.parquet as pq

TAG_RE = re.compile(r"#\s*(?:Person|person|人物|说话人)\s*(\d+)\s*#")
SPACE_RE = re.compile(r"[ \t\u3000\xa0]+")


def load_hcb5_char2id(hcb_path: Path) -> Set[str]:
    with hcb_path.open("rb") as f:
        assert f.read(4) == b"HCB5"
        (ver,) = struct.unpack("<I", f.read(4))
        assert ver == 1
        dm, _nl, _nh, _fd, _mrd, _sd, _seed = struct.unpack("<QQQQQQQ", f.read(56))
        (n_chars,) = struct.unpack("<Q", f.read(8))
        out: Set[str] = set()
        for _ in range(n_chars):
            (code,) = struct.unpack("<I", f.read(4))
            out.add(chr(code))
            f.seek(dm * 4, 1)
        return out


def norm_tags(s: str) -> str:
    # Unify `#Person1#`, `#人物1#`, etc. into clean `甲/乙/丙/丁` or `人物1/人物2`
    return TAG_RE.sub(lambda m: f"人物{m.group(1)}", s)


def clean_line(s: str) -> str:
    s = norm_tags(s.replace("\r", ""))
    s = SPACE_RE.sub(" ", s).strip()
    return s


def fmt_dialogue(raw_dlg: str, max_chars: int = 330) -> str:
    lines = [clean_line(ln) for ln in raw_dlg.split("\n") if clean_line(ln)]
    out_parts = []
    cur = 0
    for ln in lines:
        # Remove extra space after colon
        ln = re.sub(r"^(人物\d+)\s*[:：]\s*", r"\1：", ln)
        if cur + len(ln) + 1 > max_chars:
            break
        out_parts.append(ln)
        cur += len(ln) + 1
    return " / ".join(out_parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcb", type=str, default="checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    ap.add_argument("--out-dir", type=str, default="data/chinese_open/storyteller_corpus")
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    root = Path(__file__).resolve().parent.parent
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = load_hcb5_char2id(root / args.hcb)

    tr_rows: List[Dict[str, str]] = []
    va_rows: List[Dict[str, str]] = []
    counts: Counter = Counter()

    def vocab_ok(s: str, thr: float = 0.96) -> bool:
        if not s:
            return False
        return sum(1 for c in s if c in vocab) / len(s) >= thr

    # 1. DialogSum-zh (train / validation / test) -> TRUE third-person retelling!
    ds_dir = root / "data/chinese_open/dialogue_retell/dialogsum_zh"
    for split, target_list in [
        ("train.parquet", tr_rows),
        ("validation.parquet", va_rows),
        ("test.parquet", va_rows),
    ]:
        p = ds_dir / split
        if not p.exists():
            continue
        tbl = pq.read_table(p)
        cols = {c: tbl[c].to_pylist() for c in tbl.column_names}
        for dlg_raw, sum_raw, topic_raw in zip(cols["dialogue"], cols["summary"], cols["topic"]):
            if not dlg_raw or not sum_raw:
                continue
            dlg = fmt_dialogue(str(dlg_raw), max_chars=340)
            summ = clean_line(str(sum_raw)).replace(" ", "")
            topic = clean_line(str(topic_raw or "")).replace(" ", "")
            if len(dlg) < 20 or not (12 <= len(summ) <= 180):
                continue
            if not vocab_ok(dlg) or not vocab_ok(summ):
                continue
            if summ[-1] not in "。！？":
                summ += "。"
            # Skip leftover untranslated `#Person` tokens if any
            if "#" in summ or "#" in dlg:
                continue
            # Only upweight clean dialogue-retelling with real named people slightly vs generic `人物1/2`
            src = (
                f"[对话转述] 主题:{topic} | 对话:{dlg}"
                if topic
                else f"[对话转述] 对话:{dlg}"
            )
            target_list.append({"task": "dialogsum_retell", "src": src, "tgt": summ})
            counts[f"dialogsum_{split.split('.')[0]}"] += 1

    # 2. Drop VCSum (visual audit showed ASR typos + summaries referencing truncated-out context,
    #    which teaches hallucination!). Keep razor-clean DialogSum-zh + relation_weave_clause/sent!
    # 3. Clean slice of `[关系成文]` clause pivots (teaches natural 转折/因果/对比/总结 connectors!)
    sp_tr = root / "data/chinese_open/spine_grounded_corpus/spine_sft_train.jsonl.gz"
    if sp_tr.exists():
        rel_pool = []
        with gzip.open(sp_tr, "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                if r.get("task") in ("relation_weave_clause", "relation_weave_sent"):
                    rel_pool.append(r)
        rng.shuffle(rel_pool)
        for r in rel_pool[:8000]:
            tr_rows.append(r)
            counts[f"aux_{r['task']}"] += 1

    rng.shuffle(tr_rows)
    rng.shuffle(va_rows)

    with gzip.open(out_dir / "story_sft_train.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in tr_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with gzip.open(out_dir / "story_sft_valid.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in va_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    samples = {
        t: [r for r in tr_rows if r["task"] == t][:3]
        for t in ("dialogsum_retell", "vcsum_retell", "relation_weave_clause")
    }
    stats = {
        "counts": dict(counts),
        "train_total": len(tr_rows),
        "valid_total": len(va_rows),
        "samples": samples,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built storyteller corpus -> {out_dir}")
    print(f"train={len(tr_rows)} | valid={len(va_rows)} | counts={dict(counts)}")


if __name__ == "__main__":
    main()
