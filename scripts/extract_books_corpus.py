#!/usr/bin/env python3
"""
Clean local extractor for the 6 text-layer golden PDFs in D:\\BaiduNetdiskDownload.

Outputs under d:\\project\\bert-simple\\data\\chinese_open\\books_golden\\:
  - all_chunks.jsonl              : clean narrative/history paragraphs (180-650 chars)
  - storyteller_v4_candidates.jsonl : dialogue/conflict-rich chunks for Qwen4 storyteller distillation
  - stats.json                    : exact extraction, filtering, and leak-removal counts

Zero OCR needed; uses pypdfium2 native text layer with header/caption/TOC stripping,
cross-page sentence stitching, strict zero-leakage holdout scrubbing, and HCB5 coverage check.
"""
from __future__ import annotations

import json
import random
import re
import struct
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import pypdfium2 as pdfium

DL_DIR = Path(r"D:\BaiduNetdiskDownload")
OUT_DIR = Path(r"d:\project\bert-simple\data\chinese_open\books_golden")
HCB5_PATH = Path(r"d:\project\bert-simple\checkpoints\v2_hippo_512_grad_v3\hippo_512d.hcb")

BOOKS: List[Tuple[str, str]] = [
    ("永远的童话.pdf", "fairy_tale"),
    ("中华上下五千年.pdf", "cn_history_story"),
    ("世界名人百传.pdf", "world_biography"),
    ("世界上下五千年.pdf", "world_history_story"),
    ("中国通史.pdf", "cn_general_history"),
    ("世界通史.pdf", "world_general_history"),
]

# Strict zero-leakage holdouts matching all evaluation probes in this repo.
HOLDOUT_KEYWORDS = [
    "曹仁", "曹洪", "南郡", "彝陵",
    "小李", "老张", "核心支付", "推迟一周上线",
    "借伞", "阿明", "小华",
    "防汛抢排", "抽水泵车", "城郊湿地",
    "减少浪费", "随手关灯",
    "山路险峻", "背着药品",
    "坚持的力量", "阅读的意义",
    "徐光启", "几何原本", "利玛窦",
    "司马迁", "史记", "刘邦", "项羽", "韩信",
]

# Known running header substrings across the 6 Beijing Press volumes.
HEADER_SUBSTRINGS = [
    "Illustrated History",
    "Encyclopedia of China History",
    "Encyclopedia of World History",
    "WORLD FAIRY TALES",
    "CLASSICAL FAIRY TALES",
    "ENCYCLOPEDIA OF CHINA HISTORY",
    "ENCYCLOPEDIA OF WORLD HISTORY",
    "Illu s t r a t e d",
    "H i s t o r y",
    "FAMOUS PEOPLE",
    "IN THE WORLD",
    "安徒生童话·",
    "格林童话·",
    "伊索寓言·",
    "历史小百科",
]

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
TERM_PUNCT_RE = re.compile(r"[。！？…”」』）)]$")
SENT_PUNCT_RE = re.compile(r"[。！？]")
QUOTE_RE = re.compile(r"“[^”]{6,220}”")
GARBLE_RE = re.compile(r"[!\"#$%&'()*+/\\:;<=>?@\[\]^_`{|}~]{5,}")
DATE_TAG_RE = re.compile(r"^[（(]?\s*(?:约\s*)?(?:公元前?\s*)?\d+\s*(?:万?年前?|世纪|年)?\s*[～~—\-至]?\s*(?:公元前?\s*)?\d*\s*(?:万?年前?|世纪|年)?\s*[）)]?$")
ONLY_NUM_SPACE_RE = re.compile(r"^[\d\s·•.,\-—–～~:;/A-Za-z]+$")
SPACED_CJK_HEADER_RE = re.compile(r"^(?:[\u4e00-\u9fffA-Za-z]\s+){3,}[\u4e00-\u9fffA-Za-z]$")
DRAMA_RE = re.compile(r"可是|然而|但是|却|结果|最终|没想到|只好|不得不|原来|竟然|果然|因此|于是|虽然")
MULTI_SPACE_RE = re.compile(r"[ \t\u3000]+")
CJK_SPACE_CJK_RE = re.compile(r"(?<=[\u4e00-\u9fff，。！？；：、（）“”《》—…])\s+(?=[\u4e00-\u9fff，。！？；：、（）“”《》—…])")
DIGIT_SPACE_CJK_RE = re.compile(r"(?<=\d)\s+(?=[\u4e00-\u9fff年月日])")
CJK_SPACE_DIGIT_RE = re.compile(r"(?<=[元前年约第共])\s+(?=\d)")
FULLWIDTH_TRANS = str.maketrans("０１２３４５６７８９ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ",
                                "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")


def load_hcb5_vocab(path: Path) -> set[str]:
    if not path.exists():
        return set()
    chars = set()
    with path.open("rb") as f:
        if f.read(4) != b"HCB5":
            return set()
        (ver,) = struct.unpack("<I", f.read(4))
        if ver != 1:
            return set()
        dm, _nl, _nh, _fd, _mrd, _sd, _seed = struct.unpack("<QQQQQQQ", f.read(56))
        (n_chars,) = struct.unpack("<Q", f.read(8))
        stride = dm * 4
        for _ in range(n_chars):
            (code,) = struct.unpack("<I", f.read(4))
            chars.add(chr(code))
            f.seek(stride, 1)
    return chars


def is_toc_or_frontmatter(txt: str, page_idx: int) -> bool:
    s = txt.strip()
    if len(s) < 60:
        return True
    if GARBLE_RE.search(s[:200]) and len(CJK_RE.findall(s)) < 150:
        return True
    dots = s.count("...") + s.count("···") + s.count("……")
    if dots >= 8:
        return True
    cjk = len(CJK_RE.findall(s))
    punct = len(SENT_PUNCT_RE.findall(s))
    # Front-matter pages (cover, copyright, preface, TOC)
    if page_idx < 10:
        if any(k in s[:300] for k in ["目 录", "目  录", "目录", "推荐序", "前 言", "前言", "如何阅读本书", "出版说明", "版权"]):
            return True
        if cjk > 100 and punct < 12:
            return True
    # Mid-book volume divider / volume TOC
    if cjk > 180 and punct < max(3, cjk // 120):
        return True
    return False


def clean_line(line: str, book_stem: str) -> str:
    s = line.translate(FULLWIDTH_TRANS).replace("\u00a0", " ").replace("\ufeff", "").strip()
    if not s:
        return ""
    if GARBLE_RE.search(s):
        return ""
    if s == book_stem or s.startswith(book_stem + " ") or s.endswith(" " + book_stem):
        return ""
    for sub in HEADER_SUBSTRINGS:
        if sub in s:
            return ""
    if ONLY_NUM_SPACE_RE.match(s):
        return ""
    if DATE_TAG_RE.match(s):
        return ""
    if SPACED_CJK_HEADER_RE.match(s):
        return ""
    if re.search(r"\.{4,}|·{4,}", s):
        return ""
    # Drop obvious pure page-number prefixes like "56 57 中华上下五千年..."
    s = re.sub(r"^\d{1,3}\s+\d{1,3}\s+", "", s).strip()
    s = re.sub(r"\s+\d{1,3}\s+\d{1,3}$", "", s).strip()
    # Normalize spaces
    s = MULTI_SPACE_RE.sub(" ", s)
    s = CJK_SPACE_CJK_RE.sub("", s)
    s = DIGIT_SPACE_CJK_RE.sub("", s)
    s = CJK_SPACE_DIGIT_RE.sub("", s)
    return s.strip()


def normalize_text(s: str) -> str:
    s = MULTI_SPACE_RE.sub(" ", s)
    s = CJK_SPACE_CJK_RE.sub("", s)
    s = DIGIT_SPACE_CJK_RE.sub("", s)
    s = CJK_SPACE_DIGIT_RE.sub("", s)
    s = s.replace("，。", "。").replace("。。", "。").replace("！？", "？")
    s = s.replace("“ ", "“").replace(" ”", "”")
    # Fix stray leading closing quote
    if s.startswith("”"):
        s = s[1:].lstrip()
    return s.strip()


def extract_page_paragraphs(txt: str, book_stem: str) -> List[str]:
    raw_lines = [ln for ln in txt.splitlines()]
    cleaned_lines: List[str] = []
    for raw in raw_lines:
        ln = clean_line(raw, book_stem)
        if not ln:
            # Blank line acts as a soft separator
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue
        cleaned_lines.append(ln)

    # First pass: group lines into candidate blocks respecting sentence wrapping & short captions.
    blocks: List[str] = []
    cur = ""
    prev_len = 0
    for ln in cleaned_lines:
        if ln == "":
            if cur:
                blocks.append(cur)
                cur = ""
                prev_len = 0
            continue

        ln_cjk = len(CJK_RE.findall(ln))
        ln_has_sent = bool(SENT_PUNCT_RE.search(ln))
        ln_has_inner_punct = bool(re.search(r"[，；：、“”‘’]", ln))
        # A genuine caption label is short and lacks both terminal and inner punctuation.
        is_label = (ln_cjk <= 12 and not ln_has_sent and not ln_has_inner_punct)

        if not cur:
            cur = ln
            prev_len = len(ln)
            continue

        cur_ended = bool(TERM_PUNCT_RE.search(cur))
        # If the previous line was a long wrapped line ending mid-sentence, a short tail finishes it.
        prev_was_long_wrap = (prev_len >= 16 and not cur_ended)

        if cur_ended:
            # Finished sentence + new line => paragraph boundary
            blocks.append(cur)
            cur = ln
            prev_len = len(ln)
        elif is_label and not prev_was_long_wrap:
            # Consecutive short unpunctuated labels (image captions) -> break, never fuse!
            blocks.append(cur)
            cur = ln
            prev_len = len(ln)
        else:
            # Wrapped mid-sentence -> join cleanly
            cur = cur + ln
            prev_len = len(ln)

    if cur:
        blocks.append(cur)

    # Keep only substantive prose paragraphs with healthy punctuation density.
    good: List[str] = []
    for b in blocks:
        b = normalize_text(b)
        if len(b) < 40:
            continue
        cjk = len(CJK_RE.findall(b))
        if cjk < 30 or cjk / max(1, len(b)) < 0.55:
            continue
        n_sent = len(SENT_PUNCT_RE.findall(b))
        if n_sent < 1:
            continue
        # Reject fused caption runs (long text with almost no sentence endings).
        if cjk / n_sent > 95:
            continue
        # Reject any single unpunctuated clause > 85 CJK chars (fused picture labels).
        longest_unpunct = max((len(CJK_RE.findall(x)) for x in re.split(r"[。！？；，：、（）“”]", b)), default=0)
        if longest_unpunct > 55:
            continue
        if not re.search(r"[。！？…”」]", b):
            continue
        good.append(b)
    return good


def stitch_and_chunk(pages_paras: List[List[str]], target_min: int = 180, target_max: int = 620) -> List[str]:
    # Stitch cross-page broken sentences first.
    stream: List[str] = []
    for paras in pages_paras:
        if not paras:
            continue
        for j, p in enumerate(paras):
            if j == 0 and stream and not TERM_PUNCT_RE.search(stream[-1]):
                stream[-1] = normalize_text(stream[-1] + p)
            else:
                stream.append(p)

    # Merge neighboring short paragraphs into self-contained narrative chunks (180-620 chars).
    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0
    for p in stream:
        # If single paragraph is very long, split cleanly at sentence boundaries.
        if len(p) > target_max:
            if buf:
                joined = "\n".join(buf)
                if len(joined) >= target_min:
                    chunks.append(joined)
                buf, buf_len = [], 0
            sents = re.findall(r"[^。！？]+[。！？][”」』]?", p)
            if not sents:
                sents = [p]
            sbuf = ""
            for s in sents:
                if sbuf and len(sbuf) + len(s) > target_max:
                    if len(sbuf) >= target_min:
                        chunks.append(sbuf.strip())
                    sbuf = s
                else:
                    sbuf += s
            if len(sbuf) >= target_min:
                chunks.append(sbuf.strip())
            continue

        if buf and buf_len + len(p) + 1 > target_max:
            joined = "\n".join(buf)
            if len(joined) >= target_min:
                chunks.append(joined)
            buf = [p]
            buf_len = len(p)
        else:
            buf.append(p)
            buf_len += len(p) + 1

    if buf:
        joined = "\n".join(buf)
        if len(joined) >= target_min:
            chunks.append(joined)
    return chunks


def find_leak(text: str) -> str | None:
    for kw in HOLDOUT_KEYWORDS:
        if kw in text:
            return kw
    return None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vocab = load_hcb5_vocab(HCB5_PATH)

    all_records = []
    cand_records = []
    seen_hashes = set()
    stats = {"books": {}, "total_chunks": 0, "total_chars": 0, "total_cjk": 0, "leak_dropped": 0, "leak_hits": {}, "storyteller_candidates": 0}
    leak_counter: Counter[str] = Counter()
    oov_chars: Counter[str] = Counter()
    total_cjk_for_oov = 0

    for fname, genre in BOOKS:
        pdf_path = DL_DIR / fname
        book_stem = pdf_path.stem
        doc = pdfium.PdfDocument(str(pdf_path))
        n_pages = len(doc)
        skipped_pages = 0
        pages_paras: List[List[str]] = []

        for i in range(n_pages):
            page = doc[i]
            tp = page.get_textpage()
            txt = tp.get_text_bounded()
            tp.close()
            page.close()
            if is_toc_or_frontmatter(txt, i):
                skipped_pages += 1
                continue
            paras = extract_page_paragraphs(txt, book_stem)
            if paras:
                pages_paras.append(paras)
        doc.close()

        chunks = stitch_and_chunk(pages_paras, target_min=180, target_max=620)
        kept = 0
        dropped_leak = 0
        dropped_dup = 0
        book_chars = 0
        book_cjk = 0
        book_cands = 0

        for idx, ch in enumerate(chunks):
            hit = find_leak(ch)
            if hit is not None:
                dropped_leak += 1
                leak_counter[hit] += 1
                continue
            # Ensure chunk finishes on a clean sentence boundary and isn't severely quote-unbalanced.
            if not TERM_PUNCT_RE.search(ch):
                ch_cut = re.match(r"^(.*[。！？][”」』]?)", ch, re.S)
                if not ch_cut or len(ch_cut.group(1)) < 160:
                    continue
                ch = ch_cut.group(1).strip()
            if abs(ch.count("“") - ch.count("”")) > 1:
                continue
            key = ch[:80]
            if key in seen_hashes:
                dropped_dup += 1
                continue
            seen_hashes.add(key)

            cjk_list = CJK_RE.findall(ch)
            n_cjk = len(cjk_list)
            quotes = QUOTE_RE.findall(ch)
            has_drama = bool(DRAMA_RE.search(ch))
            if vocab:
                total_cjk_for_oov += n_cjk
                for c in cjk_list:
                    if c not in vocab:
                        oov_chars[c] += 1

            rec = {
                "id": f"{genre}_{idx:04d}",
                "book": book_stem,
                "genre": genre,
                "text": ch,
                "chars": len(ch),
                "cjk": n_cjk,
                "quotes": len(quotes),
                "has_drama": has_drama,
            }
            all_records.append(rec)
            kept += 1
            book_chars += len(ch)
            book_cjk += n_cjk

            # High-signal storyteller candidates: dialogue OR clear dramatic/causal arc.
            if (len(quotes) >= 1 or (has_drama and n_cjk >= 180)) and 180 <= len(ch) <= 580:
                cand_records.append(rec)
                book_cands += 1

        stats["books"][book_stem] = {
            "genre": genre,
            "pages_total": n_pages,
            "pages_skipped_toc_front": skipped_pages,
            "chunks_kept": kept,
            "chunks_dropped_leak": dropped_leak,
            "chunks_dropped_dup": dropped_dup,
            "chars": book_chars,
            "cjk": book_cjk,
            "storyteller_candidates": book_cands,
        }
        stats["total_chunks"] += kept
        stats["total_chars"] += book_chars
        stats["total_cjk"] += book_cjk
        stats["leak_dropped"] += dropped_leak
        stats["storyteller_candidates"] += book_cands
        print(f"[{book_stem}] pages={n_pages} (skip={skipped_pages}) -> kept={kept} chunks ({book_cjk:,} cjk), leak_drop={dropped_leak}, cands={book_cands}")

    stats["leak_hits"] = dict(leak_counter.most_common())
    if vocab and total_cjk_for_oov > 0:
        oov_total = sum(oov_chars.values())
        stats["hcb5_vocab_loaded"] = len(vocab)
        stats["hcb5_cjk_oov_count"] = oov_total
        stats["hcb5_cjk_oov_rate"] = round(oov_total / total_cjk_for_oov, 5)
        stats["hcb5_top_oov"] = oov_chars.most_common(20)

    all_path = OUT_DIR / "all_chunks.jsonl"
    with all_path.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cand_path = OUT_DIR / "storyteller_v4_candidates.jsonl"
    with cand_path.open("w", encoding="utf-8") as f:
        for r in cand_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats_path = OUT_DIR / "stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nDONE -> {all_path} ({stats['total_chunks']} chunks, {stats['total_chars']:,} chars, {stats['total_cjk']:,} cjk)")
    print(f"CANDS -> {cand_path} ({stats['storyteller_candidates']} storyteller candidates)")
    print(f"LEAKS DROPPED: {stats['leak_dropped']} -> {stats['leak_hits']}")
    if "hcb5_cjk_oov_rate" in stats:
        print(f"HCB5 CJK OOV rate: {stats['hcb5_cjk_oov_rate']:.4%} (vocab={stats['hcb5_vocab_loaded']})")

    # Print deterministic spot-check samples (1 per book)
    rng = random.Random(42)
    print("\n=== SPOT CHECK SAMPLES (1 per book) ===")
    for fname, genre in BOOKS:
        sub = [r for r in cand_records if r["genre"] == genre]
        if sub:
            s = rng.choice(sub)
            print(f"\n--- [{s['book']}] {s['id']} ({s['chars']} chars, quotes={s['quotes']}) ---")
            print(s["text"][:320])


if __name__ == "__main__":
    main()
