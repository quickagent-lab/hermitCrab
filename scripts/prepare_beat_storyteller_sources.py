#!/usr/bin/env python3
"""
Build clean single-beat storyteller source JSONL (zero-leakage) for Route B v4:
  - Input per beat binds EXACTLY ONE speaker (`spk`), plus `prev_turn` / `t0_turn` / `is_last`
    so GPU `nli_cross_512d` can dynamically assign the exact relation tag (`开场/承接/反驳对方/
    自转矛盾/回应赞同/回应接话/回扣开场/收尾决断`) without ANY hardcoded keywords!
  - Combines:
      1. Clean turns from `DialogSum-zh` (~9,000 beats, randomized 2-3 char ordinary names,
         strictly dropping mismatched foreign self-intros and antique titles)
      2. Real quoted speech beats from `books_golden/all_chunks.jsonl` (fairy tales & history)
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Dict, List

import pyarrow.parquet as pq

ROOT = Path(r"d:\project\bert-simple")
PARQUET = ROOT / "data/chinese_open/dialogue_retell/dialogsum_zh/train.parquet"
BOOKS = ROOT / "data/chinese_open/books_golden/all_chunks.jsonl"
OUT = ROOT / "data/chinese_open/storyteller_v4_beat_src.jsonl"

HOLDOUT = [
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

FORBIDDEN_SPK = {"曹仁", "曹洪", "小李", "老张", "阿明", "小华", "刘邦", "项羽", "韩信", "司马迁", "徐光启"}

BAD_TURN_RE = re.compile(r"·|我叫|史密斯|霍金斯|玛丽|约翰|桑迪|汤姆|杰克|迈克|戴维|鲍勃|彼得|艾丽丝|布朗|帕克|瑞奇")

SURNAMES = list("赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻柏水窦章云苏潘葛范彭郎鲁韦昌马苗凤花方俞任袁柳唐罗薛伍余米贝姚孟顾侯邵孟黄")
GIVEN1 = list("明华强伟芳娜敏静磊军洋勇艳杰娟涛超秀霞平刚桂英宇浩轩然晨阳泽航宇欣悦雪雨瑶婷思语诺")
GIVEN2 = list("远辉峰林海山川波文武安宁康乐顺达志成建国荣庆兴盛忠孝信义")
PREFIX_ROLE = ["老", "小", "阿", "大"]

BOOK_QUOTE_RE = re.compile(
    r"(?:^|[。！？\n；])\s*([\u4e00-\u9fff]{2,3}?)"
    r"(?:回答说|回答道|微笑着说|笑着说|大声说|小声说|急忙说|连忙说|说道|问道|答道|笑道|喊道|叹道|怒道|冷笑道|回答|命令|吩咐|回应|说|问|答|道|喊|劝|叹)"
    r"[：:]?\s*“([^”]{10,95})”"
)
BAD_SUBJ_START = set("他她它们这那你我但可却而就又也在把被让给对向从跟和与及或因为所以如果虽然于是便遂乃则且")


def make_name_pool(rng: random.Random) -> List[str]:
    names = set()
    for _ in range(1500):
        mode = rng.random()
        s = rng.choice(SURNAMES)
        if mode < 0.65:
            nm = s + rng.choice(GIVEN1)
        elif mode < 0.85:
            nm = s + rng.choice(GIVEN1) + rng.choice(GIVEN2)
        else:
            nm = rng.choice(PREFIX_ROLE) + s
        if nm not in FORBIDDEN_SPK and len(nm) in (2, 3):
            names.add(nm)
    return sorted(names)


def has_leak(text: str) -> bool:
    return any(k in text for k in HOLDOUT)


def clean_turn(t: str) -> str:
    s = re.sub(r"\s+", "", t.strip())
    s = s.replace("？", "？").replace("!", "！").replace("?", "？")
    return s.strip()


def main() -> None:
    rng = random.Random(20261226)
    name_pool = make_name_pool(rng)
    records: List[Dict] = []

    # --- 1. DialogSum-zh clean multi-turn dialogues ---
    table = pq.read_table(PARQUET)
    dialogues = table["dialogue"].to_pylist()
    topics = table["topic"].to_pylist()
    idxs = list(range(len(dialogues)))
    rng.shuffle(idxs)

    n_dlg_used = 0
    for di in idxs:
        raw = str(dialogues[di] or "")
        topic = str(topics[di] or "").strip()
        if not raw or has_leak(raw) or has_leak(topic):
            continue
        if BAD_TURN_RE.search(raw):
            continue
        raw_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        parsed = []
        ok = True
        for ln in raw_lines:
            m = re.match(r"^#(?:人物|Person)(\d+)#\s*[:：]\s*(.+)$", ln)
            if not m:
                ok = False
                break
            pid = m.group(1)
            utt = clean_turn(m.group(2))
            if "#人物" in utt or "#Person" in utt or not (10 <= len(utt) <= 105):
                continue
            parsed.append((pid, utt))
        if not ok or len(parsed) < 2 or len(parsed) > 20:
            continue
        pids = sorted(set(p for p, _ in parsed))
        if len(pids) != 2:
            continue
        # Ensure we didn't drop everything via BAD_TURN_RE
        chosen = rng.sample(name_pool, 2)
        if chosen[0] == chosen[1]:
            continue
        pmap = {pids[0]: chosen[0], pids[1]: chosen[1]}

        t0_spk, t0_utt = pmap[parsed[0][0]], parsed[0][1]
        for ti, (pid, utt) in enumerate(parsed):
            spk = pmap[pid]
            prev_spk = pmap[parsed[ti - 1][0]] if ti > 0 else ""
            prev_utt = parsed[ti - 1][1] if ti > 0 else ""
            # Also keep a short summary tag for book vs dialogue
            records.append({
                "kind": "dlg_beat",
                "dlg_id": f"ds_{di}",
                "turn_idx": ti,
                "n_turns": len(parsed),
                "spk": spk,
                "prev_spk": prev_spk,
                "t0_spk": t0_spk,
                "prev_utt": prev_utt,
                "t0_utt": t0_utt,
                "utt": utt,
            })
        n_dlg_used += 1
        if len(records) >= 8500:
            break

    n_dlg_beats = len(records)

    # --- 2. Real quoted beats from golden fairy-tale & history books ---
    book_beats = []
    if BOOKS.exists():
        with BOOKS.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                txt = r["text"]
                if has_leak(txt):
                    continue
                for m in BOOK_QUOTE_RE.finditer(txt):
                    spk = m.group(1).strip()
                    utt = m.group(2).strip()
                    if spk[0] in BAD_SUBJ_START or spk[-1] in "回说问答道喊笑叹叫劝忙地着了们大" or spk in FORBIDDEN_SPK:
                        continue
                    if any(w in spk for w in ["自己", "他们", "我们", "大家", "别人", "众人", "那个", "这个", "一个", "一位", "于是", "然后", "接着", "立刻", "突然", "但是", "可是"]):
                        continue
                    # Trim leading connector char if accidental
                    if len(spk) >= 3 and spk[0] in "与和跟向对见闻听":
                        spk = spk[1:]
                    if not (2 <= len(spk) <= 4) or not (8 <= len(utt) <= 95):
                        continue
                    if has_leak(spk) or has_leak(utt):
                        continue
                    book_beats.append({
                        "kind": f"book_{r['genre']}",
                        "dlg_id": r["id"],
                        "turn_idx": 0,
                        "n_turns": 1,
                        "spk": spk,
                        "prev_spk": "",
                        "t0_spk": spk,
                        "prev_utt": "",
                        "t0_utt": utt,
                        "utt": utt,
                    })
    rng.shuffle(book_beats)
    # Dedupe & cap at 1,800 book beats
    seen_b = set()
    kept_book = []
    for b in book_beats:
        k = (b["spk"], b["utt"][:25])
        if k in seen_b:
            continue
        seen_b.add(k)
        kept_book.append(b)
        if len(kept_book) >= 1800:
            break
    records.extend(kept_book)

    # Also synthesize ~400 crisp short single-sentence decider beats? No! Keep 100% real data, no hand templates!
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"DONE -> {OUT}")
    print(f"  DialogSum-zh: {n_dlg_used} dialogues -> {n_dlg_beats} beats")
    print(f"  Books golden: {len(kept_book)} quoted beats (total pool={len(book_beats)})")
    print(f"  TOTAL: {len(records)} beats")
    for s in rng.sample(kept_book, min(5, len(kept_book))):
        print(f"  [book sample] {s['kind']} | {s['spk']} -> {s['utt'][:60]}")


if __name__ == "__main__":
    main()
