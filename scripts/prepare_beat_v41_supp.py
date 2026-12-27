#!/usr/bin/env python3
"""
Build supplemental v4.1 clean beat sources (zero-leakage) focusing on the exact
weak spots observed in v4:
  1. Short decisive / closing turns (2-9 chars) from real `DialogSum-zh` dialogues
  2. Diverse `开场` / `自转矛盾` / `反驳对方` / `回扣开场` beats (never repeating `一开口便`)
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import List

import pyarrow.parquet as pq

ROOT = Path(r"d:\project\bert-simple")
PARQUET = ROOT / "data/chinese_open/dialogue_retell/dialogsum_zh/train.parquet"
OUT = ROOT / "data/chinese_open/storyteller_v41_supp_src.jsonl"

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
    "弃城",
]
FORBIDDEN_SPK = {"曹仁", "曹洪", "小李", "老张", "阿明", "小华", "刘邦", "项羽", "韩信", "司马迁", "徐光启"}
BAD_TURN_RE = re.compile(r"·|我叫|史密斯|霍金斯|玛丽|约翰|桑迪|汤姆|杰克|迈克|戴维|鲍勃|彼得|艾丽丝|布朗|帕克|瑞奇")
SURNAMES = list("赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔严华金魏陶姜戚谢邹喻柏水窦章云苏潘葛范彭郎鲁韦昌马苗凤花方俞任袁柳唐罗薛伍余米贝姚孟顾侯邵黄")
GIVEN1 = list("明华强伟芳娜敏静磊军洋勇艳杰娟涛超秀霞平刚桂英宇浩轩然晨阳泽航欣悦雪雨瑶婷思语诺")
GIVEN2 = list("远辉峰林海山川波文武安宁康乐顺达志成建国荣庆兴盛忠孝信义")
PREFIX_ROLE = ["老", "小", "阿", "大"]


def make_name_pool(rng: random.Random) -> List[str]:
    names = set()
    for _ in range(1500):
        m = rng.random()
        s = rng.choice(SURNAMES)
        if m < 0.65:
            nm = s + rng.choice(GIVEN1)
        elif m < 0.85:
            nm = s + rng.choice(GIVEN1) + rng.choice(GIVEN2)
        else:
            nm = rng.choice(PREFIX_ROLE) + s
        if nm not in FORBIDDEN_SPK and len(nm) in (2, 3):
            names.add(nm)
    return sorted(names)


def has_leak(s: str) -> bool:
    return any(k in s for k in HOLDOUT)


def clean_turn(t: str) -> str:
    return re.sub(r"\s+", "", t.strip()).replace("?", "？").replace("!", "！")


def main() -> None:
    rng = random.Random(20261227)
    pool = make_name_pool(rng)
    table = pq.read_table(PARQUET)
    dlgs = table["dialogue"].to_pylist()
    idxs = list(range(len(dlgs)))
    rng.shuffle(idxs)

    short_turns = []
    open_turns = []
    mid_turns = []

    for di in idxs:
        raw = str(dlgs[di] or "")
        if not raw or has_leak(raw) or BAD_TURN_RE.search(raw):
            continue
        parsed = []
        ok = True
        for ln in raw.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            m = re.match(r"^#(?:人物|Person)(\d+)#\s*[:：]\s*(.+)$", ln)
            if not m:
                ok = False
                break
            utt = clean_turn(m.group(2))
            if "#人物" in utt or "#Person" in utt:
                ok = False
                break
            parsed.append((m.group(1), utt))
        if not ok or len(parsed) < 3 or len(parsed) > 16:
            continue
        pids = sorted(set(p for p, _ in parsed))
        if len(pids) != 2:
            continue
        a, b = rng.sample(pool, 2)
        pmap = {pids[0]: a, pids[1]: b}
        t0_spk, t0_utt = pmap[parsed[0][0]], parsed[0][1]

        for ti, (pid, utt) in enumerate(parsed):
            spk = pmap[pid]
            prev_spk = pmap[parsed[ti - 1][0]] if ti > 0 else ""
            prev_utt = parsed[ti - 1][1] if ti > 0 else ""
            rec = {
                "kind": "supp_v41",
                "dlg_id": f"ds41_{di}",
                "turn_idx": ti,
                "n_turns": len(parsed),
                "spk": spk,
                "prev_spk": prev_spk,
                "t0_spk": t0_spk,
                "prev_utt": prev_utt,
                "t0_utt": t0_utt,
                "utt": utt,
            }
            if 2 <= len(utt) <= 9 and ti > 0:
                if len(short_turns) < 1200:
                    short_turns.append(rec)
            elif ti == 0 and 12 <= len(utt) <= 85:
                if len(open_turns) < 800:
                    open_turns.append(rec)
            elif ti >= 1 and 12 <= len(utt) <= 85 and ti == len(parsed) - 1:
                if len(mid_turns) < 1200:
                    mid_turns.append(rec)
        if len(short_turns) >= 1200 and len(open_turns) >= 800 and len(mid_turns) >= 1200:
            break

    all_recs = short_turns + open_turns + mid_turns
    with OUT.open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"DONE -> {OUT}: short={len(short_turns)} open={len(open_turns)} last={len(mid_turns)} total={len(all_recs)}")


if __name__ == "__main__":
    main()
