#!/usr/bin/env python3
"""
Step 1 of Route B: Build zero-leakage multi-turn source dialogues (random REAL Chinese names!)
for offline `Qwen3-32B` storyteller retelling.
Sources:
  - 3,200 `DialogSum-zh` multi-turn dialogues (`人物1/人物2` -> randomized real Chinese names!)
  -   800 quoted-speech / conflict narratives from `pure_human_writing_corpus/stage_a_prose.txt.gz`
  -   500 Shiji classical-history narrative paragraphs (`data/shiji/units/`? optional if present)
Strictly excludes EVERY blind eval case (`曹仁/南郡/彝陵/小李/老张/推迟上线/借伞/阿明/小华/防汛/湿地/减少浪费`).
"""

import gzip
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

REAL_NAMES = [
    "陈涛", "王敏", "林峰", "周洁", "赵强", "吴明", "郑军", "孙亮", "徐静", "刘伟",
    "张磊", "何芳", "黄俊", "马涛", "郭琳", "高鹏", "梁娜", "谢斌", "宋洁", "唐磊",
    "许浩", "韩雪", "冯亮", "邓敏", "彭飞", "曹宇", "曾静", "肖伟", "田军", "董芳",
    "袁帅", "潘悦", "蔡明", "蒋涛", "余洁", "杜磊", "叶峰", "程敏", "苏航", "魏然",
    "吕强", "丁雪", "任远", "姜琳", "姚明", "卢伟", "钟静", "崔杰", "谭敏", "廖飞",
]
ROLE_PAIRS = [
    ("甲", "乙"), ("经理", "主管"), ("队长", "副手"), ("大夫", "患者"),
    ("老师", "学生"), ("掌柜", "伙计"), ("县令", "师爷"), ("将军", "副将"),
    ("组长", "工程师"), ("船长", "大副"),
]
TAG_RE = re.compile(r"#\s*(?:Person|person|人物|说话人)\s*(\d+)\s*#")

HELDOUT_BAN = (
    "曹仁", "曹洪", "南郡", "彝陵", "小李", "老张", "核心支付", "推迟一周上线",
    "借伞", "阿明", "小华", "防汛抢排", "抽水泵车", "城郊湿地", "减少浪费",
    "随手关灯", "山路险峻", "背着药品",
)


def replace_anon_speakers(dlg: str, rng: random.Random) -> str:
    found = sorted({m.group(1) for m in TAG_RE.finditer(dlg)})
    if not found:
        return dlg
    if rng.random() < 0.72:
        chosen = rng.sample(REAL_NAMES, k=len(found))
    else:
        base = list(rng.choice(ROLE_PAIRS))
        while len(base) < len(found):
            base.append(rng.choice(REAL_NAMES))
        chosen = base[: len(found)]
    mapping = dict(zip(found, chosen))
    return TAG_RE.sub(lambda m: mapping[m.group(1)], dlg)


def main():
    rng = random.Random(20261225)
    root = Path(__file__).resolve().parent.parent
    out_p = root / "data/chinese_open/storyteller_v2_src.jsonl"
    out_p.parent.mkdir(parents=True, exist_ok=True)

    items = []

    # 1. DialogSum-zh (3,200 clean multi-turn dialogues with randomized real Chinese names!)
    tbl = pq.read_table(root / "data/chinese_open/dialogue_retell/dialogsum_zh/train.parquet")
    dlgs = tbl["dialogue"].to_pylist()
    topics = tbl["topic"].to_pylist()
    idxs = list(range(len(dlgs)))
    rng.shuffle(idxs)
    n_ds = 0
    for i in idxs:
        raw = str(dlgs[i] or "").strip()
        topic = str(topics[i] or "").strip()
        if not raw or any(b in raw for b in HELDOUT_BAN):
            continue
        lines = [ln.strip() for ln in raw.split("\n") if ln.strip()]
        if not (3 <= len(lines) <= 12):
            continue
        txt = " / ".join(lines)
        if len(txt) > 360 or len(txt) < 40:
            continue
        txt = replace_anon_speakers(txt, rng)
        # Verify zero leftover anonymous tags
        if "#" in txt:
            continue
        items.append({"kind": "dialogue", "topic": topic, "source": txt})
        n_ds += 1
        if n_ds >= 3200:
            break

    # 2. Pure-human quoted speech / conflict narratives (800 items)
    n_nh = 0
    with gzip.open(root / "data/chinese_open/pure_human_writing/stage_a_prose.txt.gz", "rt", encoding="utf-8") as f:
        paras = [ln.strip() for ln in f if ln.strip()]
    rng.shuffle(paras)
    for p in paras:
        if any(b in p for b in HELDOUT_BAN):
            continue
        if len(p) > 320 or len(p) < 70:
            continue
        if ("“" in p and "”" in p and re.search(r"(说|道|问|答|表示|称|反对|认为|强调|决定|拒绝|同意)[：:，,]*“", p)):
            items.append({"kind": "narrative_quote", "topic": "", "source": p})
            n_nh += 1
            if n_nh >= 800:
                break

    # 3. Shiji classical-history narrative snippets (500 items, teaches古风/历史词汇 like 失守/据守/撤退/讨伐!)
    shiji_p = root / "data/shiji/sentences/shiji_sentences.txt"
    n_sj = 0
    if shiji_p.exists():
        sj_lines = [ln.strip() for ln in shiji_p.read_text(encoding="utf-8").splitlines() if 40 <= len(ln.strip()) <= 260]
        rng.shuffle(sj_lines)
        for p in sj_lines:
            if any(b in p for b in HELDOUT_BAN):
                continue
            items.append({"kind": "history_story", "topic": "", "source": p})
            n_sj += 1
            if n_sj >= 500:
                break

    rng.shuffle(items)
    with out_p.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Prepared {len(items)} zero-leakage storyteller sources -> {out_p}")
    print(f"  dialogue={n_ds} | narrative_quote={n_nh} | history_story={n_sj}")


if __name__ == "__main__":
    main()
