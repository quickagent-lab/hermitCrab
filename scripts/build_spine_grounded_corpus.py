#!/usr/bin/env python3
"""
HermitCrab V2 · Spine-Anchored Grounded Realizer Corpus Builder
===============================================================
Solves TWO root causes exposed by the 5-way dual-mouth A/B experiment:
  1. Thin `[outline -> 150-char essay]` FORCED 25M-78M mouths to hallucinate unprovided facts.
  2. Flat bullet lists made multi-relation answers choppy ("各是各句，你说你的，他说他的").

Instead, builds 100% self-supervised pairs directly from our ALREADY-CLEAN pre-LLM human corpus
(`pure_human_writing_corpus/stage_a_prose.txt.gz` — ZERO Wikipedia, ZERO AI clichés, ZERO new downloads):
  - **Task 1 `[事实成文]`** (Grounded Fact-Chain Weaving):
    Splits a genuine 2-4 sentence human paragraph into atomic clauses (stripping surface discourse
    markers so the model learns to weave & smooth them back into the exact coherent paragraph with
    ZERO invented facts!).
  - **Task 2 `[关系成文]`** (Spine + Explicit Relation Tags -> Unified Dialogue/Prose):
    Detects natural human discourse relations (`因果 / 转折 / 递进 / 条件 / 总结 / 对比`), strips
    the connective keyword, attaches an explicit relation tag (`1→2[转折]`), and trains the mouth
    to **weave the reasoning relation RIGHT INTO the conversation/event spine**!
  - **Task 3 `[忠实压缩]`** (Faithful Lead/Extractive-Smooth Summary, replacing aggressive LCSTS titles):
    Keeps complete-predicate faithful summaries (ratio 0.30-0.72), zero clickbait truncation!
  - **Task 4 `[对话主干]`** (Real Multi-Turn Quoted Dialogue / Narrative Spine Weaving):
    Extracts paragraphs containing quoted speech or multi-turn speaker actions (like Cao Ren / Cao Hong!)
    so the mouth learns to keep speakers' conversation as the backbone while integrating inferred state.
"""

import argparse
import gzip
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SENT_SPLIT_RE = re.compile(r"(?<=[。！？；])")

# Natural Chinese connective -> abstract relation type (for stripping & tagging — NEVER rule-based inference!)
RELATION_PATTERNS: List[Tuple[str, List[str]]] = [
    ("转折", ["但是，", "但是", "然而，", "然而", "可是，", "可是", "不过，", "不过", "却仍然", "却依然", "却"]),
    ("因果", ["因此，", "因此", "所以，", "所以", "于是，", "于是", "因而，", "因而", "故而", "导致"]),
    ("递进", ["而且，", "而且", "并且，", "并且", "甚至", "更何况", "不仅如此，", "不仅如此"]),
    ("条件", ["如果", "只要", "只有", "一旦", "既然"]),
    ("总结", ["总之，", "总之", "由此可见，", "由此可见", "归根结底，", "归根结底", "可见，", "可见"]),
    ("对比", ["相反，", "相反", "另一方面，", "另一方面", "相比之下，", "相比之下", "而实际上"]),
]

# Light surface markers stripped in Task 1 `[事实成文]` so the model actively restores cohesion
SURFACE_MARKERS = (
    "但是，", "然而，", "可是，", "不过，", "因此，", "所以，", "于是，",
    "而且，", "并且，", "此外，", "另外，", "同时，", "接着，", "随后，",
    "首先，", "其次，", "最后，", "总之，", "其实，", "事实上，",
)

# Strictly guard held-out evaluation topics
HELDOUT_GUARD = (
    "减少浪费与保护环境", "随手关灯和少用一次性用品", "坚持的力量", "阅读的意义",
    "城郊湿地公园", "防汛抢排", "低洼道路积水严重", "抽水泵车抢排",
    "曹仁", "南郡", "彝陵失守", "徐光启", "几何原本", "利玛窦",
)


def split_sents(text: str) -> List[str]:
    return [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]


def strip_leading_markers(sent: str) -> str:
    s = sent.strip()
    changed = True
    while changed:
        changed = False
        for m in SURFACE_MARKERS:
            if s.startswith(m) and len(s) > len(m) + 4:
                s = s[len(m):].strip()
                changed = True
    return s


def extract_topic(text: str) -> str:
    c = re.split(r"[，。！？；：“”]", text)
    c = [x.strip() for x in c if len(x.strip()) >= 3]
    if not c:
        return ""
    head = c[0]
    for pfx in ("在", "当", "随着", "因为", "由于", "虽然", "如果", "今天", "昨天", "日前", "近日"):
        if head.startswith(pfx) and len(head) > len(pfx) + 3:
            head = head[len(pfx):]
    if len(head) > 12:
        # Don't slice inside a trailing digit or Latin run
        head = re.sub(r"[0-9A-Za-z.]+$", "", head[:12])
    return head.strip("，。：、 ")


def detect_and_strip_relations(sents: List[str]) -> Tuple[List[str], List[str]]:
    """Strip explicit connectives at sentence starts and record exact `i→j[REL]` tags."""
    cleaned: List[str] = []
    rel_tags: List[str] = []
    for idx, raw in enumerate(sents):
        s = raw.strip()
        found_rel: Optional[str] = None
        if idx > 0:
            for rel_name, cues in RELATION_PATTERNS:
                for cue in cues:
                    if s.startswith(cue) and len(s) > len(cue) + 5:
                        found_rel = rel_name
                        s = s[len(cue):].lstrip("，、 ")
                        break
                if found_rel:
                    break
        cleaned.append(s.rstrip("。"))
        if found_rel:
            rel_tags.append(f"{idx}→{idx+1}[{found_rel}]")
    return cleaned, rel_tags


def build_clause_level_rel(para: str) -> Optional[Tuple[str, str]]:
    """Build a crisp 2-3 clause `[关系成文]` pair directly from a multi-clause sentence."""
    for s in split_sents(para):
        if not (28 <= len(s) <= 130):
            continue
        for rel_name, cues in RELATION_PATTERNS:
            for cue in cues:
                if cue in ("却", "而实际上", "导致") and len(cue) == 1:
                    pos = s.find(cue)
                    if pos >= 6 and pos + len(cue) + 6 <= len(s):
                        # Only split on clean clause boundary or mid-sentence pivot
                        left = s[:pos].rstrip("，、； ")
                        right = s[pos + len(cue):].lstrip("，、； ").rstrip("。")
                        if 6 <= len(left) <= 50 and 6 <= len(right) <= 50:
                            src = f"[关系成文] 主干:{left} → {right} | 关系:1→2[{rel_name}]"
                            return src, s
                else:
                    needle = f"，{cue}"
                    pos = s.find(needle)
                    if pos >= 6 and pos + len(needle) + 6 <= len(s):
                        left = s[:pos].strip()
                        right = s[pos + len(needle):].lstrip("，、； ").rstrip("。")
                        if 6 <= len(left) <= 55 and 6 <= len(right) <= 55:
                            src = f"[关系成文] 主干:{left} → {right} | 关系:1→2[{rel_name}]"
                            return src, s
    return None


def is_clean_para(s: str) -> bool:
    if not (45 <= len(s) <= 280):
        return False
    if any(g in s for g in HELDOUT_GUARD):
        return False
    # Filter obvious broken quote-punct glitches spotted during visual audit
    if "：“。" in s or "。”。" in s or s.count("“") != s.count("”"):
        return False
    if s.count("……") >= 2:
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-gz", type=str, default="checkpoints/pure_human_writing_corpus/stage_a_prose.txt.gz")
    ap.add_argument("--out-dir", type=str, default="checkpoints/spine_grounded_corpus")
    ap.add_argument("--max-sft", type=int, default=120000)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    src_gz = Path(args.src_gz)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, str]] = []
    counts: Counter = Counter()

    def push(task: str, src: str, tgt: str) -> None:
        if len(src) >= 440 or len(tgt) < 16 or len(tgt) >= 320:
            return
        rows.append({"task": task, "src": src, "tgt": tgt})
        counts[task] += 1

    # Stream clean pure-human paragraphs
    with gzip.open(src_gz, "rt", encoding="utf-8") as f:
        paras = [ln.strip() for ln in f if ln.strip()]
    rng.shuffle(paras)

    for para in paras:
        if not is_clean_para(para):
            continue
        sents = split_sents(para)
        if len(sents) < 2:
            continue
        topic = extract_topic(sents[0])
        if len(topic) < 3:
            continue

        # Task 1: `[事实成文]` — ALL facts supplied (stripped of surface markers, sometimes mildly shuffled!)
        # Teaches smooth weaving & ZERO hallucination!
        if 2 <= len(sents) <= 5 and len(para) <= 230 and rng.random() < 0.42:
            facts = [strip_leading_markers(s).rstrip("。") for s in sents]
            if all(len(x) >= 6 for x in facts):
                if len(facts) >= 3 and rng.random() < 0.25:
                    # Mild reorder teaching coherence repair WITHOUT inventing facts
                    order = list(range(len(facts)))
                    i_sw = rng.randint(0, len(order) - 2)
                    order[i_sw], order[i_sw + 1] = order[i_sw + 1], order[i_sw]
                    fact_in = [facts[k] for k in order]
                    task_name = "fact_weave_reorder"
                else:
                    fact_in = facts
                    task_name = "fact_weave"
                src = f"[事实成文] 主题:{topic} | 事实:{'；'.join(fact_in)}"
                push(task_name, src, para)

        # Task 2A: Sentence-level `[关系成文]` (spine + explicit relation tags -> unified prose!)
        if 2 <= len(sents) <= 4 and len(para) <= 240:
            cleaned, rel_tags = detect_and_strip_relations(sents)
            if rel_tags and all(len(x) >= 6 for x in cleaned):
                src = (
                    f"[关系成文] 主题:{topic} | 主干:{' → '.join(cleaned)} "
                    f"| 关系:{'，'.join(rel_tags)}"
                )
                push("relation_weave_sent", src, para)

        # Task 2B: Clause-level `[关系成文]` (crisp pivot weaving, teaches 转折/因果/递进/条件!)
        pair = build_clause_level_rel(para)
        if pair:
            push("relation_weave_clause", pair[0], pair[1])

        # Task 3: `[对话主干]` — Genuine quoted speech spine (avoid scare-quoted nouns like `“布拉万”`)
        if (
            "“" in para
            and "”" in para
            and re.search(r"(说|道|问|答|喊|笑|叹|表示|认为|称|提醒|强调|回应)[：:，,]*“", para)
            and 2 <= len(sents) <= 4
            and len(para) <= 250
            and rng.random() < 0.70
        ):
            cleaned, rel_tags = detect_and_strip_relations(sents)
            rel_part = f" | 关系:{'，'.join(rel_tags)}" if rel_tags else ""
            src = f"[对话成文] 主题:{topic} | 主干:{' → '.join(cleaned)}{rel_part}"
            push("dialogue_spine", src, para)

        # Task 4: `[忠实摘要]` — Complete-sentence faithful compression (skip radio/news datelines)
        if len(sents) >= 3 and rng.random() < 0.35 and not re.match(r"^(?:中广网|新华社|中新网|人民网|央视网|本报)", sents[0]):
            # Take complete informative lead sentence (or first + last if very short)
            cand = sents[0]
            if len(cand) < 22 and len(sents) >= 2:
                cand = sents[0] + sents[1]
            ratio = len(cand) / max(1, len(para))
            if 0.28 <= ratio <= 0.68 and 20 <= len(cand) <= 105:
                src = f"[总结]基于给定的文本，生成一个短文本摘要。\n{para}"
                push("summary_faithful", src, cand)

    # Down-balance so all 4 capabilities get crisp signal (prevent summary or clause dominating)
    by_task: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    for k in by_task:
        rng.shuffle(by_task[k])

    caps = {
        "fact_weave": 26000,
        "fact_weave_reorder": 12000,
        "relation_weave_sent": 24000,
        "relation_weave_clause": 18000,
        "dialogue_spine": 16000,
        "summary_faithful": 16000,
    }
    balanced: List[Dict[str, str]] = []
    final_counts: Dict[str, int] = {}
    for t, cap in caps.items():
        pick = by_task.get(t, [])[:cap]
        balanced.extend(pick)
        final_counts[t] = len(pick)

    rng.shuffle(balanced)
    if len(balanced) > args.max_sft:
        balanced = balanced[: args.max_sft]
    n_val = min(1500, max(500, len(balanced) // 60))
    val_rows = balanced[:n_val]
    tr_rows = balanced[n_val:]

    with gzip.open(out_dir / "spine_sft_train.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in tr_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with gzip.open(out_dir / "spine_sft_valid.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    samples = {t: by_task[t][:2] for t in caps if by_task.get(t)}
    stats = {
        "raw_counts": dict(counts),
        "balanced_counts": final_counts,
        "train": len(tr_rows),
        "valid": len(val_rows),
        "samples": samples,
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Built spine-grounded corpus -> {out_dir}")
    print(f"Train={len(tr_rows)} | Valid={len(val_rows)} | Balanced={final_counts}")


if __name__ == "__main__":
    main()
