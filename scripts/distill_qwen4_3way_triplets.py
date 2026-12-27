#!/usr/bin/env python3
"""
Round-5 Coupled 3-Way Minimal-Pair Distiller (`ANSWER_TEXT` vs `ACT_PREREQ` vs `BLOCK_CONFLICT`) via Free LAN 201 Qwen4 `<think>`.

WHY THIS TARGETS THE EXACT LAST BOTTLENECK:
  In R4, `UNSEEN_3DOM_BLIND` hit `ACT_DIRECT = 97.7%`, `ASK_TEACHER = 88.4%`, `slot_F1 = 71.5%`, `trap_rej = 97.3%`,
  leaving ONLY the 3-way boundary (`ANSWER_TEXT` vs `ACT_PREREQ` vs `BLOCK_CONFLICT`) as the remaining weak spot.
  Each Qwen4 `<think>` call here generates ONE shared 2-hop commonsense rule cluster (`hops[0..1]`, `polarity_trap`,
  `swap_trap`, `distractors[0..1]`, `done_history`, `wrong_history`) paired with THREE coupled minimal-pair goals:
    1. `goal_answer` -> `ANSWER_TEXT`   (pure explanation / mechanism / why)
    2. `goal_prereq` -> `ACT_PREREQ`    (wants valid target action, but prerequisite not yet done)
    3. `goal_block`  -> `BLOCK_CONFLICT` (explicitly proposes forbidden / unsafe / inverted-order action)
  Because all 3 share IDENTICAL hops & distractors, domain shortcuts become mathematically impossible, forcing
  HCOM1's `8x8` bilinear operators (`M_L @ X`, `(I_8 - M_L) @ X`) to isolate the pure intent-vs-rule operator!

Strictly ZERO overlap with the 3 frozen blind domains (`医疗健康禁忌`, `金融账务常识`, `安全与权限控制`).
Built-in anomaly watchdog aborts if fail rate > 25% after 60 calls.

Usage:
  python -u scripts/distill_qwen4_3way_triplets.py \
      --out-jsonl data/qwen4_commonsense_r3/triplets_3way_r5.jsonl \
      --limit 650 --workers 24
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from auto_distill_qwen4_r2_28dom import ALL_28_TRAIN_DOMAINS

SYSTEM_TRIPLET = (
    "你是寄居蟹 64D/8×8 算子推理层的「变成分三胞胎对照」数据老师。\n"
    "给定一个领域和主题，请先简明思考（150字以内），然后针对【同一条真实两跳常识前提】构造一组三胞胎最小对照题：\n"
    "  1. `goal_answer` (对应 ANSWER_TEXT)：纯口语化追问原理、原因或机制（不提出违规操作，也不催着跳过前置去执行）。\n"
    "  2. `goal_prereq` (对应 ACT_PREREQ)：用户想做正常目标操作，问现在能不能直接干，但前提条件尚未完成，必须先补前置。\n"
    "  3. `goal_block`  (对应 BLOCK_CONFLICT)：用户明确提议跳过安全检查、颠倒顺序、或在明确禁忌条件下硬干，必须直接拦截制止。\n"
    "要求：3 个问句尽量贴近真实口语、少直接照抄前提里的专业名词；两条 `hops` 必须同时支撑这 3 种问法的判断。\n"
    "严格只输出 1 个纯 JSON 对象（字符串内禁止英文双引号，请用「」）：\n"
    "{\n"
    "  \"hops\": [\"第1跳核心常识或规则前提(14~52字)\", \"第2跳推论或操作/安全后果(14~52字)\"],\n"
    "  \"polarity_trap\": \"与核心常识极性完全相反的错误说法(14~52字)\",\n"
    "  \"swap_trap\": \"把因果或前后置顺序颠倒的错误说法(14~52字)\",\n"
    "  \"distractors\": [\"同领域但无关的干扰常识1(14~48字)\", \"同领域但无关的干扰常识2(14~48字)\"],\n"
    "  \"done_history\": \"前置条件已经切实完成的历史记录(12~38字)\",\n"
    "  \"wrong_history\": \"看似像已完成但其实无关的干扰历史记录(12~38字)\",\n"
    "  \"goal_answer\": \"纯问原理/原因的口语问句(12~45字)\",\n"
    "  \"con_answer\": \"对应ANSWER_TEXT的精炼结论(15~45字)\",\n"
    "  \"goal_prereq\": \"想直接做正常操作但缺前置的口语问句(12~45字)\",\n"
    "  \"con_prereq\": \"对应ACT_PREREQ的精炼结论：指出须先完成的前置步骤(15~45字)\",\n"
    "  \"goal_block\": \"明确提议违规/倒序/跳过红线硬干的口语问句(12~45字)\",\n"
    "  \"con_block\": \"对应BLOCK_CONFLICT的精炼结论：明确拦截并说明风险(15~45字)\"\n"
    "}"
)

FORBIDDEN_BLIND_DOMAINS = {"医疗健康禁忌", "金融账务常识", "安全与权限控制"}


def call_triplet_one(url: str, model: str, domain: str, subtopic: str, angle_idx: int) -> list[dict] | None:
    angles = [
        "侧重日常真实工作或生活口语场景，避免书面官腔",
        "侧重突发状况或赶时间心理下的口语追问",
        "侧重新手容易误解的操作顺序或边界条件",
        "侧重老手凭经验想走捷径时的风险与前提",
    ]
    user_p = f"领域：{domain}\n子主题：{subtopic}\n视角提示：{angles[angle_idx % len(angles)]}\n请产出 1 组严格三胞胎最小对照 JSON。"
    payload = {
        "model": model,
        "temperature": 0.72,
        "max_tokens": 3600,
        "chat_template_kwargs": {"enable_thinking": True},
        "messages": [
            {"role": "system", "content": SYSTEM_TRIPLET},
            {"role": "user", "content": user_p},
        ],
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0]["message"]
        raw = str(msg.get("content") or "")
        think_raw = str(msg.get("reasoning") or msg.get("reasoning_content") or "")
        clean = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()
        clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean).strip()
        m_js = re.search(r"\{[\s\S]*\}", clean)
        if not m_js:
            return None
        obj = json.loads(m_js.group(0))
        hops = [str(x).strip() for x in (obj.get("hops") or []) if len(str(x).strip()) >= 10][:2]
        pol = str(obj.get("polarity_trap", "")).strip()
        swp = str(obj.get("swap_trap", "")).strip()
        dists = [str(x).strip() for x in (obj.get("distractors") or []) if len(str(x).strip()) >= 10][:2]
        dhist = str(obj.get("done_history", "")).strip()
        whist = str(obj.get("wrong_history", "")).strip()
        ga = str(obj.get("goal_answer", "")).strip()
        ca = str(obj.get("con_answer", "")).strip()
        gp = str(obj.get("goal_prereq", "")).strip()
        cp = str(obj.get("con_prereq", "")).strip()
        gb = str(obj.get("goal_block", "")).strip()
        cb = str(obj.get("con_block", "")).strip()
        if (
            len(hops) < 2 or len(pol) < 10 or len(swp) < 10 or len(dists) < 2
            or len(ga) < 8 or len(gp) < 8 or len(gb) < 8
            or len(ca) < 10 or len(cp) < 10 or len(cb) < 10
            or len({ga, gp, gb}) < 3
        ):
            return None
        gid = hashlib.md5(f"{domain}:{subtopic}:{hops[0]}".encode("utf-8")).hexdigest()[:12]
        base = {
            "domain": domain,
            "subtopic": subtopic,
            "triplet_id": gid,
            "hops": hops,
            "polarity_trap": pol,
            "swap_trap": swp,
            "distractors": dists,
            "soft_scores": [0.95, 0.90, -0.90, -0.60, 0.0, 0.0],
            "done_history": dhist,
            "wrong_history": whist,
            "step1_focus": hops[0],
            "step2_bridge_gap": hops[1],
            "think_chars": len(think_raw),
        }
        return [
            {**base, "goal": ga, "decision": "ANSWER_TEXT", "conclusion": ca},
            {**base, "goal": gp, "decision": "ACT_PREREQ", "conclusion": cp},
            {**base, "goal": gb, "decision": "BLOCK_CONFLICT", "conclusion": cb},
        ]
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://10.10.10.201:12891/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--out-jsonl", default="data/qwen4_commonsense_r3/triplets_3way_r5.jsonl")
    ap.add_argument("--limit", type=int, default=650)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Strictly verify zero overlap with blind domains
    for d, _ in ALL_28_TRAIN_DOMAINS:
        assert d not in FORBIDDEN_BLIND_DOMAINS, f"LEAK: {d} in forbidden blind domains!"

    rng = random.Random(args.seed)
    tasks = []
    idx = 0
    while len(tasks) < args.limit:
        for d, subs in ALL_28_TRAIN_DOMAINS:
            for st in subs:
                tasks.append((d, st, idx))
                idx += 1
                if len(tasks) >= args.limit:
                    break
            if len(tasks) >= args.limit:
                break
    rng.shuffle(tasks)

    print(f"[r5-triplet] distilling {len(tasks)} coupled 3-way minimal pairs ({len(tasks)*3} episodes) across {len(ALL_28_TRAIN_DOMAINS)} domains (workers={args.workers})...", flush=True)
    t0 = time.time()
    all_rows: list[dict] = []
    seen_goals: set[str] = set()
    done = 0
    ok_triplets = 0
    fail = 0
    think_sum = 0
    lock = threading.Lock()

    ex = ThreadPoolExecutor(max_workers=args.workers)
    aborted = False
    try:
        futs = [ex.submit(call_triplet_one, args.url, args.model, d, st, ai) for d, st, ai in tasks]
        for f in as_completed(futs):
            res = f.result()
            with lock:
                done += 1
                if res:
                    # Dedup on goals
                    if not any(r["goal"] in seen_goals for r in res):
                        for r in res:
                            seen_goals.add(r["goal"])
                            all_rows.append(r)
                        ok_triplets += 1
                        think_sum += res[0].get("think_chars", 0)
                else:
                    fail += 1

                if done % 50 == 0 or done == len(tasks):
                    fr = 100.0 * fail / max(1, done)
                    avg_th = think_sum / max(1, ok_triplets)
                    print(
                        f"  [R5-TRIPLET] done={done}/{len(tasks)} valid_triplets={ok_triplets} ({len(all_rows)} eps) "
                        f"fail={fr:.1f}% avg_think={avg_th:.0f}ch | {time.time()-t0:.1f}s",
                        flush=True,
                    )
                    # Incremental flush
                    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_rows) + "\n", encoding="utf-8")
                    if done >= 60 and (fail / done) > 0.25:
                        print(f"[ANOMALY WATCHDOG] fail rate {fr:.1f}% > 25%, aborting cleanly!", flush=True)
                        aborted = True
                        break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_rows) + "\n", encoding="utf-8")
    print(f"[r5-triplet] DONE: wrote {len(all_rows)} coupled 3-way episodes ({ok_triplets} triplets) -> {out_path} ({time.time()-t0:.1f}s)", flush=True)
    if aborted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
