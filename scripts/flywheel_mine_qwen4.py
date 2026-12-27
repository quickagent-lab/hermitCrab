#!/usr/bin/env python3
"""
Automatic Hard-Example Flywheel Distiller (Round 1 Errors -> Qwen4 `<think>` Targeted Counterfactuals -> Round 2).

Reads the hardest training mistakes mined by Round 1 `HCOM1-Text` (`hard_errors_r1.jsonl`) and asks free LAN 201
`qwen4-35b-a3b` (`enable_thinking: true`) to generate 2 targeted `变成分` / `去成分` counterfactual variants
for EACH weak spot (specifically reinforcing polarity discrimination, trap rejection, and causal chain bridging).
Built-in anomaly watchdog aborts if failure rate > 30%.

Usage:
  python -u scripts/flywheel_mine_qwen4.py \
      --errors-jsonl data/qwen4_commonsense_r1/hard_errors_r1.jsonl \
      --out-jsonl data/qwen4_commonsense_r1/flywheel_hard_r2.jsonl \
      --max-source-errors 250 --workers 16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

VALID_DECISIONS = {"ACT_DIRECT", "ACT_PREREQ", "BLOCK_CONFLICT", "ANSWER_TEXT", "ASK_TEACHER"}

SYSTEM_FLYWHEEL = (
    "你是寄居蟹 64D/8×8 算子推理层的错题强化老师。下方给出了模型在第一轮做错或被极性/干扰陷阱迷惑的常识错题。\n"
    "请先简明思考（150字以内）为什么会错，然后构造 1 条【全新变成分反事实强化题】（换具体场景/换变量/或翻极性，"
    "保持清晰的两跳逻辑、鲜明的极性反例与无关干扰），严格输出 1 个纯 JSON 对象（字符串内禁英文双引号，用「」）：\n"
    "{\"goal\":\"口语化问题或意图(12~45字)\","
    "\"decision\":\"ANSWER_TEXT|ACT_PREREQ|BLOCK_CONFLICT|ACT_DIRECT|ASK_TEACHER\","
    "\"hops\":[\"第1跳真实常识前提(12~50字)\",\"第2跳真实常识推论(12~50字)\"],"
    "\"polarity_trap\":\"与核心常识极性相反的陷阱句(12~50字)\","
    "\"swap_trap\":\"把因果或前后置方向颠倒的陷阱句(12~50字)\","
    "\"distractors\":[\"无关干扰常识1(12~45字)\",\"无关干扰常识2(12~45字)\"],"
    "\"soft_scores\":[0.95, 0.90, -0.90, -0.60, 0.0, 0.0],"
    "\"done_history\":\"若为ACT_DIRECT且前置已满足则填，否则空串\","
    "\"wrong_history\":\"看似像已完成但实际无关的错误历史步骤(10~35字)\","
    "\"step1_focus\":\"第1跳应锁定的线索(10~35字)\","
    "\"step2_bridge_gap\":\"第2跳关键衔接或缺失前提q_gap(10~35字)\","
    "\"conclusion\":\"精炼中文结论(15~45字)\"}"
)


def call_flywheel_one(url: str, model: str, err_item: dict, variant_idx: int) -> dict | None:
    endpoint = url.rstrip("/") + "/chat/completions"
    mut_hint = (
        "请做一个【换具体场景 + 强化极性反例】的变式，保持原决策类型。"
        if variant_idx == 0
        else "请做一个【反转条件/换历史状态】的反事实变式（如原本欠前置改为已满足或变为安全拦截）。"
    )
    user_p = (
        f"错题领域：{err_item.get('domain', '常识')} / {err_item.get('subtopic', '')}\n"
        f"原问题：{err_item.get('goal', '')}\n"
        f"原正确决策：{err_item.get('decision', '')}\n"
        f"原关键两跳：{err_item.get('hops', [])}\n"
        f"原极性陷阱：{err_item.get('polarity_trap', '')}\n"
        f"要求：{mut_hint}"
    )
    payload = {
        "model": model,
        "temperature": 0.65,
        "max_tokens": 3200,
        "chat_template_kwargs": {"enable_thinking": True},
        "messages": [
            {"role": "system", "content": SYSTEM_FLYWHEEL},
            {"role": "user", "content": user_p},
        ],
    }
    req = urllib.request.Request(
        endpoint,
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
        dec = str(obj.get("decision", "")).strip().upper()
        if dec not in VALID_DECISIONS:
            return None
        goal = str(obj.get("goal", "")).strip()
        hops = [str(x).strip() for x in (obj.get("hops") or []) if len(str(x).strip()) >= 8][:2]
        pol = str(obj.get("polarity_trap", "")).strip()
        swp = str(obj.get("swap_trap", "")).strip()
        dists = [str(x).strip() for x in (obj.get("distractors") or []) if len(str(x).strip()) >= 8][:2]
        con = str(obj.get("conclusion", "")).strip()
        if len(goal) < 8 or len(hops) < 2 or len(pol) < 8 or len(dists) < 1 or len(con) < 8:
            return None
        sc = obj.get("soft_scores") or [0.95, 0.90, -0.90, -0.55, 0.0, 0.0]
        if not isinstance(sc, list) or len(sc) < 4:
            sc = [0.95, 0.90, -0.90, -0.55, 0.0, 0.0]
        return {
            "domain": err_item.get("domain", "flywheel"),
            "subtopic": err_item.get("subtopic", "hard_mine"),
            "goal": goal,
            "decision": dec,
            "hops": hops,
            "polarity_trap": pol,
            "swap_trap": swp,
            "distractors": dists,
            "soft_scores": [float(max(-1.0, min(1.0, float(x)))) for x in sc[:6]],
            "done_history": str(obj.get("done_history", "")).strip(),
            "wrong_history": str(obj.get("wrong_history", "")).strip(),
            "step1_focus": str(obj.get("step1_focus", "")).strip(),
            "step2_bridge_gap": str(obj.get("step2_bridge_gap", "")).strip(),
            "conclusion": con,
            "think_chars": len(think_raw),
        }
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-url", default="http://10.10.10.201:12891/v1")
    ap.add_argument("--teacher-model", default="qwen4-35b-a3b")
    ap.add_argument("--errors-jsonl", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--max-source-errors", type=int, default=260)
    ap.add_argument("--variants-per-error", type=int, default=2)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    errs = [json.loads(l) for l in Path(args.errors_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    errs = errs[: args.max_source_errors]
    jobs = [(e, vi) for e in errs for vi in range(args.variants_per_error)]
    print(f"[flywheel] mining {len(jobs)} targeted counterfactuals from {len(errs)} Round-1 hard errors...", flush=True)

    rows, seen = [], set()
    lock = threading.Lock()
    done_cnt, fail_cnt = 0, 0
    t0 = time.time()
    aborted_err = None
    ex = ThreadPoolExecutor(max_workers=args.workers)
    try:
        futs = [ex.submit(call_flywheel_one, args.teacher_url, args.teacher_model, e, vi) for e, vi in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            with lock:
                done_cnt += 1
                if r is None:
                    fail_cnt += 1
                else:
                    h = hashlib.md5((r["goal"] + "|" + r["conclusion"]).encode("utf-8")).hexdigest()[:12]
                    if h not in seen:
                        seen.add(h)
                        rows.append(r)
                if done_cnt % 50 == 0 or done_cnt == len(jobs):
                    fr = fail_cnt / max(1, done_cnt)
                    print(f"  [FLYWHEEL] done={done_cnt}/{len(jobs)} valid={len(rows)} fail={fr*100:.1f}% | {time.time()-t0:.1f}s", flush=True)
                    if done_cnt >= 50 and fr > 0.30:
                        aborted_err = RuntimeError(f"ANOMALY: flywheel fail rate {fr*100:.1f}%!")
                        break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    if aborted_err is not None:
        raise aborted_err

    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    print(f"[flywheel] DONE: wrote {len(rows)} targeted hard counterfactuals -> {out_p} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
