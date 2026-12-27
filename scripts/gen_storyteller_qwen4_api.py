#!/usr/bin/env python3
"""
Generate ~14,820 zero-leakage Storyteller (`说书人`) retellings using the user's
self-hosted local `qwen4-35b-a3b` endpoint (`http://127.0.0.1:12891/v1/chat/completions`).
Streaming append with polite concurrency (16 workers) and zero external API calls.
"""
import argparse
import concurrent.futures as cf
import json
import re
import threading
import time
import urllib.request
from pathlib import Path

SYS_PROMPT = (
    "你是一位严守事实的中文“说书人”。请把下面这段原始对话或引语故事，用流畅自然的第三人称白话讲清楚。\n"
    "要求：\n"
    "1. 彻底去掉对话引号，不照搬台词稿，也绝不要用“人物1/人物2”等代号，必须准确保留输入里的每一个真实人名与称呼（谁说了哪句绝不能张冠李戴！）；\n"
    "2. 忠实交代来龙去脉与关键转折（谁先提了什么、谁反对或犯难、最后怎么决定）；如果存在前后矛盾、改口或兜回最初提议，用自然的说书语气点破（如“起初……不料……转念又……兜了一圈还是……”）；\n"
    "3. 严禁编造输入里没有的人名、数字、时间、地点或结局；\n"
    "4. 直接输出一段 45~140 字的流畅讲述，不要标题、不要解释、不要编号列表。"
)


def call_one(url: str, model: str, it: dict):
    topic_prefix = f"主题：{it['topic']}\n" if it.get("topic") else ""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": f"{topic_prefix}原始材料：\n{it['source']}"},
        ],
        "temperature": 0.30,
        "top_p": 0.90,
        "max_tokens": 220,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as r:
                resp = json.loads(r.read().decode("utf-8"))
            txt = (resp["choices"][0]["message"].get("content") or "").strip()
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            txt = txt.replace("\n", "").strip()
            if 25 <= len(txt) <= 220 and "人物1" not in txt and "人物2" not in txt and "#" not in txt:
                return {
                    "kind": it["kind"],
                    "topic": it.get("topic", ""),
                    "source": it["source"],
                    "retell": txt,
                }
            return None
        except Exception:
            if attempt == 2:
                return None
            time.sleep(1.0 + attempt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:12891/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--src", default="checkpoints/storyteller_v3_q4/storyteller_v3_src.jsonl")
    ap.add_argument("--out", default="checkpoints/storyteller_v3_q4/raw_generated.jsonl")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    items = [json.loads(ln) for ln in Path(args.src).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit > 0:
        items = items[: args.limit]
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    done_src = set()
    if out_p.exists():
        for ln in out_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_src.add(json.loads(ln)["source"])
                except Exception:
                    pass
    todo = [it for it in items if it["source"] not in done_src]
    print(f"Total={len(items)} | Already done={len(done_src)} | Todo={len(todo)} | Workers={args.workers}", flush=True)

    lock = threading.Lock()
    ok, fail = 0, 0
    with out_p.open("a", encoding="utf-8") as f:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(call_one, args.url, args.model, it) for it in todo]
            for idx, fut in enumerate(cf.as_completed(futs), 1):
                res = fut.result()
                if res is not None:
                    with lock:
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        ok += 1
                else:
                    fail += 1
                if idx % 500 == 0 or idx == len(todo):
                    el = time.time() - t0
                    rate = idx / max(el, 1e-6)
                    eta = (len(todo) - idx) / max(rate, 1e-6)
                    f.flush()
                    print(f"  [{idx}/{len(todo)}] ok={ok} fail={fail} rate={rate:.1f}/s eta={eta:.0f}s", flush=True)
    print(f"DONE: ok={ok} fail={fail} total_sec={time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
