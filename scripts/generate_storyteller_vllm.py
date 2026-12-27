#!/usr/bin/env python3
"""
Step 2 of Route B: 100% Offline `Qwen3-32B` (vLLM TP=2 on GPU 1,2) Storyteller Retelling Generator.
Zero external API, zero paid quota, strict zero-leakage source pool.
Outputs -> `checkpoints/storyteller_v2/raw_generated.jsonl`
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase
if not hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):
    PreTrainedTokenizerBase.all_special_tokens_extended = property(lambda self: self.all_special_tokens)
from vllm import LLM, SamplingParams

SYS_PROMPT = (
    "你是一位严守事实的中文“说书人”。请把下面这段原始对话或引语故事，用流畅自然的第三人称白话讲清楚。\n"
    "要求：\n"
    "1. 彻底去掉对话引号，不照搬台词稿，也绝不要用“人物1/人物2”等代号，必须保留输入里出现的真实人名或称呼；\n"
    "2. 忠实交代来龙去脉与关键转折（谁先提了什么、谁反对或犯难、最后怎么决定）；如果存在前后矛盾、改口或兜回最初提议，用自然的说书语气点破（如“起初……谁料……转念又……兜了一圈还是……”）；\n"
    "3. 严禁编造输入里没有的人名、数字、时间、地点或结局；\n"
    "4. 直接输出一段 45~135 字的流畅讲述，不要标题、不要解释、不要编号列表、不要思考过程。"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="/root/.cache/modelscope/hub/models/qwen/Qwen3-32B")
    ap.add_argument("--src", type=str, default="checkpoints/storyteller_v2/storyteller_v2_src.jsonl")
    ap.add_argument("--out", type=str, default="checkpoints/storyteller_v2/raw_generated.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tp", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()
    items = [json.loads(ln) for ln in Path(args.src).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit > 0:
        items = items[: args.limit]
    print(f"Loaded {len(items)} source items from {args.src}")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = []
    for it in items:
        topic_prefix = f"主题：{it['topic']}\n" if it.get("topic") else ""
        user_msg = f"{topic_prefix}原始材料：\n{it['source']}"
        msgs = [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        txt = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompts.append(txt)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.88,
        trust_remote_code=True,
    )
    sp = SamplingParams(
        temperature=0.35,
        top_p=0.90,
        max_tokens=220,
        repetition_penalty=1.05,
    )

    t_gen = time.time()
    outputs = llm.generate(prompts, sp)
    print(f"Generated {len(outputs)} retellings in {time.time() - t_gen:.1f}s")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with out_p.open("w", encoding="utf-8") as f:
        for it, out in zip(items, outputs):
            txt = out.outputs[0].text.strip()
            # Strip any accidental <think>...</think> block if present
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            txt = txt.replace("\n", "").strip()
            if not (25 <= len(txt) <= 220):
                continue
            if "人物1" in txt or "人物2" in txt or "#" in txt:
                continue
            rec = {
                "kind": it["kind"],
                "topic": it.get("topic", ""),
                "source": it["source"],
                "retell": txt,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(f"Saved {kept}/{len(items)} clean raw retellings -> {out_p} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
