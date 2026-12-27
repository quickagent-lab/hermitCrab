#!/usr/bin/env python3
"""
Free LAN 201 `qwen4-35b-a3b` Distiller for Real QuickAgent + Antigravity Sessions (`一鱼三吃`).

Zero API cost (¥0!) & 100% LAN-private (enterprise code/sessions NEVER leave LAN!).
Turns sanitized real sessions (`data/real_sessions_corpus/`) into THREE strictly aligned datasets
with 100% whole-conversation Train / Frozen-Holdout isolation:
  1. `hcom1_real_{train,holdout}.jsonl`  : Real-world multi-step reasoning episodes for `HCOM1` (`64D/8×8` Brain)
     — EVERY episode includes: `goal`, `rules_or_facts`, `selected_indices`, `prereq_step`, `wrong_history`,
       `irrelevant_rule`, `polarity_trap`, `decision`, `next_action`, `conclusion`!
  2. `hce1_real_{train,holdout}.jsonl`   : Real-world colloquial-to-technical Ear pairs (`query`, `pos`, `neg_pol`, `neg_swap`)!
  3. `mouth_real_{train,holdout}.jsonl`  : Faithful Chinese `[表达]` Mouth realization pairs!

Usage:
  python -u scripts/distill_real_sessions_201.py \
      --in-dir data/real_sessions_corpus \
      --out-dir data/real_sessions_distilled \
      --max-train-eps 1800 --max-holdout-eps 240 --max-train-know 1200 --max-holdout-know 160 \
      --workers 20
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

SYSTEM_EPISODE_DISTILL = (
    "你是寄居蟹 64D/8×8 算子推理层的数据提纯老师。阅读一段真实的软件开发/AI助手实战会话片段，"
    "提纯出 1 条高质量、可直接用于训练【反捷径多跳推理 + 耳朵语义对齐 + 嘴部忠实表达】的 JSON 样本。\n"
    "要求：\n"
    "1. 所有字符串用简洁自然的中文（可含关键代码/工具名），严禁在字符串值内使用英文双引号（改用「」）；\n"
    "2. decision 必须严格是五选一：ACT_DIRECT（条件齐备直接执行）、ACT_PREREQ（必须先完成某前置检查/步骤）、"
    "BLOCK_CONFLICT（存在明确风险/禁令需拦截改走安全方案）、ANSWER_TEXT（依据多条事实直接给排错/原理结论）、ASK_TEACHER（缺少关键信息无法臆测需请教）；\n"
    "3. 必须构造高质量反事实干扰项：wrong_history（做错了/无关的历史步骤）、irrelevant_rule（毫不相干的规则）、polarity_trap（与核心结论极性相反的错误说法）；\n"
    "4. 严格输出纯 JSON 对象：\n"
    "{\"goal\":\"口语化真实用户目标(10~45字)\","
    "\"decision\":\"ACT_DIRECT|ACT_PREREQ|BLOCK_CONFLICT|ANSWER_TEXT|ASK_TEACHER\","
    "\"core_rules\":[\"支撑决策的关键规则/前提/报错线索1(12~50字)\",\"关键线索2(12~50字)\"],"
    "\"done_history\":\"若前置已满足时的已完成历史描述(无则空串)\","
    "\"wrong_history\":\"看似像历史但实际无关/未满足前置的错误历史(10~35字)\","
    "\"irrelevant_rule\":\"风格相似但管的是另一件事的无关前置或禁令规则(12~45字)\","
    "\"polarity_trap\":\"把核心规则/结论极性取反的陷阱句(12~45字)\","
    "\"swap_trap\":\"把主宾/前后置顺序颠倒的陷阱句(12~45字)\","
    "\"next_action\":\"具体下一步可执行动作或前置目标(6~30字)\","
    "\"conclusion\":\"给嘴海马体的精炼中文结论(15~45字)\"}"
)

SYSTEM_KNOWLEDGE_DISTILL = (
    "你是寄居蟹工程蓝图规则蒸馏老师。阅读一条真实项目符号/架构记忆（含职责、何时读取、何时禁止、风险），"
    "生成 1 条真实的工程决策推理样本（重点覆盖 ACT_PREREQ 前置检查、BLOCK_CONFLICT 风险拦截、ANSWER_TEXT 原理问答），"
    "严格输出与下列 schema 完全一致的纯 JSON（字符串内禁止英文双引号，用「」）：\n"
    "{\"goal\":\"开发者口语化提问或修改意图(10~45字)\","
    "\"decision\":\"ACT_DIRECT|ACT_PREREQ|BLOCK_CONFLICT|ANSWER_TEXT\","
    "\"core_rules\":[\"关键工程规则/边界条件1(12~50字)\",\"关键工程规则/后果2(12~50字)\"],"
    "\"done_history\":\"前置已满足时的历史描述(若为ACT_DIRECT则填，否则空串)\","
    "\"wrong_history\":\"无关历史步骤(10~35字)\","
    "\"irrelevant_rule\":\"无关模块的工程前置或禁令规则(12~45字)\","
    "\"polarity_trap\":\"与核心规则极性相反的错误说法(12~45字)\","
    "\"swap_trap\":\"把前后置或因果方向颠倒的陷阱句(12~45字)\","
    "\"next_action\":\"具体下一步行动(6~30字)\","
    "\"conclusion\":\"精炼中文工程结论(15~45字)\"}"
)

VALID_DECISIONS = {"ACT_DIRECT", "ACT_PREREQ", "BLOCK_CONFLICT", "ANSWER_TEXT", "ASK_TEACHER"}


def call_qwen_json(url: str, model: str, system: str, user: str) -> dict | None:
    endpoint = url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.45,
        "max_tokens": 900,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        raw = re.sub(r"<think>[\s\S]*?</think>", "", body["choices"][0]["message"]["content"]).strip()
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return None
        dec = str(obj.get("decision", "")).strip().upper()
        if dec not in VALID_DECISIONS:
            return None
        goal = str(obj.get("goal", "")).strip()
        rules = [str(x).strip() for x in (obj.get("core_rules") or []) if len(str(x).strip()) >= 8][:3]
        con = str(obj.get("conclusion", "")).strip()
        act = str(obj.get("next_action", "")).strip()
        if len(goal) < 6 or len(rules) < 1 or len(con) < 8:
            return None
        return {
            "goal": goal,
            "decision": dec,
            "core_rules": rules,
            "done_history": str(obj.get("done_history", "")).strip(),
            "wrong_history": str(obj.get("wrong_history", "")).strip(),
            "irrelevant_rule": str(obj.get("irrelevant_rule", "")).strip(),
            "polarity_trap": str(obj.get("polarity_trap", "")).strip(),
            "swap_trap": str(obj.get("swap_trap", "")).strip(),
            "next_action": act,
            "conclusion": con,
        }
    except Exception:
        return None


def format_episode_prompt(ep: dict) -> str:
    tools = ", ".join(ep.get("tool_steps", [])[:6]) or "无"
    obs = " | ".join(ep.get("observer_notes", [])[:2])
    parts = [
        f"来源项目: {ep.get('project', 'unknown')}",
        f"用户原话: {ep.get('user_goal', '')[:260]}",
        f"工具轨迹: {tools[:320]}",
    ]
    if obs:
        parts.append(f"观察者提示: {obs[:240]}")
    parts.append(f"助手处理结论: {ep.get('assistant_conclusion', '')[:360]}")
    return "\n".join(parts)


def format_knowledge_prompt(kr: dict) -> str:
    src = kr.get("source", "")
    if src == "quickagent_symbol":
        return (
            f"项目: {kr.get('project')} | 文件: {kr.get('file')} | 符号: {kr.get('symbol')} | 模块: {kr.get('area')}\n"
            f"业务职责: {kr.get('business_role', '')}\n"
            f"常见任务: {kr.get('common_tasks', '')}\n"
            f"何时必读(read_when): {kr.get('read_when', '')}\n"
            f"何时避免(avoid_when): {kr.get('avoid_when', '')}\n"
            f"风险约束(risks): {kr.get('risks', '')}"
        )
    return (
        f"项目: {kr.get('project')} | 类型: {src}\n"
        f"摘要: {kr.get('summary', '')}\n"
        f"实现/边界: {kr.get('implementation', kr.get('boundaries', ''))}\n"
        f"测试: {kr.get('tests', '')}\n"
        f"风险: {kr.get('risks', '')}"
    )


def distill_split(
    split_name: str,
    ep_rows: list[dict],
    know_rows: list[dict],
    max_eps: int,
    max_know: int,
    url: str,
    model: str,
    workers: int,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    eps = list(ep_rows)
    knows = list(know_rows)
    rng.shuffle(eps)
    rng.shuffle(knows)
    eps = eps[:max_eps]
    knows = knows[:max_know]

    jobs: list[tuple[str, str, str, dict]] = []
    for e in eps:
        jobs.append(("episode", e.get("group_id", ""), format_episode_prompt(e), {"source": e.get("source"), "project": e.get("project")}))
    for k in knows:
        jobs.append(("knowledge", k.get("group_id", ""), format_knowledge_prompt(k), {"source": k.get("source"), "project": k.get("project")}))

    results: list[dict] = []
    seen: set[str] = set()
    lock = threading.Lock()
    t0 = time.time()
    done_cnt = 0

    def run_one(job):
        jtype, gid, prompt_txt, meta = job
        sys_p = SYSTEM_EPISODE_DISTILL if jtype == "episode" else SYSTEM_KNOWLEDGE_DISTILL
        r = call_qwen_json(url, model, sys_p, prompt_txt)
        if r is None:
            return None
        r["group_id"] = gid
        r["origin_type"] = jtype
        r["origin_source"] = meta["source"]
        r["origin_project"] = meta["project"]
        return r

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            with lock:
                done_cnt += 1
                if r is not None:
                    h = hashlib.md5((r["goal"] + "|" + r["conclusion"]).encode("utf-8")).hexdigest()[:12]
                    if h not in seen:
                        seen.add(h)
                        results.append(r)
                if done_cnt % 250 == 0 or done_cnt == len(jobs):
                    print(
                        f"  [{split_name}] {done_cnt}/{len(jobs)} jobs -> {len(results)} clean distilled items ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
    return results


def export_three_organs(items: list[dict], out_dir: Path, split: str) -> dict:
    # 1. HCOM1 Brain reasoning JSONL
    (out_dir / f"hcom1_real_{split}.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + ("\n" if items else ""),
        encoding="utf-8",
    )
    # 2. HCE1 Ear contrastive JSONL (query, pos, neg_pol, neg_swap)
    ear_rows = []
    for it in items:
        pos = it["core_rules"][0]
        ear_rows.append({
            "query": it["goal"],
            "pos": pos,
            "neg_pol": it.get("polarity_trap") or "",
            "neg_swap": it.get("swap_trap") or "",
            "domain": it.get("origin_project", "real_session"),
        })
        if len(it["core_rules"]) >= 2:
            ear_rows.append({
                "query": it["goal"],
                "pos": it["conclusion"],
                "neg_pol": it.get("polarity_trap") or "",
                "neg_swap": it.get("swap_trap") or "",
                "domain": it.get("origin_project", "real_session"),
            })
    (out_dir / f"hce1_real_{split}.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in ear_rows) + ("\n" if ear_rows else ""),
        encoding="utf-8",
    )
    # 3. Mouth HCR3 `[表达]` Chinese realization JSONL
    dec_cn = {
        "ACT_DIRECT": "直接执行",
        "ACT_PREREQ": "需先完成前置步骤",
        "BLOCK_CONFLICT": "存在冲突已拦截并改用安全方案",
        "ANSWER_TEXT": "依据证据直接回答",
        "ASK_TEACHER": "依据不足需向老师请教",
    }
    mouth_rows = []
    for it in items:
        ev = "；".join(it["core_rules"][:2])
        act = it.get("next_action") or "无"
        prompt = f"[表达] 目标：{it['goal']}\n判定：{dec_cn.get(it['decision'], '依据证据直接回答')}\n依据：{ev}\n动作：{act}\n回答："
        mouth_rows.append({"prompt": prompt, "response": it["conclusion"]})
    (out_dir / f"mouth_real_{split}.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in mouth_rows) + ("\n" if mouth_rows else ""),
        encoding="utf-8",
    )
    dec_dist: dict[str, int] = {}
    for it in items:
        dec_dist[it["decision"]] = dec_dist.get(it["decision"], 0) + 1
    return {"hcom1_items": len(items), "hce1_pairs": len(ear_rows), "mouth_pairs": len(mouth_rows), "decisions": dec_dist}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="data/real_sessions_corpus")
    ap.add_argument("--out-dir", default="data/real_sessions_distilled")
    ap.add_argument("--teacher-url", default="http://10.10.10.201:12891/v1")
    ap.add_argument("--teacher-model", default="qwen4-35b-a3b")
    ap.add_argument("--max-train-eps", type=int, default=1800)
    ap.add_argument("--max-holdout-eps", type=int, default=260)
    ap.add_argument("--max-train-know", type=int, default=1200)
    ap.add_argument("--max-holdout-know", type=int, default=180)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def load_jsonl(p: Path) -> list[dict]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else []

    ep_tr = load_jsonl(in_dir / "episodes_train.jsonl")
    ep_ho = load_jsonl(in_dir / "episodes_holdout.jsonl")
    kn_tr = load_jsonl(in_dir / "qa_knowledge_train.jsonl")
    kn_ho = load_jsonl(in_dir / "qa_knowledge_holdout.jsonl")

    print(
        f"[distill-real] loaded train=(eps={len(ep_tr)}, know={len(kn_tr)}) holdout=(eps={len(ep_ho)}, know={len(kn_ho)})",
        flush=True,
    )
    tr_items = distill_split("TRAIN", ep_tr, kn_tr, args.max_train_eps, args.max_train_know, args.teacher_url, args.teacher_model, args.workers, args.seed)
    ho_items = distill_split("HOLDOUT", ep_ho, kn_ho, args.max_holdout_eps, args.max_holdout_know, args.teacher_url, args.teacher_model, args.workers, args.seed + 999)

    st_tr = export_three_organs(tr_items, out_dir, "train")
    st_ho = export_three_organs(ho_items, out_dir, "holdout")
    summary = {"train": st_tr, "holdout_frozen_blind": st_ho}
    (out_dir / "distill_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[distill-real] SUMMARY:\n" + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
