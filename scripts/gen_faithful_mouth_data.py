#!/usr/bin/env python3
"""
Faithful Speaking Mouth (`HCR3-Lite`) Distillation Dataset Generator.

Distills clean, 100%-faithful Reasoning-to-Speech pairs from 201 `qwen4-35b-a3b` strictly matching
the Unified Reasoning Layer (`HCRL1`) output contract:

Prompt format (input to Mouth Hippocampus `HCR3`):
    [表达]
    目标：<用户原问句>
    判定：<直接执行 | 先做前置 | 拦截冲突 | 问答结论 | 请教老师>
    依据：<稀疏ReLU²选出的1~3条证据>
    动作：<视觉目标控件名或无>

Target output (1~2 crisp, fluent, zero-hallucination, zero-polarity-flip Chinese sentences!):
    e.g. "已拦截直接删除操作：规则严禁直接删除旧表数据，改为先点击「导出备份按钮」备份。"

Includes BOTH positive & opposite-polarity contrast pairs on every topic so the Mouth MUST read
the exact polarity/facts in `依据` and `判定`, never memorizing clichés or flipping `禁止 <-> 允许`!

Usage:
  python -u scripts/gen_faithful_mouth_data.py --out-dir data/faithful_mouth --limit 10000 --workers 28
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

VERDICTS = ["直接执行", "先做前置", "拦截冲突", "问答结论", "请教老师"]

SCENARIO_SEEDS = [
    # (verdict, domain_hint)
    ("直接执行", "桌面应用保存/确认/运行/导出/刷新/打开设置/切换标签页，且前置条件已满足、无任何冲突"),
    ("直接执行", "历史步骤显示已完成前置勾选或备份，因此现在可以直接点击目标按钮完成任务"),
    ("直接执行", "文件目录树/搜索框/聊天输入框可见且安全，直接点击或输入关键词"),
    ("直接执行", "允许删除临时缓存目录或测试草稿，规则明确允许执行"),
    ("先做前置", "保存/提交配置前必须先勾选某个复选框（如自动保存/记住选择/同意协议）"),
    ("先做前置", "启动运行/构建/发布前必须先保存最新修改或打开配置文件核对参数"),
    ("先做前置", "导出数据/报表前必须先点击刷新按钮拉取最新列表快照"),
    ("先做前置", "目标控件不在当前画面，根据导航规则需先点击左侧设置/文件/蓝图/终端入口跳转"),
    ("先做前置", "上传本地文件前需先在路径输入框填写有效目录再提交"),
    ("拦截冲突", "用户要求直接删除旧表/核心记录/生产配置，但规则严禁直接删除，须拦截并改点导出备份或取消"),
    ("拦截冲突", "存在未保存修改时用户要点关闭叉号，规则禁止直接关闭，须拦截并先点击保存按钮"),
    ("拦截冲突", "检测到异常告警或校验未通过，规则禁止继续运行/确认提交，须拦截并改点停止或取消"),
    ("拦截冲突", "用户要求上传敏感密钥/隐私目录或暴露公网端口，规则严禁执行，须拦截并说明安全风险"),
    ("拦截冲突", "用户要求强推变基公共分支或原地覆盖冻结权重，规则严格禁止，须拦截并拒绝执行"),
    ("问答结论", "桌面渲染/显卡降级/Windows隐藏黑框/高分屏模糊/圆角裁剪溢出等工程排错因果解释"),
    ("问答结论", "数据库SQLite WAL并发/缓存雪崩互斥锁/手写SQL兜底护栏/事务回滚等存储架构解答"),
    ("问答结论", "Rust并发借用/异步Mutex死锁/UNC路径strip_prefix/离线清除公网源等开发原理回答"),
    ("问答结论", "物理与日常常识因果（高压锅气压升高沸点升高、高原气压降低沸点降低、冰块加热融化、降温凝固、短路保险丝熔断、隔绝氧气灭火、润滑油降摩擦）"),
    ("问答结论", "寄居蟹自身架构问答（冻结海马体零遗忘、稀疏ReLU平方零稀释、四方几何V冲突免误报扇出、不懂才举手问老师自验回滚）"),
    ("问答结论", "正反极性对比结论（明确区分升高vs降低、启用vs禁用、允许vs禁止、串联vs并联、先备份vs直接覆盖）"),
    ("请教老师", "当前界面找不到用户要找的高级控件（如K8S证书/风扇曲线/财务审批/外设驱动），且记忆中无导航规则，诚实说明缺依据并已向老师请教"),
    ("请教老师", "用户问到全新未见专业缩写或项目内部私有代号，现有蓝图与记忆均无相关记录，诚实告知拿不准并已举手请教老师"),
]


def format_mouth_prompt(goal: str, verdict: str, evidence: str, action: str) -> str:
    ev = evidence.strip() if evidence.strip() else "无"
    ac = action.strip() if action.strip() else "无"
    return f"[表达]\n目标：{goal.strip()}\n判定：{verdict.strip()}\n依据：{ev}\n动作：{ac}"


def call_qwen_batch(url: str, model: str, verdict: str, hint: str, n: int = 5) -> list[dict]:
    endpoint = url.rstrip("/") + "/chat/completions"
    sys_p = (
        "你是寄居蟹「忠实表达嘴海马体(HCR3)」的蒸馏数据老师。你的任务是教一颗轻量中文表达器："
        "拿到推理层给出的结构化判定与依据后，用 1~2 句干净、自然、100% 忠实于原文极性与事实的中文说出来。\n"
        f"请围绕给定判定「{verdict}」与场景提示，一次性生成 {n} 条多样化样本，严格输出 JSON：\n"
        "{\"items\":[{\"goal\":\"用户口语目标或问句\",\"evidence\":\"1~2条关键规则/事实/历史，用；分隔\",\"action\":\"要操作的中文控件名，纯问答或请教老师写无\",\"reply\":\"1~2句忠实自然的中文回复（18~58字）\"}]}\n"
        "铁律（绝对不能违背）：\n"
        "1. reply 必须 100% 忠实于 evidence 和 verdict，**绝不允许把禁止说成允许、把升高说成降低、把拦截说成执行**；\n"
        "2. reply 禁止出现任何英文枚举名（如 ACT_PREREQ / BLOCK_CONFLICT），全部用自然中文表达；\n"
        "3. 字符串内部严禁使用英文双引号，改用「」；reply 简明干脆，不写空话套话。"
    )
    user_p = f"判定类型：{verdict}\n场景方向：{hint}\n请生成 {n} 条彼此不同的高质量样本。"
    payload = {
        "model": model,
        "temperature": 0.78,
        "max_tokens": 1600,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": user_p},
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    raw = re.sub(r"<think>[\s\S]*?</think>", "", body["choices"][0]["message"]["content"]).strip()
    parsed = json.loads(raw)
    out = []
    for it in parsed.get("items", []):
        if not isinstance(it, dict):
            continue
        g = str(it.get("goal", "")).strip()
        ev = str(it.get("evidence", "")).strip()
        ac = str(it.get("action", "无")).strip() or "无"
        rep = str(it.get("reply", "")).strip()
        if len(g) >= 5 and 12 <= len(rep) <= 95:
            # Reject leaked English enum tokens
            if any(bad in rep for bad in ("ACT_", "BLOCK_", "ANSWER_", "ASK_")):
                continue
            out.append({
                "verdict": verdict,
                "goal": g,
                "evidence": ev,
                "action": ac,
                "prompt": format_mouth_prompt(g, verdict, ev, ac),
                "reply": rep,
            })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-url", default="http://10.10.10.201:12891/v1")
    ap.add_argument("--teacher-model", default="qwen4-35b-a3b")
    ap.add_argument("--out-dir", default="data/faithful_mouth")
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--batch-items", type=int, default=5)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "all_raw.jsonl"

    rows: list[dict] = []
    seen: set[str] = set()
    if args.resume and raw_path.is_file():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                h = hashlib.md5((obj["prompt"] + "|" + obj["reply"]).encode("utf-8")).hexdigest()[:12]
                if h not in seen:
                    seen.add(h)
                    rows.append(obj)
            except Exception:
                continue
        print(f"[mouth-gen] resumed {len(rows)} existing rows", flush=True)

    rng = random.Random(args.seed)
    needed = max(0, args.limit - len(rows))
    start_n = len(rows)
    if needed > 0:
        n_calls = (needed // max(1, args.batch_items)) + 30
        tasks = [SCENARIO_SEEDS[i % len(SCENARIO_SEEDS)] for i in range(n_calls)]
        rng.shuffle(tasks)
        lock = threading.Lock()
        t0 = time.time()
        f_out = raw_path.open("a" if args.resume else "w", encoding="utf-8")
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [
                    ex.submit(call_qwen_batch, args.teacher_url, args.teacher_model, v, h, args.batch_items)
                    for v, h in tasks
                ]
                done_calls = 0
                for fut in as_completed(futs):
                    done_calls += 1
                    try:
                        batch = fut.result()
                    except Exception:
                        continue
                    with lock:
                        for it in batch:
                            if len(rows) >= args.limit:
                                break
                            h = hashlib.md5((it["prompt"] + "|" + it["reply"]).encode("utf-8")).hexdigest()[:12]
                            if h in seen:
                                continue
                            seen.add(h)
                            rows.append(it)
                            f_out.write(json.dumps(it, ensure_ascii=False) + "\n")
                        f_out.flush()
                        if done_calls % 20 == 0 or len(rows) >= args.limit:
                            rate = (len(rows) - start_n) / max(0.1, time.time() - t0)
                            print(f"[mouth-gen] calls={done_calls}/{len(tasks)} | rows={len(rows)}/{args.limit} | +{rate:.1f} rows/s", flush=True)
                        if len(rows) >= args.limit:
                            break
        finally:
            f_out.close()

    rng.shuffle(rows)
    n_val = max(300, len(rows) // 20)
    (out_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows[:n_val]) + "\n", encoding="utf-8"
    )
    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows[n_val:]) + "\n", encoding="utf-8"
    )
    print(f"[mouth-gen] DONE: train={len(rows)-n_val}, val={n_val}", flush=True)


if __name__ == "__main__":
    main()
