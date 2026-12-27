#!/usr/bin/env python3
"""
Build and freeze the 50+20 Real QuickAgent Blueprint Benchmark (`data/quickagent_bench/blueprint_fuzzy_50.json`).

Reads real `.quickagent/blueprint/modules/**/*.js` and `relations.json` from QuickAgent
(`D:/enterpriseProject/codex-workspace-mcp`), asks the local 201 `qwen4-35b-a3b` teacher to craft
low-lexical-overlap colloquial user queries grounded strictly to real Blueprint nodes/relations,
plus 20 polarity/conflict pairs (10 true conflicts + 10 coexisting non-conflicts).

Usage:
  python scripts/build_quickagent_bench_50.py \
      --workspace "D:/enterpriseProject/codex-workspace-mcp" \
      --teacher-url "http://10.10.10.201:12891/v1" \
      --teacher-model "qwen4-35b-a3b" \
      --out "data/quickagent_bench/blueprint_fuzzy_50.json"
"""

import argparse
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def extract_js_strings(code: str, field: str) -> list[str]:
    m = re.search(rf"static\s+{field}\s*=\s*(\[[\s\S]*?\]|['\"`].*?['\"`])", code)
    if not m:
        return []
    raw = m.group(1)
    return [s.strip() for s in re.findall(r"['\"`]([^'\"`\\]*(?:\\.[^'\"`\\]*)*)['\"`]", raw) if s.strip()]


def load_real_blueprint_items(ws: Path) -> list[dict]:
    bp_dir = ws / ".quickagent" / "blueprint"
    items: list[dict] = []

    mod_dir = bp_dir / "modules"
    if mod_dir.is_dir():
        for f in sorted(mod_dir.rglob("*.js")):
            try:
                code = f.read_text(encoding="utf-8")
            except Exception:
                continue
            rel = f.relative_to(mod_dir).as_posix()
            ns = rel[:-3].replace("/", ".")
            cls_m = re.search(r"(?:export\s+)?class\s+([A-Za-z0-9_]+)", code)
            cls_name = cls_m.group(1) if cls_m else ns
            summary = " ".join(extract_js_strings(code, "summary"))
            rules = extract_js_strings(code, "rules")
            text = (summary + " " + " ".join(rules)).strip()
            if len(text) < 18:
                continue
            items.append({
                "kind": "blueprint_node",
                "source_ref": f"{ns}.{cls_name}",
                "targets": [f"{ns}.{cls_name}", cls_name, ns],
                "text": text[:360],
            })

    rel_path = bp_dir / "relations.json"
    if rel_path.is_file():
        data = json.loads(rel_path.read_text(encoding="utf-8"))
        for rel in data.get("relations", []):
            src = (rel.get("source_entity") or "").strip()
            tgt = (rel.get("target_entity") or "").strip()
            rkind = (rel.get("relation") or "").strip()
            label = (rel.get("label") or "").strip()
            if not src or not tgt or len(label) < 12:
                continue
            src_leaf = src.replace("js:", "").split(".")[-1]
            tgt_leaf = tgt.replace("js:", "").split(".")[-1]
            items.append({
                "kind": "blueprint_relation",
                "source_ref": f"{src} --{rkind}--> {tgt}",
                "targets": [f"{src} --{rkind}--> {tgt}", src.replace("js:", ""), tgt.replace("js:", ""), src_leaf, tgt_leaf],
                "text": f"{src_leaf} {rkind} {tgt_leaf}: {label}"[:360],
            })
    return items


def call_teacher(url: str, model: str, system: str, user: str) -> dict:
    endpoint = url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.35,
        "max_tokens": 300,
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
    with urllib.request.urlopen(req, timeout=45) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    raw = body["choices"][0]["message"]["content"]
    raw = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()
    return json.loads(raw)


def generate_one_query(idx: int, item: dict, url: str, model: str) -> dict | None:
    sys_p = (
        "你是测试集出题专家。请根据给定的一条软件蓝图记录，站在普通开发者的视角，"
        "写出 1 个自然口语化的中文排查/咨询问句（12~26字）。\n"
        "硬要求：\n"
        "1. 尽量换掉原文中的英文类名和专业术语，用日常口语或近义表述来问；\n"
        "2. 问句必须唯一指向这条记录的核心内容，不能泛泛而谈；\n"
        "3. 只输出合法 JSON，字符串内禁止使用英文双引号：{\"query\":\"...\",\"difficulty\":\"hard|medium\"}"
    )
    user_p = f"蓝图标识: {item['source_ref']}\n蓝图内容: {item['text']}"
    try:
        res = call_teacher(url, model, sys_p, user_p)
        q = (res.get("query") or "").strip()
        if len(q) < 8:
            return None
        return {
            "id": f"BQ{idx:02d}",
            "query": q,
            "source_ref": item["source_ref"],
            "targets": item["targets"],
            "kind": item["kind"],
            "difficulty": res.get("difficulty", "hard"),
        }
    except Exception:
        return None


def build_20_polarity_pairs() -> list[dict]:
    """10 true polarity/rule conflict pairs + 10 coexisting non-conflict fan-out pairs."""
    return [
        # 10 True V-Conflicts (shared subject `a` + shared action `c`, opposite switch & incompatible outcome)
        {"id": "PC01", "expect_conflict": True,  "a": {"input": "frontend", "op_clause": ["禁止", "修改"], "outcome": "符合桌面规范"}, "b": {"input": "frontend", "op_clause": ["允许", "修改"], "outcome": "桌面端返工"}},
        {"id": "PC02", "expect_conflict": True,  "a": {"input": "旧表", "op_clause": ["禁止", "覆盖"], "outcome": "数据安全"}, "b": {"input": "旧表", "op_clause": ["允许", "覆盖"], "outcome": "数据丢失"}},
        {"id": "PC03", "expect_conflict": True,  "a": {"input": "子进程", "op_clause": ["启用", "隐藏标志"], "outcome": "无闪黑框"}, "b": {"input": "子进程", "op_clause": ["禁用", "隐藏标志"], "outcome": "闪黑框"}},
        {"id": "PC04", "expect_conflict": True,  "a": {"input": "缓存", "op_clause": ["开启", "读取"], "outcome": "延迟降低"}, "b": {"input": "缓存", "op_clause": ["关闭", "读取"], "outcome": "延迟升高"}},
        {"id": "PC05", "expect_conflict": True,  "a": {"input": "工作区图片", "op_clause": ["禁止", "越界读取"], "outcome": "路径安全"}, "b": {"input": "工作区图片", "op_clause": ["允许", "越界读取"], "outcome": "目录穿越风险"}},
        {"id": "PC06", "expect_conflict": True,  "a": {"input": "冻结权重", "op_clause": ["禁止", "原地改写"], "outcome": "零遗忘"}, "b": {"input": "冻结权重", "op_clause": ["允许", "原地改写"], "outcome": "旧记忆损坏"}},
        {"id": "PC07", "expect_conflict": True,  "a": {"input": "数据库写操作", "op_clause": ["必须", "权限校验"], "outcome": "变更受控"}, "b": {"input": "数据库写操作", "op_clause": ["跳过", "权限校验"], "outcome": "误删表风险"}},
        {"id": "PC08", "expect_conflict": True,  "a": {"input": "客户构建", "op_clause": ["禁止", "启用日报插件"], "outcome": "合规发布"}, "b": {"input": "客户构建", "op_clause": ["默认", "启用日报插件"], "outcome": "内部功能泄漏"}},
        {"id": "PC09", "expect_conflict": True,  "a": {"input": "桌面UI测试", "op_clause": ["禁止", "弹出真实窗口"], "outcome": "无头验收通过"}, "b": {"input": "桌面UI测试", "op_clause": ["必须", "弹出真实窗口"], "outcome": "干扰宿主桌面"}},
        {"id": "PC10", "expect_conflict": True,  "a": {"input": "远程插件", "op_clause": ["必须", "校验令牌"], "outcome": "鉴权安全"}, "b": {"input": "远程插件", "op_clause": ["忽略", "校验令牌"], "outcome": "未授权调用"}},
        # 10 Coexisting Non-Conflicts (parallel fan-out `⊕`, must produce 0 false alarms!)
        {"id": "NC01", "expect_conflict": False, "fanout": True, "a": {"input": "Store", "op_clause": ["calls"], "outcome": "Db"}, "b": {"input": "Store", "op_clause": ["reads"], "outcome": "Config"}},
        {"id": "NC02", "expect_conflict": False, "fanout": True, "a": {"input": "QLeafIconProposal", "op_clause": ["relates_to"], "outcome": "FourLeafPinwheelMeaning"}, "b": {"input": "QLeafIconProposal", "op_clause": ["supersedes"], "outcome": "BreezeIconProposal"}},
        {"id": "NC03", "expect_conflict": False, "fanout": True, "a": {"input": "BlueprintArchivist", "op_clause": ["writes"], "outcome": "AgentPaperLayout"}, "b": {"input": "BlueprintArchivist", "op_clause": ["writes"], "outcome": "LinuxPortablePackageDelivery"}},
        {"id": "NC04", "expect_conflict": False, "fanout": True, "a": {"input": "WindowsGpuGuard", "op_clause": ["relates_to"], "outcome": "WeatherAmbience"}, "b": {"input": "WindowsGpuGuard", "op_clause": ["guards"], "outcome": "Studio3DRenderer"}},
        {"id": "NC05", "expect_conflict": False, "fanout": True, "a": {"input": "AgentService", "op_clause": ["calls"], "outcome": "AiProxy"}, "b": {"input": "AgentService", "op_clause": ["calls"], "outcome": "ToolCatalog"}},
        {"id": "NC06", "expect_conflict": False, "fanout": True, "a": {"input": "TurnEvidence", "op_clause": ["reads"], "outcome": "AgentTaskEvents"}, "b": {"input": "TurnEvidence", "op_clause": ["writes"], "outcome": "BlueprintTurnEvidenceTable"}},
        {"id": "NC07", "expect_conflict": False, "fanout": True, "a": {"input": "DesktopIced", "op_clause": ["composes"], "outcome": "ChatView"}, "b": {"input": "DesktopIced", "op_clause": ["composes"], "outcome": "BlueprintWorkbench"}},
        {"id": "NC08", "expect_conflict": False, "fanout": True, "a": {"input": "SqlWorkbench", "op_clause": ["uses"], "outcome": "SqlExecutionGuard"}, "b": {"input": "SqlWorkbench", "op_clause": ["renders"], "outcome": "ResultTable"}},
        {"id": "NC09", "expect_conflict": False, "fanout": True, "a": {"input": "SmartSearch", "op_clause": ["syncs"], "outcome": "BlueprintModules"}, "b": {"input": "SmartSearch", "op_clause": ["syncs"], "outcome": "SqliteMemories"}},
        {"id": "NC10", "expect_conflict": False, "fanout": True, "a": {"input": "ReleaseDelivery", "op_clause": ["packages"], "outcome": "LinuxPortable"}, "b": {"input": "ReleaseDelivery", "op_clause": ["packages"], "outcome": "WindowsZip"}},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default="D:/enterpriseProject/codex-workspace-mcp")
    ap.add_argument("--teacher-url", default="http://10.10.10.201:12891/v1")
    ap.add_argument("--teacher-model", default="qwen4-35b-a3b")
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="data/quickagent_bench/blueprint_fuzzy_50.json")
    args = ap.parse_args()

    t0 = time.time()
    items = load_real_blueprint_items(Path(args.workspace))
    # Evenly sample across nodes and relations so all domains are represented
    step = max(1, len(items) // max(1, args.count + 10))
    selected = items[::step][: args.count + 12]
    print(f"[bench-builder] loaded {len(items)} real Blueprint items, generating {args.count} fuzzy queries via {args.teacher_model}...")

    queries: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(generate_one_query, i + 1, item, args.teacher_url, args.teacher_model): i
            for i, item in enumerate(selected)
        }
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                queries.append(res)
            if len(queries) >= args.count:
                break

    queries.sort(key=lambda x: x["id"])
    queries = queries[: args.count]
    for i, q in enumerate(queries):
        q["id"] = f"BQ{i+1:02d}"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bench = {
        "version": 1,
        "workspace": args.workspace,
        "generated_by": args.teacher_model,
        "created_at_unix": int(time.time()),
        "fuzzy_queries": queries,
        "polarity_pairs": build_20_polarity_pairs(),
    }
    out_path.write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[bench-builder] saved {len(queries)} fuzzy queries + {len(bench['polarity_pairs'])} polarity pairs to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
