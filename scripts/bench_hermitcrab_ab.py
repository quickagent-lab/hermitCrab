import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

WS_ROOT = Path(r"D:\enterpriseProject\codex-workspace-mcp")
HELPER_EXE = WS_ROOT / "target" / "release" / "examples" / "ab_bench_helper.exe"
HCE1_PATH = WS_ROOT / "models" / "hermitcrab" / "hippo1_clause_256d_v7.hce1"
HCOM1_PATH = WS_ROOT / "models" / "hermitcrab" / "hcom1_text_r5c.hcom1"
LLM_URL = "http://10.10.10.201:12891/v1/chat/completions"
MODEL = "qwen4-35b-a3b"

IGNORE_DIRS = {
    ".git", "target", "node_modules", "dist", ".vite", "logs",
    ".codex-workspace-mcp", "models", "third_party", "artwork",
}

QUESTIONS = [
    {
        "id": "Q1",
        "tag": "数据库写操作报错诊断",
        "question": "在桌面端数据库工具里贴了几条 CREATE INDEX 语句点执行，报 HTTP 400 只能一条语句，拆成单条还是不让跑，这到底是 PostgreSQL 权限问题还是软件自己拦的？具体哪个文件在拦、原因是什么？",
        "must_any": [
            ["sql_guard.rs", "update_db.rs"],
            ["只读", "db_query", "read-only", "read_only"],
            ["一条", "单条", "single"],
        ],
    },
    {
        "id": "Q2",
        "tag": "老机器 GPU 降级与雪面回退",
        "question": "老电脑之前显卡驱动出过兼容问题被降级到软件渲染了，现在想强制让它每次启动重新试 GPU 该去哪改？另外输入框上面的积雪渲染在没 GPU 时会怎么处理？请给出对应文件路径。",
        "must_any": [
            ["modal_settings.rs", "gpu_guard.rs"],
            ["GPU 优先", "GPU优先", "Mode::Gpu", "Gpu"],
            ["snow_effect/surface.rs", "snow_effect\\surface.rs", "surface.rs"],
        ],
    },
    {
        "id": "Q3",
        "tag": "3D 动画多轴旋转防翻横",
        "question": "3D 动画里物体同时绕多个轴旋转，一过 90 度怎么不让姿态突然翻横抽搐？如果作者故意让它转超过半圈的大旋转呢？在哪个文件的哪个函数里处理的？",
        "must_any": [
            ["animation.rs"],
            ["interpolate_rotation"],
            ["slerp", "四元数"],
            ["180", "lerp3", "欧拉"],
        ],
    },
    {
        "id": "Q4",
        "tag": "并发回合共享快照缓存回收",
        "question": "多个对话回合同时在跑的时候，共享工作区快照缓存什么时候清？能不能只靠活跃计数归零就清？每个回合结束时还会做内存回收吗？对应哪个文件？",
        "must_any": [
            ["memory_trim.rs"],
            ["最后一个", "最后"],
            ["锁", "竞态"],
        ],
    },
    {
        "id": "Q5",
        "tag": "3D 资产库原子写盘（代码符号定位）",
        "question": "3D 资产库把索引 library.json 写到磁盘时，哪个文件的哪个方法负责保证原子写盘不写坏？大概在第几行、怎么实现的？",
        "must_any": [
            ["assets.rs"],
            ["save", "AssetLibrary"],
            ["临时", "tmp", "rename", "原子"],
        ],
    },
]


def call_llm(messages, tools):
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 700,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        LLM_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tool_list_dir(rel_path: str = ""):
    target = (WS_ROOT / rel_path).resolve()
    if not str(target).startswith(str(WS_ROOT.resolve())) or not target.is_dir():
        return {"error": f"dir not found: {rel_path}"}
    entries = []
    for p in sorted(target.iterdir()):
        if p.name in IGNORE_DIRS:
            continue
        entries.append(p.name + ("/" if p.is_dir() else ""))
        if len(entries) >= 80:
            break
    return {"path": rel_path or ".", "entries": entries}


def tool_search_text(query: str, sub_path: str = ""):
    base = (WS_ROOT / sub_path).resolve() if sub_path else WS_ROOT.resolve()
    if not str(base).startswith(str(WS_ROOT.resolve())) or not base.exists():
        return {"error": f"path not found: {sub_path}"}
    q_low = query.lower().strip()
    if not q_low:
        return {"matches": []}
    matches = []
    files_scanned = 0
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        for fn in files:
            if not fn.endswith((".rs", ".js", ".ts", ".tsx", ".md", ".json", ".toml", ".wgsl")):
                continue
            fp = Path(root) / fn
            if fp.stat().st_size > 400_000:
                continue
            files_scanned += 1
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if q_low in text.lower():
                rel = str(fp.relative_to(WS_ROOT)).replace("\\", "/")
                for i, line in enumerate(text.splitlines(), 1):
                    if q_low in line.lower():
                        matches.append({"file": rel, "line": i, "text": line.strip()[:160]})
                        if len(matches) >= 18:
                            return {"query": query, "files_scanned": files_scanned, "matches": matches, "truncated": True}
                        break
    return {"query": query, "files_scanned": files_scanned, "matches": matches, "truncated": False}


def tool_read_file(rel_path: str, start_line: int = 1, end_line: int = 80):
    target = (WS_ROOT / rel_path).resolve()
    if not str(target).startswith(str(WS_ROOT.resolve())) or not target.is_file():
        return {"error": f"file not found: {rel_path}"}
    lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
    s = max(1, int(start_line))
    e = min(len(lines), max(s, int(end_line)))
    if e - s > 100:
        e = s + 100
    numbered = "\n".join(f"{i}|{lines[i-1]}" for i in range(s, e + 1))
    return {"file": rel_path, "total_lines": len(lines), "range": f"{s}-{e}", "content": numbered[:4500]}


class HermitCrabProc:
    def __init__(self, tmpdir: Path):
        brain_db = tmpdir / "ab_brain.sqlite"
        self.proc = subprocess.Popen(
            [str(HELPER_EXE), str(WS_ROOT), str(brain_db), str(HCE1_PATH), str(HCOM1_PATH)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        ready_line = self.proc.stdout.readline()
        self.ready = json.loads(ready_line)

    def recall(self, query: str, top_k: int = 5):
        self.proc.stdin.write(json.dumps({"query": query, "top_k": top_k}, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        return json.loads(line)

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


BASE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and subdirectories in a relative workspace path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative directory path, empty for root"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Case-insensitive substring search across workspace source/doc/blueprint files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Exact keyword or phrase to search"},
                    "sub_path": {"type": "string", "description": "Optional relative subdirectory"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
]

SMART_TOOL = {
    "type": "function",
    "function": {
        "name": "smart_search",
        "description": "Pure-CPU HermitCrab semantic RAG (HCE1 v7 + HCOM1 R5c) over workspace Blueprints, rules, and code symbol cards. Accepts natural-language Chinese/English queries and returns ranked rules, anchors, code symbols with line numbers, and operator judgment in milliseconds.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language question or semantic query"},
                "top_k": {"type": "integer", "description": "Number of hits (default 4)"},
            },
            "required": ["query"],
        },
    },
}


def run_agent(question: str, hc: HermitCrabProc | None, max_turns: int = 8):
    use_hc = hc is not None
    tools = BASE_TOOLS + ([SMART_TOOL] if use_hc else [])
    sys_prompt = (
        "你是代码库工程助手。必须基于工具查到的真实文件和代码事实回答用户问题，给出准确文件路径、函数/类名和具体机制，禁止猜测。回答尽量简洁清晰。"
        + (
            " 请首轮只调用 1 次 smart_search 定位权威蓝图规则和代码精确行号(exact_lines/loc)；"
            "若 smart_search 返回的蓝图规则和代码定位已完整回答问题，请直接作答不要重复搜索；"
            "仅当需要补充源码实现细节或行号时，再按返回的精确路径和行号做 1 次 read_file 核实即可。"
            if use_hc
            else " 请用 search_text、list_dir 和 read_file 定位并核实答案，拿到足够证据后尽快简洁作答。"
        )
    )
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": question},
    ]

    t0 = time.perf_counter()
    llm_turns = 0
    tool_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    hc_ms_total = 0.0
    tool_trace = []
    final_answer = ""

    for _ in range(max_turns):
        llm_turns += 1
        resp = call_llm(messages, tools)
        usage = resp.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens", 0))
        completion_tokens += int(usage.get("completion_tokens", 0))
        msg = resp["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        messages.append(msg)
        if not tcs:
            final_answer = (msg.get("content") or "").strip()
            break
        for tc in tcs:
            tool_calls += 1
            fn = tc["function"]["name"]
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except Exception:
                args = {}
            tool_trace.append(f"{fn}({list(args.values())[0] if args else ''})"[:48])
            if fn == "smart_search" and hc is not None:
                res = hc.recall(args.get("query", ""), int(args.get("top_k", 3)))
                hc_ms_total += float(res.get("latency_ms", 0.0))
            elif fn == "search_text":
                res = tool_search_text(args.get("query", ""), args.get("sub_path", ""))
            elif fn == "list_dir":
                res = tool_list_dir(args.get("path", ""))
            elif fn == "read_file":
                res = tool_read_file(args.get("path", ""), args.get("start_line", 1), args.get("end_line", 80))
            else:
                res = {"error": f"unknown tool {fn}"}
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(res, ensure_ascii=False)[:6000],
            })
    else:
        # Force final answer if max turns hit
        llm_turns += 1
        messages.append({"role": "user", "content": "请基于已查到的信息直接给出最终答案。"})
        resp = call_llm(messages, [])
        usage = resp.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens", 0))
        completion_tokens += int(usage.get("completion_tokens", 0))
        final_answer = (resp["choices"][0]["message"].get("content") or "").strip()

    wall_s = time.perf_counter() - t0
    return {
        "wall_s": round(wall_s, 2),
        "llm_turns": llm_turns,
        "tool_calls": tool_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "hc_ms": round(hc_ms_total, 2),
        "trace": tool_trace,
        "answer": final_answer,
    }


def score_answer(ans: str, must_any):
    low = ans.lower()
    hits = 0
    missing = []
    for grp in must_any:
        if any(k.lower() in low for k in grp):
            hits += 1
        else:
            missing.append("/".join(grp))
    return hits, len(must_any), missing


def main():
    with tempfile.TemporaryDirectory(prefix="hc_ab_") as td:
        hc = HermitCrabProc(Path(td))
        print(
            f"[HERMITCRAB READY] init_ms={hc.ready['init_ms']}ms | "
            f"active_records={hc.ready['status']['active_records']} | "
            f"code_symbols={hc.ready['code_vectors']['total_symbols']} "
            f"(surface_cached={hc.ready['code_vectors']['surface_cached']})"
        )
        print(
            f"[MODELS] hce1={hc.ready['status']['hippo256_attached']} "
            f"hcom1={hc.ready['status']['hcom1_attached']} | LLM={MODEL}\n"
        )

        # Warmup 1 tiny call so KV/JIT bias is neutral
        _ = hc.recall("warmup")

        results = []
        for q in QUESTIONS:
            res_a = run_agent(q["question"], hc=None)
            sa_h, sa_t, sa_m = score_answer(res_a["answer"], q["must_any"])

            res_b = run_agent(q["question"], hc=hc)
            sb_h, sb_t, sb_m = score_answer(res_b["answer"], q["must_any"])

            row = {
                "id": q["id"],
                "tag": q["tag"],
                "plain": {**res_a, "score": f"{sa_h}/{sa_t}", "missing": sa_m},
                "hermitcrab": {**res_b, "score": f"{sb_h}/{sb_t}", "missing": sb_m},
            }
            results.append(row)
            speedup = res_a["wall_s"] / max(res_b["wall_s"], 0.01)
            tok_ratio = res_a["total_tokens"] / max(res_b["total_tokens"], 1)
            print(f"=== {q['id']} ({q['tag']}) ===")
            print(
                f"  [无寄居蟹] {res_a['wall_s']:5.2f}s | turns={res_a['llm_turns']} | tools={res_a['tool_calls']} | "
                f"tokens={res_a['total_tokens']:5d} | hit={sa_h}/{sa_t} (miss={sa_m}) | trace={res_a['trace']}"
            )
            print(
                f"  [有寄居蟹] {res_b['wall_s']:5.2f}s (hc={res_b['hc_ms']:.1f}ms) | turns={res_b['llm_turns']} | tools={res_b['tool_calls']} | "
                f"tokens={res_b['total_tokens']:5d} | hit={sb_h}/{sb_t} (miss={sb_m}) | trace={res_b['trace']}"
            )
            print(f"  --> 提速 {speedup:.2f}x | Token 节省 {(1 - res_b['total_tokens']/max(res_a['total_tokens'],1))*100:.1f}% ({tok_ratio:.2f}x)\n")

        hc.close()

        tot_a_s = sum(r["plain"]["wall_s"] for r in results)
        tot_b_s = sum(r["hermitcrab"]["wall_s"] for r in results)
        tot_a_tok = sum(r["plain"]["total_tokens"] for r in results)
        tot_b_tok = sum(r["hermitcrab"]["total_tokens"] for r in results)
        tot_a_turns = sum(r["plain"]["llm_turns"] for r in results)
        tot_b_turns = sum(r["hermitcrab"]["llm_turns"] for r in results)
        tot_a_tools = sum(r["plain"]["tool_calls"] for r in results)
        tot_b_tools = sum(r["hermitcrab"]["tool_calls"] for r in results)
        tot_a_hit = sum(int(r["plain"]["score"].split("/")[0]) for r in results)
        tot_b_hit = sum(int(r["hermitcrab"]["score"].split("/")[0]) for r in results)
        tot_max_hit = sum(int(r["plain"]["score"].split("/")[1]) for r in results)

        print("================ SUMMARY (5 REAL QUICKAGENT QUESTIONS) ================")
        print(f"无寄居蟹 (Plain Agent):   total={tot_a_s:5.2f}s (avg {tot_a_s/5:.2f}s) | turns={tot_a_turns} | tools={tot_a_tools} | tokens={tot_a_tok} | facts={tot_a_hit}/{tot_max_hit}")
        print(f"有寄居蟹 (HCE1v7+R5c):    total={tot_b_s:5.2f}s (avg {tot_b_s/5:.2f}s) | turns={tot_b_turns} | tools={tot_b_tools} | tokens={tot_b_tok} | facts={tot_b_hit}/{tot_max_hit}")
        print(f"总体提速: {tot_a_s/max(tot_b_s,0.01):.2f}x | Token 节省: {(1 - tot_b_tok/max(tot_a_tok,1))*100:.1f}% | 轮次减少: {tot_a_turns} -> {tot_b_turns}")

        out_path = Path("data/quickagent_bench/ab_benchmark_result.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8")


def run_mode_c():
    with tempfile.TemporaryDirectory(prefix="hc_c_") as td:
        hc = HermitCrabProc(Path(td))
        _ = hc.recall("warmup")
        tot_s = 0.0
        tot_tok = 0
        tot_hc_ms = 0.0
        tot_hit = 0
        tot_max = 0
        rows = []
        for q in QUESTIONS:
            t0 = time.perf_counter()
            rec = hc.recall(q["question"], 3)
            hc_ms = float(rec.get("latency_ms", 0.0))
            ctx = json.dumps(rec, ensure_ascii=False)[:2800]
            msgs = [
                {
                    "role": "system",
                    "content": "你是 QuickAgent 工程助手。以下是 HermitCrab 纯 CPU 智能 RAG 在发送给模型前自动召回的权威蓝图规则、代码符号卡片与精确行号，请直接基于这些证据简洁准确回答用户问题，给出准确文件路径、函数名与核心机制。",
                },
                {
                    "role": "user",
                    "content": f"问题：{q['question']}\n\n[HermitCrab 自动预召回证据]\n{ctx}",
                },
            ]
            resp = call_llm(msgs, [])
            wall_s = time.perf_counter() - t0
            usage = resp.get("usage") or {}
            toks = int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))
            ans = (resp["choices"][0]["message"].get("content") or "").strip()
            h, m, miss = score_answer(ans, q["must_any"])
            tot_s += wall_s
            tot_tok += toks
            tot_hc_ms += hc_ms
            tot_hit += h
            tot_max += m
            rows.append({"id": q["id"], "wall_s": round(wall_s, 2), "hc_ms": round(hc_ms, 2), "tokens": toks, "hit": f"{h}/{m}", "miss": miss})
            print(f"  [C-自动预召回 {q['id']}] {wall_s:5.2f}s (hc={hc_ms:5.2f}ms) | turns=1 | tokens={toks:4d} | hit={h}/{m} (miss={miss})")
        hc.close()
        print(f"MODE C SUMMARY: total={tot_s:.2f}s (avg {tot_s/5:.2f}s) | avg_hc={tot_hc_ms/5:.2f}ms | turns=5 | tokens={tot_tok} | facts={tot_hit}/{tot_max}")


if __name__ == "__main__":
    if "--mode-c" in sys.argv:
        run_mode_c()
    else:
        main()
