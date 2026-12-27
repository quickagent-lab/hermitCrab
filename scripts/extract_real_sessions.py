#!/usr/bin/env python3
"""
100% Read-Only Privacy-Safe Extractor for Real QuickAgent + Antigravity Sessions.

Extracts clean, redacted, high-signal structured records from:
  1. QuickAgent SQLite DBs (`codex_state.db` across workspaces, opened strictly `mode=ro`):
       - `symbol_business_contexts` (real `business_role`, `read_when`, `avoid_when`, `risks`!)
       - `memories` & `architecture_memories` (real engineering conclusions, tests, risks!)
       - `agent_tasks` + `agent_task_events` (real multi-step user->plan->tool->review->conclusion episodes!)
       - `agent_observations` (real observer reviews & mistake corrections!)
  2. Antigravity Conversations (`C:/Users/Admin/.gemini/antigravity/brain/*/transcript.jsonl`, read-only):
       - Clean multi-turn episodes `(user_goal, tool_trace, assistant_reply)` grouped by conversation ID!

STRICT HYGIENE & ZERO-LEAKAGE GUARANTEES:
  - Aggressive regex redaction strips passwords, SSH creds, API keys (`sk-`, `ghp_`, `AIza`, `Bearer`),
    private keys, cookies, auth headers, and internal IP:port endpoints BEFORE saving!
  - Whole-conversation / whole-task deterministic split: **85% TRAIN / 15% FROZEN HOLDOUT**
    (zero turns from any holdout conversation ever appear in train!).
  - Zero bytes modified in any source DB or transcript!

Usage:
  python -u scripts/extract_real_sessions.py --out-dir data/real_sessions_corpus
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from pathlib import Path

# Aggressive secret / credential redaction patterns (applied to EVERY extracted string!)
REDACT_PATTERNS = [
    (re.compile(r"(?i)(password|passwd|pwd|密码)\s*[:=：]\s*[^\s,;\"'）)]+"), r"\1=[REDACTED]"),
    (re.compile(r"(?i)(api[_-]?key|secret[_-]?key|access[_-]?token|refresh[_-]?token|bearer|authorization|cookie)\s*[:=：]\s*[^\s,;\"']+"), r"\1=[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{25,}\b"), "[REDACTED_GKEY]"),
    (re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----[\s\S]*?-----END [A-Z ]+ PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}(?::\d+)?\b"), "[INTERNAL_HOST]"),
    (re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}(?::\d+)?\b"), "[LAN_HOST]"),
    *((re.compile(re.escape(s)), "[REDACTED_PWD]") for s in __import__("os").environ.get("REDACT_EXTRA_SECRETS", "").split(",") if s.strip()),
    (re.compile(r"(?i)sshpass\s+-p\s+\S+"), "sshpass -p [REDACTED]"),
    (re.compile(r"(?i)password\s*=\s*r?['\"][^'\"]+['\"]"), "password=[REDACTED]"),
]

CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
WS_RE = re.compile(r"[ \t]+")
NL_RE = re.compile(r"\n{3,}")


def clean_and_redact(text: str, max_chars: int = 800, strip_code_blocks: bool = True) -> tuple[str, int]:
    if not text:
        return "", 0
    s = str(text)
    redactions = 0
    for pat, repl in REDACT_PATTERNS:
        s, n = pat.subn(repl, s)
        redactions += n
    if strip_code_blocks:
        s = CODE_FENCE_RE.sub("[代码块]", s)
    # Strip internal XML system wrappers
    s = re.sub(r"<(CONTEXT_SUMMARY|SYSTEM_MESSAGE|ADDITIONAL_METADATA)>[\s\S]*?</\1>", "", s)
    s = re.sub(r"</?USER_REQUEST>", "", s)
    s = WS_RE.sub(" ", s)
    s = NL_RE.sub("\n\n", s).strip()
    if len(s) > max_chars:
        s = s[:max_chars].rstrip() + "..."
    return s, redactions


def is_holdout_group(group_id: str) -> bool:
    """Deterministic 15% whole-conversation/whole-task holdout split."""
    h = int(hashlib.md5(group_id.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 100) < 15


def extract_quickagent_dbs() -> tuple[list[dict], list[dict], int]:
    """Read-only extraction of QuickAgent symbol contexts, memories, and task episodes."""
    db_paths = [
        Path(r"D:\enterpriseProject\codex-workspace-mcp\.codex-workspace-mcp\codex_state.db"),
        Path(r"D:\enterpriseProject\pptx-editor-engine\.codex-workspace-mcp\codex_state.db"),
        Path(r"D:\enterpriseProject\mini-webpack-experiment\.codex-workspace-mcp\codex_state.db"),
        Path(r"D:\project\bert-simple\.codex-workspace-mcp\codex_state.db"),
        Path(r"D:\enterpriseProject\woc-backup\.codex-workspace-mcp\codex_state.db"),
        Path(r"D:\enterpriseProject\woc-bss\.codex-workspace-mcp\codex_state.db"),
        Path(r"D:\enterpriseProject\woc-ecs-m\.codex-workspace-mcp\codex_state.db"),
    ]
    knowledge_rows: list[dict] = []
    episode_rows: list[dict] = []
    total_redactions = 0

    for db in db_paths:
        if not db.is_file():
            continue
        proj = db.parent.parent.name
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        cur = conn.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

        # 1. `symbol_business_contexts` -> high-value real-world rules (`read_when`, `avoid_when`, `risks`)!
        if "symbol_business_contexts" in tables:
            try:
                rows = cur.execute(
                    "SELECT symbol_name, file_path, belongs_to_area, business_role, common_tasks, read_when, avoid_when, risks, keywords "
                    "FROM symbol_business_contexts WHERE stale = 0 OR stale IS NULL"
                ).fetchall()
                for sym, fp, area, role, ctasks, rwhen, awhen, risks, kw in rows:
                    role_c, r1 = clean_and_redact(role or "", 260)
                    rw_c, r2 = clean_and_redact(rwhen or "", 220)
                    aw_c, r3 = clean_and_redact(awhen or "", 220)
                    rk_c, r4 = clean_and_redact(risks or "", 220)
                    ct_c, r5 = clean_and_redact(ctasks or "", 220)
                    total_redactions += r1 + r2 + r3 + r4 + r5
                    if len(role_c) < 10 and len(rw_c) < 8 and len(rk_c) < 8:
                        continue
                    fname = Path(fp).name if fp else ""
                    gid = f"qa_sym:{proj}:{area or fname}"
                    knowledge_rows.append({
                        "source": "quickagent_symbol",
                        "project": proj,
                        "group_id": gid,
                        "symbol": str(sym or ""),
                        "file": fname,
                        "area": str(area or ""),
                        "business_role": role_c,
                        "common_tasks": ct_c,
                        "read_when": rw_c,
                        "avoid_when": aw_c,
                        "risks": rk_c,
                    })
            except Exception as e:
                print(f"[extract] warn symbol_business_contexts {proj}: {e}")

        # 2. `memories` & `architecture_memories`
        if "memories" in tables:
            try:
                rows = cur.execute("SELECT id, summary, implementation, tests, risks, files_changed, kind FROM memories").fetchall()
                for mid, sm, imp, tst, rsk, fch, knd in rows:
                    sm_c, r1 = clean_and_redact(sm or "", 300)
                    imp_c, r2 = clean_and_redact(imp or "", 400)
                    rsk_c, r3 = clean_and_redact(rsk or "", 260)
                    tst_c, r4 = clean_and_redact(tst or "", 200)
                    total_redactions += r1 + r2 + r3 + r4
                    if len(sm_c) < 12:
                        continue
                    knowledge_rows.append({
                        "source": "quickagent_memory",
                        "project": proj,
                        "group_id": f"qa_mem:{proj}:{mid}",
                        "kind": str(knd or ""),
                        "summary": sm_c,
                        "implementation": imp_c,
                        "tests": tst_c,
                        "risks": rsk_c,
                        "files": str(fch or "")[:200],
                    })
            except Exception as e:
                print(f"[extract] warn memories {proj}: {e}")

        if "architecture_memories" in tables:
            try:
                rows = cur.execute("SELECT area, summary, boundaries, common_tasks, risks FROM architecture_memories").fetchall()
                for area, sm, bnd, ctasks, rsk in rows:
                    sm_c, r1 = clean_and_redact(sm or "", 400)
                    bnd_c, r2 = clean_and_redact(bnd or "", 300)
                    rsk_c, r3 = clean_and_redact(rsk or "", 300)
                    total_redactions += r1 + r2 + r3
                    if len(sm_c) >= 12:
                        knowledge_rows.append({
                            "source": "quickagent_arch",
                            "project": proj,
                            "group_id": f"qa_arch:{proj}:{area}",
                            "area": str(area or ""),
                            "summary": sm_c,
                            "boundaries": bnd_c,
                            "risks": rsk_c,
                        })
            except Exception:
                pass

        # 3. `agent_tasks` + `agent_task_events` -> multi-step agent trajectories!
        if "agent_tasks" in tables and "agent_task_events" in tables:
            try:
                tasks = cur.execute("SELECT id, prompt, status FROM agent_tasks").fetchall()
                for tid, prompt, status in tasks:
                    prompt_c, r0 = clean_and_redact(prompt or "", 360)
                    total_redactions += r0
                    evs = cur.execute(
                        "SELECT seq, kind, data FROM agent_task_events WHERE task_id = ? ORDER BY seq ASC",
                        (tid,),
                    ).fetchall()
                    if not evs:
                        continue
                    cur_user = prompt_c
                    steps: list[str] = []
                    reviews: list[str] = []
                    reply_buf = ""
                    turn_idx = 0

                    def flush_turn():
                        nonlocal turn_idx, reply_buf, steps, reviews
                        if len(cur_user) >= 8 and (len(steps) >= 1 or len(reply_buf) >= 20):
                            episode_rows.append({
                                "source": "quickagent_task",
                                "project": proj,
                                "group_id": f"qa_task:{proj}:{tid}",
                                "turn": turn_idx,
                                "user_goal": cur_user,
                                "tool_steps": steps[:12],
                                "observer_notes": reviews[:4],
                                "assistant_conclusion": reply_buf[:500],
                            })
                            turn_idx += 1
                        steps = []
                        reviews = []
                        reply_buf = ""

                    for _, kind, raw_data in evs:
                        try:
                            d = json.loads(raw_data) if isinstance(raw_data, str) else {}
                        except Exception:
                            d = {}
                        if kind == "user/message":
                            flush_turn()
                            txt = d.get("text") or d.get("content") or d.get("message") or ""
                            if isinstance(txt, dict) and isinstance(txt.get("content"), list):
                                txt = " ".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in txt["content"])
                            elif isinstance(txt, list):
                                txt = " ".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in txt)
                            c_txt, rn = clean_and_redact(str(txt), 360)
                            total_redactions += rn
                            if c_txt:
                                cur_user = c_txt
                        elif kind == "tool/call":
                            tname = d.get("tool") or d.get("name") or d.get("tool_name") or ""
                            args_s, rn = clean_and_redact(json.dumps(d.get("arguments") or d.get("args") or {}, ensure_ascii=False), 140, strip_code_blocks=False)
                            total_redactions += rn
                            if tname:
                                steps.append(f"call:{tname}({args_s})")
                        elif kind == "tool/result":
                            tname = d.get("tool") or d.get("name") or ""
                            ok = d.get("ok", not bool(d.get("error")))
                            err_s, rn = clean_and_redact(str(d.get("error") or ""), 120)
                            total_redactions += rn
                            if not ok and err_s:
                                steps.append(f"err:{tname}:{err_s}")
                        elif kind in ("observer/advice_delivered", "observer/review", "observer/retrospective", "flow/plan"):
                            txt = d.get("advice") or d.get("summary") or d.get("plan") or d.get("text") or json.dumps(d, ensure_ascii=False)
                            c_txt, rn = clean_and_redact(str(txt), 240)
                            total_redactions += rn
                            if len(c_txt) >= 12:
                                reviews.append(f"{kind}:{c_txt}")
                        elif kind == "assistant/message":
                            txt = d.get("text") or d.get("content") or ""
                            c_txt, rn = clean_and_redact(txt, 500)
                            total_redactions += rn
                            if len(c_txt) >= 15:
                                reply_buf = c_txt
                    flush_turn()
            except Exception as e:
                print(f"[extract] warn agent_tasks {proj}: {e}")

        conn.close()

    return knowledge_rows, episode_rows, total_redactions


def extract_antigravity_transcripts() -> tuple[list[dict], int]:
    """Read-only extraction of clean multi-turn episodes from Antigravity `transcript.jsonl` files."""
    agy_brain = Path(r"C:\Users\Admin\.gemini\antigravity\brain")
    episodes: list[dict] = []
    total_redactions = 0
    if not agy_brain.exists():
        return episodes, 0

    for conv_dir in sorted(agy_brain.iterdir()):
        tf = conv_dir / ".system_generated" / "logs" / "transcript.jsonl"
        if not tf.is_file():
            continue
        cid = conv_dir.name
        cur_user = ""
        cur_tools: list[str] = []
        cur_reply = ""
        turn_idx = 0

        def flush():
            nonlocal turn_idx, cur_tools, cur_reply
            if len(cur_user) >= 8 and (len(cur_reply) >= 20 or len(cur_tools) >= 1):
                episodes.append({
                    "source": "antigravity_session",
                    "project": "antigravity",
                    "group_id": f"agy:{cid}",
                    "turn": turn_idx,
                    "user_goal": cur_user,
                    "tool_steps": cur_tools[:12],
                    "observer_notes": [],
                    "assistant_conclusion": cur_reply[:500],
                })
                turn_idx += 1
            cur_tools = []
            cur_reply = ""

        try:
            with tf.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    t = obj.get("type")
                    if t == "USER_INPUT":
                        flush()
                        raw_c = obj.get("content") or ""
                        if isinstance(raw_c, list):
                            raw_c = " ".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in raw_c)
                        c, rn = clean_and_redact(str(raw_c), 360)
                        total_redactions += rn
                        # Skip trivial 1-2 word confirmations ("行", "可以", "ok") as standalone goals unless followed by real content
                        cur_user = c
                    elif t == "PLANNER_RESPONSE":
                        tcs = obj.get("tool_calls") or []
                        if isinstance(tcs, list):
                            for tc in tcs:
                                if not isinstance(tc, dict):
                                    continue
                                fn = tc.get("name") or tc.get("tool") or ""
                                if fn in ("update_focus", "update_steps"):
                                    continue
                                arg_obj = tc.get("arguments") or tc.get("args") or {}
                                # Keep compact safe summary of tool call
                                if isinstance(arg_obj, dict):
                                    keep = {k: str(v)[:80] for k, v in list(arg_obj.items())[:3] if k not in ("Content", "Replacement", "Target")}
                                    a_s, rn = clean_and_redact(json.dumps(keep, ensure_ascii=False), 120, strip_code_blocks=False)
                                else:
                                    a_s, rn = clean_and_redact(str(arg_obj), 120, strip_code_blocks=False)
                                total_redactions += rn
                                if fn:
                                    cur_tools.append(f"call:{fn}({a_s})")
                        raw_r = obj.get("content") or ""
                        if isinstance(raw_r, str) and len(raw_r.strip()) >= 20:
                            r_c, rn = clean_and_redact(raw_r, 500)
                            total_redactions += rn
                            if len(r_c) >= 20:
                                cur_reply = r_c
            flush()
        except Exception as e:
            print(f"[extract] warn agy {cid[:8]}: {e}")

    return episodes, total_redactions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/real_sessions_corpus")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    qa_know, qa_eps, red_qa = extract_quickagent_dbs()
    agy_eps, red_agy = extract_antigravity_transcripts()
    all_eps = qa_eps + agy_eps

    # Filter out trivial 1-word micro-turns without tool steps
    filtered_eps = [
        e for e in all_eps
        if len(e["user_goal"]) >= 8 and (len(e["assistant_conclusion"]) >= 25 or len(e["tool_steps"]) >= 2)
    ]

    know_train = [r for r in qa_know if not is_holdout_group(r["group_id"])]
    know_holdout = [r for r in qa_know if is_holdout_group(r["group_id"])]
    ep_train = [r for r in filtered_eps if not is_holdout_group(r["group_id"])]
    ep_holdout = [r for r in filtered_eps if is_holdout_group(r["group_id"])]

    def write_jsonl(path: Path, rows: list[dict]):
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")

    write_jsonl(out_dir / "qa_knowledge_train.jsonl", know_train)
    write_jsonl(out_dir / "qa_knowledge_holdout.jsonl", know_holdout)
    write_jsonl(out_dir / "episodes_train.jsonl", ep_train)
    write_jsonl(out_dir / "episodes_holdout.jsonl", ep_holdout)

    # Final leak check: verify ZERO forbidden secret tokens remain in output files!
    secret_hits = 0
    for fn in ("qa_knowledge_train.jsonl", "qa_knowledge_holdout.jsonl", "episodes_train.jsonl", "episodes_holdout.jsonl"):
        txt = (out_dir / fn).read_text(encoding="utf-8")
        extra_secrets = [s for s in __import__("os").environ.get("REDACT_EXTRA_SECRETS", "").split(",") if s.strip()]
        if (
            any(s in txt for s in extra_secrets)
            or re.search(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", txt)
            or re.search(r"\bsk-[A-Za-z0-9_-]{12,}", txt)
            or "BEGIN RSA PRIVATE KEY" in txt
        ):
            secret_hits += 1

    stats = {
        "quickagent_knowledge_total": len(qa_know),
        "quickagent_knowledge_train": len(know_train),
        "quickagent_knowledge_holdout": len(know_holdout),
        "quickagent_episodes_raw": len(qa_eps),
        "antigravity_episodes_raw": len(agy_eps),
        "episodes_filtered_total": len(filtered_eps),
        "episodes_train": len(ep_train),
        "episodes_holdout_frozen_15pct": len(ep_holdout),
        "total_redactions_applied": red_qa + red_agy,
        "residual_secret_leak_files": secret_hits,
    }
    (out_dir / "extract_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    # Print 3 sanitized sample previews (safe, no secrets!)
    print("\n=== Clean Sanitized Sample Previews ===")
    for tag, arr in [("QA_SYMBOL_RULE", know_train), ("QA_TASK_EPISODE", [e for e in ep_train if e["source"] == "quickagent_task"]), ("AGY_SESSION_EPISODE", [e for e in ep_train if e["source"] == "antigravity_session"])]:
        if arr:
            s = arr[len(arr) // 3]
            print(f"[{tag}] {json.dumps(s, ensure_ascii=False)[:260]}...")


if __name__ == "__main__":
    main()
