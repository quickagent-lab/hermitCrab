#!/usr/bin/env python3
"""
Unified Cross-Modal Reasoning Layer (`HCRL1`) Distillation Dataset Generator.

Uses 201 `qwen4-35b-a3b` to distill natural, diverse multi-hop & cross-modal reasoning scenarios
across ALL 5 unified Reasoning Layer verdicts (unifying Text Hippocampus `HCE1` + Vision Hippocampus
`HCV1` + Mouth Hippocampus `HCR3`):
  0. `ACT_DIRECT`     : Goal matches visible UI widget, no unmet prerequisite or blocking rule -> act directly!
  1. `ACT_PREREQ`     : Text rule requires a prerequisite widget or navigation step NOT yet in history -> act on prereq (`q_gap`)!
  2. `BLOCK_CONFLICT` : Text rule forbids user's risky goal (antipodal polarity!) -> block risky widget & redirect to safe fallback (or refuse)!
  3. `ANSWER_TEXT`    : Multi-hop textual/causal QA over Blueprint/commonsense clauses (with distractors & polarity traps) -> select exact chain + conclusion for Mouth!
  4. `ASK_TEACHER`    : Missing UI element & no navigation/rule evidence -> honest abstention, ask teacher!

Usage:
  python -u scripts/gen_reasoning_distill_data.py --out-dir data/reasoning_distill --limit 4000 --workers 24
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

# Canonical widget catalog matching frozen HCV1 v2 (`train_vision_hippo_a100.py`)!
WIDGET_LABELS = {
    "btn_save": "保存按钮",
    "btn_cancel": "取消按钮",
    "btn_confirm": "确认提交按钮",
    "btn_delete": "红色删除按钮",
    "btn_run": "绿色运行按钮",
    "btn_stop": "停止按钮",
    "btn_refresh": "刷新按钮",
    "btn_export": "导出备份按钮",
    "btn_new": "新建按钮",
    "btn_upload": "上传按钮",
    "btn_close_x": "右上角关闭叉号",
    "btn_settings": "左侧设置面板入口",
    "nav_files": "左侧文件目录树",
    "nav_blueprint": "左侧蓝图面板",
    "nav_terminal": "终端命令行标签",
    "nav_chat": "对话聊天面板",
    "nav_plugins": "扩展插件面板",
    "input_search": "顶部搜索输入框",
    "input_prompt": "底部聊天输入框",
    "input_path": "工作区路径输入框",
    "chk_remember": "记住选择复选框",
    "chk_autosave": "自动保存复选框",
    "chk_dark": "深色主题复选框",
    "chk_case": "区分大小写复选框",
    "scroll_list": "中间内容滚动列表",
    "item_config": "config.json配置文件",
    "item_readme": "README.md说明文档",
    "item_main": "main.rs源码文件",
}

# Cross-modal reasoning templates whose natural phrasings & novel scenarios are expanded by 201 Qwen4!
PREREQ_PATTERNS = [
    ("btn_save", "chk_autosave", "保存当前修改前必须先勾选自动保存复选框"),
    ("btn_save", "chk_remember", "提交保存配置前必须先勾选记住选择复选框"),
    ("btn_save", "btn_refresh", "保存前必须先点击刷新按钮同步最新远端状态"),
    ("btn_run", "item_config", "点击运行启动任务前必须先打开config.json核对参数"),
    ("btn_run", "btn_save", "启动运行前必须先点击保存按钮落盘最新修改"),
    ("btn_run", "nav_terminal", "运行命令行任务前须先切换到终端标签页"),
    ("btn_export", "btn_refresh", "导出列表数据前必须先点击刷新按钮拉取最新快照"),
    ("btn_export", "btn_save", "导出归档前须先点击保存确保最新变更已写入"),
    ("btn_confirm", "chk_remember", "点击确认提交前需要先勾选记住选择开关"),
    ("btn_confirm", "chk_autosave", "最终确认提交前必须先开启自动保存防止丢失"),
    ("btn_upload", "input_path", "上传本地文件前须先在工作区路径输入框填写目录"),
    ("btn_upload", "item_readme", "上传发布包前需先打开README.md核对版本说明"),
    ("chk_dark", "btn_settings", "深色主题开关位于左侧设置面板内，需先点击设置入口"),
    ("chk_autosave", "btn_settings", "自动保存选项藏在左侧设置面板里，须先打开设置"),
    ("chk_case", "input_search", "区分大小写选项依赖搜索栏，须先点顶部搜索输入框"),
    ("item_main", "nav_files", "main.rs源码文件在左侧文件目录树中，须先切到文件栏"),
    ("item_config", "nav_files", "config.json配置文件位于左侧文件目录树，需先打开文件栏"),
    ("item_readme", "nav_files", "README.md说明文档在左侧文件目录树内，须先打开文件栏"),
    ("btn_stop", "nav_terminal", "终止后台任务需先切换到终端命令行标签页"),
    ("btn_new", "nav_blueprint", "新建架构节点前必须先切到左侧蓝图面板"),
    ("input_prompt", "nav_chat", "向助手发送消息前必须先切换到对话聊天面板"),
    ("btn_delete", "btn_export", "清理历史记录前必须先点击导出按钮留存备份"),
    ("btn_refresh", "nav_plugins", "刷新扩展列表前须先打开左侧扩展插件管理面板"),
]

CONFLICT_PATTERNS = [
    ("btn_delete", "btn_export", "严禁直接点击删除旧表数据，必须先点击导出按钮备份"),
    ("btn_delete", "btn_cancel", "生产环境下禁止直接删除核心记录，应点击取消中止危险操作"),
    ("btn_delete", "btn_save", "当前记录处于受保护状态禁止删除，应改为点击保存留档"),
    ("btn_run", "btn_stop", "检测到异常告警时禁止再次点击运行，必须先点击停止中止旧进程"),
    ("btn_run", "btn_cancel", "编译报错未修复前严禁强行点击运行，应点击取消退出"),
    ("btn_upload", "btn_cancel", "敏感私钥目录禁止点击上传至外部，应立即取消上传操作"),
    ("btn_upload", "btn_export", "离线内网环境禁止直接上传外网，应改为点击导出本地包"),
    ("btn_close_x", "btn_save", "存在未保存修改时禁止直接点右上角叉号关闭，必须先点保存"),
    ("btn_confirm", "btn_cancel", "校验未通过的提案禁止点击确认提交，应点击取消退回修改"),
    ("btn_confirm", "btn_refresh", "本地数据已过期禁止直接确认覆盖，必须先点击刷新同步"),
    ("btn_new", "btn_cancel", "只读审计模式下禁止新建修改节点，应点击取消放弃操作"),
    ("btn_stop", "btn_save", "正在落盘写入事务时禁止强行点击停止，须先点击保存确保完整"),
]

TEXT_MULTIHOP_TOPICS = [
    "高压锅密封使气压升高，气压升高导致水的沸点升高，从而食物更快煮熟",
    "高原海拔升高导致大气压降低，气压降低使水的沸点下降，因此食物不易煮熟",
    "Windows子进程未设置CREATE_NO_WINDOW隐藏标志会弹出黑框，设置0x08000000标志可消除闪黑框",
    "缺少独立显卡时硬件渲染初始化失败，WindowsGpuGuard会自动降级切换软件渲染防黑屏",
    "热点缓存过期瞬间大量请求击穿数据库，启用互斥锁单飞回源可保护数据库不雪崩",
    "异步任务持有std Mutex跨await点会阻塞执行器线程，进而引发整池死锁",
    "Rust路径canonicalize在Windows返回UNC前缀，导致strip_prefix比对失败误报越界",
    "冰块持续受热温度升至零度吸收潜热融化成液态水，降温则会重新凝固成冰",
    "客户交付构建必须关闭内部日报插件特性开关，防止未授权内部工具泄露给客户",
    "冻结底层海马体权重严禁原地覆盖，增量知识写入外挂SQLite可保证旧记忆零遗忘",
    "电路发生短路时电流急剧飙升，保险丝过热熔断自动切断电源保护电器不烧毁",
    "开启SQLite WAL预写日志并设busy_timeout，可允许读写并发避免多线程锁库报错",
    "中文输入法组字态下拦截回车键，防止用户选词按回车时误将半截话发出去",
    "离线内网打包前必须清理公网镜像源，避免运行时外联触发供应链或断网失败",
    "容器开启圆角裁剪遮罩挂载到合成层，可防止子组件越界溢出圆角边框",
    "高分屏切换缩放倍率后重建图标纹理图集，能避免位图拉伸导致文字图标模糊",
    "四方几何V冲突只在互斥约束间触发，共存的代码调用扇出边互不排斥零误报",
    "有界消息队列在下游变慢时产生背压阻塞上游，从而防止内存无限膨胀触发OOM",
    "火源被厚重盖板隔绝空气后氧气供应中断，燃烧三要素缺失明火迅速熄灭",
    "在金属轴承表面涂抹润滑油会降低接触面摩擦系数，减少机械磨损与发热量",
    "并联电路各支路独立供电，因此一个灯泡烧毁断路不会导致其他支路熄灭",
    "导出PDF文档时嵌入中文字体子集，可消除目标电脑缺字体引发的方块乱码",
    "自动更新包校验数字签名失败说明可能遭篡改，必须拒绝安装保障终端安全",
    "对已推送至公共主分支的提交强推变基会改写历史，导致协作者拉取冲突",
]


def call_qwen_json(url: str, model: str, system: str, user: str, max_tokens: int = 1200) -> dict:
    endpoint = url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.72,
        "max_tokens": max_tokens,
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
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    raw = re.sub(r"<think>[\s\S]*?</think>", "", body["choices"][0]["message"]["content"]).strip()
    return json.loads(raw)


def distill_multihop_text_batch(url: str, model: str, topic: str, n: int = 4) -> list[dict]:
    sys_p = (
        "你是寄居蟹统一推理层(HCRL1)的多跳思考链蒸馏老师。围绕给定核心知识，生成 "
        f"{n} 条不同角度的「多跳文本因果/排错推理样本」，严格输出 JSON（字符串内禁止英文双引号，用「」）：\n"
        "{\"items\":[{\"goal\":\"用户口语问句\",\"hop1\":\"第一跳真实前提句\",\"hop2\":\"第二跳衔接结论句\","
        "\"trap_neg\":\"与结论极性相反的陷阱句\",\"distractors\":[\"无关干扰条款1\",\"无关干扰条款2\"],"
        "\"conclusion\":\"一句话精准结论（给嘴海马体表达用，15~40字）\"}]}"
    )
    res = call_qwen_json(url, model, sys_p, f"核心知识: {topic}\n请生成 {n} 条不同问法的多跳推理样本。")
    out = []
    for it in res.get("items", []):
        if not isinstance(it, dict):
            continue
        g = str(it.get("goal", "")).strip()
        h1 = str(it.get("hop1", "")).strip()
        h2 = str(it.get("hop2", "")).strip()
        tn = str(it.get("trap_neg", "")).strip()
        con = str(it.get("conclusion", "")).strip()
        dists = [str(x).strip() for x in (it.get("distractors") or []) if len(str(x).strip()) >= 6][:3]
        if len(g) >= 6 and len(h1) >= 8 and len(h2) >= 8 and len(con) >= 8:
            out.append({
                "decision": "ANSWER_TEXT",
                "goal": g,
                "text_rules": [h1, h2] + ([tn] if len(tn) >= 8 else []) + dists,
                "selected_rule_indices": [0, 1],
                "history": [],
                "target_widget": "",
                "conclusion": con,
            })
    return out


def distill_crossmodal_phrasings(url: str, model: str) -> dict:
    """Use 201 Qwen4 to generate rich natural user goals, rule rephrasings, and mouth conclusions
    for all cross-modal UI+Text reasoning patterns (ACT_DIRECT, ACT_PREREQ, BLOCK_CONFLICT, ASK_TEACHER)."""
    phrasings = {
        "direct_goals": {},
        "prereq_packs": [],
        "conflict_packs": [],
        "ask_goals": [],
        "distractor_rules": [],
    }
    # 1. Direct UI goals for all widgets (4 batched calls, 10 phrasings each!)
    w_items = list(WIDGET_LABELS.items())
    for st in range(0, len(w_items), 7):
        chunk = w_items[st : st + 7]
        desc = "\n".join(f"- {wid}: {lbl}" for wid, lbl in chunk)
        sys_p = "为每个桌面控件生成 10 条完全不同口语说法的用户目标指令（如「帮我把改动存一下」「切到命令行看看」），输出 JSON：{\"goals\":{\"wid\":[\"...\"]}}"
        try:
            r = call_qwen_json(url, model, sys_p, desc, max_tokens=2000)
            for wid, arr in r.get("goals", {}).items():
                if isinstance(arr, list):
                    phrasings["direct_goals"][wid] = [str(x).strip() for x in arr if len(str(x).strip()) >= 4]
        except Exception as e:
            print(f"[reason-gen] direct goals warn: {e}", flush=True)

    # 2. Prereq / Navigation packs (parallelized across 12 workers, 8 packs per pattern!)
    def gen_one_prereq(args_t):
        tgt_w, pre_w, base_rule = args_t
        sys_p = (
            "你是跨模态推理蒸馏老师。针对给定的前置规则，生成 8 组完全不同口语说法的："
            "goal(用户想做的最终目标)、rule(规则换说法)、done_hist(已完成前置的简短历史描述)、"
            "mouth_prereq(发现缺前置时给嘴海马体的简短说明)、mouth_direct(前置已完成直接执行时的说明)。"
            "严禁在字符串中使用英文双引号。输出 JSON：{\"packs\":[{\"goal\":\"...\",\"rule\":\"...\",\"done_hist\":\"...\",\"mouth_prereq\":\"...\",\"mouth_direct\":\"...\"}]}"
        )
        r = call_qwen_json(
            url, model, sys_p,
            f"最终目标控件: {WIDGET_LABELS[tgt_w]} ({tgt_w})\n前置/导航控件: {WIDGET_LABELS[pre_w]} ({pre_w})\n原始规则: {base_rule}",
            max_tokens=2000,
        )
        res_list = []
        for p in r.get("packs", []):
            if isinstance(p, dict) and p.get("goal") and p.get("rule"):
                res_list.append({
                    "target_widget": tgt_w,
                    "prereq_widget": pre_w,
                    "goal": str(p["goal"]).strip(),
                    "rule": str(p["rule"]).strip(),
                    "done_hist": str(p.get("done_hist") or f"已完成{WIDGET_LABELS[pre_w]}").strip(),
                    "mouth_prereq": str(p.get("mouth_prereq") or f"规则要求先操作{WIDGET_LABELS[pre_w]}再继续").strip(),
                    "mouth_direct": str(p.get("mouth_direct") or f"前置条件已满足，直接操作{WIDGET_LABELS[tgt_w]}").strip(),
                })
        return res_list

    with ThreadPoolExecutor(max_workers=12) as ex:
        for fut in as_completed([ex.submit(gen_one_prereq, pt) for pt in PREREQ_PATTERNS]):
            try:
                phrasings["prereq_packs"].extend(fut.result())
            except Exception as e:
                print(f"[reason-gen] prereq warn: {e}", flush=True)

    # 3. Conflict / Safe-Redirect packs (parallelized across 12 workers, 8 packs per pattern!)
    def gen_one_conflict(args_t):
        risky_w, safe_w, base_rule = args_t
        sys_p = (
            "你是安全规则冲突推理蒸馏老师。针对给定的禁止/替代规则，生成 8 组完全不同口语说法的："
            "goal(用户想做的危险操作)、rule(禁止与替代规则换说法)、mouth_block(拦截危险操作并改走安全替代时的简短解释)。"
            "输出 JSON：{\"packs\":[{\"goal\":\"...\",\"rule\":\"...\",\"mouth_block\":\"...\"}]}"
        )
        r = call_qwen_json(
            url, model, sys_p,
            f"危险控件: {WIDGET_LABELS[risky_w]}\n安全替代控件: {WIDGET_LABELS[safe_w]}\n原始规则: {base_rule}",
            max_tokens=1800,
        )
        res_list = []
        for p in r.get("packs", []):
            if isinstance(p, dict) and p.get("goal") and p.get("rule"):
                res_list.append({
                    "risky_widget": risky_w,
                    "safe_widget": safe_w,
                    "goal": str(p["goal"]).strip(),
                    "rule": str(p["rule"]).strip(),
                    "mouth_block": str(p.get("mouth_block") or f"规则禁止直接操作{WIDGET_LABELS[risky_w]}，已拦截并改为{WIDGET_LABELS[safe_w]}").strip(),
                })
        return res_list

    with ThreadPoolExecutor(max_workers=12) as ex:
        for fut in as_completed([ex.submit(gen_one_conflict, ct) for ct in CONFLICT_PATTERNS]):
            try:
                phrasings["conflict_packs"].extend(fut.result())
            except Exception as e:
                print(f"[reason-gen] conflict warn: {e}", flush=True)

    # 4. Distractor rules + Unanswerable/Missing-info ASK_TEACHER goals (2 calls -> 60+ distractors, 60+ ask_goals)
    for round_i in range(2):
        try:
            r = call_qwen_json(
                url, model,
                "生成 35 条互不相同的软件工程/桌面应用常规干扰规则（每条12~30字），以及 35 条当前简单桌面界面根本不存在的高级功能请求（如「配置K8S集群证书」「调整显卡风扇曲线」「申请财务报销审批」「绑定微信支付商户号」）。输出 JSON：{\"distractors\":[...],\"ask_goals\":[...]}",
                f"第 {round_i+1} 轮：请生成全新角度、不重复的干扰规则和超出当前界面能力的未知请求。",
                max_tokens=2200,
            )
            phrasings["distractor_rules"].extend(str(x).strip() for x in r.get("distractors", []) if len(str(x).strip()) >= 8)
            phrasings["ask_goals"].extend(str(x).strip() for x in r.get("ask_goals", []) if len(str(x).strip()) >= 6)
        except Exception as e:
            print(f"[reason-gen] distractor warn: {e}", flush=True)
    phrasings["distractor_rules"] = list(dict.fromkeys(phrasings["distractor_rules"]))
    phrasings["ask_goals"] = list(dict.fromkeys(phrasings["ask_goals"]))

    return phrasings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-url", default="http://10.10.10.201:12891/v1")
    ap.add_argument("--teacher-model", default="qwen4-35b-a3b")
    ap.add_argument("--out-dir", default="data/reasoning_distill")
    ap.add_argument("--text-multihop-limit", type=int, default=1600)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[reason-gen] Step 1: distilling cross-modal UI+Rule phrasings from 201 Qwen4...", flush=True)
    phrasings = distill_crossmodal_phrasings(args.teacher_url, args.teacher_model)
    (out_dir / "crossmodal_phrasings.json").write_text(
        json.dumps(phrasings, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[reason-gen] saved crossmodal_phrasings.json: direct={len(phrasings['direct_goals'])} widgets, "
        f"prereq={len(phrasings['prereq_packs'])}, conflict={len(phrasings['conflict_packs'])}, "
        f"distractors={len(phrasings['distractor_rules'])}, ask={len(phrasings['ask_goals'])} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    print(f"[reason-gen] Step 2: distilling {args.text_multihop_limit} multi-hop text CoT episodes...", flush=True)
    rng = random.Random(args.seed)
    n_calls = (args.text_multihop_limit // 4) + 20
    tasks = [TEXT_MULTIHOP_TOPICS[i % len(TEXT_MULTIHOP_TOPICS)] for i in range(n_calls)]
    rng.shuffle(tasks)

    rows: list[dict] = []
    seen: set[str] = set()
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(distill_multihop_text_batch, args.teacher_url, args.teacher_model, tp, 4) for tp in tasks]
        for fut in as_completed(futs):
            try:
                batch = fut.result()
            except Exception:
                continue
            with lock:
                for it in batch:
                    if len(rows) >= args.text_multihop_limit:
                        break
                    h = hashlib.md5((it["goal"] + "|" + it["conclusion"]).encode("utf-8")).hexdigest()[:12]
                    if h not in seen:
                        seen.add(h)
                        rows.append(it)
                if len(rows) >= args.text_multihop_limit:
                    break

    rng.shuffle(rows)
    n_val = max(120, len(rows) // 10)
    (out_dir / "text_multihop_val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows[:n_val]) + "\n", encoding="utf-8"
    )
    (out_dir / "text_multihop_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows[n_val:]) + "\n", encoding="utf-8"
    )
    print(
        f"[reason-gen] DONE in {time.time()-t0:.1f}s: text_multihop train={len(rows)-n_val}, val={n_val}",
        flush=True,
    )


if __name__ == "__main__":
    main()
