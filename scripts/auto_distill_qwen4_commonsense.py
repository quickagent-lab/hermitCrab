#!/usr/bin/env python3
"""
Automatic Pure-Text Qwen4 `<think>` Commonsense & Smart-RAG Distillation Pipeline (Round 1).

Runs 100% on free LAN 201 `qwen4-35b-a3b` (`enable_thinking: true`!) at ¥0 cost:
  - Covers 16 diverse text-only commonsense + software/engineering domains:
      * 13 TRAIN domains (strictly isolated)
      * 3 STRICTLY HELD-OUT UNSEEN DOMAINS (`医疗健康禁忌`, `金融账务常识`, `安全与权限控制`) ->
        ZERO topic overlap with train, serving as permanent zero-shot commonsense blind exam!
  - For EVERY topic, Qwen4 runs real `<think>` slow reasoning and emits a verified multi-hop cluster:
      * `goal` (zero-literal-overlap colloquial query)
      * `decision` (`ANSWER_TEXT | ACT_PREREQ | BLOCK_CONFLICT | ASK_TEACHER | ACT_DIRECT`)
      * `hops` (2..3 causal/logical premise clauses)
      * `polarity_trap` (exact opposite-polarity false rule)
      * `swap_trap` (reversed causal/order trap)
      * `distractors` (2 plausible irrelevant rules)
      * `soft_scores` (Qwen4's per-slot logical support/conflict soft scores for ranking distillation!)
      * `think_steps` (step1_focus, step2_bridge_or_gap, missing_gap_clause -> supervises HCOM1 hop-by-hop!)
      * `wrong_history`, `done_history`, `conclusion`
  - Built-in Watchdog: logs live throughput/error rate every 100 jobs; aborts cleanly if error rate > 35%.

Usage:
  python -u scripts/auto_distill_qwen4_commonsense.py \
      --out-dir data/qwen4_commonsense_r1 \
      --train-limit 2400 --unseen-domain-limit 420 --workers 16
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

TRAIN_DOMAINS = [
    ("物理力学与热学", ["气压与沸点", "热胀冷缩与相变", "摩擦与润滑", "杠杆滑轮与受力平衡", "浮力与密度", "惯性与刹车制动"]),
    ("日常安全与应急", ["火灾灭火与隔绝氧气", "燃气泄漏处置", "触电急救与断电", "雷雨防雷与高空防护", "食物中毒与保鲜", "化学品混用禁忌"]),
    ("电路与能源常识", ["串联与并联电路", "短路熔断与过载保护", "接地漏电保护", "锂电池过充过放", "光伏储能与逆变", "静电放电防护"]),
    ("逻辑推理与反证", ["充分条件与必要条件", "逆否命题等价性", "排中律与反证法", "归因谬误与相关性", "传递律与互斥集合", "边界反例证伪"]),
    ("数据库与并发", ["WAL预写日志与锁超时", "事务隔离与脏读幻读", "死锁成因与加锁顺序", "索引失效与回表", "热点缓存击穿与单飞锁", "幂等键防重复扣款"]),
    ("操作系统与网络", ["进程线程与死锁", "虚拟内存与OOM背压", "TCP三次握手与超时重传", "DNS解析与回环监听", "文件描述符泄漏", "子进程隐藏窗口与信号"]),
    ("软件工程与排错", ["路径规范化与越界校验", "空指针与前置判空", "依赖循环与分层解耦", "编码乱码与字体子集", "异步跨await持锁阻塞", "回归测试与蓝图核对"]),
    ("分布式与容错", ["熔断限流与降级兜底", "消息队列背压与死信", "主从复制延迟与脑裂", "重试退避与雪崩防护", "分布式锁续期与时钟漂移", "灰度发布与快速回滚"]),
    ("数据管道与存储", ["增量备份与删前归档", "日志轮转与磁盘写满", "分片均衡与热点倾斜", "数据校验和防篡改", "冷热分层与压缩归档", "幂等重放与断点续传"]),
    ("算法与数据结构", ["哈希冲突与扩容", "有序二分与边界条件", "拓扑排序与有向环检测", "滑动窗口与单调队列", "图搜索剪枝与死循环", "浮点精度与整数溢出"]),
    ("日常办公与协作", ["版本分支保护与禁止强推", "敏感凭据脱敏与防外泄", "离线打包去公网依赖", "发布签核与变更审计", "文档同步与冲突合并", "跨平台换行与路径分隔"]),
    ("交通出行与气象", ["高原低氧与海拔爬升", "雨雪路面制动距离", "能见度与雾灯开启", "逆风油耗与空气阻力", "雷暴对流与航班延误", "疲劳驾驶与安全车距"]),
    ("机械制造与材料", ["金属疲劳与应力集中", "防锈涂层与电化学腐蚀", "轴承磨损与散热间隙", "焊接热变形与退火", "公差配合与装配干涉", "阻尼减振与共振频率"]),
]

# STRICTLY HELD-OUT UNSEEN DOMAINS (ZERO overlap with TRAIN_DOMAINS!)
UNSEEN_HOLDOUT_DOMAINS = [
    ("医疗健康禁忌", ["高海拔与心血管禁忌", "药物配伍禁忌与酒精冲突", "发烧物理降温与脱水补液", "过敏休克与肾上腺素", "外伤止血与破伤风预防", "空腹服药与胃黏膜保护"]),
    ("金融账务常识", ["复式记账借贷平衡", "先扣减冻结再清算防超卖", "利率通胀与实际购买力", "担保连带责任与风险隔离", "跨境汇率波动与对冲", "异常大额交易风控拦截"]),
    ("安全与权限控制", ["最小权限原则与越权拦截", "数字签名校验防包篡改", "SQL注入与参数化查询", "私钥隔离与零明文落盘", "双因素认证与防重放攻击", "供应链投毒与离线隔离"]),
]

VALID_DECISIONS = {"ACT_DIRECT", "ACT_PREREQ", "BLOCK_CONFLICT", "ANSWER_TEXT", "ASK_TEACHER"}

SYSTEM_THINK_DISTILL = (
    "你是寄居蟹 64D/8×8 算子推理层的慢思考常识蒸馏老师。请先做简明精准的思考（思考控制在200字以内），"
    "然后严格输出 1 个纯 JSON 对象，构造 1 条【零字面重叠口语提问 + 多跳常识推理链 + 极性/倒序/无关干扰 + 逐跳思考轨迹】样本。\n"
    "硬性要求：\n"
    "1. 字符串内严禁英文双引号（统一用「」）；\n"
    "2. goal 必须用自然口语发问，尽量避免照抄 hops 里的专业原词；\n"
    "3. decision 从 5 类中自然选择（确保多跳问答 ANSWER_TEXT、缺前置 ACT_PREREQ、禁忌拦截 BLOCK_CONFLICT、条件满足 ACT_DIRECT、证据不足 ASK_TEACHER 均有覆盖）；\n"
    "4. hops 含 2 条逻辑相连的真实常识句（hop1 -> hop2）；polarity_trap 是极性取反的错误常识句；swap_trap 是因果/主宾倒置的错误句；distractors 是 2 条无关干扰句；\n"
    "5. soft_scores 依次给出 [hop1, hop2, polarity_trap, swap_trap, dist1, dist2] 的逻辑支持分（范围 -1.0 到 1.0，正数代表真支持，负数代表极性冲突/反例，0.0 代表无关干扰）；\n"
    "6. 严格输出 JSON：\n"
    "{\"goal\":\"口语化问题或意图(12~45字)\","
    "\"decision\":\"ANSWER_TEXT|ACT_PREREQ|BLOCK_CONFLICT|ACT_DIRECT|ASK_TEACHER\","
    "\"hops\":[\"第1跳真实常识前提(12~50字)\",\"第2跳真实常识推论(12~50字)\"],"
    "\"polarity_trap\":\"与核心常识极性相反的陷阱句(12~50字)\","
    "\"swap_trap\":\"把因果或前后置方向颠倒的陷阱句(12~50字)\","
    "\"distractors\":[\"看似相关但实际无关的干扰常识1(12~45字)\",\"无关干扰常识2(12~45字)\"],"
    "\"soft_scores\":[0.95, 0.90, -0.90, -0.60, 0.0, 0.0],"
    "\"done_history\":\"若为ACT_DIRECT且前置已满足时填已完成步骤，否则空串\","
    "\"wrong_history\":\"看似像已完成但实际无关的错误历史步骤(10~35字)\","
    "\"step1_focus\":\"第1跳思考应先锁定哪条线索(10~35字)\","
    "\"step2_bridge_gap\":\"第2跳思考推导出的关键衔接或缺失前提q_gap(10~35字)\","
    "\"conclusion\":\"最终精炼中文结论(15~45字)\"}"
)


def call_qwen_think_json(url: str, model: str, domain: str, subtopic: str, target_dec: str, seed_idx: int) -> dict | None:
    endpoint = url.rstrip("/") + "/chat/completions"
    user_p = (
        f"领域：{domain}\n子主题：{subtopic}\n"
        f"请围绕该子主题构造第 #{seed_idx} 个全新具体生活/工程场景，目标决策类型优先为：{target_dec}。\n"
        f"如果是 ACT_PREREQ，请体现「做某事必须先满足前置条件，且 wrong_history 未满足」；"
        f"如果是 BLOCK_CONFLICT，请体现「某高危做法因常识禁忌必须拦截并改走安全替代」；"
        f"如果是 ACT_DIRECT，请体现「前置已满足或无冲突可直接执行」；"
        f"如果是 ANSWER_TEXT，请体现「需要两跳常识串联才能正确回答」；"
        f"如果是 ASK_TEACHER，请体现「现有常识线索与目标不匹配，不足以胡乱下结论」。"
    )
    payload = {
        "model": model,
        "temperature": 0.65,
        "max_tokens": 3600,
        # Do NOT mix response_format=json_object with enable_thinking=True on vLLM (they conflict!)
        "chat_template_kwargs": {"enable_thinking": True},
        "messages": [
            {"role": "system", "content": SYSTEM_THINK_DISTILL},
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
        m_th = re.search(r"<think>([\s\S]*?)</think>", raw)
        if m_th and not think_raw:
            think_raw = m_th.group(1).strip()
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
            "domain": domain,
            "subtopic": subtopic,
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


def run_pool(
    tag: str,
    domains: list[tuple[str, list[str]]],
    limit: int,
    url: str,
    model: str,
    workers: int,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    dec_cycle = ["ANSWER_TEXT", "ANSWER_TEXT", "ACT_PREREQ", "ACT_PREREQ", "BLOCK_CONFLICT", "ACT_DIRECT", "ASK_TEACHER"]
    jobs = []
    # Over-schedule by 12% so dedup/failures still hit exact limit cleanly
    n_jobs = int(limit * 1.12) + 16
    all_pairs = [(d, st) for d, subs in domains for st in subs]
    for i in range(n_jobs):
        d, st = all_pairs[i % len(all_pairs)]
        jobs.append((d, st, dec_cycle[i % len(dec_cycle)], i + 1))
    rng.shuffle(jobs)

    rows: list[dict] = []
    seen: set[str] = set()
    lock = threading.Lock()
    done_cnt = 0
    fail_cnt = 0
    t0 = time.time()

    ex = ThreadPoolExecutor(max_workers=workers)
    aborted_err = None
    try:
        futs = [ex.submit(call_qwen_think_json, url, model, d, st, dec, idx) for d, st, dec, idx in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            with lock:
                done_cnt += 1
                if r is None:
                    fail_cnt += 1
                else:
                    h = hashlib.md5((r["goal"] + "|" + r["conclusion"]).encode("utf-8")).hexdigest()[:12]
                    if h not in seen and len(rows) < limit:
                        seen.add(h)
                        rows.append(r)
                if done_cnt % 50 == 0 or len(rows) >= limit:
                    fail_rate = fail_cnt / max(1, done_cnt)
                    avg_th = sum(x.get("think_chars", 0) for x in rows) / max(1, len(rows))
                    print(
                        f"  [{tag}] done={done_cnt}/{len(jobs)} valid={len(rows)}/{limit} "
                        f"fail={fail_rate*100:.1f}% avg_think={avg_th:.0f}ch | {time.time()-t0:.1f}s",
                        flush=True,
                    )
                    if done_cnt >= 50 and fail_rate > 0.30:
                        aborted_err = RuntimeError(f"ANOMALY: high distillation failure rate {fail_rate*100:.1f}% in {tag}!")
                        break
                if len(rows) >= limit:
                    break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    if aborted_err is not None:
        raise aborted_err
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-url", default="http://10.10.10.201:12891/v1")
    ap.add_argument("--teacher-model", default="qwen4-35b-a3b")
    ap.add_argument("--out-dir", default="data/qwen4_commonsense_r1")
    ap.add_argument("--train-limit", type=int, default=2000)
    ap.add_argument("--unseen-domain-limit", type=int, default=360)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[auto-distill] starting Qwen4 <think> commonsense distillation (train={args.train_limit}, unseen_domains={args.unseen_domain_limit})...", flush=True)
    tr_rows = run_pool("TRAIN_13DOM", TRAIN_DOMAINS, args.train_limit, args.teacher_url, args.teacher_model, args.workers, args.seed)
    ho_rows = run_pool("UNSEEN_3DOM", UNSEEN_HOLDOUT_DOMAINS, args.unseen_domain_limit, args.teacher_url, args.teacher_model, args.workers, args.seed + 777)

    (out_dir / "train_commonsense.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in tr_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "unseen_domains_blind.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in ho_rows) + "\n", encoding="utf-8"
    )
    summary = {
        "train_count": len(tr_rows),
        "unseen_domain_blind_count": len(ho_rows),
        "train_domains": [d for d, _ in TRAIN_DOMAINS],
        "unseen_blind_domains": [d for d, _ in UNSEEN_HOLDOUT_DOMAINS],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[auto-distill] DONE:\n" + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
