#!/usr/bin/env python3
"""
Round-3 Super-Distillation: 28 Diverse Text-Only Domains (`3,600` Qwen4 `<think>` Commonsense Clusters).

Strictly ZERO overlap with the 3 frozen unseen blind domains (`医疗健康禁忌`, `金融账务常识`, `安全与权限控制`)!
Key upgrades over Round 1:
  - 28 diverse domains (13 core + 15 brand-new engineering/science/real-world domains = 168 subtopics!)
  - Incremental checkpoint flush every 200 valid items (crash-safe, zero lost progress!)
  - Automatic Ear pair extraction (`hce1_commonsense_r2.jsonl`: zero-overlap colloquial `query <-> hop1/hop2/conclusion`
    + `polarity_trap` + `swap_trap`!) so BOTH Ear (`HCE1 v5`) and Brain (`HCOM1-Text R3`) level up together!
  - Strict anomaly watchdog: aborts cleanly if fail rate > 25% after 100 items.

Usage:
  python -u scripts/auto_distill_qwen4_r2_28dom.py \
      --out-dir data/qwen4_commonsense_r2 --limit 3600 --workers 24
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from auto_distill_qwen4_commonsense import TRAIN_DOMAINS, call_qwen_think_json

EXTRA_15_DOMAINS = [
    ("化工与实验安全", ["浓酸稀释顺序", "强氧化剂与有机物隔离", "通风橱有毒气体排放", "易燃溶剂静电火花", "废液分类防剧烈放热", "高压气瓶减压阀校验"]),
    ("农业气象与生态", ["倒春寒与幼苗防冻", "土壤盐碱化与排水洗盐", "轮作休耕与病虫害", "温室通风降湿防霉", "干旱滴灌与蒸发损耗", "水体富营养化与缺氧"]),
    ("建筑结构与消防", ["承重墙严禁拆除", "防火门常闭防烟囱效应", "逃生通道禁堆杂物", "混凝土养护防开裂", "地基沉降与伸缩缝", "高层电梯火灾停用"]),
    ("食品营养与保鲜", ["生熟案板分离防交叉污染", "冷链断链细菌繁殖", "反复解冻破坏细胞汁液", "霉变坚果黄曲霉耐高温", "隔夜绿叶菜亚硝酸盐", "真空隔氧防油脂氧化"]),
    ("硬件电子与维修", ["防静电手环防击穿芯片", "散热硅脂老化与降频", "电源纹波与电容鼓包", "热插拔浪涌电流保护", "阻抗匹配与信号反射", "固件刷写断电变砖防护"]),
    ("前端渲染与浏览器", ["重排回流与合成层隔离", "事件循环微任务阻塞渲染", "跨域CORS预检与凭据", "虚拟列表防大DOM卡顿", "防抖节流控制高频事件", "输入法组字态回车拦截"]),
    ("编译器与内存管理", ["栈溢出与尾递归优化", "悬垂指针与生命周期借用", "内存泄漏与循环引用", "字节对齐与缓存行伪共享", "浮点NaN传染与比较陷阱", "整数回绕溢出与边界检查"]),
    ("容器编排与云原生", ["就绪探针与存活探针区别", "无状态副本滚动零停机", "资源限额OOMKill排查", "配置与镜像分离解耦", "优雅停机SIGTERM排空连接", "持久卷挂载与节点亲和"]),
    ("人工智能与模型训练", ["数据泄露导致虚高验证分", "捷径学习与反事实检验", "梯度爆炸与范数裁剪", "类不平衡导致先验坍缩", "量化精度对齐与位级复现", "过拟合与早停验证集隔离"]),
    ("物流供应链与库存", ["安全库存与前置补货期", "先进先出FIFO防效期损耗", "长鞭效应与需求放大", "多仓分流降末端运费", "冷链温控断层拒收标准", "盘点差异锁库核账流程"]),
    ("合同规范与合规原则", ["口头承诺与书面条款效力", "不可抗力免责举证边界", "违约金上限与实际损失", "保密协议期限与脱敏要求", "知识产权归属与开源协议", "变更须经双方书面签字"]),
    ("项目管理与发布流程", ["变更先评估影响面再排期", "关键路径阻塞优先解耦", "灰度放量与指标回滚阈值", "冻结窗口严禁非紧急上线", "需求范围蔓延与评审把关", "故障复盘对事不对人追根因"]),
    ("测试工程与质量保障", ["回归测试防修复引入新错", "边界值与空输入等价类", "并发竞态压力复现定位", "Mock过度导致集成漏测", "确定性随机种子可复现", "生产只读流量影子验证"]),
    ("数据分析与统计陷阱", ["幸存者偏差误导归因", "辛普森悖论分组反转", "相关性不等于因果性", "均值被极端离群值拉偏", "样本量过小假阳性显著", "指标口径变更不可直接同比"]),
    ("网络运维与故障排查", ["端口占用与回环地址绑定", "防火墙策略与安全组放行", "连接池耗尽与未关闭句柄", "时钟不同步导致签名失效", "证书过期与中间链缺失", "带宽打满与丢包重传恶化"]),
]

ALL_28_TRAIN_DOMAINS = TRAIN_DOMAINS + EXTRA_15_DOMAINS


def export_ear_pairs(rows: list[dict], out_path: Path) -> int:
    ear_rows = []
    for r in rows:
        goal = r.get("goal", "")
        hops = r.get("hops") or []
        pol = r.get("polarity_trap", "")
        swp = r.get("swap_trap", "")
        con = r.get("conclusion", "")
        if len(goal) < 8 or len(hops) < 2 or len(pol) < 8:
            continue
        ear_rows.append({
            "query": goal,
            "pos": hops[0],
            "neg_pol": pol,
            "neg_swap": swp,
            "domain": r.get("domain", "cs"),
        })
        ear_rows.append({
            "query": goal,
            "pos": hops[1],
            "neg_pol": pol,
            "neg_swap": swp,
            "domain": r.get("domain", "cs"),
        })
        if len(con) >= 10:
            ear_rows.append({
                "query": goal,
                "pos": con,
                "neg_pol": pol,
                "neg_swap": swp,
                "domain": r.get("domain", "cs"),
            })
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ear_rows) + "\n", encoding="utf-8")
    return len(ear_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-url", default="http://10.10.10.201:12891/v1")
    ap.add_argument("--teacher-model", default="qwen4-35b-a3b")
    ap.add_argument("--out-dir", default="data/qwen4_commonsense_r2")
    ap.add_argument("--limit", type=int, default=3600)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "train_commonsense_r2.jsonl"

    # Dedup against Round 1 + Flywheel if present!
    seen: set[str] = set()
    for prev in ("data/qwen4_commonsense_r1/train_commonsense.jsonl", "data/qwen4_commonsense_r1/flywheel_hard_r2.jsonl"):
        p = Path(prev)
        if p.is_file():
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    x = json.loads(l)
                    seen.add(hashlib.md5((x["goal"] + "|" + x["conclusion"]).encode("utf-8")).hexdigest()[:12])

    rng = random.Random(args.seed)
    dec_cycle = ["ANSWER_TEXT", "ANSWER_TEXT", "ACT_PREREQ", "ACT_PREREQ", "BLOCK_CONFLICT", "ACT_DIRECT", "ASK_TEACHER"]
    all_pairs = [(d, st) for d, subs in ALL_28_TRAIN_DOMAINS for st in subs]
    n_jobs = int(args.limit * 1.12) + 40
    jobs = []
    for i in range(n_jobs):
        d, st = all_pairs[i % len(all_pairs)]
        jobs.append((d, st, dec_cycle[i % len(dec_cycle)], 5000 + i))
    rng.shuffle(jobs)

    rows: list[dict] = []
    lock = threading.Lock()
    done_cnt, fail_cnt = 0, 0
    t0 = time.time()
    aborted_err = None

    print(
        f"[r3-distill] starting 28-domain ({len(all_pairs)} subtopics) Qwen4 <think> super-distill: target={args.limit}, workers={args.workers}...",
        flush=True,
    )
    ex = ThreadPoolExecutor(max_workers=args.workers)
    try:
        futs = [ex.submit(call_qwen_think_json, args.teacher_url, args.teacher_model, d, st, dec, idx) for d, st, dec, idx in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            with lock:
                done_cnt += 1
                if r is None:
                    fail_cnt += 1
                else:
                    h = hashlib.md5((r["goal"] + "|" + r["conclusion"]).encode("utf-8")).hexdigest()[:12]
                    if h not in seen and len(rows) < args.limit:
                        seen.add(h)
                        rows.append(r)
                        # Incremental crash-safe flush every 200 items!
                        if len(rows) % 200 == 0:
                            out_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
                if done_cnt % 100 == 0 or len(rows) >= args.limit:
                    fr = fail_cnt / max(1, done_cnt)
                    avg_th = sum(x.get("think_chars", 0) for x in rows) / max(1, len(rows))
                    print(
                        f"  [R3_28DOM] done={done_cnt}/{len(jobs)} valid={len(rows)}/{args.limit} "
                        f"fail={fr*100:.1f}% avg_think={avg_th:.0f}ch | {time.time()-t0:.1f}s",
                        flush=True,
                    )
                    if done_cnt >= 100 and fr > 0.25:
                        aborted_err = RuntimeError(f"ANOMALY: R3 distill fail rate {fr*100:.1f}%!")
                        break
                if len(rows) >= args.limit:
                    break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    out_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    if aborted_err is not None:
        raise aborted_err

    # Also build combined Ear pairs across R1 + Flywheel + R2 (strictly excluding UNSEEN_3DOM blind!)
    all_cs_train = []
    for src in (
        "data/qwen4_commonsense_r1/train_commonsense.jsonl",
        "data/qwen4_commonsense_r1/flywheel_hard_r2.jsonl",
        str(out_jsonl),
    ):
        p = Path(src)
        if p.is_file():
            all_cs_train.extend(json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
    n_ear = export_ear_pairs(all_cs_train, out_dir / "hce1_commonsense_all_train.jsonl")
    print(f"[r3-distill] DONE in {time.time()-t0:.1f}s: r2_new={len(rows)}, total_cs_train={len(all_cs_train)}, ear_pairs={n_ear}", flush=True)


if __name__ == "__main__":
    main()
