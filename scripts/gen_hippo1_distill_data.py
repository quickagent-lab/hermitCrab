#!/usr/bin/env python3
"""
Hippocampus #1 (`HCE1` 256D Polarity-Split Clause Encoder) Distillation Dataset Generator.

Uses the intranet 8xA100 vLLM teacher (`http://10.10.10.201:12891/v1`, model `qwen4-35b-a3b`) to
generate high-signal CN/EN/Code paraphrase + antipodal polarity contrast quadruples:
    {
      "id": "...",
      "domain": "...",
      "query": "口语化/跨说法问句（尽量少与原文撞字）",
      "pos_key": "对应规范条款/蓝图事实/代码语义短句",
      "pos_key_alt": "同义英文或混合代码技术表述",
      "neg_polarity": "同主体同动作、但极性/约束/结果严格相反的反例条款"
    }

Strict leakage protection:
  - Loads `data/quickagent_bench/blueprint_fuzzy_50.json` (if present) and guarantees ZERO
    overlap with the frozen 50 evaluation queries.
  - Supports `--resume` (append & deduplicate) so you can scale from 20 -> 5,000 -> 50,000+ rows.

Usage (dry-run 20 samples):
  python scripts/gen_hippo1_distill_data.py --limit 20 --workers 6 --out-dir target/hippo1_dryrun

Usage (full 201 8xA100 distillation corpus, e.g. 20,000 rows):
  python scripts/gen_hippo1_distill_data.py --limit 20000 --workers 24 --out-dir data/hippo1_distill --resume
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


DOMAIN_TOPICS: list[tuple[str, list[str]]] = [
    ("desktop_ui_gpu", [
        "无独立显卡回退与软件渲染降级",
        "窗口最小化隐藏控制台闪黑框 CREATE_NO_WINDOW",
        "侧边栏展开铺平与会话切换作用域",
        "Markdown本地图片路径越界防护与右键保存菜单",
        "矢量线稿与原生画笔图层渲染验收",
        "深色浅色主题切换与高DPI缩放模糊修复",
        "拖拽分屏布局记忆与面板状态持久化",
        "无头桌面UI自动化截图验收禁止弹真窗",
        "剪贴板图片粘贴转本地缓存与过期清理",
        "长列表虚拟滚动防卡顿与帧率上限控制",
    ]),
    ("agent_blueprint_memory", [
        "应用重启打断后台归档任务后的断点恢复",
        "蓝图入库前质量门拦截低质噪音与重复记录",
        "聊天记录执行流与蓝图共用统一事件树",
        "只读冻结权重零遗忘与局部增量SQLite写入",
        "四方几何V冲突检出互斥规则并免误报代码扇出",
        "跨语言口语词与代码符号语义对齐检索",
        "记忆过期标记失效tombstone与版本取代链",
        "模型自知不懂主动举手问老师与本地自验回滚",
        "工具调用权限审批与只读沙盒路径越界拦截",
        "长上下文压缩摘要保留关键决策与文件锚点",
    ]),
    ("database_storage_cache", [
        "手写SQL修改数据库作为最后兜底与权限护栏",
        "SQLite WAL模式并发读与busy_timeout防锁库",
        "禁止直接覆盖旧表数据必须先备份或迁移",
        "缓存命中降延迟与缓存穿透雪崩防护策略",
        "事务原子提交与失败自动回滚保证一致性",
        "索引覆盖扫描避免全表扫描导致查询超时",
        "连接池上限控制与空闲连接超时回收",
        "只读副本分流查询流量禁止执行DDL写操作",
        "字段类型变更向后兼容与空值默认值兜底",
        "日志轮转磁盘配额上限防打满根目录",
    ]),
    ("build_packaging_ops", [
        "Windows便携包漏打包DLL动态库或固件导致启动失败",
        "Linux免安装压缩包依赖剥离与可执行权限保留",
        "客户交付构建禁用内部日报测试插件防泄漏",
        "Windows路径canonicalize带UNC前缀触发strip_prefix失败",
        "跨平台路径分隔符正反斜杠归一化处理",
        "子进程超时强杀连带清理孤儿进程树",
        "环境变量覆盖默认配置与缺省回退优先级",
        "离线内网部署禁止访问公网CDN与外部模型源",
        "发布构建开启LTO剥离调试符号减小体积",
        "增量编译缓存命中与依赖锁文件严格校验",
    ]),
    ("network_security_auth", [
        "远程插件调用必须校验访问令牌防未授权执行",
        "本地回环监听127.0.0.1禁止暴露到0.0.0.0公网",
        "API密钥严禁写入明文日志或提交进Git仓库",
        "HTTP请求超时重试退避策略与幂等键防重复扣款",
        "JSON Schema严格校验防模型输出非法转义截断",
        "WebSocket心跳保活与断线自动重连恢复订阅",
        "代理转发保留原始Host头与大包体流式传输",
        "文件上传大小限制与魔数类型校验防脚本注入",
        "CORS跨域白名单限制仅允许受信任本地源",
        "敏感操作二次确认与审计日志不可篡改追加",
    ]),
    ("commonsense_causal_logic", [
        "加热冰块融化成液态水与降温凝固成固态冰",
        "高压锅密封使内部气压升高从而水的沸点升高",
        "金属导热快适合散热片而木头绝缘导热慢",
        "电流短路触发保险丝熔断自动切断电路保护设备",
        "缺少氧气火焰熄灭而通风助燃使火势增大",
        "增加摩擦力防滑刹车而涂润滑油降低摩擦磨损",
        "气压降低高原地区沸点下降导致食物难煮熟",
        "重力使物体下落而浮力大于重力使船漂浮水面",
        "串联电路一处断开全断而并联支路互不影响",
        "光线垂直入射不偏折斜射入水发生折射偏移",
    ]),
    ("rust_concurrency_compiler", [
        "Rust借用检查可变引用与不可变引用互斥防数据竞争",
        "异步任务持有std Mutex跨await点导致死锁",
        "if let链式条件语句要求Rust Edition 2024及格式化版本对齐",
        "多轮次并发结束清理共享快照缓存必须加原子序号防竞态",
        "Arc与RwLock读多写少锁粒度拆小避免阻塞主线程",
        "tokio spawn_blocking隔离CPU密集计算防阻塞异步运行时",
        "Channel有界队列背压限制防内存无限增长OOM",
        "Drop析构自动释放文件句柄与临时锁文件防泄漏",
        "unsafe FFI指针空值与生命周期对齐检查防段错误",
        "整数溢出checked_add与浮点NaN比较导致排序panic",
    ]),
    ("frontend_layout_interaction", [
        "容器开启clip裁剪模式但子组件超出圆角边界溢出显示",
        "点击聊天消息内目录路径链接错误走文件预览触发不存在报错",
        "局部UI元数据字段新增后未写入持久化序列化导致重启丢失",
        "历史消息轮次底部耗时徽章按起止事件时间戳差值计算",
        "弹窗遮罩点击穿透与ESC快捷键关闭焦点回退",
        "表格列宽拖拽自适应与固定表头滚动同步错位",
        "输入框中文IME组合态按回车误触发消息发送拦截",
        "图片缩放拖拽边界回弹与双指手势中心点锚定",
        "字体回退链缺失CJK字符导致界面出现方框豆腐块",
        "动画节流与页面切后台暂停定时器降低CPU空转",
    ]),
    ("devtools_git_testing", [
        "Git变基rebase改写已推送公共分支历史引发协作冲突",
        "单元集成测试隔离临时目录并在结束后自动清理残留",
        "快照测试忽略动态时间戳与随机UUID避免偶发抖动失败",
        "条件编译feature门控隐藏实验性插件确保默认构建零泄漏",
        "代码格式化rustfmt与Clippy静态告警纳入CI阻断门禁",
        "模糊测试fuzzing捕获非UTF8字节切片切分panic崩溃",
        "性能基准benchmark预热与P50 P95 P99尾延迟统计",
        "依赖版本锁Cargo.lock冻结保障离线可复现构建",
        "热重载文件监听器防抖合并短时间连续多次保存事件",
        "错误链路保留原始上下文与根因码便于定位排查",
    ]),
    ("ai_model_inference_distill", [
        "只读冻结权重校验和防静默篡改保障零遗忘隔离",
        "稀疏ReLU平方读出抑制无关噪音避免Softmax平均稀释",
        "反义词与否定词在单位球上对跖排斥防正反语义混为一谈",
        "Python训练与Rust推理FP16导出逐比特对齐误差小于1e-6",
        "独立短子句槽位分别编码避免长文档平均池化摊薄关键规则",
        "模型低置信度与生词缺口自主举手向老师提问再本地自验",
        "自验失败零比特回滚内存与数据库防止幻觉污染长期记忆",
        "量化INT8或FP16压缩模型体积提升纯CPU端侧推理速度",
        "验证集严格去重防测试题泄漏保证评测成绩真实可信",
        "多海马体分权架构把表达视觉代码记忆与推理层彻底解耦",
    ]),
    ("office_workflow_automation", [
        "定时任务错过执行窗口后的补跑策略与防重复触发幂等锁",
        "桌面应用多实例启动检测通过命名互斥体唤醒已有主窗口",
        "大文件分块流式上传断点续传与SHA256分片完整性校验",
        "电子表格公式重算循环引用检测与单元格格式化保留",
        "PDF导出嵌入中文字体子集防止跨平台打开乱码错位",
        "系统托盘常驻与关闭按钮最小化到托盘而非直接退出",
        "自动更新包数字签名校验失败禁止安装防止中间人篡改",
        "全局快捷键冲突检测与自定义按键绑定持久化保存",
        "本地搜索索引增量更新只重算变更文件避免全盘扫描卡顿",
        "用户隐私敏感目录默认加入排除列表禁止自动抓取索引",
    ]),
    ("ui_operation_grounding", [
        "点击右上角设置齿轮打开偏好配置面板并切换深色主题",
        "在顶部搜索框输入关键字后按回车过滤左侧文件目录树",
        "勾选弹窗底部的记住本次选择复选框再点击确认保存按钮",
        "右键点击表格某一行弹出上下文菜单选择导出CSV或删除记录",
        "拖拽右侧边栏分隔线调整面板宽度并点击折叠按钮收起",
        "切换到终端标签页输入构建命令观察底部状态栏报错徽章",
        "点击浏览器地址栏左侧刷新图标重新加载本地调试预览页面",
        "按下Ctrl加Shift加P呼出命令面板搜索并执行格式化文档",
        "将鼠标悬停在折线图数据点上显示详细数值提示浮层Tooltip",
        "滚动设置页面到底部点击恢复默认出厂配置并二次确认弹窗",
    ]),
    ("everyday_science_society", [
        "植物叶片通过光合作用吸收二氧化碳释放氧气制造养分",
        "地震发生时先躲在坚固桌下护住头部震后走楼梯切勿乘电梯",
        "冰箱冷藏室保持四度延缓细菌繁殖冷冻室零下十八度长期保鲜",
        "疫苗接种刺激免疫系统产生特异性抗体预防传染病重症感染",
        "银行定期存款提前支取按活期计息到期自动转存保留定期利率",
        "合同签订前须核对甲方乙方权责条款违约赔偿比例与生效日期",
        "高铁列车进站前提前检票开车前五分钟停止检票请勿越过黄线",
        "锂电池避免高温暴晒和过度放电长期存放应保持一半电量",
        "烹饪绿叶蔬菜急火快炒减少维生素流失切忌长时间浸泡冷水",
        "垃圾分类将废旧电池过期药品投入有害垃圾桶严禁混入厨余",
    ]),
    ("directional_causal_swap", [
        "模块A同步调用模块B的数据校验服务并返回状态码",
        "上游生产者向有界消息队列写入任务下游消费者异步拉取处理",
        "客户端校验证书机构颁发的服务器数字证书防止中间人劫持",
        "主进程监控子进程心跳超时后重启子进程并回收句柄",
        "新版本配置策略覆盖取代旧版本默认参数并写入审计记录",
        "温度升高加快分子热运动促使固态晶体吸收潜热融化为液体",
        "降雨量持续增大导致河流水位上涨触发下游防汛预警泄洪",
        "反向代理服务器接收外部HTTPS流量转发至内网应用端口",
        "代码审查机器人拦截未通过安全扫描的合并请求退回作者修改",
        "调度中心根据节点负载把高优先级训练作业分配到空闲显卡",
    ]),
]


def extract_js_strings(code: str, field: str) -> list[str]:
    m = re.search(rf"static\s+{field}\s*=\s*(\[[\s\S]*?\]|['\"`].*?['\"`])", code)
    if not m:
        return []
    raw = m.group(1)
    return [s.strip() for s in re.findall(r"['\"`]([^'\"`\\]*(?:\\.[^'\"`\\]*)*)['\"`]", raw) if s.strip()]


def mine_workspace_seeds(ws: Path) -> list[tuple[str, str]]:
    seeds: list[tuple[str, str]] = []
    mod_dir = ws / ".quickagent" / "blueprint" / "modules"
    if mod_dir.is_dir():
        for f in sorted(mod_dir.rglob("*.js")):
            try:
                code = f.read_text(encoding="utf-8")
            except Exception:
                continue
            rel = f.relative_to(mod_dir).as_posix()
            ns = rel[:-3].replace("/", ".")
            summary = " ".join(extract_js_strings(code, "summary"))
            rules = extract_js_strings(code, "rules")
            if summary:
                seeds.append(("workspace_blueprint", f"{ns}: {summary[:220]}"))
            for r in rules[:4]:
                if len(r) >= 14:
                    seeds.append(("workspace_blueprint", f"{ns}: {r[:220]}"))
    rel_path = ws / ".quickagent" / "blueprint" / "relations.json"
    if rel_path.is_file():
        try:
            data = json.loads(rel_path.read_text(encoding="utf-8"))
            for rel in data.get("relations", []):
                src = (rel.get("source_entity") or "").replace("js:", "")
                tgt = (rel.get("target_entity") or "").replace("js:", "")
                label = (rel.get("label") or "").strip()
                if label:
                    seeds.append(("workspace_relation", f"{src} -> {tgt}: {label[:200]}"))
        except Exception:
            pass
    return seeds


def load_forbidden_queries(bench_paths: list[Path]) -> set[str]:
    out: set[str] = set()
    for bp in bench_paths:
        if not bp.is_file():
            continue
        try:
            data = json.loads(bp.read_text(encoding="utf-8"))
            for key in ("fuzzy_queries", "zero_lex_recall"):
                for item in data.get(key, []):
                    for field in ("query", "key"):
                        q = (item.get(field) or "").strip().lower()
                        if q:
                            out.add(q)
            for key in ("polarity_pairs", "swap_pairs"):
                for item in data.get(key, []):
                    for field in ("pos", "neg", "fwd", "rev"):
                        q = (item.get(field) or "").strip().lower()
                        if q:
                            out.add(q)
        except Exception:
            pass
    return out


def call_teacher_batch(
    url: str,
    model: str,
    domain: str,
    seed_topic: str,
    n_items: int,
    variant_hint: str,
) -> list[dict]:
    endpoint = url.rstrip("/") + "/chat/completions"
    sys_p = (
        "你是寄居蟹语义海马体(HCE1)的蒸馏数据构造老师。请围绕给定主题，一次性生成 "
        f"{n_items} 组高质量、彼此视角不同的语义对照样本，严格输出一个合法 JSON 对象，格式：\n"
        "{\"items\":[{\"query\":\"...\",\"pos_key\":\"...\",\"pos_key_alt\":\"...\",\"neg_polarity\":\"...\",\"neg_swap\":\"...\"}]}\n"
        "硬规则：\n"
        "1. query：普通用户口语化中文问句或短句（10~32字），刻意避开 pos_key 里的英文符号和专业黑话，用日常说法表达相同意思；\n"
        "2. pos_key：对应的规范中文/中英混合技术条款、规则或因果事实短句（12~48字），可含真实代码风格词；\n"
        "3. pos_key_alt：与 pos_key 同义的另一种说法（中英混合或换一套同义动词，12~48字）；\n"
        "4. neg_polarity：与 pos_key 共享同一主体与动作词，但极性/开关/结果严格相反的矛盾条款（如 禁止↔允许、启用↔禁用、升高↔降低、必须↔跳过）；\n"
        "5. neg_swap：与 pos_key 用词高度相似，但**主客体互换、因果方向倒置或作用对象错位**的易混淆误导句（如「A调用B」改成「B调用A」、「甲导致乙」改成「乙导致甲」）；\n"
        "6. 字符串内部严禁出现未转义英文双引号，改用「」；只输出 JSON。"
    )
    user_p = f"领域: {domain}\n核心主题: {seed_topic}\n角度变化要求: {variant_hint}\n请生成 {n_items} 组完全不同的对照样本。"
    payload = {
        "model": model,
        "temperature": 0.75,
        "max_tokens": 1800,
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
    raw = body["choices"][0]["message"]["content"]
    raw = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()
    parsed = json.loads(raw)
    items = parsed.get("items", [])
    valid: list[dict] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        q = str(it.get("query", "")).strip()
        pk = str(it.get("pos_key", "")).strip()
        pka = str(it.get("pos_key_alt", "")).strip()
        np_ = str(it.get("neg_polarity", "")).strip()
        ns_ = str(it.get("neg_swap", "")).strip()
        if len(q) >= 6 and len(pk) >= 8 and len(np_) >= 8 and pk != np_:
            row = {
                "domain": domain,
                "query": q,
                "pos_key": pk,
                "pos_key_alt": pka if len(pka) >= 6 else pk,
                "neg_polarity": np_,
            }
            if len(ns_) >= 8 and ns_ != pk and ns_ != np_:
                row["neg_swap"] = ns_
            valid.append(row)
    return valid


VARIANT_HINTS = [
    "偏向排查报错与故障现象的口语问法",
    "偏向设计原则、安全护栏与架构约束的问法",
    "偏向中英混杂代码符号与日常口语的跨说法桥接",
    "偏向因果推理（如果做X会导致什么后果/为什么禁止Y）",
    "偏向极简短问句（10~16字）与完整技术条款的对应",
    "偏向否定与边界异常场景（没开启X/漏掉Y/关闭Z会出什么问题）",
    "偏向两种方案或两种状态的对比区别问法",
    "偏向何时必须触发、何时禁止执行、何时降级兜底的条件判断问法",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-url", default="http://10.10.10.201:12891/v1")
    ap.add_argument("--teacher-model", default="qwen4-35b-a3b")
    ap.add_argument("--workspace", default="D:/enterpriseProject/codex-workspace-mcp")
    ap.add_argument("--bench-json", default="data/quickagent_bench/blueprint_fuzzy_50.json")
    ap.add_argument("--hard-bench-json", default="data/hippo1_hard_bench/hard_eval_100.json")
    ap.add_argument("--out-dir", default="data/hippo1_distill")
    ap.add_argument("--limit", type=int, default=2000, help="Total target rows (train + val)")
    ap.add_argument("--batch-items", type=int, default=4, help="Rows requested per teacher call")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_path = out_dir / "all_raw.jsonl"
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"

    forbidden_qs = load_forbidden_queries([Path(args.bench_json), Path(args.hard_bench_json)])
    seen_hashes: set[str] = set()
    rows: list[dict] = []

    if args.resume and all_path.is_file():
        for line in all_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                h = obj.get("id") or hashlib.md5((obj["query"] + "|" + obj["pos_key"]).encode("utf-8")).hexdigest()[:12]
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    rows.append(obj)
            except Exception:
                continue
        print(f"[distill-gen] resumed {len(rows)} existing rows from {all_path}")

    # Build diverse seed pool (general domains + workspace seeds)
    seed_pool: list[tuple[str, str]] = []
    for dom, topics in DOMAIN_TOPICS:
        for tp in topics:
            seed_pool.append((dom, tp))
    ws_seeds = mine_workspace_seeds(Path(args.workspace))
    # Cap workspace seed proportion to ~25% so Hippocampus #1 stays genuinely general & cross-domain
    rng.shuffle(ws_seeds)
    ws_cap = min(len(ws_seeds), max(30, len(seed_pool) // 3))
    seed_pool.extend(ws_seeds[:ws_cap])
    print(
        f"[distill-gen] seed_pool={len(seed_pool)} (general={len(seed_pool) - ws_cap}, "
        f"ws={ws_cap}), forbidden_bench_qs={len(forbidden_qs)}, target={args.limit}",
        flush=True,
    )

    needed = max(0, args.limit - len(rows))
    start_rows = len(rows)
    if needed > 0:
        n_calls = (needed // max(1, args.batch_items)) + max(4, args.workers)
        tasks = []
        for ci in range(n_calls):
            dom, tp = seed_pool[ci % len(seed_pool)]
            vh = VARIANT_HINTS[(ci // len(seed_pool) + ci) % len(VARIANT_HINTS)]
            tasks.append((dom, tp, vh))
        rng.shuffle(tasks)

        lock = threading.Lock()
        t0 = time.time()
        f_out = all_path.open("a" if args.resume else "w", encoding="utf-8")
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [
                    ex.submit(call_teacher_batch, args.teacher_url, args.teacher_model, d, tp, args.batch_items, vh)
                    for d, tp, vh in tasks
                ]
                done_calls = 0
                for fut in as_completed(futs):
                    done_calls += 1
                    try:
                        batch = fut.result()
                    except Exception:
                        continue
                    with lock:
                        for item in batch:
                            if len(rows) >= args.limit:
                                break
                            if item["query"].strip().lower() in forbidden_qs:
                                continue
                            h = hashlib.md5((item["query"] + "|" + item["pos_key"]).encode("utf-8")).hexdigest()[:12]
                            if h in seen_hashes:
                                continue
                            seen_hashes.add(h)
                            item["id"] = h
                            rows.append(item)
                            f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
                        f_out.flush()
                        if done_calls % 10 == 0 or len(rows) >= args.limit:
                            dt = time.time() - t0
                            rate = (len(rows) - start_rows) / max(0.1, dt)
                            print(f"[distill-gen] calls={done_calls}/{len(tasks)} | rows={len(rows)}/{args.limit} | +{rate:.1f} rows/s", flush=True)
                        if len(rows) >= args.limit:
                            break
        finally:
            f_out.close()

    # Deterministic train/val split
    shuffled = list(rows)
    rng.shuffle(shuffled)
    n_val = max(2, int(len(shuffled) * args.val_ratio)) if len(shuffled) >= 10 else max(1, len(shuffled) // 5)
    val_rows = shuffled[:n_val]
    train_rows = shuffled[n_val:]

    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")
    print(f"[distill-gen] DONE: train={len(train_rows)} ({train_path}), val={len(val_rows)} ({val_path})")


if __name__ == "__main__":
    main()
