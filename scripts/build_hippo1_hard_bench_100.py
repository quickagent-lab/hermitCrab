#!/usr/bin/env python3
"""
Build and freeze the 100-item Hard Standalone Hippocampus #1 Benchmark (`data/hippo1_hard_bench/hard_eval_100.json`).

Specifically designed to stress-test `HCE1` STANDALONE (zero lexical fallback, zero structured trajectories!):
  1. 40 Zero-Lexical-Overlap Cross-Phrasing Recall items (`zero_lex_recall`):
     - User colloquial query shares almost ZERO keywords with the target technical/factual clause!
     - Scored as 40-way retrieval (Top-1 / Top-3 / MRR) using ONLY `HCE1` `dot(encode_query(q), encode_key(k))`.
  2. 30 Natural-Language Polarity Contradiction Pairs (`polarity_pairs`):
     - Pure natural language sentences (same subject + same topic, strictly opposite rule/effect).
     - Tests BOTH `cos(q, pos) > cos(q, neg)` AND strict antipodal separation `cos(pos, neg) < -0.30`!
  3. 30 Subject-Object / Causal-Direction Swap Pairs (`swap_pairs`):
     - Exact same words rearranged into opposite direction/role (e.g. `A调用B` vs `B调用A`, `甲引发乙` vs `乙引发甲`).
     - Tests whether `HCE1` distinguishes directional syntax rather than collapsing into a bag-of-characters!

Usage:
  python scripts/build_hippo1_hard_bench_100.py
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ZERO_LEX_SEEDS = [
    ("显卡驱动与渲染降级", "无独立显卡环境自动切换软件光栅化管线"),
    ("文件系统权限与目录穿越", "阻止读取工作区根目录以外的任意本地文件"),
    ("控制台进程启动视觉闪烁", "Windows拉起子进程时隐藏命令行黑框"),
    ("数据库写操作安全护栏", "禁止绕过结构化接口直接手写SQL修改生产表"),
    ("缓存失效与雪崩保护", "热点键过期瞬间采用互斥锁单飞回源防止击穿"),
    ("异步并发死锁预防", "禁止在持有同步互斥锁期间跨越异步等待点"),
    ("长列表界面滚动卡顿", "启用虚拟化窗口仅挂载可视区前后缓冲区节点"),
    ("离线内网依赖供应链安全", "构建交付产物前彻底清除公网镜像源地址"),
    ("冻结模型权重零遗忘", "只读底层网络严禁原地覆盖必须增量外挂记忆"),
    ("多实例桌面程序防重开", "通过系统命名互斥体检测已有进程并唤起主窗"),
    ("高分屏模糊与缩放适配", "DPI倍率变更时重建图标纹理图集并重新采样"),
    ("中文输入法回车误发", "处于IME拼音组字阶段时拦截回车键提交消息"),
    ("子进程超时孤儿进程清理", "命令超时强杀时连带终止整个进程树防止残留"),
    ("敏感凭据防泄露审计", "访问密钥严禁写入明文日志或提交至版本库"),
    ("SQLite并发锁库缓解", "开启WAL预写日志并配置忙等待超时避免锁冲突"),
    ("大文件分片断点续传", "按固定块大小流式上传并逐片校验SHA256摘要"),
    ("桌面弹窗焦点与快捷键", "按下ESC关闭模态遮罩后自动归还输入焦点"),
    ("定时任务错过窗口补跑", "服务重启恢复后按幂等锁补齐漏执行的周期作业"),
    ("压缩包跨平台权限丢失", "打包Linux免安装归档时保留二进制可执行位"),
    ("网络请求幂等重试退避", "遇到瞬时超时采用指数退避重试并携带幂等键"),
    ("物理学相变与热量传递", "固态冰块吸收足够热量后温度上升融化成水"),
    ("高压锅气压与沸点关系", "密闭容器内部压强升高使液态水沸点随之提高"),
    ("电路过载保护机制", "线路发生短路电流激增时保险丝熔断切断供电"),
    ("燃烧三要素与灭火原理", "隔绝周围空气切断氧气供应可使明火迅速熄灭"),
    ("摩擦力与润滑剂作用", "在机械轴承接触面涂抹润滑油以减小滑动磨损"),
    ("高原地区烹饪困难原因", "海拔升高大气压强下降导致水不到百度即沸腾"),
    ("串联与并联电路差异", "并联支路中单一灯泡烧毁不影响其余支路照明"),
    ("船体浮力与重力平衡", "钢铁巨轮排开水的重量大于自身重力因而漂浮"),
    ("金属导热与木材绝缘", "散热片选用铝合金利用其高导热率快速导走热量"),
    ("光学折射与垂直入射", "光线斜射入水中在界面处偏折而垂直入射不变向"),
    ("版本控制公共分支改写", "严禁对已推送至多人协作主分支的提交执行强推变基"),
    ("条件编译实验特性隔离", "未成熟功能须包裹在可选特性开关内防默认包泄漏"),
    ("模型评测防数据污染", "冻结测试考卷中的问句必须从蒸馏训练集中彻底剔除"),
    ("电子表格循环引用检测", "公式求值图发现闭环依赖时中止重算并标记错误"),
    ("PDF跨平台字体乱码", "导出文档时内嵌中文字体子集保障异机排版一致"),
    ("系统托盘驻留交互习惯", "点击窗口右上角关闭图标时最小化至托盘不杀进程"),
    ("自动更新包签名防篡改", "安装包数字签名验证未通过时拒绝执行覆盖升级"),
    ("文件监听保存事件防抖", "短时间内连续多次写盘事件合并为单次热重载触发"),
    ("有界通道背压内存保护", "异步生产者速率超限时通过有界队列阻塞防内存耗尽"),
    ("容器圆角裁剪溢出修复", "父容器启用合成层裁剪遮罩防止子视图越过圆角边界"),
]


def call_qwen(system: str, user: str, temp: float = 0.4) -> dict:
    payload = {
        "model": "qwen4-35b-a3b",
        "temperature": temp,
        "max_tokens": 500,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    req = urllib.request.Request(
        "http://10.10.10.201:12891/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    raw = body["choices"][0]["message"]["content"]
    raw = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()
    return json.loads(raw)


def gen_zero_lex(idx: int, topic: str, key_clause: str) -> dict:
    sys_p = (
        "你是高难度检索出题专家。给定一条技术或常识条款 `key`，请写出 1 个完全换说法的日常口语问句 `query`（12~26字）：\n"
        "铁律：尽可能做到与 `key` **零撞字**（绝对不要照抄 `key` 里的关键词和英文术语，用完全不同的通俗表达描述同一件事）。\n"
        "只输出合法 JSON：{\"query\":\"...\"}"
    )
    res = call_qwen(sys_p, f"主题: {topic}\nkey: {key_clause}")
    return {
        "id": f"ZL{idx:02d}",
        "topic": topic,
        "query": res["query"].strip(),
        "key": key_clause,
    }


def build_polarity_30() -> list[dict]:
    pairs = [
        ("允许直接覆盖生产环境的旧数据表", "禁止直接覆盖生产环境的旧数据表"),
        ("开启本地缓存后接口平均响应延迟明显降低", "关闭本地缓存后接口平均响应延迟明显升高"),
        ("Windows子进程必须启用隐藏控制台标志避免闪黑框", "Windows子进程禁用隐藏控制台标志会导致闪黑框"),
        ("远程插件调用必须校验访问令牌拒绝匿名请求", "远程插件调用跳过访问令牌校验允许匿名请求"),
        ("冰块持续加热吸收热量后会融化成液态水", "冰块持续降温冷冻后会保持凝固不会融化成水"),
        ("高压锅密闭加压使锅内气压升高从而水的沸点升高", "高压锅漏气泄压使锅内气压降低从而水的沸点降低"),
        ("禁止访问工作区根目录以外的本地图片路径", "允许随意访问工作区根目录以外的本地图片路径"),
        ("只读冻结权重严禁原地改写以保证零遗忘", "只读冻结权重允许原地覆盖改写无需考虑遗忘"),
        ("客户交付构建中必须禁用内部日报插件防泄漏", "客户交付构建中默认启用内部日报插件对外开放"),
        ("无头自动化UI测试禁止弹出宿主真实桌面窗口", "无头自动化UI测试必须弹出宿主真实桌面窗口"),
        ("发布离线镜像前必须清除所有公网软件源配置", "发布离线镜像时保留全部公网软件源配置无需清除"),
        ("检测到验证集重复题目时必须执行去重防泄漏", "检测到验证集重复题目时禁止去重直接保留评测"),
        ("中文输入法组字状态下应拦截回车键防止误发送", "中文输入法组字状态下放行回车键立即发送消息"),
        ("发现安装包数字签名校验失败必须中止升级安装", "即使安装包数字签名校验失败仍继续强制覆盖安装"),
        ("已推送至公共主分支的提交严禁使用强推变基改写", "已推送至公共主分支的提交可以随意强推变基改写"),
        ("异步任务持有同步互斥锁时严禁跨越等待点以防死锁", "异步任务持有同步互斥锁时允许随意跨越等待点"),
        ("API密钥与数据库密码严禁输出到明文日志文件", "API密钥与数据库密码可以直接打印到明文日志文件"),
        ("命令执行超时强杀时必须连带清理整个子进程树", "命令执行超时强杀时无需清理孤儿进程任其残留"),
        ("本地服务默认仅绑定回环地址禁止暴露到公网网卡", "本地服务默认绑定全部公网网卡对外公开监听"),
        ("电子表格公式检测到循环引用必须中止重算报错", "电子表格公式检测到循环引用继续无限重算不报错"),
        ("高分屏切换缩放比例后必须重建图标缓存防止模糊", "高分屏切换缩放比例后无需重建图标缓存沿用旧图"),
        ("容器开启裁剪模式后子组件超出圆角部分必须截断隐藏", "容器开启裁剪模式后允许子组件越过圆角边界溢出显示"),
        ("热点缓存失效时必须启用互斥锁防止并发请求击穿数据库", "热点缓存失效时取消互斥锁放任全部并发请求直打数据库"),
        ("电流发生严重短路时保险丝应立即熔断切断电源保护设备", "电流发生严重短路时保险丝保持导通持续供电不切断"),
        ("切断火源周围氧气供应能迅速扑灭明火阻止蔓延", "加大火源周围通风供氧会让火势迅速增大加速蔓延"),
        ("在金属轴承表面涂抹润滑油能够显著降低机械摩擦磨损", "清除金属轴承表面润滑油会导致机械摩擦磨损急剧增加"),
        ("手写原始SQL改库只能作为最后兜底方案且需审批", "日常数据库变更优先直接手写原始SQL改库无需审批"),
        ("用户隐私目录默认加入排除列表禁止后台自动索引", "用户隐私目录默认开放全部权限允许后台自动抓取索引"),
        ("定时任务重启补跑必须加幂等锁防止同一任务重复执行", "定时任务重启补跑去掉幂等锁允许同一任务并发重复执行"),
        ("导出PDF文档时必须嵌入中文字体子集防止异机乱码", "导出PDF文档时不嵌入任何中文字体完全依赖目标机默认字体"),
    ]
    return [
        {"id": f"PL{i+1:02d}", "pos": a, "neg": b}
        for i, (a, b) in enumerate(pairs)
    ]


def build_swap_30() -> list[dict]:
    pairs = [
        ("模块A同步调用模块B的鉴权接口", "模块B同步调用模块A的鉴权接口"),
        ("前端页面向后端网关发送心跳检测请求", "后端网关向前端页面发送心跳检测请求"),
        ("气压升高导致液态水的沸点升高", "液态水的沸点升高导致气压升高"),
        ("客户端校验证书机构签发的服务端公钥", "服务端校验证书机构签发的客户端公钥"),
        ("主进程监控并回收异常退出的子进程", "子进程监控并回收异常退出的主进程"),
        ("归档器将清洗后的证据写入蓝图仓库", "蓝图仓库将清洗后的证据写入归档器"),
        ("海马体将表层句式提炼后交给推理层计算", "推理层将表层句式提炼后交给海马体计算"),
        ("老师模型向学生模型蒸馏极性语义空间", "学生模型向老师模型蒸馏极性语义空间"),
        ("父容器的裁剪边界限制子组件的绘制区域", "子组件的裁剪边界限制父容器的绘制区域"),
        ("写入事务阻塞后续等待获取排他锁的读取器", "读取器阻塞后续等待获取排他锁的写入事务"),
        ("新版本决策记录取代并作废旧版本架构规范", "旧版本架构规范取代并作废新版本决策记录"),
        ("电流短路引发保险丝过热熔断", "保险丝过热熔断引发电流短路"),
        ("猫在院子里追逐一只受惊的小老鼠", "一只受惊的小老鼠在院子里追逐猫"),
        ("开发分支合并进入受保护的主干分支", "受保护的主干分支合并进入开发分支"),
        ("代理服务器将外部请求转发给内网微服务", "内网微服务将外部请求转发给代理服务器"),
        ("快捷键处理器把事件路由到当前聚焦的输入框", "当前聚焦的输入框把事件路由到快捷键处理器"),
        ("索引构建器扫描工作区源码生成倒排表", "倒排表扫描工作区源码生成索引构建器"),
        ("缓存未命中触发数据库回源查询", "数据库回源查询触发缓存未命中"),
        ("权限网关拦截未携带有效令牌的外部调用", "未携带有效令牌的外部调用拦截权限网关"),
        ("编译器把高级Rust源码翻译为底层机器指令", "底层机器指令把高级Rust源码翻译为编译器"),
        ("温度骤降促使液态水结冰凝固", "液态水结冰凝固促使温度骤降"),
        ("压缩工具把多个零散日志打包成单个归档文件", "单个归档文件把多个零散日志打包成压缩工具"),
        ("调度器把高优先级任务分配给空闲计算节点", "空闲计算节点把高优先级任务分配给调度器"),
        ("质量门禁在入库前过滤低价值的噪音卡片", "低价值的噪音卡片在入库前过滤质量门禁"),
        ("备份脚本将在线主库快照同步至异地灾备库", "异地灾备库将在线主库快照同步至备份脚本"),
        ("渲染引擎依据样式表计算每个节点的几何坐标", "每个节点的几何坐标依据样式表计算渲染引擎"),
        ("异常捕获器把底层数据库错误封装为友好提示", "友好提示把底层数据库错误封装为异常捕获器"),
        ("用户点击保存按钮触发本地配置文件持久化", "本地配置文件持久化触发用户点击保存按钮"),
        ("审计模块记录管理员对敏感权限表的修改行为", "敏感权限表记录管理员对审计模块的修改行为"),
        ("上游生产者向有界通道持续推送待处理消息", "有界通道向上游生产者持续推送待处理消息"),
    ]
    return [
        {"id": f"SW{i+1:02d}", "fwd": a, "rev": b}
        for i, (a, b) in enumerate(pairs)
    ]


def main() -> None:
    t0 = time.time()
    zl_items: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(gen_zero_lex, i + 1, t, k) for i, (t, k) in enumerate(ZERO_LEX_SEEDS)]
        for fut in as_completed(futs):
            zl_items.append(fut.result())
    zl_items.sort(key=lambda x: x["id"])

    out = Path("data/hippo1_hard_bench/hard_eval_100.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": 1,
        "created_at_unix": int(time.time()),
        "zero_lex_recall": zl_items,
        "polarity_pairs": build_polarity_30(),
        "swap_pairs": build_swap_30(),
    }
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[hard-bench] saved 40 zero-lex + 30 polarity + 30 swap = 100 items to {out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
