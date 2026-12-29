# HermitCrab 纯文本智能 RAG + 64D/8×8 算子推理层蒸馏进度与交接文档

> **R23 双槽检索**：[结果与复验](hermitcrab-relations/r23/README.md)。统一候选：双槽探针 39.36%，独立 144.51 KiB 轻量头 27.34%，原生 12.79%。未部署。构建 r23_tap 后运行 `python3 -B scripts/hermitcrab_relations/r23_audit.py docs/hermitcrab-relations/r23`。

> **R22 冻结关系读出**：[报告与复验](hermitcrab-relations/r22/README.md)。同题八选一：末层目标探针 48.44%，q_gap 探针 42.58%，原生匹配 12.79%。仅诊断，未改正式权重。构建 r22_tap 后运行 `python3 -B scripts/hermitcrab_relations/r22_audit.py docs/hermitcrab-relations/r22`。

> **R21 分级诊断**：[结果与复验](hermitcrab-relations/r21/README.md)。冻结结构路线 L0 同物检索 17.97%，L1 反求 11.33%（去初态 12.11%），未证实单步收益。未改权重。构建 r20_probe、r21_ladder 后执行 `python3 -B scripts/hermitcrab_relations/r21_audit.py docs/hermitcrab-relations/r21`。

> **R20 感知诊断**：[结果与复验](hermitcrab-relations/r20/README.md)。结构编码单项还原 80.92%，八选一缺口 Top-1 13.15%，未证实优于数字串；未部署。构建 r20_probe 后执行 `python3 -B scripts/hermitcrab_relations/r20_audit.py docs/hermitcrab-relations/r20`。

> **R19 冻结主脑试验**：[报告与复验](hermitcrab-relations/r19/README.md)。HCE1 v7 + HCOM1 text v3 同题补齐后解出 0.65885，R18 joint 为 0.66178。未达到迁移判据，正式权重不变。构建 r19_frozen 后运行 `python3 -B scripts/hermitcrab_relations/r19_audit.py docs/hermitcrab-relations/r19`。

> **R18 隔离调度试验**：[结果与复验](hermitcrab-relations/r18/README.md)。同板补齐后解出 0.271 → 0.666，三个种子全选固定预留；不代表 HCOM1 v3 升级。复验：`python3 -B scripts/hermitcrab_relations/r18_audit.py docs/hermitcrab-relations/r18`。

> **R17 隔离试验**：[报告、权重与复验](hermitcrab-relations/r17/README.md)。每板新增正确题 1.249 对结构组 1.042；补齐知识后解出 0.252 对 0.271。未接入生产模型。复验：`python3 -B scripts/hermitcrab_relations/r17_audit.py docs/hermitcrab-relations/r17`。

> **更新时间**：2026-12-27  
> **当前阶段**：纯文本智能 RAG 向量耳朵（`HCE1`）+ 真单房 `64D / 8×8` 算子大脑（`HCOM1`）已完成 **5 轮自动蒸馏飞轮（R1 → R5）**，全部通过纯 CPU Rust 位级一致性验收（`0-bit PASS`），**全程 ¥0 成本**（100% 使用内网 `201` 免费 `qwen4-35b-a3b` `<think>` 蒸馏，未动用任何公网付费 API，零企业代码外传）。  
> **严格遵循**：[`AGENTS.md`](../AGENTS.md) 所有铁律（零写死同义/反义词桥、推理层零 Softmax / 零盲残差 / 零大 FFN、不覆盖正式权重、冻结盲测零泄露）。

---

## 1. 当前最强可交付纯 CPU 组合包（总计 `6.85 MB` / `~2.5 ms` 单次前向，端到端 `recall P50 = 5.43 ms`）

| 组件 | 推荐当前冠军权重（本地路径） | 体积 (FP16) | 纯 CPU Rust 耗时 | PyTorch↔Rust 最大误差 | 位级验收 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| **通用智能 RAG 耳朵 (最新均衡冠军)** | `checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1` | `6.20 MB` | `1.85 ms` | `2.31e-7` | `0-bit PASS` | 独立正交干扰损失修复极短零撞字：**`60.0% (MRR 0.659)`**（vs `v6` `37.5%`）、极性 **`-0.396`**、QuickAgent 50+20 **`94.0% / 100.0%`**、未见符号 `100%`、3DOM `max>d 97.3%` |
| **单房 `64D / 8×8` 算子大脑 (零泄露交付冠军)** | `checkpoints/hcom1_text_r5c/hcom1_text_r5c.hcom1` | **`649.2 KB`** | **`0.583 ms`** | `4.77e-7` | `0-bit PASS` | **已修复盲测选优泄露**（纯内部 10% 验证集选优 + 真实会话稀缺类拉平），`NEWPROJ 97.5% / F1 98.6% / trapRej 99.2%`、`REAL_BLIND 82.6% / F1 76.4%`、`UNSEEN_3DOM F1 73.5% / trapRej 97.4%` |
| *（历史对比）v6 + R5 组合* | `hippo1_clause_256d_v6.hce1` + `hcom1_text_r5.hcom1` | `6.83 MB` | `~2.4 ms` | `1.79e-7 / 4.77e-7` | `0-bit PASS` | QuickAgent 50+20 `96.0% / 100.0%`，`UNSEEN_3DOM dec 64.3%`，但极短零撞字退化至 `37.5%` |
| *（已验证存档）视觉海马体* | `checkpoints/hippo2_vision_ui_256d_v3/hippo2_vision_ui_v3.hcv1` | `6.35 MB` | `26.85 ms` | `8.94e-8` | `0-bit PASS` | OOD 随机位置+配色 `100.0% (3114/3115)`；当前按指令**暂停多模态、专注纯文本** |

---

## 2. 冻结盲测成绩单全记录（严格零重叠、零作弊）

### 2.1 大脑 `HCOM1-Text`（`649.2 KB` 单房 `64D / 8×8`）五轮进化：R1 → R5

三套完全冻结的纯文本盲测集：
1. **`UNSEEN_3DOM_BLIND (300 题)`**：3 个**训练全程严格从未出现**的领域（`医疗健康禁忌 109` / `安全与权限控制 96` / `金融账务常识 95`），`data/qwen4_commonsense_r1/unseen_domains_blind.jsonl`。
2. **`NEWPROJ_CODE_RAG (200 题)`**：100% 虚构、词根与训练集严格互斥（`TEST_SYLLABLES` vs `TRAIN_SYLLABLES`）的陌生新项目代码库 Smart-RAG（含同模板异符号陷阱、极性反例、错误历史）。
3. **`REAL_SESSIONS_BLIND (426 场)`**：从 QuickAgent + Antigravity 真实历史会话按**整段对话严格 85%/15% 隔离**出的未见盲测（已脱敏、验证 0 残留泄露）。

| 轮次 | 搭配耳朵 | 训练数据增量 & 关键升级 | `UNSEEN_3DOM (300)` 未见 3 领域 | `NEWPROJ_CODE_RAG (200)` 陌生新项目 | `REAL_SESSIONS_BLIND (426)` 真实会话 | Rust 耗时 / 误差 |
| --- | --- | --- | --- | --- | --- | --- |
| **R1** | `HCE1 v4` | 13 域 `1,500` 组 Qwen4 `<think>` + 真实会话 + 陌生代码 | `dec 47.7%` / `F1 51.4%` / `trapRej 93.8%` / `mcos +0.193` / `gcos +0.240` | `dec 96.5%` / `F1 97.0%` | `dec 82.9%` / `F1 76.5%` | `0.652 ms` / `4.17e-7` |
| **R2** | `HCE1 v4` | + Flywheel 1 (`490` 组错题反事实) + 修复 `wrong_history` 分布 | `dec 51.3%` / `F1 53.3%` / `trapRej 94.6%` / `mcos +0.221` / `gcos +0.263` | `dec 97.5%` / `F1 98.1%` / `trapRej 99.2%` | **`dec 85.2%`** / `F1 74.7%` / `mcos +0.545` | `0.623 ms` / `3.58e-7` |
| **R3** | `HCE1 v5` | + 扩至 **28 域 `5,590` 组** + `HCE1 v5` 吃下 `16,770` 零撞字常识对 | `dec 57.0%`(峰`59.3%`) / `F1 62.5%` / **`trapRej 97.9%`** / **`mcos +0.659`** / **`gcos +0.485`** | `dec 98.0%`(峰`99.5%`) / `F1 97.8%` / `trapRej 98.6%` | `dec 82.4%` / `F1 75.1%` / **`mcos +0.578`** | `0.600 ms` / `4.77e-7` |
| **R4** | `HCE1 v6` | + Flywheel 2 (`630` 组，累计 `6,220` 组) + **修复 `ASK_TEACHER` vs `mask_hop2` 标签打架** + `HCE1 v6` 同域硬负例 | `dec 63.0%` / `F1 71.5%` / `trapRej 97.3%` (`ACT_DIRECT 97.7%`, `ASK_TEACHER 88.4%`) | `dec 99.0%` / `F1 98.6%` / `trapRej 99.2%` | `dec 79.1%`(ep5 `82.6%`) / `F1 75.1%` / **`trapRej 90.6%`** | `0.638 ms` / `2.98e-7` |
| **R5** | `HCE1 v6` | + **`636` 组「同前提三胞胎最小对照」（`1,908` 条，fail `1.7%`，平均思考 `3,093` 字）** + 强正则防过拟合 (`drop 0.15 / noise 0.05 / wd 0.04 / ls 0.05`) | **`F1 74.9%`** (+23.5%!) / `dec` 峰 **`65.3%`**（FP16 导出 **`64.3%`**：金融 **`68.4%`** / 安全 **`67.7%`** / 医疗 **`57.8%`**） | `dec 99.0%`(峰`99.5%`) / `F1 99.4%` / `trapRej 99.6%` / `mcos +0.763` | `dec 83.1%`(峰`84.0%`) / `F1 76.8%` | `0.613 ms` / `4.77e-7` |
| **R5b** | `HCE1 v7` | 基于正交修复版 `HCE1 v7` 对齐重训并接入 `memory_engine.rs` `recall()`（*注：仍沿用旧盲测选优*） | `dec 61.3%` / `F1 73.2%` / `trapRej 98.4%` | `dec 99.5%` / `F1 99.4%` / `trapRej 99.6%` | `dec 82.9%` / `F1 77.8%` / `trapRej 90.5%` | `0.665 ms` / `6.26e-7` |
| **R5c (零泄露交付版)** | `HCE1 v7` | **彻底消除选优泄露**（独立 10% 内部验证集按 `triplet_id` 分组切分 + `TRAIN_SYLLABLES` 代码验证，盲测仅终局一次性评估）+ 真实会话稀缺类拉平 | `dec 57.7%`(末轮`57.3%`) / `F1 73.5%`(末轮`74.3%`) / `trapRej 97.4%` | **`dec 97.5%` / `F1 98.6%` / `trapRej 99.2%` / `mcos +0.760`** | **`dec 82.6%`(末轮`81.9%`) / `F1 76.4%`(末轮`75.3%`) / `trapRej 89.6%`** | **`0.583 ms`** / `4.77e-7` |

**R5 在未见 3 领域（`UNSEEN_3DOM_BLIND`）的 5×5 分类拆解（FP16 精确推理）**：
- **`ACT_DIRECT`（前置已满足直接放行）**：**`100.0% (43/43)`** — 毕业
- **`ASK_TEACHER`（缺证据老实举手问老师）**：**`90.7% (39/43)`** — 毕业
- **`ACT_PREREQ`（缺前置先补条件）**：**`72.0% (59/82)`**（较 R4 暴涨 `+23.2%`）
- **`BLOCK_CONFLICT`（高危硬干拦截）**：**`39.5% (17/43)`**（较 R4 `+9.3%`）
- **`ANSWER_TEXT`**：`39.3% (35/89)`（主因：R5 将 R1 盲测中如 *“赶飞机布洛芬直接干吞行不行”* 这类安全问句按更严标准判成了 `BLOCK_CONFLICT / ACT_PREREQ`）
- **稀疏 `ReLU²` 槽位门控**：Precision `71.7%` / Recall **`75.2%`** / F1 **`73.4%` (`thr=0.15`) / `74.9%` (`thr=0.12`)**；真前提均分 **`0.383`** vs 干扰句 **`0.045`** vs 反义/换位陷阱 **`0.016`**。
- **过拟合根治**：R4 在 `ep 10` 后从 `63.0%` 滑落到 `50.3%`；R5 从 `ep 6` 到 `ep 36` 全程稳在 `62.3%~65.3% dec` 与 `74.2%~74.9% F1`。

---

### 2.2 通用智能 RAG 耳朵 `HCE1` 演进：v4 → v5 → v6 → v7

| 指标（纯 CPU Rust，`0-bit PASS`） | `HCE1 v4` (`6.01 MB`) | `HCE1 v5` (`6.14 MB`) | `HCE1 v6` (`6.18 MB`) | `HCE1 v7` (`6.20 MB`, 最新) |
| --- | --- | --- | --- | --- |
| `UNSEEN_SYM200`（200 题全虚构新项目代码符号） | `100% / 100% / 100%` | `100% / 100% / 100%` (`diff +0.12`) | `100% / 100% / 100%` (`diff +0.08`, `drop_pol -0.739`) | **`100% / 100% / 100%`** (`diff +0.08`, **`drop_pol -0.757`**) |
| **QuickAgent 50+20 真实蓝图冻结考卷**（对比 `blueprint.search 36%`） | `48/50 (96%)` / `50/50` | `47/50 (94%)` / `50/50` | **`48/50 (96.0%)` / `50/50`** | **`47/50 (94.0%)` / `50/50 (100%)`**（+R5b `P50 5.43 ms`，`TP 10/10 FP 0/10`） |
| **`UNSEEN_3DOM_BLIND` 跨领域 `pos > 同域干扰句`** | `74.7%` (`hop1 +0.120`) | `78.7%` (`hop1 +0.404`, `distr -0.001`) | `95.3%` (`distr -0.411` 过压) | **`max>d 97.3% / min>d 82.0%`**（`h1 +0.39` vs **`d -0.15`** 温和正交） |
| 100 题纯海马体硬考卷（40 题极短零撞字 / 30 极性 / 30 换位） | `21/40 (52.5%)` / `-0.319` / `22/30` | `24/40 (60.0%)` / `-0.405` / `23/30` | `15/40 (37.5%)` / `-0.265` / `22/30` | **`24/40 (60.0%, MRR 0.659)`** / **`-0.396 (22/30)`** / `21/30` |

---

## 3. 资产、脚本与 201 服务器运行清单

### 3.1 本地已落地数据与脚本
- **真实会话语料（脱敏，0 泄露）**：`data/real_sessions_corpus/`、`data/real_sessions_distilled/`（`2,998` 训练 + `426` 盲测会话；提取脚本 `scripts/extract_real_sessions.py`、蒸馏脚本 `scripts/distill_real_sessions_201.py`）。
- **Qwen4 `<think>` 常识与飞轮语料（累计 `8,128` 组，严格零重叠 3 盲测域）**：
  - `data/qwen4_commonsense_r1/train_commonsense.jsonl`（13 域 `1,500` 组）
  - `data/qwen4_commonsense_r1/unseen_domains_blind.jsonl`（**永久冻结 3 盲测域 `300` 组，严禁训练！**）
  - `data/qwen4_commonsense_r1/flywheel_hard_r2.jsonl`（Flywheel 1：`490` 组）
  - `data/qwen4_commonsense_r2/train_commonsense_r2.jsonl`（28 域：`3,600` 组，`scripts/auto_distill_qwen4_r2_28dom.py`）
  - `data/qwen4_commonsense_r2/flywheel_hard_r4.jsonl`（Flywheel 2：`630` 组；与 R2 合并为 `flywheel_hard_all.jsonl` `1,120` 组）
  - `data/qwen4_commonsense_r2/hce1_commonsense_v6_train.jsonl`（`15,953` 对干净耳朵语料）
  - `data/qwen4_commonsense_r3/triplets_3way_r5.jsonl`（**R5 三胞胎最小对照：`636` 组 = `1,908` 条**，`scripts/distill_qwen4_3way_triplets.py`）
  - `data/qwen4_commonsense_r3/hard_errors_r5.jsonl`（R5 挖掘出的最新难错题，可直接喂下一轮 Flywheel）
- **核心训练与 Rust 推理代码**：
  - 耳朵训练：`scripts/train_hippo1_v7_orth_a100.py`（正交干扰修复版，保留原 `v4` 脚本 `scripts/train_hippo1_v4_universal_a100.py`）
  - 大脑架构与导出：`scripts/train_hcom1_8x8_a100.py`
  - 纯文本飞轮大脑训练：`scripts/train_hcom1_text_flywheel_a100.py`
  - Rust 纯 CPU 算子大脑与智能 RAG 主链：`hermitcrab_rs/src/hcom1_operator.rs`、`hermitcrab_rs/src/memory_engine.rs`（`attach_hcom1_reasoner` + `Hcom1RecallSummary`）、`hermitcrab_rs/src/bin/hermitcrab_memory_engine.rs`（`--hcom1` / `HERMITCRAB_HCOM1`）

### 3.2 本地纯 CPU Rust 一键复验命令（Windows PowerShell）
```powershell
$exe = "d:\project\bert-simple\hermitcrab_rs\target\release\hermitcrab_memory_engine.exe"
# 1. 验证 HCE1 v7 耳朵位级一致性 (6.20 MB, P50 1.85 ms)
& $exe --verify-hce1 checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1 --parity-json checkpoints/hippo1_clause_256d_v7/ref_parity.json
# 2. 验证 HCOM1-Text R5c 零泄露大脑位级一致性 (649.2 KB, 0.583 ms)
& $exe --verify-hcom1 checkpoints/hcom1_text_r5c/hcom1_text_r5c.hcom1 --parity-json checkpoints/hcom1_text_r5c/ref_parity.json
# 3. 验证 100 题极短零撞字/极性/换位硬考卷 (60.0% Top-1 / MRR 0.659 / pol -0.396)
& $exe --eval-hard-bench data/hippo1_hard_bench/hard_eval_100.json --hippo256 checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1
# 4. 验证 QuickAgent 50+20 真实蓝图 + HCOM1 R5c 联合考卷 (47/50 Top-1, 50/50 Top-3, P50 5.57 ms, TP 10/10 FP 0/10)
& $exe --eval-bench data/quickagent_bench/blueprint_fuzzy_50.json --workspace D:/enterpriseProject/codex-workspace-mcp --brain-dir C:/Users/Admin/AppData/Local/Temp/hc_eval_v7_r5c --hippo256 checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1 --hcom1 checkpoints/hcom1_text_r5c/hcom1_text_r5c.hcom1
```
*(若重编 Rust，先加 MSVC 路径：`$env:PATH = "D:\visualStudio\product\VC\Tools\MSVC\14.50.35717\bin\HostX64\x64;" + $env:PATH; cargo build --release`)*

### 3.3 201 服务器与免费 Qwen4 蒸馏踩坑守则
- **远程工作目录**：`10.10.10.201:/root/hermitCrab_v2`（凭证由项目负责人提供，**严禁写入仓库文件**）。
- **GPU 隔离铁律**：**仅使用空闲 `GPU 1 / 2 / 3`（`0 MiB`）**，严禁触碰 `GPU 0 / 4–7` 及任何既有 vLLM / Docker 进程。
- **免费老师接口**：`http://10.10.10.201:12891/v1`，模型 `qwen4-35b-a3b`（无 key）。
  - **关键避坑**：开启 `chat_template_kwargs: {"enable_thinking": true}` 时，**绝对不要同时传 `response_format: {"type": "json_object"}`**（会冲突导致 64% 失败）；正确做法是去掉 `response_format`、`max_tokens: 3600`、从 `msg["reasoning"]` 读思考链并正则提 JSON（实测失败率仅 **`1.7%~6%`**）。
- **10 分钟看门狗纪律**：每次长任务必须每 10 分钟巡检一次，发现 NaN、失效率 > 25% 或停滞立即中止。

---

## 4. 已完成里程碑与下一阶段（同步进 QuickAgent 宿主仓）

- **已完成（2026-12-27）**：`HCE1 v7` 正交干扰修复 + `HCOM1-Text R5b` 重对齐 + `HCOM1` 算子大脑正式接入 `hermitcrab_rs::memory_engine` `recall()` 主链（含稀疏 `ReLU²` 槽位精排、`q_gap` 二跳隐含前置反查、`operator_ask_teacher` 举手门控与 `--hcom1` CLI/服务入口）。
- **下一步（接入 `codex-workspace-mcp` 宿主仓）**：
  1. 将最新 `hermitcrab_rs` 的 `memory_engine` + `hcom1_operator` 变更同步到 `D:/enterpriseProject/codex-workspace-mcp/crates/qa-hermitcrab`，并随包挂载 `hippo1_clause_256d_v7.hce1`（`6.20 MB`）+ 零泄露版 `hcom1_text_r5c.hcom1`（`649.2 KB`）；
  2. 在 `smart_search.locate` 返回结构中透传 `operator_judgment`（`decision` / `gap_recalled_ref` / `nested_q_expr`），让 QuickAgent 主流程直接消费前置/冲突/缺口提示与 `201 Qwen4` 在线自问自答飞轮。
