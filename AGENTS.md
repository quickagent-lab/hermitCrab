# HermitCrab（寄居蟹）项目核心架构铁律

本文件为仓库级永久约束规则，任何 AI 助手在本项目中设计、编码、训练或评测时必须无条件遵守。

## 1. 核心架构：一脑多官（`64D / 8×8` 非交换算子大脑 + 共享 `128D` 单位球面器官）

HermitCrab 已彻底放弃早期 3D 房 / `SO(3)` 桥 / 小学语文实验路线，全面收敛至 **纯 CPU、极致轻量化、位级可验（`0-bit`）的多器官推理与智能 RAG 架构**：

1. **算子大脑（`HCOM1`，`hermitcrab_rs/src/hcom1_operator.rs`，~649 KB FP16 / `< 0.7 ms` CPU）**：
   - 统一 `64D = 8×8` 非交换矩阵算子空间（`Y_L = M_L @ X` 正向组合、`Y_R = X @ M_R` 逆向/历史消去、`Y_C = (I - M_L) @ X` 子空间补/缺口 `q_gap`）；
   - **严格零 Softmax、零盲残差（`x + Attn(x)`）、零大 Transformer FFN**；
   - 通过统一槽位契约（`ROLE_GOAL` / `ROLE_TEXT_RULE` / `ROLE_VISION_OBJ` / `ROLE_HISTORY_DONE`）整合文本规则、视觉控件与历史状态，输出 5 分类行动裁决（`ACT_DIRECT` / `ACT_PREREQ` / `BLOCK_CONFLICT` / `ANSWER_TEXT` / `ASK_TEACHER`）、稀疏 `ReLU²` 证据权重、缺口反查向量 `q_gap` 与可读算子表达式 `nested_q_expr`。
2. **只读感知器官（全部映射至共享 `128D` 单位球面 `S^{127}`，各自独立 `0-bit` 冻结）**：
   - **文本语义耳朵 `HCE1`**（`hermitcrab_rs/src/hippocampus_v2/clause_hippo_256.rs`，`6.20 MB` FP16 / `~1.8 ms` CPU）：非对称双投影（`encode_query` / `encode_key`）+ 极性对跖 + 温和正交干扰约束；
   - **视觉器官 `HCW2` / `HCW1`**（`hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs`，`~2.5–4.2 MB` FP16）：保笔画 `stride=2` 卷积 + CTC 字符读字（`seen_text`）+ 动作/状态识别 + 对齐 `HCE1` `128D` 球面；视觉器官只负责看清与读字，决策整合由大脑 `HCOM1` 承担，并驱动嘴巴清晰表达；
   - **语义矛盾门控 `HNLI`**（`hermitcrab_rs/src/hippocampus_v2/nli_cross.rs`，可选挂载）。
3. **增量记忆与智能 RAG 引擎（`hermitcrab_rs/src/memory_engine.rs`）**：
   - 托管于单文件 SQLite WAL，与只读冻结权重完全解耦（权重升级自动按 `surf_encoder_sig` 增量补编，无需重建蓝图）；
   - 支持毫秒级增量 `ingest`（内容哈希精确去重）、代码符号卡片 `sync_file_symbols`（仅索引方法名 + 签名 + 注释，改函数体 `0` 重算）、`invalidate` 墓碑失效、`compact_stale` 压缩，以及自主识别盲区举手 `ASK_TEACHER` → 老师后台自验补课闭环。

## 2. 严禁作弊与防泄露红线

- **严禁硬编码词桥 / 同义词表 / 关键词触发器**：不得在 Rust 引擎或推理链中手写中英词典映射、领域关键词白/黑名单或手工特征打分伪装模型能力。
- **严禁盲测集偷看与选优泄露**：训练脚本中 `best_state` 必须严格仅由训练集切分出的独立内部验证集挑选；冻结盲测集（`UNSEEN_3DOM`、`NEWPROJ_CODE_RAG`、`REAL_SESSIONS_BLIND`、`blind_unseen` 视觉屏等）严禁参与训练、超参或早停选优，仅在训练彻底结束后一次性评估，并同步报告末轮零选优对照。
- **严禁位置/颜色/模板捷径**：视觉与跨模态训练必须做颜色/反色/位置去相关，且禁用绝对位置或颜色泄露词。
- **严禁滥用平均值稀释**：推理与召回主链坚持稀疏 `ReLU²` 非稀释打分，不把关键矛盾或区分信号摊薄在无关噪声槽里。
- **位级一致性铁律（`0-bit PASS`）**：任何 Python 导出至 Rust 的 `.hce1` / `.hcom1` / `.hcw1` / `.hcw2` 权重必须通过本地 Windows 纯 CPU `--verify-*` 严格 FP16/FP32 数值比对与冻结指纹校验。

## 3. 仓库结构与文档同步

- 核心进度与基准总表：[`docs/PURE_TEXT_DISTILLATION_PROGRESS.md`](docs/PURE_TEXT_DISTILLATION_PROGRESS.md)
- QuickAgent 集成交接：[`docs/HANDOFF_20261226_QA_HERMITCRAB_QWEN4.md`](docs/HANDOFF_20261226_QA_HERMITCRAB_QWEN4.md)
- 演进规格台账：[`docs/HERMITCRAB_CLOSED_LOOP_SPEC.md`](docs/HERMITCRAB_CLOSED_LOOP_SPEC.md)
- 每次核心架构变更、新权重验收或重要基准实测后，须同步更新上述文档与复验命令，确保任何开发者或 AI 助手接手即可复现。
