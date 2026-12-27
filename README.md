# HermitCrab / 寄居蟹

> **利用已有数学的特性，来表达我们推理出来的关系。**
> **Use the intrinsic properties of mathematics to express the relations we infer.**
>
> 先用点积捞出初级关系簇，再用极小算子大脑深挖组合出新关系簇——纯 CPU、零 Python、约 `7 MB`、`~2.8 ms`。
> Extract initial relation clusters with dot-product similarity, then dig deeper and recompose new relation clusters with a tiny operator brain — pure CPU, zero Python, ~`7 MB`, ~`2.8 ms`.

[![Core](https://img.shields.io/badge/Core-Pure%20CPU%20Rust-000000.svg)](#仓库导览与复验--repository--verification)
[![Brain](https://img.shields.io/badge/HCOM1%20v2-780.0%20KB%20%7C%200.905%20ms-0a7ea4.svg)](#纯-cpu-实测成绩--empirical-results)
[![Ear](https://img.shields.io/badge/HCE1%20v7-6.20%20MB%20%7C%201.85%20ms-2ea44f.svg)](#纯-cpu-实测成绩--empirical-results)
[![License](https://img.shields.io/badge/License-AGPL--3.0%20%7C%20Commercial-blue.svg)](#版权与许可协议--license--copyright)

---

## 一、3 分钟看懂：寄居蟹和传统 Transformer 到底有什么不同？
## In 3 Minutes: How HermitCrab Differs from a Traditional Transformer

**中文。** 传统 Transformer 把“看懂字面”和“想通逻辑”揉在同一堆越堆越大的层里：每层都用 Softmax 给所有词强行分权重、用硬加法残差一路叠加、再配一个巨大的前馈网络去猜下一个词。**寄居蟹（HermitCrab）把这两件事彻底拆开**：

- **前端感知器官（借用点积）**：只读冻结的小耳朵 `HCE1 v7`（`6.20 MB`）、视觉眼 `HCV1/HCW2` 与核验眼 `HNLI`，利用点积相似度先把原始文字/界面压成干净的**初级关系簇**（单位球 `128D` 向量）。
- **核心推理大脑（`HCOM1 v2`，`780.0 KB`）**：接过这些初级关系簇，**不靠 Softmax、不靠硬加残差、不靠大 FFN**，而是在一个极小的 **`8×8` 非交换算子房**里深挖关系，并在层间**临时铺开一张 `64×64` 双向夹逼表**交叉看清更多关系，压回 `8×8` 后**立刻销毁大表**，最终输出**全新组合出来的关系结果**：决策动作、缺失条件反推（`q_gap`）、结论向量、目标指针，以及一条人眼可读的嵌套推理式 `nested_q_expr`。
- **外部记忆库（SQLite WAL）**：具体事实、代码符号和历史对话不塞进神经权重里背，而是按开放词表增量存在外部 SQLite；推理时只捞出当下相关的几张卡片进大脑算完就散。

**English.** A traditional Transformer merges reading and reasoning inside tall stacks of Softmax attention, additive residuals, and wide FFNs trained to predict the next token. **HermitCrab splits perception, reasoning, and memory apart**:

- **Frozen perceptual organs (dot-product stage)**: Compact read-only organs (`HCE1 v7` text ear at `6.20 MB`, `HCV1/HCW2` vision organ, `HNLI` contradiction guard) use dot-product similarity to turn raw text or UI frames into clean **initial relation clusters** on a shared unit sphere.
- **Tiny reasoning brain (`HCOM1 v2`, `780.0 KB`)**: Takes those clusters and—without Softmax, blind residuals, or wide FFNs—digs deeper inside a single **`8×8` non-commutative operator room**. Between layers it briefly opens a **temporary `64×64` bilateral clamping table** to cross-examine richer relations, crystallizes the result back down to `8×8`, and **immediately drops the table**. Out come **newly recomposed relation outputs**: an action decision, a missing-premise query (`q_gap`), a conclusion vector, a target pointer, and a readable nested expression (`nested_q_expr`). *(Note: weights stay frozen at runtime; newly learned facts are written to external SQLite memory, forming fresh clusters for future turns.)*
- **External SQLite (WAL) memory**: Facts and code symbols live outside the neural weights, growing incrementally without forgetting.

```mermaid
flowchart LR
    T["文字 / 代码 / 界面<br/>Raw Text / Code / UI"] --> ORG["冻结感知器官（借用点积）<br/>HCE1 v7 · HCV1/HCW2 · HNLI"]
    ORG --> C0["初级关系簇 (128D 单位球)<br/>Initial Relation Clusters"]
    MEM[("外部 SQLite (WAL)<br/>动态开放词表记忆")] <-->|"捞出相关卡片 / 存新事实"| C0
    C0 --> B1["HCOM1 v2（8×8 非交换算子层）<br/>无关干扰直接清零 (零 Softmax)"]
    B1 --> CL["临时 64×64 双向夹逼表<br/>交叉看清深层关系"]
    CL -->|"压缩回 8×8 · 大表当场销毁 (0 残留)"| B2["输出全新组合关系结果<br/>决策 · q_gap 缺口 · 结论 · 指针 · nested_q_expr"]
    B2 -.->|"缺前提? 带着 q_gap 再捞一次"| MEM
```

| 对比维度 / Dimension | 传统 Transformer | 寄居蟹 / HermitCrab (`HCOM1 v2`) |
| :--- | :--- | :--- |
| **权重注意力 / Weighting** | Softmax 强制和为 1（没匹配也硬塞噪声） | 稀疏 $\operatorname{ReLU}^2$ + `+1` 锚点（**没匹配直接等于 `0`**） |
| **词序与方向 / Order** | 靠位置编码暗示 | **`8×8` 矩阵非交换律**（左乘 ≠ 右乘，天然分方向） |
| **深层交叉 / Deep Cross-Check** | 长期堆大参数 / 宽矩阵 | **临时 `64×64` 夹逼表**，算完压回 `8×8` 立刻销毁 |
| **防分散 / Focus** | 多头并行平铺 | 单房内生成**嵌套数学式** `M_L[规则]((M_L[前提](目标) ⊖ M_R[历史]))` |
| **知识更新 / Memory** | 重新微调权重（易遗忘） | 权重 `0-bit` 冻结 + **外部 SQLite 增量生长** |
| **部署代价 / Runtime** | GPU / 数 GB~数十 GB | **纯 CPU Rust · `~7 MB` · `~2.8 ms`**（零 Python） |

---

## 二、核心设计与训练直觉（不放吓人大公式）
## Five Core Ideas in Plain Language

### 1. 核心训练：「去成分、变成分、删废话」 / Core Training: Remove, Flip, Drop
模型**不是靠死记硬背答案**训出来的，而是靠三道“找不同”训练（见 [train_hcom1_text_flywheel_a100.py](scripts/train_hcom1_text_flywheel_a100.py#L174-L198)）：
- **去成分（缺啥说啥）**：故意挖掉中间关键一步，逼模型老实回答“信息不够（`ASK_TEACHER`）”，同时反推出缺的是哪一句话（`q_gap`）。
- **变成分（只改一个条件，结论必须翻）**：例如把“没做完”改成“已完成”，模型必须把判定从 `ACT_PREREQ`（先补前置）翻成 `ACT_DIRECT`（直接执行）。
- **删废话（留一法抗干扰）**：随机扔掉几句无关背景，最终输出必须纹丝不动（`Δ ≈ 0`）。

*关于逆否律 / On contraposition*: **“下雨 → 地湿”等价于“地没湿 → 没下雨”** 这种逻辑对称性，是非常契合“去成分、找不同”的训练约束。目前现役 `HCOM1` 训练已经用上了反事实翻转、极性反转、缺口反推与留一法；**显式的逆否一致性损失**尚未接入现役 `HCOM1` 训练脚本，是后续非常值得补上的增强项。

### 2. `8×8` 小矩阵的「非交换律」：换位置，意思就变
### Non-Commutativity in `8×8`: Position Changes Meaning
小学生背的乘法叫**交换律**（`3 × 5 = 5 × 3`），换顺序看不出区别，就像分不清“狗咬人”和“人咬狗”。
**矩阵乘法天然不满足交换律**（`A × B ≠ B × A`）。寄居蟹把每条证据都折成一张 `8×8` 小矩阵：
- **左乘 `M × X`**：往前施加规则 / 推演前提；
- **右乘 `X × M`**：抵消已经完成的历史 / 区分逆序；
- **补分支 `(I - M) × X`**：顺手留出“还差什么 / 有什么反例”的余量。

### 3. 「临时夹逼矩阵」：替代又肥又容易背题的永久大矩阵
### Ephemeral Clamping Matrix: Replacing Bloated Permanent Matrices
如果直接把单房 `8×8` 稠密大脑扩成 `16×16`，参数会暴涨 **约 `14×`（飙到 `~9 MB`）**，在有限蒸馏数据上反而更容易背题过拟合。
寄居蟹的做法更巧：**长期只留 `8×8` 小算子，只在推理中途临时铺开一张 `64×64`（`4,096` 个浮点）的双向夹逼表**：
1. 先按目标挡住无关废话（废话直接 `0` 增量跳过，不破坏顺序）；
2. 用双光束聚光灯 + 两轮稀疏夹逼，把“谁在前、谁在后、谁和谁冲突”交叉夹清楚；
3. 把结果压缩回 **1 枚 `8×8` 算子** + 两条带方向读出；
4. **6 张临时大表当场全部销毁**（`clamp_live_floats == 0`），永久权重只多了 **`~131 KB` FP16**！

### 4. 「零 Softmax 沉默 + 嵌套数学式」：减少注意力分散
### Zero-Softmax Silence + Nested Expressions: Less Distraction
- **清零噪声**：无关证据经过 `+1` 锚定的稀疏门控后**严格输出 `0`**，不像 Softmax 那样总要分一点权重给废话。
- **单房嵌套，不乱拆多房**：在同一个 `8×8` 房间里把 4 层动作串成一条嵌套主线，例如：
  ```text
  M_L[规则B]((M_L[前提A](q_goal) ⊖ M_R[已完成历史]))
  ```
  哪怕基础算子只有 `8` 个，叠 `4` 层也能组合出 `8⁴ = 4,096` 条不同推理路径——**既不用平铺塞爆房间，也不用拆成一堆难联训的小房，人类和程序还能一眼看懂它是怎么推的**。

### 5. 「大记忆放外面，小大脑放里面」
### Big Memory Outside, Tiny Brain Inside
`HCE1 v7` 和 `HCOM1 v2` 权重加载后全程**只读 + `FNV-1a` 校验（`0-bit` 不被改写）**；项目代码、文档和对话全放在外部 **SQLite（WAL）** 里，靠内容哈希增量同步与四方 V 型冲突判据区分“合法一对多”和“真矛盾”。

---

## 三、纯 CPU 实测成绩
## Empirical Results (Pure-CPU Rust Verified)

所有权重均通过 PyTorch ↔ Rust FP16 对拍（`0-bit PASS`，最大误差 $\le 7.75\times 10^{-7}$），完整账本见 [docs/PURE_TEXT_DISTILLATION_PROGRESS.md](docs/PURE_TEXT_DISTILLATION_PROGRESS.md)。

### 3.1 小耳朵 `HCE1` 演进（纯 CPU `1.85 ms`）

| 指标 / Metric | `v4` (`6.01 MB`) | `v5` (`6.14 MB`) | `v6` (`6.18 MB`) | **`v7` (`6.20 MB`, 现役主力)** |
| :--- | :---: | :---: | :---: | :---: |
| 全新随机代码符号（`UNSEEN_SYM200`） | `100/100/100%` | `100/100/100%` | `100/100/100%` | **`100/100/100%`**（极性落差 `-0.757`） |
| 真实蓝图检索（`Top-1 / Top-3`） | `96.0% / 100%` | `94.0% / 100%` | `96.0% / 100%` | **`94.0% / 100.0%`**（`P50 5.43 ms`） |
| 未见领域“正例 > 同域干扰” | `74.7%` | `78.7%` | `95.3%`（干扰被推歪到 `-0.41`） | **`max>d 97.3% / min>d 82.0%`** |
| Hard 100（零撞字短问 / 极性 / 换位） | `52.5%` / `-0.319` / `22/30` | `60.0%` / `-0.405` / `23/30` | `37.5%` / `-0.265` / `22/30` | **`60.0%`** / **`-0.396 (22/30)`** / `21/30` |

### 3.2 小大脑 `HCOM1-Text` 演进（三套严格隔离盲测集）

- **`UNSEEN_3DOM (300)`**：3 个训练从未见过的领域（医疗禁忌 / 安全权限 / 金融账务）。
- **`NEWPROJ_CODE (200)`**：训练词根池与测试词根池完全互斥的全新代码项目。
- **`REAL_BLIND (426)`**：按会话粒度切分的 426 条真实历史对话。

| 轮次 / Round | 耳朵 | 核心变化 | `UNSEEN_3DOM` | `NEWPROJ_CODE` | `REAL_BLIND` | Rust 耗时 / 误差 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **R1** | `v4` | 13 域（`1,500` 条） | `dec 47.7% / F1 51.4%` | `dec 96.5% / F1 97.0%` | `dec 82.9% / F1 76.5%` | `0.652 ms / 4.17e-7` |
| **R3** | `v5` | 28 域（`5,590` 条） | `dec 57.0% / F1 62.5%` | `dec 98.0% / F1 97.8%` | `dec 82.4% / F1 75.1%` | `0.600 ms / 4.77e-7` |
| **R4** | `v6` | 飞轮 2（`6,220` 条）+ 标签修复 | `dec 63.0% / F1 71.5%` | `dec 99.0% / F1 98.6%` | `dec 79.1% / F1 75.1%` | `0.638 ms / 2.98e-7` |
| **R5** | `v6` | `+636` 最小三胞胎 | `dec 64.3% / F1 74.9%` | `dec 99.0% / F1 99.4%` | `dec 83.1% / F1 76.8%` | `0.613 ms / 4.77e-7` |
| **R5c（零泄露 v1）** | `v7` | 改用内部 10% 验证集选优（`649.2 KB`） | `dec 57.7% / F1 73.5% / trap 97.4%` | `dec 97.5% / F1 98.6% / trap 99.2%` | `dec 82.6% / F1 76.4% / trap 89.6%` | `0.583 ms / 4.77e-7` |
| **R5c-Clamped（v2）** | **`v7`** | **接回临时 `64×64` 夹逼 → 压回 `8×8` → 销毁（`780.0 KB`）** | `dec 55.7% / F1 73.2% /` **`trap 98.2%`** | **`dec 99.0% / F1 99.4%`**（ep45 `99.7%`） / **`trap 99.6%`** | `dec 82.4% / F1 76.3% /` **`trap 89.9%`** | **`0.905 ms / 7.75e-7`** |

---

## 四、演进脉络：一步步踩坑走出来的架构
## Evolution Timeline: Built by Hitting Real Bottlenecks

它不是看几篇论文一步到位画出来的，而是从第一性原理出发，每撞上一堵真墙就做一次减法和升级：

> **`3D` 碎房** → **`64D / 8×8` 非交换算子** → **发明临时 `64×64` 夹逼表** → **拆出点积感知器官** → **严守 `R5c` 零泄露接入实战** → **大扫除 + 夹逼回归 + 统一多模态 `HCOM1 v2`**

| 阶段 / Phase | 时间 | 当时做了什么 / What Was Built | 为什么拐弯 / Real Bottleneck |
| :--- | :---: | :--- | :--- |
| **1. `3D` 原子与「感」中枢** | 早期 | `3×6→3×15` 动态扩房、`SO(3)` 桥、14 原点「感」中枢、贝塞尔动杆（见 [架构白皮书](docs/HERMITCRAB_ARCHITECTURE_AND_MATH.md)） | 房间太碎（上万个 `3D` 小房），跨房架桥代价爆炸 |
| **2. `64D / 8×8` 双面代数** | `12-16~19` | 升级为 `64D ≅ 8×8` 非交换算子，冻结 V2 核心；写下闭环总纲（[闭环规格](docs/HERMITCRAB_CLOSED_LOOP_SPEC.md)） | 单张 `8×8` 装不下长句与多跳交叉关系 |
| **3. 临时夹逼表破局** | `12-20~21` | 提出并融合 `ClampedRelay4096`：**临时 `64×64` 夹逼 → 压回 `8×8` → 当场销毁** | 需要稳住开放词表与真实语料的感知/表达器官 |
| **4. 「一脑多官」分化** | `12-22~25` | 试水 `512D` 海马体与写手线、去硬编码、接 `HNLI`；实证冻结小编码器瓶颈 | 不能靠大词表死记硬背，感知与推理必须彻底拆分 |
| **5. 零泄露纯文本落地** | `12-26~27` | `HCE1 v7` + `HCOM1 R5c` 接入 QuickAgent（[蒸馏账本](docs/PURE_TEXT_DISTILLATION_PROGRESS.md)） | 纯 `8×8` 推理漏掉了早期的临时夹逼设计，且旧代码包袱重 |
| **6. 瘦身 + 夹逼回归 + 多模态** | `12-27` | 清理旧 3D 与写手线，接回夹逼（`e8c2062`），产出统一多模态 **`HCOM1 v2`（`780 KB`，`7b05709`）** | 持续打磨开放域常识泛化与显式逆否一致性训练 |

---

## 五、诚实边界与反作弊说明
## Honest Limitations & Anti-Shortcut Notes

1. **老语料近义改写提示**：零原句重合、代码测试词根严格互斥；但反作弊审计（[scripts/audit_antishortcut_v3.py](scripts/audit_antishortcut_v3.py)）提示早期 `hippo1_distill_v3` 与部分 `blueprint_fuzzy_50`、`hard_eval_100` 题目存在同主题近义问法（bigram Jaccard ≈ `0.4–0.5`）。判断真实泛化请以零重叠的 `UNSEEN_3DOM` 和 `NEWPROJ_CODE` 为准。
2. **修复选优泄露（`R5 → R5c`）**：把 checkpoint 选优从盲测集挪回内部 10% 验证集（按 `triplet_id` 整组隔离）后，`UNSEEN_3DOM` 诚实回落到 `57.7%`，**`R5c` 是正式零泄露基线**。
3. **感知层仍保留 Softmax**：`HCE1` 和 `HNLI` 内部为了把原始字序列稳稳压成向量仍保留标准 Softmax；**推理、路由、定位和记忆层严格零 Softmax**。
4. **几处已知可打磨的工程细节**：
   - `HCOM1` 的 `rms_norm64`（[hcom1_operator.rs](hermitcrab_rs/src/hcom1_operator.rs#L563-L570)、[L905](hermitcrab_rs/src/hcom1_operator.rs#L905)）在门控接近 `0` 时仍可能把极小底噪放大；改成带下界锚点的归一化会更安静。
   - `I_8 - M_eff_L` 是受投影补元启发的可学移位作用，不是严格正交投影补。
   - [memory_engine.rs](hermitcrab_rs/src/memory_engine.rs#L876) 低层句子累加器仍保留 `y_u[i] + 0.35 * msg[i]` 局部残差。
   - 开放域未见领域上，结构匹配与陷阱拦截已很强（`trapRej 98.2%–99.6%`），真正的短板仍是零样本常识语义泛化。

---

## 六、仓库导览与复验
## Repository & Verification

| 路径 / Path | 职责 / Role |
| :--- | :--- |
| [hermitcrab_rs/src/lib.rs](hermitcrab_rs/src/lib.rs) | 核心 crate 入口（「一脑多官」5 大模块） |
| [hermitcrab_rs/src/hcom1_operator.rs](hermitcrab_rs/src/hcom1_operator.rs) | `HCOM1 v1/v2` 算子大脑（兼容 `649.2 KB` 与夹逼版 `780.0 KB` + `nested_q_expr`） |
| [hermitcrab_rs/src/v2/clamped_relay.rs](hermitcrab_rs/src/v2/clamped_relay.rs) | 临时 `64×64` 双向夹逼中继与 `8×8` 结晶器（算完即 `drop`） |
| [hermitcrab_rs/src/v2/math64.rs](hermitcrab_rs/src/v2/math64.rs) | `64D ≅ 8×8` 双面原语、非放大截断与解析梯度 |
| [hermitcrab_rs/src/hippocampus_v2/](hermitcrab_rs/src/hippocampus_v2/mod.rs) | 冻结感知器官：`HCE1`（`clause_hippo_256.rs`）、`HCV1/HCW2`（`vision_hippo.rs`）、`HNLI`（`nli_cross.rs`） |
| [hermitcrab_rs/src/reasoning_layer.rs](hermitcrab_rs/src/reasoning_layer.rs) | 跨模态证据槽与决策契约（`HCRL1`） |
| [hermitcrab_rs/src/memory_engine.rs](hermitcrab_rs/src/memory_engine.rs) | SQLite WAL 增量记忆、`sync_file_symbols`、四方 V 型冲突判据 |
| [hermitcrab_rs/src/bin/hermitcrab_memory_engine.rs](hermitcrab_rs/src/bin/hermitcrab_memory_engine.rs) | 独立命令行 / 验收入口 |
| `scripts/` | `HCE1 v7`、`HCOM1 v1/v2`、多模态训练与反作弊审计脚本（见 [hcom1_clamped_v2.py](scripts/hcom1_clamped_v2.py)、[train_hcom1_multimodal_a100.py](scripts/train_hcom1_multimodal_a100.py)） |

### 一键复验（Windows PowerShell）

```powershell
# 1. 编译并跑 HCOM1 / ClampedRelay 核心单测
cargo test --manifest-path hermitcrab_rs/Cargo.toml --lib -- hcom1 clamped_relay

# 2. 校验 HCE1 v7 与 HCOM1 R5c 位级对拍（需先 cargo build --release）
$exe = "hermitcrab_rs\target\release\hermitcrab_memory_engine.exe"
& $exe --verify-hce1 checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1 `
       --parity-json checkpoints/hippo1_clause_256d_v7/ref_parity.json
& $exe --verify-hcom1 checkpoints/hcom1_text_r5c/hcom1_text_r5c.hcom1 `
       --parity-json checkpoints/hcom1_text_r5c/ref_parity.json
& $exe --eval-hard-bench data/hippo1_hard_bench/hard_eval_100.json `
       --hippo256 checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1
```

### 推荐阅读顺序 / Reading Order

1. [AGENTS.md](AGENTS.md) — 架构铁律与训练冻结规则。
2. [docs/HERMITCRAB_ARCHITECTURE_AND_MATH.md](docs/HERMITCRAB_ARCHITECTURE_AND_MATH.md) — 完整架构与数学演进说明。
3. [docs/PURE_TEXT_DISTILLATION_PROGRESS.md](docs/PURE_TEXT_DISTILLATION_PROGRESS.md) — `HCE1 v4→v7` 与 `HCOM1 R1→R5c` 全量成绩账本。
4. [docs/HERMITCRAB_CLOSED_LOOP_SPEC.md](docs/HERMITCRAB_CLOSED_LOOP_SPEC.md) — 闭环规范与审计记录。
5. [docs/HANDOFF_20261226_QA_HERMITCRAB_QWEN4.md](docs/HANDOFF_20261226_QA_HERMITCRAB_QWEN4.md) — QuickAgent 进程内接入交接。

---

<details>
<summary><b>📐 点击展开：论文式数学实现附录 / Click to expand: Mathematical Implementation Appendix</b></summary>

### A.1 `64D ≅ 8×8` Dual-Face Primitives (`v2::math64`)

*Source*: [hermitcrab_rs/src/v2/math64.rs](hermitcrab_rs/src/v2/math64.rs) ($D=64$, $S=8$, $\varepsilon_n = 10^{-4}$)

Every vector $v \in \mathbb{R}^{64}$ folds zero-copy into $M = \operatorname{mat}_8(v)$ via $M_{ab} = v_{8a+b}$:

| Primitive | Forward Map $y = f(v)$ | Exact Analytical Adjoint $\partial \mathcal{L}/\partial v$ | Property |
| :--- | :--- | :--- | :--- |
| `smooth_unit64` | $y = v / \rho,\; \rho = \sqrt{\varepsilon_n^2 + \|v\|_2^2}$ | $g_v = \rho^{-1} g_y - \rho^{-3}\langle g_y, v\rangle v$ | $C^\infty$ at $v=0$; approaches $\mathbb{S}^{63}$ |
| `radial_cap64` | $y = s v,\; s = (1 + \rho / c)^{-1}$ | $g_v = s g_y - \frac{s^2}{c\rho}\langle g_y, v\rangle v$ | Preserves $0 \mapsto 0$ while capping sparse bursts |
| `soft_cap64` | $y = v / \delta,\; \delta = \sqrt{1 + \|v\|_2^2 / r_{\max}^2}$ | $g_v = \delta^{-1} g_y - \frac{\langle g_y, v\rangle}{r_{\max}^2 \delta^3} v$ | Strictly non-amplifying: $\|y\|_2 \le \min(\|v\|_2, r_{\max})$ |
| `bridge64_to_gl8` | $M = I_8 + \alpha \operatorname{mat}_8(r)$ | linear in $r$ | Identity-anchored perturbation in $GL(8)$ |
| `mat8_lie_op` | $M = (1 - 0.65g)I_8 + 1.25g\,\operatorname{mat}_8(e)$ | linear in $e$ | Gated Lie-like interpolation away from $I_8$ |

### A.2 `HCE1 v7` Three-Way Negative Contrastive Geometry

*Sources*: [clause_hippo_256.rs](hermitcrab_rs/src/hippocampus_v2/clause_hippo_256.rs), [train_hippo1_v7_orth_a100.py](scripts/train_hippo1_v7_orth_a100.py)

Character-level dual-encoder (`d_model=256, L=3, H=4, d_h=64, ffn_dim=1024, out_dim=128`, FP16 `6.20 MB`), using $\frac{1}{2}\operatorname{ReLU}^2$ FFN, sum pooling + $\ell_2$ normalization, and decoupled projections $W_K, W_Q \in \mathbb{R}^{128\times 256} \to \mathbb{S}^{127}$.

In `v6`, benign same-domain distractors $d$ entered InfoNCE alongside contradictions, warping $d$ to $\cos \approx -0.41$ and invading the negation hemisphere. `v7` excludes $d$ from InfoNCE `all_keys` and applies:

$$\mathcal{L}_{\text{HCE1-v7}} = \mathcal{L}_{\text{NCE}}(q, k^+, k_{\text{alt}}^+, k^{\neg}, k^{\text{sw}}) + 1.5\,\mathcal{L}_{\text{pos}} + 2.8\,\mathcal{L}_{\text{pol}} + 1.8\,\mathcal{L}_{\text{swap}} + \mathcal{L}_{\text{distr}},$$

with bounded orthogonal distractor hinge (zero gradient strictly inside $[-0.15, 0.05]$):

$$\mathcal{L}_{\text{distr}} = 0.9\,[\langle q, d\rangle - 0.05]_+^2 + 0.4\,[\langle k^+, d\rangle - 0.12]_+^2 + 0.25\,[-0.15 - \langle q, d\rangle]_+^2.$$

### A.3 `HCOM1 v1` Sparse Routing, Tri-Branch Action & LOO Objective

*Sources*: [hcom1_operator.rs](hermitcrab_rs/src/hcom1_operator.rs#L776-L1023), [train_hcom1_8x8_a100.py](scripts/train_hcom1_8x8_a100.py), [train_hcom1_text_flywheel_a100.py](scripts/train_hcom1_text_flywheel_a100.py)

For each layer $\ell \in \{1\dots 4\}$ and side $\sigma \in \{L, R\}$ (`sparse_route_8x8`, L776–L844, $\tau_{\text{qk}}=0.20$):

$$w_{ij}^{(h)} = \left[\frac{\langle q_i^{(h)}, k_j^{(h)}\rangle}{\sqrt{d_h}} - \tau_{\text{qk}}\right]_+^2, \qquad \bar{w}_{ij} = \frac{1}{H}\sum_{h=1}^H \frac{w_{ij}^{(h)}}{1 + \sum_{u=0}^{n} w_{iu}^{(h)}}, \qquad M_{\text{eff}, i}^{(\sigma)} = \operatorname{cap}_3\!\left(\sum_j \bar{w}_{ij} O_j^{(\sigma)}\right).$$

Tri-branch non-commutative $8\times 8$ action (`reason`, L846–L917):

$$Y_{L,i} = \operatorname{cap}_3(M_{\text{eff},i}^{(L)} X_i), \qquad Y_{R,i} = \operatorname{cap}_3(X_i M_{\text{eff},i}^{(R)}), \qquad Y_{C,i} = \operatorname{cap}_3\bigl((I_8 - M_{\text{eff},i}^{(L)}) X_i\bigr).$$

Concatenated $c_i = [X_i;\, Y_{L,i};\, Y_{R,i};\, Y_{C,i};\, X_i^{(0)}] \in \mathbb{R}^{320}$ passes through the bounded rational-quadratic gate $\tilde{g} = \frac{1}{2}[W_g c_i + b_g]_+^2$, $g = \tilde{g}/(1+\tilde{g}) \in [0,1)$, and $X_i^{(\ell+1)} = \operatorname{RMSNorm}_{64}(g \odot (W_v c_i + b_v))$.

Deep-supervised flywheel objective with leave-one-out invariance ($\lambda_\ell \in \{0.15, 0.25, 0.45, 1.0\}$):

$$\mathcal{L}_{\text{HCOM1}} = \sum_{\ell=1}^{4} \lambda_\ell \Bigl(\mathcal{L}_{\text{CE}} + 1.8\,\mathcal{L}_{\text{slot}^+} + 2.4\,\mathcal{L}_{\text{slot}^-} + 0.8\,\mathcal{L}_{\text{soft}} + 1.2\,\mathcal{L}_{\text{mouth}} + 1.5\,\mathcal{L}_{\text{gap}}\Bigr) + 0.5\,\|h - h_{\setminus d}\|_2^2 + 0.12\,\|\ell_{\text{dec}} - \ell_{\text{dec},\setminus d}\|_2^2.$$

### A.4 `HCOM1 v2` Ephemeral `64×64` Bilateral Clamping Relay

*Sources*: [hcom1_operator.rs](hermitcrab_rs/src/hcom1_operator.rs#L349-L576), [clamped_relay.rs](hermitcrab_rs/src/v2/clamped_relay.rs), [hcom1_clamped_v2.py](scripts/hcom1_clamped_v2.py)

Inserted after layer `clamp_after_layer = 1` (`+131 KB` FP16 weights, `0` persistent table floats):

1. **Goal-relative sparse admission**: $g_0 = 1$, $g_{\text{raw},t} = [\langle \hat{q}_0, \hat{k}_t\rangle - 0.10]_+^2$, $g_t = g_{\text{raw},t}/(1 + g_{\text{raw},t})$. Distractors satisfy $g_t = 0 \implies \gamma_t = 1$, exact zero delta.
2. **$O(M)$ prefix-sum table**: $Z_0 \mathrel{+}= (L_1 p_t)(R_1 (g_t X_t))^\top$, $p_{t+1} = (1 - (1-\gamma)g_t)p_t + g_t X_t$.
3. **2-beam Gram-Schmidt spotlight**: $u_1 = \operatorname{unit}(L_1 X_0)$, $\hat{u}_2 = \operatorname{unit}(u_2 - \langle u_1, u_2\rangle u_1)$, $Z_{\text{spot}} = u_1(Z_0^\top u_1)^\top + \hat{u}_2(Z_0^\top \hat{u}_2)^\top$.
4. **Two-stage $\mathbb{S}^{4095}$ clamping**: $Z_1 = [\operatorname{unit}(Z_{\text{spot}}) - \tau_1]_+^2$, $Z_2 = [\operatorname{unit}(L_2 Z_1 R_2^\top) - \tau_2]_+^2$ (live sparsity `76%–93%`).
5. **Tri-path crystallization & immediate drop**: $M_{\text{clamp}} = \operatorname{cap}_3(P_8 Z_2 Q_8^\top)$, $v_{\text{fwd}} = \operatorname{cap}_3(Z_2^\top X_0)$, $v_{\text{bwd}} = \operatorname{cap}_3(Z_2 X_0)$, followed by `drop(z0, z_spot, z1, t_mat, u_raw, z2)` (`clamp_live_floats == 0`). Then apply $M_{\text{clamp}} X_i$, $X_i M_{\text{clamp}}$, fuse $[X_i; Y_{cl}; Y_{cr}; v_{\text{fwd}}; v_{\text{bwd}}]$ through the bounded $\operatorname{ReLU}^2$ gate and `RMSNorm64`.

### A.5 Companion Organs & Four-Party V-Conflict Witness

- **`HCRL1`** ([reasoning_layer.rs](hermitcrab_rs/src/reasoning_layer.rs)): shared role IDs (`ROLE_GOAL`, `ROLE_TEXT_RULE`, `ROLE_VISION_OBJ`, `ROLE_HISTORY_DONE`) and `T=3` non-residual sparse $\operatorname{ReLU}^2$ hops.
- **`HCV1/HCW2`** ([vision_hippo.rs](hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs)): `256×256` UI patch encoder aligned onto $\mathbb{S}^{127}$ with zero-Softmax dot-product grounding and abstention below `min_cos`.
- **`HNLI v1`** ([nli_cross.rs](hermitcrab_rs/src/hippocampus_v2/nli_cross.rs)): read-only FP16 cross-encoder outputting 3-way OvR logits `[neutral, entail, contradict]` with zero-Softmax readout.
- **V-conflict witness** ([memory_engine.rs](hermitcrab_rs/src/memory_engine.rs#L714-L743)): two non-fanout transitions $(in_b, op_b, out_b)$ and $(in_d, op_d, out_d)$ witness a true conflict iff:
  $$in_b = in_d \;\wedge\; out_b \neq out_d \;\wedge\; op_b \neq op_d \;\wedge\; (op_b \cap op_d \neq \emptyset) \;\wedge\; (op_b \setminus op_d \neq \emptyset) \;\wedge\; (op_d \setminus op_b \neq \emptyset).$$

</details>

---

## 版权与许可协议 / License & Copyright (Dual License)

**Copyright © 2026 [hahaliangchen](https://github.com/hahaliangchen). All rights reserved.**

本项目采用 **「GNU AGPL-3.0 + 商业授权」双协议** / This repository is distributed under a **GNU AGPL-3.0 + Commercial Dual License**:

- **开源使用 / Open Source**: 受 [LICENSE](LICENSE)（GNU AGPL-3.0）与 [NOTICE](NOTICE) 约束。任何修改版本只要通过网络（内网或外网）提供服务，均须按 AGPL-3.0 开源对应源码并保留原版权声明。
- **企业闭源与商业授权 / Commercial**: 如需闭源集成、商业再分发或豁免 AGPL-3.0 开源义务，请参阅 [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md) 并联系版权人获取书面商业授权。
