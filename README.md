# HermitCrab（寄居蟹）：面向纯 CPU 的 `64D / 8×8` 非交换算子大脑与多器官记忆架构

**HermitCrab: A Pure-CPU `64D / 8×8` Non-Commutative Operator-Matrix Brain and Multi-Organ Memory Architecture**

> **语言 / Language**: 本文采用中英文双语学术论文体例编写（Sections in English & 中文）。
>
> **正式项目名 / Official Name**: **HermitCrab（寄居蟹）**
>
> **权威规范 / Authoritative Specs**: [AGENTS.md](AGENTS.md) · [架构与数学白皮书 HERMITCRAB_ARCHITECTURE_AND_MATH.md](docs/HERMITCRAB_ARCHITECTURE_AND_MATH.md) · [闭环规格 HERMITCRAB_CLOSED_LOOP_SPEC.md](docs/HERMITCRAB_CLOSED_LOOP_SPEC.md) · [纯文本蒸馏进度 PURE_TEXT_DISTILLATION_PROGRESS.md](docs/PURE_TEXT_DISTILLATION_PROGRESS.md) · [QuickAgent 集成交接 HANDOFF_20261226_QA_HERMITCRAB_QWEN4.md](docs/HANDOFF_20261226_QA_HERMITCRAB_QWEN4.md)

---

## Abstract / 摘要

**English.** **HermitCrab** is a pure-CPU, zero-Python reasoning and incremental memory system implemented in Rust (`hermitcrab_rs/`) with PyTorch-to-Rust bit-exact FP16 export pipelines (`scripts/`). Following a **"One Brain, Multiple Organs" (`一脑多官`)** separation, frozen perceptual organs map heterogeneous inputs—text clauses (`HCE1`), desktop UI frames (`HCV1`/`HCW1`/`HCW2`), and contradiction verification pairs (`HNLI`)—onto a shared unit sphere $\mathbb{S}^{127}$, while an incremental SQLite (WAL) engine handles open-vocabulary facts and workspace symbols without mutating neural weights. At the core sits **`HCOM1`**, a compact single-room **`64D` $\cong$ `8×8`** non-commutative operator-matrix reasoner (`649.2 KB` FP16, `0.583 ms` CPU) built without Softmax, blind additive residuals, or wide Transformer FFNs. This paper-style README dissects the **exact mathematics live in the repository**: (i) `64D` $\cong$ $\mathbb{R}^{8\times 8}$ dual-face primitives and strictly non-amplifying caps with closed-form adjoints (`v2::math64`); (ii) `HCE1 v7` (`6.20 MB`, `1.85 ms` CPU) and its three-way negative contrastive geometry separating polarity repulsion, swap separation, and bounded orthogonal distractor hinges; (iii) `HCOM1`'s $+1$-anchored sparse $\operatorname{ReLU}^2$ routing, tri-branch left/right/complement bilinear actions, rational-quadratic gating, explicit nested operator expression (`nested_q_expr`), and leave-one-out invariance regularization; (iv) the cross-modal evidence contracts (`HCRL1`), visual grounding (`HCV1`), contradiction guard (`HNLI`), and four-party V-conflict witness (`memory_engine.rs`). It also documents the intended **"small permanent `8×8` + ephemeral bilateral clamping matrix (`夹逼矩阵`)"** design—explicitly separating what is *currently live* from what is *not yet wired back into `HCOM1`*—alongside zero-leak blind benchmarks, anti-shortcut audit disclosures, and dual licensing.

**中文。** **寄居蟹（HermitCrab）** 是一套以纯 CPU Rust（`hermitcrab_rs/`）为核心、零 Python 运行时依赖、配备 PyTorch→Rust FP16 位级一致性导出链路（`scripts/`）的记忆与推理引擎。系统采用 **「一脑多官」** 解耦架构：只读冻结的感知器官——文本耳朵（`HCE1`）、视觉器官（`HCV1/HCW1/HCW2`）与 NLI 矛盾核验眼（`HNLI`）——将异构输入统一投影到共享单位球 $\mathbb{S}^{127}$；外部 SQLite（WAL）记忆引擎以动态开放词表增量存储事实与代码符号，与神经权重物理分离；核心大脑 **`HCOM1`** 是一个仅 **`649.2 KB`**、纯 CPU **`0.583 ms`** 的单房 **`64D` $\cong$ `8×8`** 非交换算子推理层（零 Softmax、零盲残差、零巨型 Transformer FFN）。本文以论文体例逐项剖析**现役代码中的真实数学实现**：（1）`64D` $\cong$ $\mathbb{R}^{8\times 8}$ 双面原语与严格非放大截断及其解析伴随梯度（`v2::math64`）；（2）`HCE1 v7`（`6.20 MB`、`1.85 ms` CPU）及其将“极性对跖斥力 / 换位负例 / 有界正交干扰铰链”三路解耦的几何损失；（3）`HCOM1` 的 $+1$ 锚定稀疏 $\operatorname{ReLU}^2$ 路由、左乘/右乘/补空间三路双线性作用、有理二次门控、可读嵌套算子式（`nested_q_expr`）与留一不变性正则；（4）跨模态契约（`HCRL1`）、零 Softmax 视觉定位（`HCV1`）、矛盾守卫（`HNLI`）以及四方 V 型冲突判据（`memory_engine.rs`）。此外，本文明确记录了**「长期 `8×8` 算子 + 临时双向夹逼矩阵替代永久大矩阵」**的顶层设计，并如实区分**已落地代码**与**待补回缺口**，最后给出零泄露盲测成绩、反作弊审计与双许可声明。

---

## 1. Architecture & Design Axioms / 总体架构与核心公理

```mermaid
flowchart LR
    T["Text / Code Symbols<br/>文本 / 代码符号"] --> E["HCE1 v7 Text Ear<br/>256D×3L → 128D<br/>(6.20 MB, 1.85 ms CPU)"]
    I["256×256 UI Frame<br/>桌面截图"] --> V["HCV1/HCW2 Vision Organ<br/>16×16 patches → 128D<br/>(zero-Softmax grounding)"]
    E --> DB["SQLite WAL Memory Engine<br/>memory_engine.rs<br/>Open Vocab + Incremental Sync"]
    DB --> S["Shared Evidence Slots (S^127)<br/>{ROLE_GOAL, TEXT_RULE, VISION_OBJ, HISTORY_DONE}"]
    V --> S
    S --> O["HCOM1 Single-Room Brain<br/>64D ≅ 8×8, L=4, H=4<br/>(649.2 KB, 0.583 ms CPU)"]
    O --> D["5-way Decision / q_gap / q_mouth<br/>Sparse Slot Scores / nested_q_expr"]
    D -->|"q_gap (Hop-2 recall)"| DB
    D -->|"Contradiction check"| N["HNLI v1 Cross-Encoder<br/>[neutral, entail, contradict]"]
    D -->|"ASK_TEACHER"| Q["External Teacher<br/>(Verification & Online Distill)"]
    Q -->|"Verified commit"| DB
```

Three structural invariants govern the reasoning core ([AGENTS.md](AGENTS.md), [docs/HERMITCRAB_CLOSED_LOOP_SPEC.md](docs/HERMITCRAB_CLOSED_LOOP_SPEC.md)):

1. **Zero Softmax dilution in reasoning (推理层零 Softmax 稀释).** Standard Softmax forces positive weights summing to $1$, injecting nonzero mass into irrelevant evidence. Inside `HCOM1`, `HCRL1`, `HCV1`, and `memory_engine.rs`, HermitCrab uses shifted squared-rectifier activations $[z]_+^2$ and either unnormalized or $+1$-anchored denominators so unmatched items map strictly to $0$.
2. **No blind additive residuals across unaligned spaces (严禁跨空间盲残差相加).** Distinct role projections and operator slots are never summed blindly via $x + \operatorname{Attn}(x)$. `HCOM1` combines states through explicit non-commutative matrix actions ($MX$, $XM$, $(I_8 - M)X$) and channel concatenation with an explicit initial-state slot ($[X_i; Y_L; Y_R; Y_C; X_i^{(0)}]$).
3. **Matrix scale discipline: small permanent, ephemeral large (长期留小，临时用大).** Rather than inflating permanent model weights into large dense matrices (e.g., dense `16×16` increases `HCOM1` parameters by $\sim 14\times$ to $\sim 9\text{ MB}$), the design keeps **`64D` $\cong$ `8×8`** as the permanent operator currency and uses a **temporary bilateral clamping matrix (`夹逼矩阵`)** only at inference time to absorb multi-hop interaction, crystallizing back into `8×8` before immediate deallocation.
4. **Zero hardcoded semantic bridges & 0-bit freezing (零硬编码词桥与 0-bit 冻结).** Read-only weights carry deterministic FNV-1a checksums (`verify_frozen_0bit()`), strictly decoupled from per-workspace incremental SQLite memory.

> **Implementation Status & Honesty Note / 现役状态诚实说明.**
> - Within the *frozen surface encoder* `HCE1` (`clause_hippo_256.rs`) and `HNLI` (`nli_cross.rs`), standard Softmax self-attention and residual additions are **retained strictly inside perceptual encoding** to map raw character sequences onto $\mathbb{S}^{127}$ or 3-way OvR logits; *reasoning, routing, grounding, and memory* obey the zero-Softmax regime.
> - **Clamping matrix status**: Restored in [hermitcrab_rs/src/v2/clamped_relay.rs](hermitcrab_rs/src/v2/clamped_relay.rs) and now **live in `HCOM1 v2` (`hcom1_operator.rs` + `scripts/hcom1_clamped_v2.py`, `780.0 KB` FP16, `0.905 ms` CPU, `0-bit PASS`, `clamp_live_floats == 0`)** while keeping full backward compatibility with `HCOM1 v1` (`649.2 KB`).
> - **Training policy**: Formal training remains gated by [AGENTS.md §0](AGENTS.md).

---

## 2. Mathematical Dissection of Live Code / 现役核心数学实现剖析

### 2.1 Unified `64D` $\cong$ $\mathbb{R}^{8\times 8}$ Dual-Face Primitives (`v2::math64`)

*Source*: [hermitcrab_rs/src/v2/math64.rs](hermitcrab_rs/src/v2/math64.rs)

Every V2 vector $v \in \mathbb{R}^{64}$ folds with zero copy into an $8\times 8$ matrix $M = \operatorname{mat}_8(v)$ via $M_{ab} = v_{8a+b}$ (`vec64_to_mat8` / `mat8_to_vec64`, constants $D=64$, $S=8$, $\varepsilon_n = 10^{-4}$). All normalization and bounding operators provide exact analytical adjoints in `f64`:

| Primitive | Forward Map $y = f(v)$ | Exact Analytical Adjoint $\partial \mathcal{L}/\partial v$ | Property |
| --- | --- | --- | --- |
| `smooth_unit64` | $y = v / \rho,\; \rho = \sqrt{\varepsilon_n^2 + \|v\|_2^2}$ | $g_v = \rho^{-1} g_y - \rho^{-3}\langle g_y, v\rangle v$ | $C^\infty$ at $v=0$; approaches $\mathbb{S}^{63}$ for $\|v\| \gg \varepsilon_n$ |
| `radial_cap64` | $y = s v,\; s = (1 + \rho / c)^{-1}$ | $g_v = s g_y - \frac{s^2}{c\rho}\langle g_y, v\rangle v$ | Preserves $0 \mapsto 0$ while bounding sparse $\operatorname{ReLU}^2$ bursts |
| `soft_cap64` | $y = v / \delta,\; \delta = \sqrt{1 + \|v\|_2^2 / r_{\max}^2}$ | $g_v = \delta^{-1} g_y - \frac{\langle g_y, v\rangle}{r_{\max}^2 \delta^3} v$ | **Strictly non-amplifying**: $\|y\|_2 \le \min(\|v\|_2, r_{\max})$ |
| `bridge64_to_gl8` | $M = I_8 + \alpha \operatorname{mat}_8(r)$ | linear in $r$ | Identity-anchored perturbation in $GL(8)$ |
| `mat8_lie_op` | $M = (1 - 0.65g)I_8 + 1.25g\,\operatorname{mat}_8(e)$ | linear in $e$ | Gated Lie-like interpolation away from identity |

`math64.rs` also provides exact Gaussian-elimination inversion with partial pivoting (`mat8_inv`) for bidirectional $GL(8)$ loop audits ($M^{-1}Mx = x$), plus FNV-1a checksumming for `0-bit` freeze verification.

---

### 2.2 `HCE1 v7`: Compact Text Ear & Three-Way Negative Geometry

*Sources*: [hermitcrab_rs/src/hippocampus_v2/clause_hippo_256.rs](hermitcrab_rs/src/hippocampus_v2/clause_hippo_256.rs), [scripts/train_hippo1_v7_orth_a100.py](scripts/train_hippo1_v7_orth_a100.py)

`HCE1` is a compact character-level dual-encoder (`d_model=256, L=3, H=4, d_h=64, ffn_dim=1024, max_rel_dist=16, max_seq_len=96, out_dim=128`, FP16 `6.20 MB`, magic `HCE1`). ASCII letters are lowercased for identifier stability (`camelCase` / `snake_case`). Each layer applies pre-RMSNorm, relative-position-biased multi-head attention, and a **$\frac{1}{2}\operatorname{ReLU}^2$ FFN**, followed by final RMSNorm, **sum pooling + $\ell_2$ unit normalization** *(implementation note: `clause_hippo_256.rs:L498` comment says "energy-weighted pooling", while L499–L511 perform unweighted sum pooling before unit normalization)*, and decoupled projections $W_K, W_Q \in \mathbb{R}^{128\times 256}$ onto $\mathbb{S}^{127}$.

**Geometric root-cause fix (`v6` $\to$ `v7`).** In `v6`, benign same-domain distractors $d$ were concatenated into global InfoNCE negative keys alongside true contradictions. That pushed distractors to $\cos \approx -0.41$, invading the *antipodal hemisphere* reserved for logical negation and causing short zero-lexical colloquial recall to drop from `60.0%` to `37.5%`.

**Decoupled three-way negative loss (`compute_loss_v7`, L111–L204).** With learnable inverse temperature $s = \operatorname{clip}(e^\alpha, 2, 30)$, positive pair $(q, k^+)$, alternate paraphrase $k_{\text{alt}}^+$, contradiction $k^{\neg}$, swap/direction negative $k^{\text{sw}}$, and distractor $d$ (*strictly excluded* from InfoNCE `all_keys`):

$$\mathcal{L}_{\text{HCE1-v7}} = \mathcal{L}_{\text{NCE}}(q, k^+, k_{\text{alt}}^+, k^{\neg}, k^{\text{sw}}) + 1.5\,\mathcal{L}_{\text{pos}} + 2.8\,\mathcal{L}_{\text{pol}} + 1.8\,\mathcal{L}_{\text{swap}} + \mathcal{L}_{\text{distr}},$$

- **Positive alignment**: $\mathcal{L}_{\text{pos}} = [0.85 - \langle q, k^+\rangle]_+^2 + 0.4[0.85 - \langle q_{\text{alt}}, k^+\rangle]_+^2 + 0.4[0.85 - \langle k_{\text{alt}}^+, k^+\rangle]_+^2$.
- **Antipodal polarity repulsion** ($m_p = 0.72$): $\mathcal{L}_{\text{pol}} = 1.2[\langle q, k^{\neg}\rangle + m_p]_+^2 + 1.8[\langle k^+, k^{\neg}\rangle + m_p]_+^2 + 1.0[\langle k_{\text{alt}}^+, k^{\neg}\rangle + m_p]_+^2$.
- **Swap / direction / unseen-symbol separation**: $\mathcal{L}_{\text{swap}} = 1.4[\langle q, k^{\text{sw}}\rangle - 0.05]_+^2 + 1.6[\langle k^+, k^{\text{sw}}\rangle - 0.12]_+^2$.
- **Bounded orthogonal distractor hinge** (zero gradient strictly inside $[-0.15, 0.05]$):
  $$\mathcal{L}_{\text{distr}} = 0.9\,[\langle q, d\rangle - 0.05]_+^2 + 0.4\,[\langle k^+, d\rangle - 0.12]_+^2 + 0.25\,[-0.15 - \langle q, d\rangle]_+^2.$$
  The lower hinge $[-0.15 - \langle q, d\rangle]_+^2$ explicitly guards the antipodal negation hemisphere against benign same-domain distractors.

---

### 2.3 `HCOM1`: Single-Room `64D / 8×8` Non-Commutative Operator Brain

*Sources*: [hermitcrab_rs/src/hcom1_operator.rs](hermitcrab_rs/src/hcom1_operator.rs), [scripts/train_hcom1_8x8_a100.py](scripts/train_hcom1_8x8_a100.py), [scripts/train_hcom1_text_flywheel_a100.py](scripts/train_hcom1_text_flywheel_a100.py)

`HCOM1` (`649.2 KB` FP16, magic `HCM1`, `in_dim=128`, `meta_dim=4`, $D=64 \cong 8\times 8$, $L=4$, $H=4$, $d_h=16$) processes a goal slot ($i=0$) and $n$ evidence slots ($i=1\dots n$) in a **single shared `8×8` parameter workspace**. Each slot enters through a dedicated role projection $W_{\text{role}(i)} [v_i; m_i] + b_{\text{role}(i)}$ and $\operatorname{RMSNorm}$ into $X_i^{(0)} \in \mathbb{R}^{8\times 8}$.

**Step 1 — Softmax-free $+1$-anchored sparse $\operatorname{ReLU}^2$ routing** (`sparse_route_8x8`, L372–L440). For each layer and side $\sigma \in \{L, R\}$, compute $q_i = W_Q^{(\sigma)} X_i$, $k_j = W_K^{(\sigma)} X_j$, and operator matrices $O_j^{(\sigma)} = \operatorname{cap}_3(W_M^{(\sigma)} X_j)$. With $\tau_{\text{qk}} = 0.20$:

$$w_{ij}^{(h)} = \left[\frac{\langle q_i^{(h)}, k_j^{(h)}\rangle}{\sqrt{d_h}} - \tau_{\text{qk}}\right]_+^2, \qquad \bar{w}_{ij} = \frac{1}{H}\sum_{h=1}^H \frac{w_{ij}^{(h)}}{1 + \sum_{u=0}^{n} w_{iu}^{(h)}}.$$

The $+1$ denominator anchor breaks the Softmax simplex constraint: $\sum_j \bar{w}_{ij} < 1$, allowing unmatched queries to emit strictly **zero mass**. The composed effective operator is $M_{\text{eff}, i}^{(\sigma)} = \operatorname{cap}_3\!\left(\sum_j \bar{w}_{ij} O_j^{(\sigma)}\right)$.

**Step 2 — Tri-branch non-commutative $8\times 8$ bilinear action** (`reason`, L466–L498):

$$Y_{L,i} = \operatorname{cap}_3\bigl(M_{\text{eff}, i}^{(L)} X_i\bigr), \qquad Y_{R,i} = \operatorname{cap}_3\bigl(X_i M_{\text{eff}, i}^{(R)}\bigr), \qquad Y_{C,i} = \operatorname{cap}_3\bigl((I_8 - M_{\text{eff}, i}^{(L)}) X_i\bigr).$$

Here $Y_L$ models forward rule composition, $Y_R$ models order-sensitive inverse/history cancellation ($MX \ne XM$), and $Y_C$ acts as a complement/residual-gap branch *(note: because $M_{\text{eff}, i}^{(L)}$ is only Frobenius-capped rather than constrained to an idempotent projector, $I_8 - M_{\text{eff}, i}^{(L)}$ is a learned shift complement, not a strict orthogonal projector complement)*. The five matrices concatenate into $c_i = [X_i;\, Y_{L,i};\, Y_{R,i};\, Y_{C,i};\, X_i^{(0)}] \in \mathbb{R}^{320}$ and pass through a **bounded rational-quadratic gate**:

$$z_g = W_g c_i + b_g, \qquad \tilde{g} = \frac{1}{2}[z_g]_+^2, \qquad g = \frac{\tilde{g}}{1 + \tilde{g}} \in [0, 1), \qquad X_i^{(\ell+1)} = \operatorname{RMSNorm}_{64}\!\bigl(g \odot (W_v c_i + b_v)\bigr).$$

**Step 3 — Multi-head readout & nested operator expression.** From $h_{\text{goal}} = X_0^{(L)}$:
- **5-way decision logits**: $\texttt{ACT\_DIRECT} \mid \texttt{ACT\_PREREQ} \mid \texttt{BLOCK\_CONFLICT} \mid \texttt{ANSWER\_TEXT} \mid \texttt{ASK\_TEACHER}$.
- **Gap & conclusion queries**: unit-norm $q_{\text{gap}}, q_{\text{mouth}} \in \mathbb{S}^{127}$ (`q_gap` triggers secondary Hop-2 prerequisite recall in `memory_engine.rs`).
- **Sparse slot scores**: $a_j = [\langle \hat{q}_s, \hat{k}_j\rangle - 0.10]_+^2$.
- **Visual/target pointer**: $q_{\text{vis}} = \operatorname{norm}\!\bigl(\sum_{j \in \mathcal{V}} [\langle \hat{q}_p, \hat{k}_{p,j}\rangle - 0.10]_+^2 v_j + 0.10\, q_{\text{gap}}\bigr)$.
- **Explicit nested expression (`nested_q_expr`, L583–L606)**: walking layers $\ell=1\dots L$, the strongest routed slots with $\bar{w}_{0j}^{(\sigma)} > 0.08$ reconstruct a human-readable trace: `M_L[规则B]((M_L[前提A](q_goal) ⊖ M_R[历史]))`. With only $r=8$ reusable base operators nested across $4$ layers, the single `8×8` room spans $8^4 = 4{,}096$ distinct composed paths without splitting into separate domain rooms.

**Step 4 — Deep-supervised flywheel objective with LOO invariance** (`train_hcom1_text_flywheel_a100.py`, L557–L602). Using layer weights $\lambda_\ell \in \{0.15, 0.25, 0.45, 1.0\}$ and teacher soft scores $s_j^{\text{soft}}$:

$$\mathcal{L}_{\text{HCOM1}} = \sum_{\ell=1}^{4} \lambda_\ell \Bigl(\mathcal{L}_{\text{CE}} + 1.8\,\mathcal{L}_{\text{slot}^+} + 2.4\,\mathcal{L}_{\text{slot}^-} + 0.8\,\mathcal{L}_{\text{soft}} + 1.2\,\mathcal{L}_{\text{mouth}} + 1.5\,\mathcal{L}_{\text{gap}}\Bigr) + 0.5\,\|h - h_{\setminus d}\|_2^2 + 0.12\,\|\ell_{\text{dec}} - \ell_{\text{dec},\setminus d}\|_2^2,$$

enforcing positive slot margin $\ge 0.75$, irrelevant slot silencing $\le 0.03$, soft-rank MSE, $[0.86 - \cos(\cdot)]_+^2$ hinges on $q_{\text{mouth}}$ / $q_{\text{gap}}$, and **leave-one-out invariance** ($\Delta \approx 0$ when dropping a random irrelevant slot $d$).

---

### 2.4 Designed Replacement for Large Matrices: Ephemeral Bilateral Clamping (`夹逼矩阵`)

*Design principle* (see [docs/HERMITCRAB_ARCHITECTURE_AND_MATH.md](docs/HERMITCRAB_ARCHITECTURE_AND_MATH.md), [docs/HERMITCRAB_CLOSED_LOOP_SPEC.md](docs/HERMITCRAB_CLOSED_LOOP_SPEC.md)):

Instead of allocating permanent `16×16` or `64×64` parameter matrices (which inflate `HCOM1` weights by $\sim 14\times$ to $\sim 9\text{ MB}$ and increase overfitting risk on finite distillation sets), HermitCrab's intended full design pairs the **permanent `8×8` operator currency** with an **ephemeral bilateral clamping table** (`64×64` = `4,096` temporary floats):

1. **Expand on demand**: On ambiguous or multi-hop queries, expand active relations into a temporary `Z_0 → Z_1 → Z_2` table gated by sparse $\operatorname{ReLU}^2$ and pure relative order (`before` / `between-fwd` / `between-bwd` / `after`), reading forward via $Z_2^\top q$ and backward via $Z_2 q$ (non-transposeable direction).
2. **Crystallize back to `8×8`**: Project the resolved table down to one compact `8×8` operator ($P_8 Z_2 Q_8^\top$, `64` floats).
3. **Drop immediately**: Free all temporary floats (`0` persistent memory overhead).

**Live in `HCOM1 v2` (`hermitcrab_rs/src/hcom1_operator.rs` + `hermitcrab_rs/src/v2/clamped_relay.rs` + `scripts/hcom1_clamped_v2.py`)**: `HCOM1 v2` (`780.0 KB` FP16, `0.905 ms` CPU, `0-bit PASS`, `max_abs_err = 7.75e-7`) executes this exact mid-core ephemeral `64×64` bilateral clamping (`Z_0 → Z_spot → Z_1 → Z_2`, live sparsity `Z_2 = 76%–93%`), crystallizes `M_clamp = soft_cap(P_8 Z_2 Q_8^T)` plus non-transposeable `Z_2^T q / Z_2 q` readouts, and drops all `4,096` temporary floats (`clamp_live_floats == 0`).

---

### 2.5 Companion Organs, Shared Contracts & Online Memory Engine

- **Shared Cross-Modal Contracts (`HCRL1`)** — [hermitcrab_rs/src/reasoning_layer.rs](hermitcrab_rs/src/reasoning_layer.rs): defines `ROLE_GOAL`, `ROLE_TEXT_RULE`, `ROLE_VISION_OBJ`, `ROLE_HISTORY_DONE`, and `T=3` non-residual sparse $\operatorname{ReLU}^2$ iterative thought hops ($\tau = 0.25$, $+1$-anchored denominator) for heterogeneous slot reasoning.
- **Visual Grounding Organ (`HCV1 / HCW1 / HCW2`)** — [hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs](hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs): maps `256×256` RGB UI frames (`16×16` patches) onto $\mathbb{S}^{127}$ patch keys aligned with `HCE1`, plus 6-way action head and sub-patch `(dx, dy, bw, bh)` refinement. Grounding uses **zero-Softmax dot product** $\langle q_{\text{intent}}, k_{r,c}\rangle$ with honest abstention below `min_cos`.
- **Contradiction Guard (`HNLI v1`)** — [hermitcrab_rs/src/hippocampus_v2/nli_cross.rs](hermitcrab_rs/src/hippocampus_v2/nli_cross.rs): read-only FP16 cross-encoder (`[p; SEP; h]`) outputting 3-way OvR logits `[neutral, entail, contradict]` with zero Softmax in the readout head.
- **Incremental Memory & V-Conflict Witness** — [hermitcrab_rs/src/memory_engine.rs](hermitcrab_rs/src/memory_engine.rs): SQLite WAL engine with content-hash deduplication, tombstone invalidation, `sync_file_symbols`, `compact_stale`, and open-vocab CN-EN/code tokenization. Block-diagonal `8×8` online transform updates split contradictions using `detect_four_party_v_conflict` (L714–L743): two non-fanout transitions $(in_b, op_b, out_b)$ and $(in_d, op_d, out_d)$ witness a V-conflict iff:
  $$in_b = in_d \;\wedge\; out_b \neq out_d \;\wedge\; op_b \neq op_d \;\wedge\; (op_b \cap op_d \neq \emptyset) \;\wedge\; (op_b \setminus op_d \neq \emptyset) \;\wedge\; (op_d \setminus op_b \neq \emptyset).$$

---

## 3. Empirical Results (Pure-CPU Rust Verified) / 实测基准（纯 CPU Rust 验收）

All checkpoints pass PyTorch↔Rust FP16 parity (`0-bit PASS`, max error $\le 6.3\times 10^{-7}$). Full ledger: [docs/PURE_TEXT_DISTILLATION_PROGRESS.md](docs/PURE_TEXT_DISTILLATION_PROGRESS.md).

### 3.1 `HCE1` Clause Encoder Evolution (`v4` → `v7`, pure CPU Rust)

| Metric | `HCE1 v4` (`6.01 MB`) | `HCE1 v5` (`6.14 MB`) | `HCE1 v6` (`6.18 MB`) | **`HCE1 v7` (`6.20 MB`, Champion)** |
| --- | :---: | :---: | :---: | :---: |
| `UNSEEN_SYM200` (fabricated code symbols) | `100% / 100% / 100%` | `100% / 100% / 100%` | `100% / 100% / 100%` | **`100% / 100% / 100%`** (`drop_pol -0.757`) |
| QuickAgent 50+20 real blueprint (`Top-1 / Top-3`) | `96.0% / 100%` | `94.0% / 100%` | `96.0% / 100%` | **`94.0% / 100.0%`** (`P50 5.43 ms` w/ R5b) |
| `UNSEEN_3DOM_BLIND` `pos > same-domain distractor` | `74.7%` | `78.7%` | `95.3%` (`d = -0.411` warped) | **`max>d 97.3% / min>d 82.0%`** (`d = -0.15`) |
| Hard 100 (40 zero-lexical / 30 polarity / 30 swap) | `52.5%` / `-0.319` / `22/30` | `60.0%` / `-0.405` / `23/30` | `37.5%` / `-0.265` / `22/30` | **`60.0% (MRR 0.659)`** / **`-0.396 (22/30)`** / `21/30` |

### 3.2 `HCOM1-Text` (`649.2 KB`, Single-Room `64D / 8×8`) Flywheel Progression

Three strictly isolated blind suites: `UNSEEN_3DOM_BLIND` (300 episodes across 3 never-seen domains: medical contraindications, security/permissions, finance), `NEWPROJ_CODE_RAG` (200 episodes with disjoint `TEST_SYLLABLES` vs `TRAIN_SYLLABLES`), and `REAL_SESSIONS_BLIND` (426 held-out conversations split strictly 85%/15% at session granularity).

| Round | Ear | Key Change | `UNSEEN_3DOM (300)` | `NEWPROJ_CODE (200)` | `REAL_BLIND (426)` | Rust Latency / Max Err |
| --- | --- | --- | :---: | :---: | :---: | :---: |
| **R1** | `v4` | 13 domains (`1,500` Qwen4 `<think>`) | `dec 47.7%` / `F1 51.4%` | `dec 96.5%` / `F1 97.0%` | `dec 82.9%` / `F1 76.5%` | `0.652 ms` / `4.17e-7` |
| **R3** | `v5` | 28 domains (`5,590`) + `v5` ear | `dec 57.0%` / `F1 62.5%` / `trap 97.9%` | `dec 98.0%` / `F1 97.8%` | `dec 82.4%` / `F1 75.1%` | `0.600 ms` / `4.77e-7` |
| **R4** | `v6` | Flywheel 2 (`6,220`) + label fix | `dec 63.0%` / `F1 71.5%` / `trap 97.3%` | `dec 99.0%` / `F1 98.6%` | `dec 79.1%` / `F1 75.1%` | `0.638 ms` / `2.98e-7` |
| **R5** | `v6` | `+636` 3-way minimal triplets + reg. | `dec 64.3%` / `F1 74.9%` | `dec 99.0%` / `F1 99.4%` | `dec 83.1%` / `F1 76.8%` | `0.613 ms` / `4.77e-7` |
| **R5c (Zero-Leak, v1)** | `v7` | Internal 10% val selection (`triplet_id`-grouped) + rare-class balance (`649.2 KB`) | `dec 57.7%` / `F1 73.5%` / `trap 97.4%` | `dec 97.5%` / `F1 98.6%` / `trap 99.2%` | `dec 82.6%` / `F1 76.4%` / `trap 89.6%` | `0.583 ms` / `4.77e-7` |
| **R5c-Clamped (v2)** | **`v7`** | **Same zero-leak split + mid-core ephemeral `64×64` bilateral clamp → `8×8` crystallize → `drop` (`780.0 KB`)** | `dec 55.7%` / `F1 73.2%` / **`trap 98.2%`** | **`dec 99.0%` / `F1 99.4%` (`ep45 99.7%`) / `trap 99.6%` (`ep45 99.8%`)** | `dec 82.4%` (`ep45 82.6%`) / `F1 76.3%` / **`trap 89.9%`** | **`0.905 ms` / `7.75e-7`** |

> *Deployed footprint (`HCE1 v7` + `HCOM1 R5c`)*: **`6.85 MB`**, **`~2.43 ms`** pure-CPU forward pass, end-to-end recall **`P50 = 5.43–5.57 ms`**, distillation cost **¥0** (intranet `qwen4-35b-a3b`).

---

## 4. Limitations, Mathematical Tensions & Anti-Shortcut Audit / 已知边界、数学张力与审计

1. **Paraphrase overlap caveat on legacy distillation sets.** Exact sentence overlap between frozen blind sets and training corpora is `0`, and `TRAIN_SYLLABLES` / `TEST_SYLLABLES` are strictly disjoint. However, anti-shortcut audit records (`BP.code.hermitcrab.antishortcut_audit`, alongside [scripts/audit_antishortcut_v3.py](scripts/audit_antishortcut_v3.py)) caution that the legacy `hippo1_distill_v3` corpus exhibits **topical paraphrase similarity** (bigram Jaccard $\approx 0.4\text{–}0.5$) with parts of `blueprint_fuzzy_50` and `hard_eval_100`. Interpret those scores alongside the strictly zero-overlap `UNSEEN_3DOM_BLIND` and `NEWPROJ_CODE_RAG` suites.
2. **Checkpoint-selection leakage fix (`R5` $\to$ `R5c`).** Switching selection from blind suites to an internal 10% validation split (grouped by `triplet_id`) reduced `UNSEEN_3DOM` accuracy honestly from `64.3%` to `57.7%` while keeping `F1 73.5%` and `trapRej 97.4%`. **`R5c` is the canonical zero-leak baseline.**
3. **Ephemeral clamping relay now live in `HCOM1 v2`.** `HCOM1 v2` (`780.0 KB`) wires the mid-core `64×64` bilateral clamping relay (`Z_0 → Z_spot → Z_1 → Z_2 → P_8 Z_2 Q_8^T`, immediate `drop`), lifting disjoint-symbol `NEWPROJ_CODE_RAG` to `dec 99.0% / F1 99.4%` (`ep45 99.7%`) / `trapRej 99.6%` (`ep45 99.8%`) and `trapRej` across all three blind suites; the `v1` (`649.2 KB`) path remains supported for compatibility.
4. **`RMSNorm` silence amplification & shift-complement approximation.** Applying standard `rms_norm64` directly after `gv = g * val` (`hcom1_operator.rs:L497`) can re-amplify near-zero residual noise on silent slots; a floor-anchored norm ($\sqrt{\text{mean}(gv^2) + c^2}$) would preserve silence more faithfully. Likewise, `I_8 - M_eff_L` is a soft-capped learned shift complement, not a strict orthogonal projector complement.
5. **Local residual inside `OnlineTransformGeometry`.** `memory_engine.rs:L876` currently retains `y_u[i] + 0.35 * msg[i]` inside the low-level clause accumulator.

---

## 5. Repository Structure & Verification / 仓库结构与复验命令

| Path | Role / 职责 |
| --- | --- |
| [hermitcrab_rs/src/lib.rs](hermitcrab_rs/src/lib.rs) | Crate root exposing the 5 core modules ("One Brain, Multiple Organs") |
| [hermitcrab_rs/src/hcom1_operator.rs](hermitcrab_rs/src/hcom1_operator.rs) | `HCOM1` `64D / 8×8` operator-matrix reasoner (`HCM1` FP16 loader + `nested_q_expr` trace) |
| [hermitcrab_rs/src/hippocampus_v2/](hermitcrab_rs/src/hippocampus_v2/mod.rs) | Frozen organs: `HCE1` (`clause_hippo_256.rs`), `HCV1/HCW2` (`vision_hippo.rs`), `HNLI` (`nli_cross.rs`) |
| [hermitcrab_rs/src/reasoning_layer.rs](hermitcrab_rs/src/reasoning_layer.rs) | Shared cross-modal evidence slot & decision contracts (`HCRL1`) |
| [hermitcrab_rs/src/memory_engine.rs](hermitcrab_rs/src/memory_engine.rs) | SQLite WAL incremental memory, open-vocab tokenizer, V-conflict witness, `sync_file_symbols` |
| [hermitcrab_rs/src/v2/math64.rs](hermitcrab_rs/src/v2/math64.rs) | Unified `64D` $\cong$ `8×8` (`GL(8)`) algebraic primitives & analytical adjoints |
| [hermitcrab_rs/src/bin/hermitcrab_memory_engine.rs](hermitcrab_rs/src/bin/hermitcrab_memory_engine.rs) | Standalone CLI / service entrypoint (`--verify-hce1`, `--verify-hcom1`, `--eval-bench`) |
| `scripts/` | Distillation & training (`train_hippo1_v7_orth_a100.py`, `train_hcom1_text_flywheel_a100.py`, `train_hcom1_8x8_a100.py`, audits) |
| `docs/` | Architecture whitepaper, closed-loop spec, distillation progress & integration handoffs |

### Pure-CPU Rust Verification (Windows PowerShell)

```powershell
$exe = "hermitcrab_rs\target\release\hermitcrab_memory_engine.exe"

# 1. Verify HCE1 v7 bit-level parity (6.20 MB, P50 1.85 ms)
& $exe --verify-hce1 checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1 `
       --parity-json checkpoints/hippo1_clause_256d_v7/ref_parity.json

# 2. Verify HCOM1-Text R5c zero-leak brain parity (649.2 KB, 0.583 ms)
& $exe --verify-hcom1 checkpoints/hcom1_text_r5c/hcom1_text_r5c.hcom1 `
       --parity-json checkpoints/hcom1_text_r5c/ref_parity.json

# 3. Evaluate 100-item hard recall benchmark (zero-lexical / polarity / swap)
& $exe --eval-hard-bench data/hippo1_hard_bench/hard_eval_100.json `
       --hippo256 checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1
```

To rebuild from source: `cargo build --release --manifest-path hermitcrab_rs/Cargo.toml`.

### Key Reading Order / 推荐阅读顺序

1. [AGENTS.md](AGENTS.md) — Architectural iron laws and current training freeze policy.
2. [docs/HERMITCRAB_ARCHITECTURE_AND_MATH.md](docs/HERMITCRAB_ARCHITECTURE_AND_MATH.md) — Full architectural & mathematical whitepaper (including design evolution).
3. [docs/HERMITCRAB_CLOSED_LOOP_SPEC.md](docs/HERMITCRAB_CLOSED_LOOP_SPEC.md) — Living closed-loop specification and audit ledger.
4. [docs/PURE_TEXT_DISTILLATION_PROGRESS.md](docs/PURE_TEXT_DISTILLATION_PROGRESS.md) — Full `HCE1 v4→v7` and `HCOM1 R1→R5c` benchmarks and reproduction commands.
5. [docs/HANDOFF_20261226_QA_HERMITCRAB_QWEN4.md](docs/HANDOFF_20261226_QA_HERMITCRAB_QWEN4.md) — In-process QuickAgent mounting & online teacher closed-loop handoff.

---

## License & Copyright / 版权与许可协议（Dual License）

**Copyright © 2026 [hahaliangchen](https://github.com/hahaliangchen). All rights reserved.**

This repository is distributed under a **GNU AGPL-3.0 + Commercial Dual License** / 本项目采用 **「GNU AGPL-3.0 + 商业授权」双协议**：

- **Open Source / 开源使用**: Governed by [LICENSE](LICENSE) (GNU AGPL-3.0) and [NOTICE](NOTICE). Any modified version deployed or provided over a network (external or internal) must disclose corresponding source code under AGPL-3.0 and preserve the original copyright notices.
- **Commercial / 企业闭源与商业授权**: For closed-source integration, commercial redistribution, or exemption from AGPL-3.0 copyleft obligations, please review [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md) and contact the copyright holder for a written commercial license.
