# HermitCrab（寄居蟹）：面向纯 CPU 记忆与推理的非交换矩阵代数与稀疏算子架构

**HermitCrab: Non-Commutative Matrix Algebra, Cayley–Gram Projector Logic, and Sparse Operator-Matrix Reasoning for Pure-CPU Memory and Inference**

> **语言 / Language**: 本文采用中英文双语学术论文体例编写（Sections in English & 中文）。
>
> **正式项目名 / Official Name**: **HermitCrab（寄居蟹）**
>
> **权威规范 / Authoritative Specs**: [AGENTS.md](AGENTS.md) · [闭环规格 HERMITCRAB_CLOSED_LOOP_SPEC.md](docs/HERMITCRAB_CLOSED_LOOP_SPEC.md) · [纯文本蒸馏进度 PURE_TEXT_DISTILLATION_PROGRESS.md](docs/PURE_TEXT_DISTILLATION_PROGRESS.md) · [QuickAgent 集成交接 HANDOFF_20261226_QA_HERMITCRAB_QWEN4.md](docs/HANDOFF_20261226_QA_HERMITCRAB_QWEN4.md)

---

## Abstract / 摘要

**English.** **HermitCrab** is a pure-CPU reasoning and incremental memory architecture implemented in Rust (`hermitcrab_rs/`) with PyTorch-to-Rust bit-level FP16 export pipelines (`scripts/`). Rather than compressing all world knowledge and inference into deep, Softmax-normalized, additive-residual Transformers over a fixed offline vocabulary, HermitCrab separates *perceptual encoding* from *algebraic reasoning* and represents operational states directly as dual-face objects $X \in \mathbb{R}^{64} \cong \mathbb{R}^{8\times 8}$ (and primitive atomic rooms in $\mathbb{R}^3$ / $\mathbb{R}^{3\times 6}$). This paper-style README dissects the **actual mathematics implemented in the codebase**: (i) closed-form $3\times 6$ Moore–Penrose pseudoinversion and Rodrigues $SO(3)$ alignment; (ii) differentiable Cayley–Gram soft projectors $\Pi(B) = I_8 - (I_8 + BB^\top)^{-1}$ with exact matrix-calculus adjoints, $O(1)$ negation, Newton–Schulz crystallization, De Morgan union, and zero-shot contraposition; (iii) non-commutative $8\times 8$ composition algebras, von Neumann regular inverses, and associative hierarchical chain folding; (iv) the compact `HCE1 v7` clause encoder (`6.20 MB`, `1.85 ms` CPU) trained with a three-way negative geometry that separates polarity repulsion, swap separation, and bounded orthogonal distractor hinges; and (v) the single-room `HCOM1` operator-matrix reasoner (`649.2 KB`, `0.583 ms` CPU) featuring Softmax-free $+1$-anchored $\operatorname{ReLU}^2$ routing, left/right/complement bilinear actions, rational quadratic gating, and leave-one-out invariance regularization. We also report frozen blind-benchmark results alongside explicit limitations, anti-shortcut audit findings, and the current architectural freeze policy in [AGENTS.md](AGENTS.md).

**中文。** **寄居蟹（HermitCrab）** 是一套以纯 CPU Rust（`hermitcrab_rs/`）为核心、并配备 PyTorch→Rust FP16 位级一致性导出链路（`scripts/`）的记忆与推理架构。与将全部知识与推理耦合进固定词表、多层 Softmax 注意力与盲残差叠加的传统 Transformer 不同，寄居蟹将**表层感知编码**与**代数推理**显式解耦，并以双面等价对象 $X \in \mathbb{R}^{64} \cong \mathbb{R}^{8\times 8}$（以及底层原子空间 $\mathbb{R}^3$ / $\mathbb{R}^{3\times 6}$）作为统一计算货币。本文以论文方式逐项剖析仓库中**已落地的数学实现**：（1）闭式 $3\times 6$ Moore–Penrose 右伪逆与 Rodrigues $SO(3)$ 刚体旋转对齐；（2）可微 Cayley–Gram 软投影算子 $\Pi(B) = I_8 - (I_8 + BB^\top)^{-1}$ 及其精确伴随梯度、$O(1)$ 补元否定、三次 Newton–Schulz 结晶化、德摩根并集与零样本逆否律；（3）非交换 $8\times 8$ 算子合成代数、冯·诺依曼广义逆分类与结合律多跳折叠；（4）体积 `6.20 MB`、单次纯 CPU `1.85 ms` 的 `HCE1 v7` 分句编码器，重点分析其将“极性对跖斥力 / 换位负例 / 有界正交干扰铰链”三路解耦的几何损失；（5）体积 `649.2 KB`、单次纯 CPU `0.583 ms` 的单房 `HCOM1` 算子大脑，包含零 Softmax 的 $+1$ 锚定 $\operatorname{ReLU}^2$ 路由、左乘/右乘/补空间三路双线性作用、有理二次门控以及留一无关项不变性正则。最后给出冻结盲测结果、反作弊审计披露、已知数学边界与双许可声明。

---

## 1. Introduction & Design Axioms / 引言与核心公理

```mermaid
flowchart LR
    T["Raw Text / Code Symbols<br/>原始文本 / 代码符号"] --> E["HCE1 v7 Clause Ear<br/>256D×3L → 128D<br/>(6.20 MB, 1.85 ms CPU)"]
    E --> DB["SQLite WAL Memory Engine<br/>memory_engine.rs<br/>Open Vocab + Incremental Sync"]
    DB --> S["Candidate Evidence Slots<br/>{v_j ∈ S^127, meta_j ∈ R^4, role_j}"]
    S --> O["HCOM1 Single-Room Reasoner<br/>64D ≅ 8×8, L=4, H=4<br/>(649.2 KB, 0.583 ms CPU)"]
    O --> D["Decision (5-way) / q_gap / q_mouth<br/>Sparse Slot Scores / Operator Tree"]
    D -->|"q_gap (Hop-2 recall)"| DB
    D -->|"ASK_TEACHER"| Q["External Teacher<br/>(Verification & Online Distill)"]
    Q -->|"Verified commit"| DB

    subgraph V2["HermitCrab V2 Pure Algebraic Core (src/v2/ + src/math3d.rs)"]
        M3["3D / 3×6<br/>SO(3) & M^+"]
        M8["64D ≅ 8×8<br/>InnerAlgebra8 & GL(8)"]
        PJ["Cayley–Gram Projectors<br/>Π(B) = I_8 - (I_8+BB^T)^{-1}"]
        HF["Hierarchical Folding<br/>H2 → H1 → L1..L4"]
    end
```

Three structural hypotheses govern the repository (codified as hard invariants in [AGENTS.md](AGENTS.md) and [HERMITCRAB_CLOSED_LOOP_SPEC.md](docs/HERMITCRAB_CLOSED_LOOP_SPEC.md)):

1. **Non-dilution via sparse silencing (严禁平均值稀释).** Standard Softmax distributes nonzero probability mass across irrelevant tokens/slots. Inside the reasoning modules (`HCOM1`, `ProjectorLogicRoom`, `OnlineTransformGeometry`), HermitCrab enforces shifted squared-rectifier activations $[z]_+^2$ and unnormalized or $+1$-anchored denominators so irrelevant items map strictly to $0$ without diluting a single decisive contradiction or prerequisite signal.
2. **No blind cross-space residual addition (严禁跨空间盲残差相加).** Local 3D rooms and $8\times 8$ operator slots carry distinct coordinate bases. Adding vectors across unaligned frames ($x + \operatorname{Attn}(x)$) mixes incompatible coordinates. Instead, HermitCrab uses explicit rigid alignment ($SO(3)$), matrix actions ($M X$, $X M$, $(I_8 - M)X$), or channel concatenation with an explicit reference slot ($[X_i; Y_L; Y_R; Y_C; X_i^{(0)}]$).
3. **Zero hardcoded semantic bridges & bit-exact freezing (零硬编码词桥与 0-bit 冻结).** Hand-authored synonym tables, bilingual code dictionaries, and heuristic keyword triggers are prohibited. Persisted neural organs carry deterministic FNV-1a checksums (`verify_frozen_0bit()`) and are strictly decoupled from per-workspace incremental SQLite memory.

> **Architectural Honesty Note / 架构诚实声明.** Inside the *frozen sensory ear* `HCE1` (`clause_hippo_256.rs`), standard Softmax self-attention and residual additions are **explicitly retained** solely to map variable-length character sequences into unit vectors $v \in \mathbb{S}^{127}$; all *algebraic reasoning, routing, logic, and memory* layers (`HCOM1`, `v2/*`, `memory_engine.rs`) obey the zero-Softmax, non-residual regime. Likewise, the repository is currently under an explicit **formal-training freeze** governed by [AGENTS.md §0](AGENTS.md) (isolated, reproducible research experiments and static verification are permitted; formal training requires explicit phase sign-off).

---

## 2. Mathematical Dissection of Implemented Modules / 核心数学实现剖析

### 2.1 Primitive 3D Geometry, Pseudoinversion, and $SO(3)$ Alignment

*Source*: [hermitcrab_rs/src/math3d.rs](hermitcrab_rs/src/math3d.rs)

At the lowest atomic level, a local relational room projects $6$-dimensional contextual features into $3$-dimensional unit coordinates via $M \in \mathbb{R}^{3\times 6}$. Exact inversion and cross-room frame alignment use three closed-form primitives (in `f64`):

1. **Non-amplifying radial segment gate** (`nonlinear_gate`, L56–L62):
   $$\gamma(s) = \frac{s}{\sqrt{s^2 + \varepsilon_g}}, \qquad s = \|x\|_2, \quad \gamma(0) = 0, \quad 0 \le \gamma(s) < 1.$$
2. **Regularized Moore–Penrose right pseudoinverse** (`pinv3x6`, L140–L160):
   $$M^+ = M^\top \bigl(MM^\top + 10^{-10} I_3\bigr)^{-1} \in \mathbb{R}^{6\times 3},$$
   computed analytically via the exact cofactor inverse `inv3x3` (L117–L137, singular guard $|\det| < 10^{-12}$).
3. **Rodrigues $SO(3)$ geodesic alignment** (`align_so3_single`, `rodrigues_so3`, L163–L197):
   For unit vectors $u, v \in \mathbb{S}^2$, define $d = \operatorname{clip}(\langle u, v\rangle, -1, 1)$. Setting $k = \widehat{u \times v}$ and $\theta = \arccos(d)$ (with the antipodal branch $d < -1 + 10^{-8}$ choosing an orthogonal reference axis $e \in \{e_1, e_2\}$ and $\theta = \pi$), the rotation matrix is:
   $$R(k, \theta) = \cos\theta\, I_3 + (1 - \cos\theta)\, k k^\top + \sin\theta\, [k]_\times \in SO(3),$$
   guaranteeing $R^\top R = I_3$, $\det(R) = +1$, and $Ru = v$ without iterative optimization.

---

### 2.2 Unified $64\text{D} \cong \mathbb{R}^{8\times 8}$ Dual-Face Primitives & Non-Amplifying Caps

*Source*: [hermitcrab_rs/src/v2/math64.rs](hermitcrab_rs/src/v2/math64.rs)

Every V2 vector $v \in \mathbb{R}^{64}$ folds with zero copy into an $8\times 8$ matrix $M = \operatorname{mat}_8(v)$ via $M_{ab} = v_{8a+b}$ (`vec64_to_mat8` / `mat8_to_vec64`, constants $D=64$, $S=8$, $\varepsilon_n = 10^{-4}$). All normalization and bounding operators have exact analytical backward passes:

| Primitive | Forward Map $y = f(v)$ | Exact Analytical Adjoint $\partial \mathcal{L} / \partial v$ | Key Property |
| --- | --- | --- | --- |
| `smooth_unit64` | $y = v / \rho,\; \rho = \sqrt{\varepsilon_n^2 + \|v\|_2^2}$ | $g_v = \rho^{-1} g_y - \rho^{-3}\langle g_y, v\rangle v$ | $C^\infty$ at $v=0$; approaches $\mathbb{S}^{63}$ for $\|v\| \gg \varepsilon_n$ |
| `radial_cap64` | $y = s v,\; s = (1 + \rho / c)^{-1}$ | $g_v = s g_y - \frac{s^2}{c\rho}\langle g_y, v\rangle v$ | Strictly preserves $0 \mapsto 0$ while bounding sparse $\operatorname{ReLU}^2$ bursts |
| `soft_cap64` | $y = v / \delta,\; \delta = \sqrt{1 + \|v\|_2^2 / r_{\max}^2}$ | $g_v = \delta^{-1} g_y - \frac{\langle g_y, v\rangle}{r_{\max}^2 \delta^3} v$ | **Strictly non-amplifying**: $\|y\|_2 \le \min(\|v\|_2, r_{\max})$ everywhere |
| `bridge64_to_gl8` | $M = I_8 + \alpha \operatorname{mat}_8(r)$ | linear in $r$ | Identity-anchored perturbation in $GL(8)$ (invertible for small $\alpha\|r\|_2$) |

The non-amplifying invariant of `soft_cap64` is immediate: since $\delta = \sqrt{1 + \|v\|_2^2/r_{\max}^2} \ge 1$ and $\delta \ge \|v\|_2/r_{\max}$, we have $\|y\|_2 = \|v\|_2 / \delta \le \|v\|_2$ (zero free energy injected into noise) and $\|y\|_2 < r_{\max}$ (prevents blow-up under iterated matrix multiplication).

---

### 2.3 Differentiable Cayley–Gram Projector Logic (`ProjectorLogicRoom`)

*Source*: [hermitcrab_rs/src/v2/projector_logic.rs](hermitcrab_rs/src/v2/projector_logic.rs)

Instead of encoding propositions as points in Euclidean space, each concept $P$ inside an independent $8\times 8$ domain room is parameterized by an unconstrained matrix $B_P \in \mathbb{R}^{8\times 8}$ and mapped to a symmetric soft orthogonal projector via the **Cayley–Gram parameterization** (`build_projector`, L35–L41):

$$\Pi(B) = I_8 - K, \qquad K = \bigl(I_8 + B B^\top\bigr)^{-1} \succ 0.$$

**Spectral guarantee.** Because $BB^\top \succeq 0$, $I_8 + BB^\top$ is strictly symmetric positive definite (always invertible). If $\lambda_i \ge 0$ are eigenvalues of $BB^\top$, then $\Pi(B)$ is symmetric with eigenvalues $\mu_i = \frac{\lambda_i}{1+\lambda_i} \in [0, 1)$, so rank grows smoothly with evidence and never blows up.

**Exact matrix-calculus adjoint (`projector_bwd`, L45–L49).** Using $d\Pi = -dK = K (dB\,B^\top + B\,dB^\top) K$ and cyclic invariance of trace with $K^\top = K$:

$$\langle G_\Pi, d\Pi\rangle = \operatorname{tr}\!\bigl(G_\Pi^\top K\, dB\, B^\top K\bigr) + \operatorname{tr}\!\bigl(G_\Pi^\top K B\, dB^\top K\bigr) = \bigl\langle 2\, K\,\operatorname{sym}(G_\Pi)\,K\, B,\; dB \bigr\rangle,$$

where $\operatorname{sym}(G_\Pi) = \frac{1}{2}(G_\Pi + G_\Pi^\top)$. This matches `mat8_scale(&mat8_mul(&mid, b), 2.0)` line for line.

**Boolean algebra & zero-shot contraposition.** Over crystallized projectors obtained by 3 iterations of the cubic Newton–Schulz map $X_{t+1} = 3X_t^2 - 2X_t^3$ (`crystallize_proj`, L59–L67, which sharpens $\mu \in (0.5, 1) \to 1$ and $(0, 0.5) \to 0$ with fixed points at $0, 1$):

- **Negation ($O(1)$, `negate_proj`)**: $\Pi_{\neg P} = I_8 - \Pi_P$.
- **Conjunction (`intersect_proj`)**: von Neumann alternating projection initialized at $X_0 = \Pi_P \Pi_Q \Pi_P$ with 12 iterations $X_{t+1} = \Pi_P \Pi_Q X_t \Pi_P$.
- **Disjunction (`union_proj`)**: exact De Morgan duality $\Pi_{P \vee Q} = I_8 - \bigl((I_8 - \Pi_P) \wedge (I_8 - \Pi_Q)\bigr)$.
- **Undiluted implication violation (`implies_violation`)**: $V(P \Rightarrow Q) = \|\Pi_Q \Pi_P - \Pi_P\|_F^2$ (measured in *subspace dimensions*, strictly $\approx 0$ iff $P \subseteq Q$, and $\ge 1$ for even a single counterexample dimension).
- **Undiluted compatibility volume (`compatible_volume`)**: $C(P, Q) = \|\Pi_Q \Pi_P\|_F^2$ (strictly $0$ iff $P \wedge Q = \emptyset$).

**Theorem (Zero-Shot Contraposition).** *For symmetric idempotent projectors $\Pi_P, \Pi_Q$:*
$$\Pi_Q \Pi_P = \Pi_P \iff (I_8 - \Pi_Q)\Pi_P = 0 \stackrel{(\cdot)^\top}{\iff} \Pi_P(I_8 - \Pi_Q) = 0 \iff (I_8 - \Pi_P)(I_8 - \Pi_Q) = I_8 - \Pi_Q.$$
*Hence enforcing only forward 1-hop implications $P \Rightarrow Q$ during training yields arbitrary-hop contrapositives $\neg Q \Rightarrow \neg P$ as an algebraic identity.*

**Training objective (`ProjectorLogicRoom::loss_and_grad`, L307–L374).** Given forward edges $\mathcal{E}$ and unrelated branch pairs $\mathcal{D}$:
$$\mathcal{L}_{\text{proj}} = \frac{1}{2}\sum_{(p,q)\in\mathcal{E}} \|\Pi_q \Pi_p - \Pi_p\|_F^2 + \frac{w_{\text{idem}}}{2}\sum_i \|\Pi_i^2 - \Pi_i\|_F^2 + \sum_i \bigl([1 - \operatorname{tr}(\Pi_i)]_+^2 + [\operatorname{tr}(\Pi_i) - 6.5]_+^2\bigr) + \frac{0.85}{2}\sum_{(a,b)\in\mathcal{D}} [\langle \Pi_a, \Pi_b\rangle_F]_+^2.$$
Here the soft trace bounds $1.0 \le \operatorname{tr}(\Pi_i) \le 6.5$ prevent trivial zero collapse or full-space rank-8 saturation while leaving intermediate concept ranks free to reflect extensional breadth.

---

### 2.4 Non-Commutative Operator Algebra & Hierarchical Chain Folding

*Sources*: [hermitcrab_rs/src/v2/inner_algebra.rs](hermitcrab_rs/src/v2/inner_algebra.rs), [hermitcrab_rs/src/v2/hierarchical_folding.rs](hermitcrab_rs/src/v2/hierarchical_folding.rs)

Unlike symmetric projectors, directed relations ($A \text{ acts on } B \ne B \text{ acts on } A$) require **non-commutative multiplication**. `InnerAlgebra8` assigns each relation $r$ a matrix $M_r \in \mathbb{R}^{8\times 8}$ and trains composition rules $(a, b \mapsto c)$ with soft-capped products $\widetilde{P}_{ab} = \operatorname{cap}_r(M_a M_b)$ (`composition_rule_loss_and_grad`, L127–L200):

$$\mathcal{L}_{\text{comp}}(a,b,c) = \frac{1}{2}\|\widetilde{P}_{ab} - M_c\|_F^2 + \frac{0.25}{2}\sum_{idx \in \{a,b,c\}} [1.2 - \|M_{idx}\|_F]_+^2 + 0.0002\sum_{idx} \|M_{idx}\|_F^2 + \frac{w_{\perp}}{2}\sum_{k \ne c} \bigl[|\cos_F(M_c, M_k)| - m_{\perp}\bigr]_+^2.$$

The one-sided Frobenius floor $\|M\|_F \ge 1.2$ eliminates trivial zero-matrix solutions ($0 \cdot 0 = 0$) without penalizing higher-rank idempotents ($\|P\|_F = \sqrt{\operatorname{rank}(P)}$). At query time, `solve_algebraic_reverse` (L388–L435) classifies relational inverses algebraically without hardcoded tables:

1. **Exact self-return retraction** (`SelfReturnRetraction`): $\max\bigl(\cos_F(\widetilde{OM}, M_{\text{self}}),\; \cos_F(\widetilde{MO}, M_{\text{self}})\bigr) > 0.78$.
2. **Von Neumann regular inverse** (`VonNeumannRegular`, explicitly excluding idempotents where $\cos_F(\widetilde{M^2}, M) > 0.80$): $\min\bigl(\cos_F(\widetilde{MOM}, M),\; \cos_F(\widetilde{OMO}, O)\bigr) > 0.75$.

In `HierarchicalFoldingEngine`, associativity $(M_4 M_3)(M_2 M_1) = M_4 M_3 M_2 M_1$ compresses verified 4-hop causal chains into 2-hop macro operators $H_1$ and 1-step super-concepts $H_2$. Each candidate macro must pass a **bidirectional $GL(8)$ loop audit** (`verify_gl8_bidirectional_loop`, L159–L165) using exact Gaussian elimination inverse `mat8_inv`: $\cos(x,\; M^{-1} M x) > 0.9999$. Background identity drift is stripped by centering: $\Delta M_4 = M_4 M_3 M_2 M_1 - I_8$. At inference time, `infer_4hop_with_early_stop` tries $H_2$ (1 step) $\to$ $H_1$ (2 steps) $\to$ primitive $L_{1..4}$ (4 steps), gracefully falling back on partial mismatches.

---

### 2.5 `HCE1 v7`: Compact Clause Ear & Three-Way Negative Geometry

*Sources*: [hermitcrab_rs/src/hippocampus_v2/clause_hippo_256.rs](hermitcrab_rs/src/hippocampus_v2/clause_hippo_256.rs), [scripts/train_hippo1_v7_orth_a100.py](scripts/train_hippo1_v7_orth_a100.py)

`HCE1` is a compact character-level dual-encoder (`vocab -> d_model=256, L=3, H=4, d_h=64, ffn_dim=1024, max_rel_dist=16, max_seq_len=96, out_dim=128`, exported in FP16 as `6.20 MB` with magic `HCE1`). Lowercasing ASCII stabilizes code identifiers (`camelCase` / `snake_case`). Each layer uses pre-RMSNorm, relative-position-biased multi-head attention, and a **$\frac{1}{2}\operatorname{ReLU}^2$ FFN** (`0.5 * x^2` for `x > 0`), followed by final RMSNorm, **sum pooling + $\ell_2$ normalization** (note: `clause_hippo_256.rs:L498` comment mentions "energy-weighted pooling", whereas the actual implemented code on L499–L511 performs unweighted sum pooling followed by $\ell_2$ unit projection), and separate linear heads $W_K, W_Q \in \mathbb{R}^{128\times 256}$ onto the unit sphere $\mathbb{S}^{127}$.

**Geometric diagnosis (`v6` $\to$ `v7`).** In `v6`, benign same-domain irrelevant distractors $d$ were concatenated into global InfoNCE negative keys alongside true contradictions. This drove their cosine similarity with queries down to $-0.41$ — occupying the *antipodal hemisphere* reserved for logical negation — which warped $\mathbb{S}^{127}$ and collapsed short zero-lexical colloquial recall from `60.0%` down to `37.5%`.

**`v7` decoupled three-way negative loss (`compute_loss_v7`, L111–L204).** With learnable inverse temperature $s = \operatorname{clip}(e^\alpha, 2, 30)$, positive pair $(q, k^+)$, alternate paraphrase $k_{\text{alt}}^+$, true polarity contradiction $k^{\neg}$, swap/direction negative $k^{\text{sw}}$, and same-domain distractor $d$ (*strictly excluded* from InfoNCE `all_keys`):

$$\mathcal{L}_{\text{HCE1-v7}} = \mathcal{L}_{\text{NCE}}(q, k^+, k_{\text{alt}}^+, k^{\neg}, k^{\text{sw}}) + 1.5\,\mathcal{L}_{\text{pos}} + 2.8\,\mathcal{L}_{\text{pol}} + 1.8\,\mathcal{L}_{\text{swap}} + \mathcal{L}_{\text{distr}},$$

where:
- **Positive alignment**: $\mathcal{L}_{\text{pos}} = [0.85 - \langle q, k^+\rangle]_+^2 + 0.4[0.85 - \langle q_{\text{alt}}, k^+\rangle]_+^2 + 0.4[0.85 - \langle k_{\text{alt}}^+, k^+\rangle]_+^2$.
- **Antipodal polarity repulsion** ($m_p = 0.72$): $\mathcal{L}_{\text{pol}} = 1.2[\langle q, k^{\neg}\rangle + m_p]_+^2 + 1.8[\langle k^+, k^{\neg}\rangle + m_p]_+^2 + 1.0[\langle k_{\text{alt}}^+, k^{\neg}\rangle + m_p]_+^2$ (drives true contradictions toward $\cos \le -0.72$).
- **Swap / direction / unseen-symbol margin**: $\mathcal{L}_{\text{swap}} = 1.4[\langle q, k^{\text{sw}}\rangle - 0.05]_+^2 + 1.6[\langle k^+, k^{\text{sw}}\rangle - 0.12]_+^2$.
- **Bounded orthogonal distractor hinge** (zero gradient strictly inside $[-0.15, 0.05]$):
  $$\mathcal{L}_{\text{distr}} = 0.9\,[\langle q, d\rangle - 0.05]_+^2 + 0.4\,[\langle k^+, d\rangle - 0.12]_+^2 + 0.25\,[-0.15 - \langle q, d\rangle]_+^2.$$
  The lower guard $[-0.15 - \langle q, d\rangle]_+^2$ explicitly protects the antipodal negation hemisphere from being polluted by benign distractors.

---

### 2.6 `HCOM1`: Single-Room `64D / 8×8` Operator-Matrix Reasoner

*Sources*: [hermitcrab_rs/src/hcom1_operator.rs](hermitcrab_rs/src/hcom1_operator.rs), [scripts/train_hcom1_text_flywheel_a100.py](scripts/train_hcom1_text_flywheel_a100.py)

`HCOM1` (`649.2 KB` FP16, magic `HCM1`, `in_dim=128`, `meta_dim=4`, $D=64 \cong 8\times 8$, $L=4$ layers, $H=4$ heads, $d_h=16$) reasons over a goal slot ($i=0$) and $n$ evidence slots ($i=1\dots n$) encoded by `HCE1`. Each slot is role-projected via $W_{\text{role}(i)} [v_i; m_i] + b_{\text{role}(i)}$ and $\operatorname{RMSNorm}$-ed into $X_i^{(0)} \in \mathbb{R}^{8\times 8}$.

**Step 1: Softmax-free $+1$-anchored sparse $\operatorname{ReLU}^2$ operator routing** (`sparse_route_8x8`, L372–L440). For each layer and side $\sigma \in \{L, R\}$, compute $q_i = W_Q^{(\sigma)} X_i$, $k_j = W_K^{(\sigma)} X_j$, and operator matrices $O_j^{(\sigma)} = \operatorname{cap}_3(W_M^{(\sigma)} X_j)$. For head $h \in \{1,\dots,4\}$ with offset $\tau_{\text{qk}} = 0.20$:

$$w_{ij}^{(h)} = \left[\frac{\langle q_i^{(h)}, k_j^{(h)}\rangle}{\sqrt{d_h}} - \tau_{\text{qk}}\right]_+^2, \qquad \bar{w}_{ij} = \frac{1}{H}\sum_{h=1}^H \frac{w_{ij}^{(h)}}{1 + \sum_{u=0}^{n} w_{iu}^{(h)}}.$$

Unlike Softmax, the $+1$ denominator anchor guarantees $\sum_j \bar{w}_{ij} < 1$ and allows unmatched queries to route strictly zero mass ($\bar{w}_{ij} = 0$). The effective composed operator is $M_{\text{eff}, i}^{(\sigma)} = \operatorname{cap}_3\!\left(\sum_j \bar{w}_{ij} O_j^{(\sigma)}\right)$.

**Step 2: Tri-branch non-commutative $8\times 8$ bilinear action** (`reason`, L466–L498). Every slot undergoes three distinct algebraic operations:

$$Y_{L,i} = \operatorname{cap}_3\bigl(M_{\text{eff}, i}^{(L)} X_i\bigr), \qquad Y_{R,i} = \operatorname{cap}_3\bigl(X_i M_{\text{eff}, i}^{(R)}\bigr), \qquad Y_{C,i} = \operatorname{cap}_3\bigl((I_8 - M_{\text{eff}, i}^{(L)}) X_i\bigr),$$

corresponding respectively to forward rule composition ($Y_L$), inverse/history cancellation sensitive to order ($Y_R$), and subspace complement / unexplained gap ($Y_C$). Rather than blind additive residual $X_i + \Delta$, the five matrices are concatenated into $c_i = [X_i;\, Y_{L,i};\, Y_{R,i};\, Y_{C,i};\, X_i^{(0)}] \in \mathbb{R}^{320}$ and passed through a **bounded rational-quadratic gate**:

$$z_g = W_g c_i + b_g, \qquad \tilde{g} = \frac{1}{2}[z_g]_+^2, \qquad g = \frac{\tilde{g}}{1 + \tilde{g}} \in [0, 1), \qquad X_i^{(\ell+1)} = \operatorname{RMSNorm}_{64}\!\bigl(g \odot (W_v c_i + b_v)\bigr).$$

**Step 3: Multi-head readout & explicit operator expression tree.** From $h_{\text{goal}} = X_0^{(L)}$:
- **5-way decision logits**: $\texttt{ACT\_DIRECT} \mid \texttt{ACT\_PREREQ} \mid \texttt{BLOCK\_CONFLICT} \mid \texttt{ANSWER\_TEXT} \mid \texttt{ASK\_TEACHER}$.
- **Gap & conclusion vectors**: unit-norm $q_{\text{gap}}, q_{\text{mouth}} \in \mathbb{S}^{127}$ (`q_gap` triggers secondary Hop-2 prerequisite recall in `memory_engine.rs`).
- **Sparse slot scores**: $a_j = [\langle \hat{q}_s, \hat{k}_j\rangle - 0.10]_+^2$ ($\tau_{\text{ptr}} = 0.10$).
- **Visual/target pointer**: $q_{\text{vis}} = \operatorname{norm}\!\bigl(\sum_{j \in \mathcal{V}} [\langle \hat{q}_p, \hat{k}_{p,j}\rangle - 0.10]_+^2 v_j + 0.10\, q_{\text{gap}}\bigr)$.
- **Explicit nested $q$-expression**: walking layers $\ell=1\dots L$, the strongest active routed indices with $\bar{w}_{0j}^{(\sigma)} > 0.08$ reconstruct a symbolic trace of the form `M_L[lbl](... ⊖ M_R[lbl])`.

**Step 4: Deep-supervised flywheel objective with leave-one-out invariance** (`train_hcom1_text_flywheel_a100.py`, L557–L602). Using layer weights $\lambda_\ell \in \{0.15, 0.25, 0.45, 1.0\}$ and per-slot teacher soft targets $s_j^{\text{soft}}$:

$$\mathcal{L}_{\text{HCOM1}} = \sum_{\ell=1}^{4} \lambda_\ell \Bigl(\mathcal{L}_{\text{CE}} + 1.8\,\mathcal{L}_{\text{slot}^+} + 2.4\,\mathcal{L}_{\text{slot}^-} + 0.8\,\mathcal{L}_{\text{soft}} + 1.2\,\mathcal{L}_{\text{mouth}} + 1.5\,\mathcal{L}_{\text{gap}}\Bigr) + 0.5\,\|h - h_{\setminus d}\|_2^2 + 0.12\,\|\ell_{\text{dec}} - \ell_{\text{dec},\setminus d}\|_2^2,$$

where:
- $\mathcal{L}_{\text{slot}^+}$ pushes positive slots toward $\ge 0.75$ via $\operatorname{ReLU}^2$;
- $\mathcal{L}_{\text{slot}^-}$ silences irrelevant slots below $0.03$ via $\operatorname{ReLU}^2$;
- $\mathcal{L}_{\text{soft}} = \operatorname{MSE}(a_j, s_j^{\text{soft}})$ distills teacher soft-ranking;
- $\mathcal{L}_{\text{mouth}}$ and $\mathcal{L}_{\text{gap}}$ apply $[0.86 - \cos(\cdot)]_+^2$ margin hinges;
- the final **leave-one-out (LOO) invariance term** drops one random irrelevant slot $d$ ($\text{sel}_d = 0$) and enforces $\Delta \approx 0$ on both $h_{\text{goal}}$ and decision logits.

---

### 2.7 Online Memory Engine & Four-Party V-Conflict Witness

*Source*: [hermitcrab_rs/src/memory_engine.rs](hermitcrab_rs/src/memory_engine.rs)

The persistent SQLite (WAL) engine decouples the read-only neural chassis from dynamic workspace knowledge (supporting content-hash deduplication, tombstone invalidation, and incremental `sync_file_symbols` + `compact_stale`). Its online 64D transform geometry (`OnlineTransformGeometry`, L747–L905) uses block-diagonal $8\times 8$ operator actions (`apply_mat8_to_vec64`) and local $\operatorname{ReLU}^2$ QK message passing ($a_{ij} = [\langle \hat{q}_i, \hat{k}_j\rangle - \tau_{\text{qk}}]_+^2$). Conflict splitting uses an explicit structural predicate, `detect_four_party_v_conflict` (L714–L743): two non-fanout transitions $(in_b, op_b, out_b)$ and $(in_d, op_d, out_d)$ witness a V-conflict iff:

$$in_b = in_d \;\wedge\; out_b \neq out_d \;\wedge\; op_b \neq op_d \;\wedge\; (op_b \cap op_d \neq \emptyset) \;\wedge\; (op_b \setminus op_d \neq \emptyset) \;\wedge\; (op_d \setminus op_b \neq \emptyset).$$

This cleanly separates legitimate fan-out facts from true same-input, same-context, opposite-switch contradictions (`允许` vs `禁止`, etc.).

---

## 3. Empirical Results (Pure-CPU Rust Verified) / 实测基准（纯 CPU Rust 验收）

All checkpoints below pass PyTorch↔Rust FP16 parity (`0-bit PASS`, max error $\le 6.3\times 10^{-7}$). Source of record: [docs/PURE_TEXT_DISTILLATION_PROGRESS.md](docs/PURE_TEXT_DISTILLATION_PROGRESS.md).

### 3.1 `HCE1` Clause Encoder Evolution (`v4` → `v7`, pure CPU Rust)

| Metric | `HCE1 v4` (`6.01 MB`) | `HCE1 v5` (`6.14 MB`) | `HCE1 v6` (`6.18 MB`) | **`HCE1 v7` (`6.20 MB`, Champion)** |
| --- | :---: | :---: | :---: | :---: |
| `UNSEEN_SYM200` (fabricated code symbols) | `100% / 100% / 100%` | `100% / 100% / 100%` | `100% / 100% / 100%` | **`100% / 100% / 100%`** (`drop_pol -0.757`) |
| QuickAgent 50+20 real blueprint (`Top-1 / Top-3`) | `96.0% / 100%` | `94.0% / 100%` | `96.0% / 100%` | **`94.0% / 100.0%`** (`P50 5.43 ms` w/ R5b) |
| `UNSEEN_3DOM_BLIND` `pos > same-domain distractor` | `74.7%` | `78.7%` | `95.3%` (`d = -0.411` warped) | **`max>d 97.3% / min>d 82.0%`** (`d = -0.15`) |
| Hard 100 (40 zero-lexical / 30 polarity / 30 swap) | `52.5%` / `-0.319` / `22/30` | `60.0%` / `-0.405` / `23/30` | `37.5%` / `-0.265` / `22/30` | **`60.0% (MRR 0.659)`** / **`-0.396 (22/30)`** / `21/30` |

### 3.2 `HCOM1-Text` (`649.2 KB`, Single-Room `64D / 8×8`) Across Flywheel Rounds

Three strictly isolated blind suites: `UNSEEN_3DOM_BLIND` (300 episodes across 3 never-seen domains: medical contraindications, security/permissions, finance), `NEWPROJ_CODE_RAG` (200 episodes with disjoint `TEST_SYLLABLES` vs `TRAIN_SYLLABLES`), and `REAL_SESSIONS_BLIND` (426 held-out conversations split strictly 85%/15% at session granularity).

| Round | Ear | Key Change | `UNSEEN_3DOM (300)` | `NEWPROJ_CODE (200)` | `REAL_BLIND (426)` | Rust Latency / Max Err |
| --- | --- | --- | :---: | :---: | :---: | :---: |
| **R1** | `v4` | 13 domains (`1,500` Qwen4 `<think>`) | `dec 47.7%` / `F1 51.4%` | `dec 96.5%` / `F1 97.0%` | `dec 82.9%` / `F1 76.5%` | `0.652 ms` / `4.17e-7` |
| **R3** | `v5` | 28 domains (`5,590`) + `v5` ear | `dec 57.0%` / `F1 62.5%` / `trap 97.9%` | `dec 98.0%` / `F1 97.8%` | `dec 82.4%` / `F1 75.1%` | `0.600 ms` / `4.77e-7` |
| **R4** | `v6` | Flywheel 2 (`6,220`) + label fix | `dec 63.0%` / `F1 71.5%` / `trap 97.3%` | `dec 99.0%` / `F1 98.6%` | `dec 79.1%` / `F1 75.1%` | `0.638 ms` / `2.98e-7` |
| **R5** | `v6` | `+636` 3-way minimal triplets + reg. | `dec 64.3%` / `F1 74.9%` | `dec 99.0%` / `F1 99.4%` | `dec 83.1%` / `F1 76.8%` | `0.613 ms` / `4.77e-7` |
| **R5c (Zero-Leak)** | **`v7`** | **Internal 10% val selection (`triplet_id`-grouped) + rare-class balance** | **`dec 57.7%` / `F1 73.5%` / `trap 97.4%`** | **`dec 97.5%` / `F1 98.6%` / `trap 99.2%`** | **`dec 82.6%` / `F1 76.4%` / `trap 89.6%`** | **`0.583 ms` / `4.77e-7`** |

> *Total deployed footprint (`HCE1 v7` + `HCOM1 R5c`)*: **`6.85 MB`**, **`~2.43 ms`** pure-CPU forward pass, end-to-end recall **`P50 = 5.43–5.57 ms`**, distillation cost **¥0** (intranet `qwen4-35b-a3b`).

### 3.3 HermitCrab V2 Algebraic Core (Profile A Summary)

On the standalone pure-CPU algebraic foundation (documented in [HERMITCRAB_V2_ROADMAP_AND_ALGEBRAIC_FOUNDATION.md](docs/HERMITCRAB_V2_ROADMAP_AND_ALGEBRAIC_FOUNDATION.md) and [HERMITCRAB_V2_FORMAL_RUN_A_REPORT.md](docs/HERMITCRAB_V2_FORMAL_RUN_A_REPORT.md)):
- `V2-ACC-1..11`: **11/11 PASS** in `1.23 s` pure CPU.
- Non-commutative word-order swap (100% bag-of-words identical): **91.7%** (vs BoW ceiling 50%).
- 3-hop zero-shot contrapositive violation: **0.0035**; De Morgan law cosine: **1.00000**; bidirectional `GL(8)` loop: **cos = 1.0000**.

---

## 4. Limitations & Anti-Shortcut Audit / 已知边界与反作弊审计

Scientific rigor requires stating plainly what the current system does **not** solve and where evaluation overlap exists:

1. **Paraphrase overlap caveat on legacy distillation sets.** Exact sentence overlap between frozen blind sets and training corpora is `0`, and `TRAIN_SYLLABLES` / `TEST_SYLLABLES` are strictly disjoint. However, repository anti-shortcut audit records (`BP.code.hermitcrab.antishortcut_audit`, alongside `scripts/audit_antishortcut_v3.py`) explicitly caution that the legacy `hippo1_distill_v3` corpus exhibits **topical paraphrase similarity** (bigram Jaccard $\approx 0.4\text{–}0.5$) with parts of `blueprint_fuzzy_50` and `hard_eval_100`. Those numbers should be interpreted alongside the strictly zero-overlap `UNSEEN_3DOM_BLIND` and `NEWPROJ_CODE_RAG` suites.
2. **Checkpoint-selection leakage fix (`R5` $\to$ `R5c`).** Prior to `R5c`, model selection peaked on the blind suites (`R5: UNSEEN_3DOM 64.3%`). Switching to strictly internal 10% validation splits (grouped by `triplet_id` so counterfactual triplets never leak across splits) reduced `UNSEEN_3DOM` accuracy honestly from `64.3%` to `57.7%` while preserving `F1 73.5%` and `trapRej 97.4%`. **`R5c` is therefore the canonical zero-leak baseline.**
3. **Single `8×8` room pigeonhole bound.** An $8\times 8$ projector room cleanly separates at most $\sim 6\text{–}8$ orthogonal basis concepts. Scaling requires dynamic multi-room splitting and $SO(3)/SO(8)$ bridging rather than inflating one monolithic matrix.
4. **First-order variable binding & non-monotonic defaults.** Propositional projector algebra ($\Pi_Q\Pi_P = \Pi_P$) models strict universal inclusion, not full first-order binding ($\forall x, \exists y: R(x,y)$) or defeasible commonsense overrides ("birds fly, except penguins").
5. **Local residual note in `OnlineTransformGeometry`.** While `HCOM1` eliminates additive residual connections, the low-level clause accumulator inside `memory_engine.rs:L876` currently retains `y_u[i] + 0.35 * msg[i]`, which is tracked separately from the V2 closed-loop specification.

---

## 5. Repository Structure & Verification Commands / 仓库结构与复验命令

| Path | Role / 职责 |
| --- | --- |
| `hermitcrab_rs/src/hcom1_operator.rs` | Pure-CPU Rust `HCOM1` `64D / 8×8` operator-matrix reasoner (`HCM1` binary loader + trace readout) |
| `hermitcrab_rs/src/hippocampus_v2/` | `HCE1` (`clause_hippo_256.rs`) and specialized hippocampus encoders |
| `hermitcrab_rs/src/memory_engine.rs` | SQLite WAL incremental memory engine, open-vocab tokenizer, V-conflict witness, `sync_file_symbols` |
| `hermitcrab_rs/src/math3d.rs` | Closed-form $3\times 6$ Moore–Penrose pseudoinverse & Rodrigues $SO(3)$ alignment |
| `hermitcrab_rs/src/v2/` | Unified `64D ≅ 8×8` algebra, Cayley–Gram projectors, `InnerAlgebra8`, hierarchical folding |
| `hermitcrab_rs/src/bin/` | Standalone binaries (`hermitcrab_memory_engine`, `v2_chat`, exam harnesses) |
| `scripts/` | Distillation pipelines, `train_hippo1_v7_orth_a100.py`, `train_hcom1_text_flywheel_a100.py`, anti-shortcut audits |
| `docs/` | Living specs, progress reports, and QuickAgent integration handoffs |
| `checkpoints/` | Local FP16 `.hce1` / `.hcom1` / `.hcv2` weights and parity JSONs |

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

1. [AGENTS.md](AGENTS.md) — Architectural iron laws and current training freeze rules.
2. [docs/HERMITCRAB_CLOSED_LOOP_SPEC.md](docs/HERMITCRAB_CLOSED_LOOP_SPEC.md) — Single source of truth for the closed-loop specification and audit ledger.
3. [docs/PURE_TEXT_DISTILLATION_PROGRESS.md](docs/PURE_TEXT_DISTILLATION_PROGRESS.md) — Full `HCE1 v4→v7` and `HCOM1 R1→R5c` benchmark tables and reproduction commands.
4. [docs/HERMITCRAB_V2_ROADMAP_AND_ALGEBRAIC_FOUNDATION.md](docs/HERMITCRAB_V2_ROADMAP_AND_ALGEBRAIC_FOUNDATION.md) — Matrix algebra $\leftrightarrow$ reasoning properties and roadmap.
5. [MATH_PRINCIPLES_HANDBOOK.md](MATH_PRINCIPLES_HANDBOOK.md) — Hand-calculable worked numerical examples of the 3D/subspace primitives.
6. [docs/HANDOFF_20261226_QA_HERMITCRAB_QWEN4.md](docs/HANDOFF_20261226_QA_HERMITCRAB_QWEN4.md) — In-process QuickAgent mounting & online teacher closed-loop handoff.

---

## License & Copyright / 版权与许可协议（Dual License）

**Copyright © 2026 [hahaliangchen](https://github.com/hahaliangchen). All rights reserved.**

This repository is distributed under a **GNU AGPL-3.0 + Commercial Dual License** / 本项目采用 **「GNU AGPL-3.0 + 商业授权」双协议**：

- **Open Source / 开源使用**: Governed by [LICENSE](LICENSE) (GNU AGPL-3.0) and [NOTICE](NOTICE). Any modified version deployed or provided over a network (external or internal) must disclose corresponding source code under AGPL-3.0 and preserve the original copyright notices.
- **Commercial / 企业闭源与商业授权**: For closed-source integration, commercial redistribution, or exemption from AGPL-3.0 copyleft obligations, please review [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md) and contact the copyright holder for a written commercial license.
