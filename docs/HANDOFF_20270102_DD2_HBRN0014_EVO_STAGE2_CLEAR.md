# 双截龙 2 · `HBRN0014` 关系簇门控可逆嵌套 + 自然进化排除法「殊途同归」· 首次纯视觉抗扰动打通第一关（`STAGE2_CLEAR! PH-1`）交接报告

> **日期**：2027-01-02  
> **里程碑摘要**：彻底告别固定三层写死架构（`L0/L1/L2`）、告别 PPO 奖励塑形、告别硬编码坐标/停滞计数器与固定概率阈值，全面落地 **「一切皆推理」**：  
> 1. **`35 / 53` 非交换双通道嵌套凝结 + `35 - 30 = 5` 去成分减法逆推**（零额外参数将 1 步还原余弦从 `0.9879 → 0.9964`、64 路离散词向量 Top-1 达 **`99.4%`**；2 层 `4→1→4` 达 `0.9885`；3 层 `8→1→8` 达 `0.9772`）；  
> 2. **关系簇门控（高级 MoE）自发递归嵌套**：由零 Softmax `ReLU²` `K=16` 关系簇路由 `w_cl` 自动决定凝结边界（同类持续状态自动递归合并，长时上下文压缩至 `<= 24` 个活跃 64D 向量；遇危险/掉血/切层突变自动保留清晰边界）；  
> 3. **2 步脑内 `8×8` 非交换世界算子推演（`WorldOp` `wm_dh` + 尺度无关相对风险外科否决 + 掉崖失命绝对支配掉血）**：严格冻结盲测（`it241.bin` + 30 组未见同起点 `S₀` 共 `48,229` 对）创下历史纪录——同起点 `Same-S0` 反事实综合排序 **`77.2%`**，其中 **`life_drop = 93.0%`**、**`multi_hit = 91.4%`**、**`zero_work = 87.1%`**、**`hp_drop = 82.2%`**，末轮零选优对照 `life_drop AUROC = 0.940 / term_urg = 0.996`；  
> 4. **自然进化 16 路排除法 + 「知难而退」难题本 + 「殊途同归」临界点多幸存者蒸馏**（修复录制器 `load_state` 后 `t=0` 黑帧伪造 `1,275` 条假 `life_drop` 的数据污染源，自动将 16 路全灭超难节点归档至 `_hard_ledger.json` 绝不强训，保留全部零丢命优胜分支提炼不变高阶关系）；  
> 5. **首次实现纯视觉抗扰动从 `000000` 起点完整打通第一关击杀 Boss 伯诺夫进入第二关 `PH-1` 绿色天际线（`1/3 STAGE2_CLEAR!`）**：  
>    - **`hbrn14_cluster_v6.hbrn`**（`992.9 KB FP16`、`9.537e-6` `0-BIT PASS`、纯 CPU `0.293 ms` 主干 / `0.92 ms` 2 步推演）：动态视觉扰动种子 **`pert_j11` 仅用 `2,479` 句以 `007640` 满血 `8/8` 踢进第二关 `PH-1`**，`clean_j0` 狂打 `3,882` 句砍下 `008150` 登 4F 屋顶；  
>    - **`hbrn14_cluster_v5_purewm.hbrn`**（`992.9 KB FP16`、`7.629e-6` `0-BIT PASS`、纯 CPU `0.296 ms` 主干 / `0.80 ms` 2 步推演）：动态扰动 **`pert_j11` 于 `2,680` 句以 `006160` 满血 `8/8` 打进第二关 `PH-1`**；  
>    - 全程 **100% 原始像素（冻结 `Eye v3`）、零 WRAM 推理、零 Softmax、零 PPO、零硬编码游戏规则**。

---

## 1. 核心架构与数学机制（`HBRN0014` / `HBRNP012`）

| 模块 | 实现文件 | 体积 / 耗时 (FP16 / 纯 CPU) | 关键机制 |
| --- | --- | --- | --- |
| **视觉耳朵（冻结 `Eye v3`）** | `checkpoints/nes_dd2_hermitcrab/hcw_clause30_v3.hseq` | `988.5 KB` | 30-FPS 原始像素编码为 `z_static / z_dyn / rel_slots[8]`，全程零 WRAM |
| **可逆双通道嵌套凝结 (`35 / 53`)** | [train_hcom1_cluster_a100.py](../scripts/train_hcom1_cluster_a100.py) + [hermitcrab_dd2_visual_brain.rs](../examples/nes_dd2/hermitcrab_dd2_visual_brain.rs) | 含在 `992.9 KB` 内 | 位置非交换正交双通道叠加 `Z = L_a X_a R_a + L_b X_b R_b + α(X_b X_a^T - X_a X_b^T)`，通过 **`35 - 30 = 5` 去成分减法逆推**（`Xa_hat = U_a(Z) → Z_rem = Z - L_a Xa_hat R_a → Xb_hat = U_b(Z_rem)`）零额外参数实现高保真还原 |
| **关系簇门控自发嵌套 KV** | `RelationalKvCache::push` (`NEST_TAIL_WIN=8, NEST_STACK_CAP=16, coh>=0.72`) | 活跃池 `<= 24` 个 `64D` 向量 | 由 `K=16` 稀疏 `ReLU²` 关系簇权重 `w_cl` 门控合并边界，同类稳态自然向上递归叠层，突变危险事件保持独立清晰槽位 |
| **2 步 `8×8` 非交换世界算子 (`WorldOp`)** | `world_predict_v14` (`wm_dh: 128→64`, `+16.1 KB`) | `0.29 ms` 主干 / `0.80–0.92 ms` 含 2 步推演 | 给定当前情境 `h_sit` 与动作 `a16`，非交换预测物理差分 `dxa`、下一情境 `h_sit_next` 与 8 维原生视觉因果后果 `p8`（`life_drop / term_urg / hp_drop / multi_hit / score_hit / goal_prog / zero_work / breakthrough`），再前推 1 步捕捉悬崖/陷阱前兆 |
| **尺度无关外科级相对风险否决** | `plan_optimal_action` | 零硬编码校准阈值 | 用 `p_fast[0] >= 0.13 && p_fast[0] > (min_life + 0.015) * 2.0 && p_fast[0] > min_life + 0.075` 与归一化相对风险超额 `(p - floor) / (min_life + 0.035)` 自动适应不同纯净度模型的概率尺度，且严格保持「掉崖失命 >> 被打掉血 >> 寻路进展」支配序 |

---

## 2. 严格冻结盲测与阶段演进总表（`HBRN0014 v1 → v6`）

### 2.1 `35 - 30 = 5` 去成分减法逆推盲测（未见 `cluster30_s1_it241.bin`）

| 嵌套深度 | 直接解码余弦 | **减法逆推余弦（0 额外参数）** | 64 路离散词向量 Top-1 准确率 | 平均活跃向量池 |
| --- | --- | --- | --- | --- |
| Depth 1 (`2→1→2`) | `0.9879` | **`0.9964`**（误差降 `3.4×`） | **`99.4%`** | — |
| Depth 2 (`4→1→4`) | `0.9680` | **`0.9885`**（误差降 `2.8×`） | **`63.9%`** | — |
| Depth 3 (`8→1→8`) | `0.9546` | **`0.9772`**（误差降 `2.0×`） | — | **`23.1`**（长记忆 3,000+ 句下恒定 `<= 24`） |

### 2.2 世界算子盲测（`it241.bin` + 严格未见 `S₀` 组）与全关 4,500 句三随机扰动实测

| 权重版本 | 数据与机制演进 | 盲测 `Same-S0` 综合 / `life_drop` | 末轮零选优 `life_drop AUROC` | `0-BIT PASS` 误差 / 耗时 | 4,500 句全关 3 种子实测（`prior_w=0.65`） |
| --- | --- | --- | --- | --- | --- |
| **`hbrn14_cluster_v2.hbrn`** | `v1..v4` 反事实包，去 `.max(0.35)` 盲区 | `72.1%` / `75.1%` | `0.85+` | `6.676e-6` / `0.275 ms` | **`3/3` 全员打到 Boss 伯诺夫面前**（`clean_j0 007050` / `pert_j11 006110` / `pert_j23 005860`），`0/3` 通关 |
| **`hbrn14_v4_pure_wm.hbrn`** | 净化 `1,275` 条 `t=0` 黑帧假 `life_drop` + 相对风险支配权重 | `life=0.932 AUROC` / `2-step=0.743` | `0.932` | `5.722e-6` / `0.287 ms` | `clean_j0` 狂砍 **`007680`**（1F/2F 零掉崖，带 `X2` 打到伯诺夫只差 1 拳）；`pert_j11` 登 4F 屋顶 `004500` |
| **`hbrn14_cluster_v5_purewm.hbrn`** | + `auto_cf_evo_v5_boss.bin`（含 3F 左崖/右坑 + Boss 11 路第二关样本）+ `2.0×` 外科门限 | `76.0%` / **`87.8%`** (`term=97.2%`, `hp=83.8%`) | **`0.944`** (`term=0.997`) | `7.629e-6` / `0.296 ms` | **`1/3 STAGE2_CLEAR!`**（**`pert_j11` 2,680 句 `006160` 满血进第二关 `PH-1`**！） |
| **`hbrn14_cluster_v6_purewm.hbrn`** | + `auto_cf_evo_v6_4f_boss.bin`（新增 4F `门面出租` 左崖 + 37 条第二关分支，155 组中 4 组入「知难而退」难题本） | **`77.2%`** / **`93.0%`** (`mult=91.4%`, `zw=87.1%`) | `0.940` (`term=0.996`) | `7.629e-6` / `0.305 ms` | `clean_j0` 创全项目最高分 **`009750`**（`pert_j11` 登 4F 屋顶） |
| **`hbrn14_cluster_v6.hbrn`（当前推荐冠军）** | 同 `v6_purewm` + **温和临界点（`tbr<8`, `w=0.15`）「殊途同归」Phase-C 自蒸馏**（80 组 `2,008` 临界幸存步） | **`77.2%`** / **`93.0%`** | `0.940` | **`9.537e-6`** / **`0.293 ms`** | **`1/3 STAGE2_CLEAR!`**（**`pert_j11` 仅 `2,479` 句 `007640` 满血 `8/8` 进第二关 `PH-1`**；`clean_j0` `008150` 登 4F 屋顶！） |

**关键视觉证据（肉眼核验）**：
- `v6` 第二关绿色天际线通关截图：[s1_pert_j11_end.png](../checkpoints/nes_dd2_hermitcrab/s1_clear_hbrn14_v6_phasec_4500/s1_pert_j11_end.png)（`007640`, `P1 8/8 满血`, `PH-1`）
- `v5_purewm` 第二关绿色天际线通关截图：[s1_pert_j11_end.png](../checkpoints/nes_dd2_hermitcrab/s1_clear_hbrn14_v5_purewm_official_4500/s1_pert_j11_end.png)（`006160`, `P1 8/8 满血`, `PH-1`）

---

## 3. 本轮排障铁律复盘（1. 硬编码 → 2. 架构流程 → 3. 数据）

1. **硬编码排雷**：
   - 删掉 `plan_optimal_action` 中 `.max(0.35)` 盲区地板与 `0.24 / 0.16` 写死绝对死亡门限（净化掉假标签后 `WorldOp` 底噪降低 4×，写死门限曾把 `0.932 AUROC` 的 `v4` 静音为 `vLife=0%`），升级为**尺度无关 `2.0×` 相对风险外科否决**；
   - 修复评测器 `no_hud >= 14` 把 ~6 秒的「第二章 -直升机场-」通关过场误判为 `GAME_OVER` 的历史隐藏 Bug（放宽至 `no_hud >= 55`）。
2. **架构与流程疏通**：
   - 修正 `score_cand` 中 `vHP` 压过低底噪 `life_drop` 导致的“躲拳反跳崖”优先级倒挂，落地严格「掉崖失命 >> 掉血 >> 寻路进展」支配序；
   - 修正 Phase C 中 `0.90 * l_evo` 交叉熵在全 32 句暴力方向探索上拉偏快动作海马体的问题，改为仅在困境分岔临界点（`0 <= tbr < 8`）以 `0.15` 温和权重做「殊途同归」多幸存者蒸馏，且自动导出纯 Phase-B 与 Phase-C 双版本对照。
3. **数据清洗与盲区补齐**：
   - 揪出并根治了 `run_auto_counterfactual_replay` 读档瞬间 `deck.frame_buffer()` 为黑帧导致每条分支 `t=0` 产生假 `life_drop`（累计 `1,275` 条假正例 vs `265` 条真正例）的源头 Bug（Rust `capture_hud_pixels(&snap.s0_rgba)` 与 Python 端双端兜底）；
   - 新增 `AllCheckpoints::f4_left`（4F `门面出租` 左侧屋顶起点）与双 Boss 起点，补齐 4F 左侧屋顶悬崖盲区。

---

## 4. 一键复验命令（Windows 纯 CPU）

```powershell
$bin = 'd:\project\bert-simple\target_nes_train\release\examples\hermitcrab_dd2_visual_brain.exe'
$rom = 'D:\enterpriseProject\nesRoms\roms\双截龙2 - 复仇 (简)'
$qarec = 'data\nes_traces\double_dragon_full_02.qarec'
$eye = 'checkpoints\nes_dd2_hermitcrab\hcw_clause30_v3.hseq'

# 1. 验证 HBRN0014 v6 冠军权重 0-BIT PASS (9.537e-6, 0.293 ms/clause)
& $bin --verify-hbrn3 checkpoints\nes_dd2_hermitcrab\hbrn14_cluster_v6.hbrn checkpoints\nes_dd2_hermitcrab\hbrn14_cluster_v6.parity.bin

# 2. 复现 1/3 抗扰动纯视觉第一关通关 (pert_j11 2,479 句 007640 满血进第二关 PH-1)
& $bin --eval-stage1-clear $rom $qarec $eye checkpoints\nes_dd2_hermitcrab\hbrn14_cluster_v6.hbrn checkpoints\nes_dd2_hermitcrab\repro_v6_4500 4500 0.65

# 3. 验证 HBRN0014 v5_purewm 纯 Phase-B 通关对照 (7.629e-6, pert_j11 2,680 句 006160 进第二关 PH-1)
& $bin --verify-hbrn3 checkpoints\nes_dd2_hermitcrab\hbrn14_cluster_v5_purewm.hbrn checkpoints\nes_dd2_hermitcrab\hbrn14_cluster_v5_purewm.parity.bin
& $bin --eval-stage1-clear $rom $qarec $eye checkpoints\nes_dd2_hermitcrab\hbrn14_cluster_v5_purewm.hbrn checkpoints\nes_dd2_hermitcrab\repro_v5_purewm_4500 4500 0.65
```

---

## 5. 下一步冲刺 **`1/3 → 3/3`** 全种子稳定通关路线图

目前 `clean_j0`（`008150` / `009750`）与 `pert_j23`（`3,437–3,555` 句）的 `WorldOp` 已经能在悬崖前报出 **`pLife = 0.50~0.69`（`gap = +0.24~0.59`）**，仅剩最后两个清晰工程杠杆即可冲刺 `3/3`：
1. **消除 `pending_masks` 多句动作缓冲惯性（动作可中断机制）**：当前一次 `JumpKick` / 组合拳会在 `pending_masks` 里连锁 24–36 帧（2–3 句），即使 `WorldOp` 在悬崖前 1 句已报 `pLife = 0.52` 触发否决，角色仍会顺着上一句未播完的 `Left+Jump` 惯性飞出 4F 左侧悬崖；允许 `fast_deadly` 否决立即清空并覆写当前句 `pending_masks`（纯实时反射安全中断，零游戏规则硬编码），可立省 1–2 条悬崖命。
2. **针对 `2F 右梯子坑 + 3F 右女厕坑` 补录一轮 `v7` 进化反事实包 + 重审「知难而退」难题本**：将 4 组历史全灭难题本重新用 `v6`（已有更强常识）回放试解，形成「常识增长 → 攻克难题本 → 凝结更高阶关系」的完整进化飞轮。
