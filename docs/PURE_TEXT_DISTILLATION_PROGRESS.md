# HermitCrab 纯文本智能 RAG + 64D/8×8 算子推理层蒸馏进度与交接文档

> **双截龙 2 · 最新里程碑（2027-01-02 · `HBRN0015 v2 → v5` 因式分解嵌套算子 `ax + bx → (a+b)x` + 坏公因自动回溯「君子不立危墙之下」· 刷新全项目盲测 `80.9% / life 91.6%` 与 `14/15` 局零 Game Over 纪录）**：[HANDOFF_20270102_DD2_HBRN0015_FACTORIZED_NEST.md](HANDOFF_20270102_DD2_HBRN0015_FACTORIZED_NEST.md)（零新增参数仍为 **`992.9 KB FP16` / `0.292~0.305 ms/clause` 纯 CPU / `0-BIT PASS`**，落地逐行 `ReLU²` 自动提公因式 $X_{\text{base}}$ + 对称净和 $(A+B)$ / 反对称顺序 $(A-B)$ 分解 + Haar 去成分减法逆推 + 4 头拆分聚焦注意力（Head 0–1 只读 `F_net (a+b)`、Head 2–3 读 `X_base (x)`），严格盲测 `it241.bin` 自动抽离 **`93.2%`** 重复背景，64 路离散还原 **Depth-1 `100.0%` (`0.9986`)、Depth-2 `63.9% → 92.2%`（`+28.3%`！）、Depth-3 `45.6%` (`0.9835`)**；6×7 擂台赛 `HBRN0015` 夺 5/7 场景第一（`v2_purewm` `z_boss` `415` 句 `X1 8/8` 斩杀 Boss 进 `PH-1`）；新增纯时序两级**坏公因自动回溯**（`S_0-32/-64`，5/5 `16/16` 全灭坏公因节点全部找到零丢命脱险解，`auto_cf_backtrack_v15.bin` 588 MB），将难题本未解组从 `14` 压至 **`4/294`**；**`HBRN0015 v4`** 在 9 包 `100,851` 对严格未见 `S₀` 盲测上全面刷破历史纪录：**`Same-S0 80.9%`**（**`life=91.6%`**, `term=88.5%`, `mult=93.2%`, `zero=88.8%`）、**2 步 `term AUROC = 0.970`**、**`zero_work AUROC = 0.967`**、**`h_sit_next_cos = 0.8830`**（末轮零选优）；实机 `v4 / v5_nav4` 合计 **`14/15` 局 4,500 句全程零 Game Over**（`v4 pw=0.65` 45 分钟仅丢 2 命余 `X2/X2/X3`），纯净快脑对齐 **`v5_nav2`**（`4.77e-6`）满血 `8/8` 杀至 4F Boss 天窗（`008720`）；下一步 **`HBRN0015 v6`** 压低 `head 1` 上游上限 + 融合 `v5_nav` 无偏对齐合体冲 `2/3 ~ 3/3` 全关通关，当前实机通关冠军仍为已归档的 `HBRN0014 v6 / v5_purewm`（`1/3 STAGE2_CLEAR! PH-1`））。

> **双截龙 2 · 上一里程碑（2027-01-02 · `HBRN0014 v6 → v10` 关系簇门控可逆嵌套 + 自然进化排除法「殊途同归」· 首次纯视觉抗扰动打通第一关 `1/3 STAGE2_CLEAR! PH-1` + `80.6%` 盲测纪录 + `12` 分钟零掉命与 4F 梯顶治愈）**：[HANDOFF_20270102_DD2_HBRN0014_EVO_STAGE2_CLEAR.md](HANDOFF_20270102_DD2_HBRN0014_EVO_STAGE2_CLEAR.md)（彻底取消写死三层与 PPO 奖励塑形，落地 **`35/53` 非交换双通道嵌套凝结 + `35-30=5` 去成分减法逆推**（0 额外参数，Depth-1 余弦 **`0.9964` / 64 路 Top-1 `99.4%`**、Depth-2 **`0.9885`**、Depth-3 **`0.9772`**，活跃池恒 `<=24` 个 `64D` 向量）+ 关系簇门控自发嵌套 + **2 步脑内 `8×8` 世界算子 `WorldOp`** + **方向物理一致性 `L_dir_cons`** + **自然进化 16 路排除法 / 多权重擂台 `--record-multiweight-arena` / 「知难而退」难题本 / 解冻 `K=16` 专家层 Phase-C 蒸馏** + 尺度无关相对风险否决；根治 `1,275` 条 `t=0` 黑帧假 `life_drop`、第二章过场误判与 `f4_left` (`r48>=150`) 3F→4F 梯顶抓点缺失；严格冻结盲测创 **`80.6%`** `Same-S0` CF-Rank（`v8_purewm`）与 **`h_sit_next_cos = 0.8248`**（`v10_purewm`）历史新高，`v6` 盲测 **`life_drop = 93.0%`**、`multi_hit = 91.4%`；全系 `992.9 KB FP16` 权重严格 **`0-BIT PASS`（`7.6e-6 ~ 9.5e-6`，纯 CPU `0.29 ms` 主干 / `0.80–0.92 ms` 2 步推演）**：`v6`（`2,479` 句 `007640` 满血）与 `v5_purewm`（`2,680` 句 `006160` 满血）均实现 **纯原始像素抗扰动 `pert_j11` 从 `000000` 打通第一关进绿色天际线 `PH-1`**；`v9_wm6` 达 `agree=90%/vLife=4%` 全程 `X4` 零掉命穿 `1F+2F`；`v10_purewm` 创 **`clean_j0 X4` 零掉命撑至 `@st=3645`（12 分钟）并干净越过 4F 梯顶左崖至 `门面出租 007580` 满血**；下一步升级 **`HBRN0015` 因式分解嵌套算子（`ax + bx → (a+b)x`）**）。

> **双截龙 2 · 上一里程碑（2027-01-01 · `HBRN0010` `K=16` 慢转快 `O(1)` 嵌套算子编译 + `cs_pack` 512-KV 接线修复 · `CL213 → CL220`）**：[HANDOFF_20270101_DD2_HBRN0010_K16_S2F_CL220.md](HANDOFF_20270101_DD2_HBRN0010_K16_S2F_CL220.md)（零改 Rust 代码平滑扩容零 Softmax 稀疏 `ReLU²` 嵌套算子库 **`K=4 → 16`**（`802.5 KB FP16 / 0.25–0.26 ms CPU`，`dead=0/64,329`，Boss 自主分化 `C00/C07/C08/C14`），修复 `cs_pack` 白手套/死胡同折返链 `kv_raw=None` 断联并加入**慢思考 512-KV → 快思考 `O(1)` 无 KV 稀疏簇蒸馏**（`s2f_O1 0.666 → 0.207`、`cf_causal 1.037 → 0.144`、`it147–148` 盲测 `LifeDrop=0.794 / VisLoop=0.864`、`h_age=[4.9, 6.7, 17.1, 138.1]`）；全 9 权重严格 **`0-BIT PASS`（`old_logp 1.65e-6`）**；根治 `CL212 cs=0` 全员卡死 1F 死胡同退化：**`CL219`（`cs=0.000` 纯无监督）创 `score_ticks=340` 新高 + 全 5 区 100% 存活 + `290 [S2!]`（58.0s 零伤 `007350 X3 8/8`）+ `3F` 起点登 Boss 屋顶 `B11 (005030 X2 8/8)` + 全关 `clean_j0` 自主逃出 1F 死胡同折返打到 `2F→3F` 白梯口（`005060 X3` 零掉命）**；**`CL220`（`cs=0.000`）`482 [S2!]` 且全关 3/3 零卡死 1F 墙、`pert_j23` 打至 `2F→3F` 白梯口二波战（`005000 X1 8/8`, `step 3117`）**；`CL213/214/219/220` 均稳定单杀 Boss）。

> **双截龙 2 · 上一里程碑（2027-01-01 · `HBRN0010` 静+动 `272D` 大上下文 `WIN=512` KV Cache + 同节点存档读档因果对照 · `CL197 → CL204`）**：[HANDOFF_20270101_DD2_HBRN0010_CAUSAL_KV512_CL204.md](HANDOFF_20270101_DD2_HBRN0010_CAUSAL_KV512_CL204.md)（升级 `272D` `[xa,dx_a,xdyn,dx_d,a16]` 静+动纯视觉 KV + `WIN=512` 无损对数时间尺度上下文 `647.2 KB FP16 / ~0.27 ms CPU`，新增自动错题本存档读档对照机 `--auto-counterfactual-replay`；未见 `S₀` 组事前预判 AUROC 从 `0.701 → 0.769`、同 `S₀` 读档泛化达 `0.889 / PRE 0.863`；连续 7 轮 `CL198–CL204` 全 4 楼层 `480/320/320/320` 100% 存活；**`CL204`（`cs=0.000` 纯无监督）达成全 5 区 100% 存活 + 确定性单杀 Boss `516 [S2!]`（`006450 X2 8/8`）、`breakout:futile=3.79×`**，`CL200` 同样确定性 `645 [S2!]`，全 9 权重严格 **`0-BIT PASS`（`old_logp` 对齐 `1.7e-6`）**；Eye v3 像素擦除实测闪烁白手套在 `z_dyn` 信号 `0.84–0.88` / `d_dyn47=1.65–1.75`；归档 `CL200/203/204`）。

> **双截龙 2 · 上一里程碑（2027-01-01 · `HBRN0009` 视觉相减自惩戒 + 持续脱困 · `CL181 → CL196`）**：[HANDOFF_20270101_DD2_HBRN0009_SELF_PEN_CL196.md](HANDOFF_20270101_DD2_HBRN0009_SELF_PEN_CL196.md)（纯像素 `144D` 视觉句相减 `is_futile` + 持续 `1..14` 句换动作脱困 `is_breakout` 自惩戒，`HBRN0009` `615.2 KB FP16 / ~0.24 ms CPU` 全部 **`0-BIT PASS`**；**`CL195`（`cs=0.000` 纯无监督）创全项目历史最快 Boss 单杀纪录 `264 [S2!]`（`52.8s`），`X3` 满命 `8/8` 满血零伤进 Stage 2 `PH-1`**；**`CL194 pert_j23` 首次从 `000000` 端到端打上 `3F (step1800)` 并登上 Stage-1 Boss 屋顶 `B11 (step2400)`**；`CL196`（`cs=0.000`）`2F` 滚动 **`2400/2400` 零掉崖/零死亡**、全 5 分区 100% 存活、在线 `breakout:futile = 3.05×`、`CL192` 全 16 局总掉命降至历史新低 `2` 次；归档 `CL194/195/196`）。

> **双截龙 2 · 上一里程碑（2027-01-01 · `HBRN0009` 零手工事件纯 `144D` 视觉句子 KV Cache + 局部因果归因 · `CL165 → CL180`）**：[HANDOFF_20270101_DD2_HBRN0009_PURE_KV_CL180.md](HANDOFF_20270101_DD2_HBRN0009_PURE_KV_CL180.md)（彻底砍掉 `16×12` 马赛克假楼层/假房间奖、`max_white_flash`、`bg_diff`、手工 `ev5` HUD 抠框、手工 `ltm32` 与 `gamma=0.96` 全局连坐；`HBRN0009` `615.2 KB` FP16 / `~0.24 ms` CPU 仅缓存纯视觉三元组 `[x_a, dx, a16]`，仅靠终局 `Game Over` 时间倒计时自监督在严格盲测 `it147–148` 上自发涌现 **`LifeDrop AUROC = 0.850` / `MultiHit+ = 0.843` / `VisLoop = 0.897`** 与单调风险排序，4 头全活（最远跨度 `30.7` 句），`kv_g` 张开至 `+0.655`；冻结感知主干后 Boss 簇 `C0` 飙升至 `85%~93.4%` 且零遗忘；**`CL180` 纯无监督（`cs=0.000`）单杀 Boss Burnov 进第二关 `PH-1`（`587 [S2!] 007020 X2 8/8`）**；`CL176/CL178` 全关 `pert_j23` 从 `000000` 治愈 `1F` 死胡同并零掉崖推进至 **`2F→3F` 梯顶（`X2 8/8`）**；全部 **`0-BIT PASS (< 6e-6)`**，实机 `old_logp` 对齐 `1.2e-6`）。

> **双截龙 2 · 上一里程碑（2027-01-01 · `HBRN0007` 纯抽象 `8×8` 慢思考 `GoalOp` + 因果闭环 · `CL141 → CL164`）**：[HANDOFF_20270101_DD2_HBRN0007_GOALOP_CL164.md](HANDOFF_20270101_DD2_HBRN0007_GOALOP_CL164.md)（`HBRN0007` `554.9 KB` FP16 / `~0.24 ms` CPU，在 Eye v3 正交 `s_env` 空间用纯 `64D=8×8` 非交换算子从长记忆自监督提炼局部高阶关系 `(A,B,C,D)` + Stage-1.5 桥接对齐 + 释放 `act_layer.decays[14:16]=[1.0,1.0]`；严格未见盲测 `it147–148` 刷新至 **`88.9%` / `z3 88%` / `Hop2 89.1%`**；因果消融实锤导航区 `6.4%–7.6%` vs Boss `3.0%` 自动解耦；`CL152` 恢复 **`boss=423 [S2!] X3 8/8`**，`CL162` 创探路回报 **`+1,904.1` (`MAJOR_FLOORS=54, STAGE2_CLEARS=1`)**，`CL163` 纯无监督 `STAGE2_CLEARS=2`，`CL164` 纯无监督探路掉命降至历史最低 **`lives_drops=3`** 且 Boss `C0=80.6%` 专化 `650` 句存活；归档 `CL152/156/162/164` 全部 **`0-BIT PASS (< 7e-6)`**）。

> **双截龙 2 · 上一里程碑（2026-12-31 · `Eye v3 HSEQW003` + `GramNestedV` + `EpisodicOutcomeMemory / HBRN0006` · `CL81 → CL140`）**：[HANDOFF_20261231_EYE_V3_LTM_CL140.md](HANDOFF_20261231_EYE_V3_LTM_CL140.md)（`Eye v3` `988.5 KB` 盲测梯 `98.0%` / 崖 `99.9%` / 敌 `73.5%`；`HBRN0006` `503.6 KB` 接入 128D+空间双键长记忆上下文与超线性 `ReLU²` 无效确信度彻底消除锁梯死锁；`CL131` 纯无监督创 `+2,009.7` 总回报；`CL138` 全 5 区零阵亡并以历史最快 **`283` 句（`56.6s`）`8/8 X3` 零死单杀 Boss 进第二关 `PH·1`**；`CL122_ltm0` 零样本从 `000000` 自主满血连打至三楼「男/女」走廊；全部 `0-BIT PASS`）。

> **双截龙 2 · 纯视觉 `30-FPS` 双通道海马体 + 稀疏 `ReLU²` 权重簇大脑（`CL1 → CL36`）交接**：[HANDOFF_20261230_DD2_CLUSTER30_STAGE1.md](HANDOFF_20261230_DD2_CLUSTER30_STAGE1.md)（`CL37 → CL80` 见 [HANDOFF_20261230_DD2_HBRN0004_CL37_CL80.md](HANDOFF_20261230_DD2_HBRN0004_CL37_CL80.md)）。

> **双截龙 2 · 第十一轮历史失效门**：[训练与复验](HERMITCRAB_DD2_SEQUENCE_TRAINING.md)。失效加权选择器留出 F1 0.65421，低于第十轮 0.65469；突发与血条变化未改善，保留原策略。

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


---

## 2026-12-28：NES《双截龙2》100% 纯视觉 Qwen4 常识蒸馏（`HVIS0001` · 零 WRAM 输入 / 零 WRAM Loss / `0-bit PASS`）

彻底放弃一切 WRAM 读内存奖励与手工 RGB 规则，建立「**Qwen4-35B-A3B 视觉常识教师 → 寄居蟹纯像素视觉器官 `HCW-Game` + 双同构 `HCOM1 v3` 思考/决策大脑 → Rust 纯 CPU 位级复现 + 零 WRAM 自解释实战**」完整闭环：

1. **数据集（零 WRAM 特征、零盲测泄露）**：
   - 采集 `2,153` 对原始 `256×240` 前后帧与执行动作（覆盖人类全通关 `978`、实机轨迹 `700`、定向高危/失败/悬崖坠落/Boss/受击掉命/撞墙死胡同 `475`）；
   - 由 201 服务器 `qwen4-35b-a3b`（`enable_thinking=False`，24 并发，`2,153/2,153` 零报错）纯视觉标注场景、敌人、梯子、悬崖危险度、底部 HUD 血量/命数（实测纯视觉读出 `X3→X2→X1→X0`）、因果事件、纯视觉 Loss（`[-1, +1]`）与中文自解释，经 `qwen3-embedding` SVD 压缩至共享 `128D` 单位球面 `S^{127}`。
2. **模型架构与严格防泄露盲测（每源连续时间块切分 `75% / 10% / 15%`，盲测 `326` 帧严格隔离）**：
   - `HCWGameVision`（8 通道 `128×120` `[RGB_curr, 2×(RGB_curr-RGB_prev), CoordXY]`，5 层保笔画 `stride=2` 卷积+RMSNorm+ReLU）+ 双 100% 同构 `HCOM1 v3`（`Think-HCOM → Act-HCOM`，严格零 Softmax），总计 **`522,757` 参数（`1.00 MB` FP16）**；
   - 训练脚本：`scripts/train_dd2_visual_commonsense_a100.py`（A100 GPU 1，55 轮 `85.8s`）；
   - **严格未见盲测（`326` 帧）**：
     - `BEST_VAL_CKPT`：`cos=0.566`、`scene=73.9%`、`ladder=78.8%`、`cliff=91.1%`、`hp±1=100.0%`、`lives=100.0%`、`vloss_MAE=0.339`、`rec_mv=59.8%`、`rec_act=70.9%`、`ev_F1(hit/wall/climb)=[0.35, 0.61, 0.47]`；
     - `LAST_EPOCH_CTRL`（末轮零选优对照）：`cos=0.537`、`scene=79.1%`、`enemy=50.0%`、`ladder=72.4%`、`cliff=91.1%`、`vloss_MAE=0.289`、`rec_mv=61.3%`、`rec_act=70.2%`、`ev_F1(wall/climb)=[0.59, 0.63]`。
3. **Rust 纯 CPU 导出、`0-bit` 位级一致性与实机零 WRAM 自解释验证**：
   - 导出脚本：`scripts/export_dd2_visual_brain.py` → `checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v2.hvis`（`2.3 MB` FP32，含 320 条仅来自训练集的 128D 中文自解释码本）；
   - Rust 引擎：`examples/nes_dd2/hermitcrab_dd2_visual_brain.rs`（含纯视觉情景 Loss 记忆库 `VisualEpisodicBank`，零 WRAM 输入、零 WRAM Loss）；
   - **位级一致性（`--verify-parity`）**：4 帧未见盲测全 11 个输出头 `global_max_abs_diff = 1.192e-6`（**`0-BIT PASS!`**），纯 CPU 延迟 **`15.5–18.0 ms/step`**（单步执行 8~27 NES 帧，远快于 60 FPS 实时）；
   - **实机零 WRAM 自解释实测（`--play`）**：在街头准确读出“洗车店门前 + 左侧敌人”并出拳得分；在二楼平台边缘纯视觉识别 `场景=二楼悬崖平台 / 崖=右崖危险 / 梯=梯在左`、计算正 `vLoss=+0.17` 并写入情景记忆，自主输出中文悬崖警告并向左撤离避崖（`cliff_avoids=2`）。
   - 复验命令：
     ```bash
     ./target_nes_train/release/examples/hermitcrab_dd2_visual_brain --verify-parity \
       checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v2.hvis \
       checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v2.parity.bin
     ```

4. **100% 纯视觉强化学习微调（`Act-HCOM` PPO + Qwen4 视觉教练抽检，零 WRAM 输入 / 零 WRAM 奖励）**：
   - 架构策略：冻结视觉器官 `HCW-Game` 与 `Think-HCOM`（100% 保留 Qwen4 视觉常识与 128D 中文自解释，零遗忘），仅对 `Act-HCOM`（`act_layer` + `thk_mix_raw` + `head_rec_mv` + `head_rec_act`）进行 A100 剪裁 PPO 更新（`scripts/ppo_dd2_visual_rl_a100.py`，带 Critic 预热与冻结 Qwen4 先验 KL 锚定）；
   - 100% 纯视觉奖励（零 WRAM）：`Think-HCOM` 自判 `-vloss` + 因果事件（`hit/climb/-wall/-hurt/-die`）+ 悬崖安全门控 + 场景推进 + 128D 语义探索新颖度 + 屏幕底部 HUD 纯像素变化（得分跳动 / 血条像素减少 / 命数翻转，0 字节 WRAM）；
   - 本地 24 核 Rust 并行采 16 条跨 5 区域反背板抖动轨迹（`--rollout-visual-rl`，16.5s/轮），Rust↔PyTorch `old_logp` 位级误差 `mean = 2.20e-7, max = 1.91e-6`；
   - **Qwen4-35B-A3B 实机盲画面打分对比（`scripts/qwen4_audit_visual_rollout.py`，同条件 5 场长程实机测试）**：
     - `Base V2`（微调前）：**`71.0 / 100`**（街头 `85` / 街头未见抖动 `j=13` `85` / 一楼仓库与黄梯 `40` / 二楼悬崖 `85` / 天台 Boss `60`）；
     - `S2-IT3`：**`72.0 / 100`**（未见抖动 `j=13` 升至 `90`）；
     - `Soup50`（`0.5×V2 + 0.5×S2-IT6`）：**`73.0 / 100`**（未见抖动 `j=13` 达 `95`）；
     - **`dd2_visual_brain_rl_v2.hvis`（`S2-IT6` 冠军）**：**`77.0 / 100`（+6.0 分）**——**一楼仓库与黄梯从 `40` 暴涨至 `95/100`（实机纯像素成功爬上黄梯且 0 掉血）**、街头未见抖动 `j=13` `85/100`、二楼悬崖 `85/100`（`cliff_avoids=219`、0 掉血、0 掉命）、全部 5 场测试均保持 `X3` 命数且 `cliff=0 / wall=0`；
   - **冠军权重 `0-bit` 位级一致性复验**：
     ```bash
     ./target_nes_train/release/examples/hermitcrab_dd2_visual_brain --verify-parity \
       checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_rl_v2.hvis \
       checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_rl_v2.parity.bin
     # -> global_max_abs_diff=1.192e-6 | avg_cpu_latency=23.96 ms/step | STATUS=0-BIT PASS!
     ```

5. **V3 全动作纯视觉升级（`HVIS0002`：全 `9×7` 武术招式 + 防因果混淆 + 496 对后期/梯子/Boss Qwen4 补充蒸馏）**：
   - 新增采集 `496` 对一楼黄梯/二楼白梯/三楼/天台 Boss 与通关原始帧（`qwen4_commonsense_v3.jsonl` 扩至 `2,649/2,649` 零报错）与 `2,448` 条覆盖全第一关的纯像素 `9×7` 决策集（`bc97_dataset.bin`，零 WRAM）；
   - 抓出并根治模仿学习因果混淆捷径（训练时对 `BC97` 动作槽做 50% 随机 + 50% 置零，强制 `Act-HCOM` 100% 仅凭像素决策），模型总计 **`523,797` 参数（`1.00 MB` FP16）**（`scripts/train_dd2_visual_v3_a100.py`）；
   - **402 帧严格未见盲测（创历史新高）**：`scene = 80.6%`（末轮 `80.8%`）、`cliff = 88.8–89.1%`、`ladder = 75.1%`、`vloss_MAE = 0.251–0.270`、`ev_F1(wall/climb) = [0.62, 0.61]`、`BC97(零捷径) mv9 = 47.2% / sk7 = 69.8%`；
   - **纯视觉 `9×7` PPO 微调（`scripts/ppo_dd2_visual_rl_v3_a100.py`）与实机肉眼复核**：
     - 街头起点 (`j=0`) 实机推进至一楼仓库入口（得分 `000890`、`X3`）；街头未见反背板抖动 (`j=13`) **零伤满血（`8/8`、`X3`）清敌推进至得分 `001130`**；二楼安全清敌（`003800`、`0` 掉崖）；三楼零伤对打（`vis_score_ticks=7`、`0` 掉血）；天台 Boss 战成功进入实机对抗并存活 320 步（`X3`），但经肉眼核验截图尚未能击杀 Boss Burnov（定位根因：Burnov 受击仅闪烁不涨 HUD 得分，需补充纯像素受击闪烁/倒地视觉奖励与 Boss 专项连招蒸馏）；
   - **冠军权重 `dd2_visual_brain_rl_v3.hvis` 严格 `0-bit` 复验**：
     ```bash
     ./target_nes_train/release/examples/hermitcrab_dd2_visual_brain --verify-parity \
       checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_rl_v3.hvis \
       checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_rl_v3.parity.bin
     # -> global_max_abs_diff=2.265e-6 | avg_cpu_latency=24.31 ms/step | STATUS=0-BIT PASS!
     ```

6. **V4 老师眼力纠偏 + 专项补图蒸馏（`2×` 锐化全图 + `4×` HUD 血条高清对比 + 红甲 Boss / 蓝衣主角显式读图规则）**：
   - **老师眼力先验纠偏（4/4 全部 100% 精准）**：升级 `scripts/distill_qwen4_nes_commonsense.py` 与 `scripts/qwen4_audit_visual_rollout.py`，发给 Qwen4 `512×480`（2× 最近邻锐化）全图 + `544×344`（4× 上下帧 P1 状态栏高清对比图）+ 蓝衣主角/红甲 Boss 外观铁律；在原错判天台 Boss 截图上 100% 精准读出 `HP=3/8`、`HP=1/8`、`HP=6/8`、`HP=8/8` 与“红衣 Boss 站立、蓝裤 Billy 倒地”。
   - **V4 专项补图与旧高危样本重标（`840/840` 零报错，总数据集扩至 `3,249` 对）**：新增 `600` 对（`v4_boss_win=220` 人类击杀通关、`v4_boss_hurt=190` 真 Boss 重击掉血、`v4_stage_hp=190` 全楼层多档残血）+ 重标旧 `240` 对受击/Boss 样本，彻底打通 `hud_hp` 全档位标签（`1/8~7/8` 共 78 例实测非满血样本、新增 34 例精准受击倒地）。
   - **V4 严格未见盲测（`495` 帧未见连续帧，A100 55 轮，`523,797` 参数 / `1.00 MB` FP16）**：
     - **`ev_hurt` F1 首次从 `0.00` 突破至 `0.26`**，**残血盲测（`hp<8`）`±1` 准确率达 `50.0%`**（总体 `hp=96.8%` / 末轮 `97.0%`）；
     - **`vloss_MAE = 0.243`（历史最低）**、`cliff = 91.1%`、`ladder = 79.4%`（历史新高）、`BC97(零捷径) sk7 = 71.7%`（历史新高）；
   - **升级版鹰眼 Qwen4 实机 6 区域同条件盲评 + 逐张肉眼核验**：
     - **6 区域均分跃升至 `89.2 / 100`**（5 项达 `95/100`）：街头未见抖动 `j=13` **`95`**、一楼仓库与黄梯 **`95`**（`002050`、`5/8` 血）、二楼悬崖 **`95`**（`003350`、`6/8` 血、主动避崖 `98` 次、0 掉崖）、三楼走廊 **`95`**（`004270`、把绿衣敌人摔下左侧边缘）、天台 Boss 战 **`95`**（实机主动出招 `65` 次、**得分从 `005800` 涨至 `006800`（+1000 分）**、与红甲 Boss 正面对峙未倒地）；且升级版 Qwen4 读出的全部 6 场血格（`1/8, 1/8, 5/8, 6/8, 8/8, 1/8`）与命数均经肉眼复核 100% 精准无幻觉。
   - **V4 权重 `0-bit` 复验**：
     ```bash
     ./target_nes_train/release/examples/hermitcrab_dd2_visual_brain --verify-parity \
       checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v4.hvis \
       checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v4.parity.bin
     # -> global_max_abs_diff=5.215e-6 | avg_cpu_latency=19.93 ms/step | STATUS=0-BIT PASS!
     ```

7. **V4 精细纯视觉 PPO（`dd2_visual_brain_rl_v4.hvis`，`0.85×V4 + 0.15×V4-RL-IT1`，零 WRAM + 纯像素攻击闪白命中信号）**：
   - 在 16 路并行反背板 Rollout 中加入纯像素攻击闪白检测（`playfield_white_flash_px`，0 字节 WRAM），重点倾斜街头（5 路）与天台 Boss（5 路、260 步），完成 4 轮强 KL 锚定 PPO（`old_logp` 位级误差 `mean = 3.98e-7 ~ 4.48e-7`）；
   - **实机肉眼核验对比选优（`V4 BASE` vs `V4-RL IT1/IT3/IT4` vs `SOUP15_IT1`）**：
     - 保留 **`dd2_visual_brain_v4.hvis`（`V4 BASE`）** 为「6 区域零 Game Over 稳态版」（`0/6` 全灭、仅掉 3 命、`0` 掉崖，Boss 战 `006800`）；
     - 晋升 **`dd2_visual_brain_rl_v4.hvis`（`SOUP15_IT1`）** 为「V4-RL 高攻高分冠军版」：
       - **总得分跳动与攻击量创新高**：`sum_score_ticks = 25`（`+25%`）、`sum_atks = 247`；
       - **天台 Boss 战（450 步）**：实机主动出招 **`101` 次**，**得分从 `005800` 飙升至 `007300`（`+1,500` 分，连续打出 3 轮重创得分！）**，剩余 `7/8` 血、`X2` 命（尚未最终击杀 Burnov）；
       - **二楼悬崖**：**全清二楼敌人得分飙至 `005360`（`7/8` 血、`X3` 满命、0 掉崖、`cliff_avoids=50`）**；
       - **一楼仓库**：`atk=70`、`vis_score_ticks=11`（`+57%`）、`X3` 满命推进至二楼；
       - **街头 `j=0` & 未见抖动 `j=13`**：均推进至一楼仓库入口（`end_scene=一楼仓库`）。
   - **V4-RL 冠军权重 `0-bit` 复验**：
     ```bash
     ./target_nes_train/release/examples/hermitcrab_dd2_visual_brain --verify-parity \
       checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_rl_v4.hvis \
       checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_rl_v4.parity.bin
     # -> global_max_abs_diff=2.146e-6 | STATUS=0-BIT PASS!
     ```

8. **V5 原生算子「找不同」自监督 + 实机「暂停求助（`ASK_TEACHER`）」动态自学习闭环（`HVIS0003`）**：
   - **原生 `HCOM1` 找不同 & 世界模型自监督（`scripts/train_dd2_visual_v5_a100.py`，`527,957` 参数 / `1.01 MB` FP16，零 Softmax / 零 WRAM）**：
     - 独立单帧空间编码 + 帧间原位算子去成分残差 **`Y_C = (I - M_bg) @ X`** 显式预测 `8×8` 像素变化热图（同时在连续帧与批内乱序跨步帧对上强制 `ReLU²` 稀疏定位）；
     - 同步联合训练 **前向世界模型**（`Y_L = M_act @ X_0 →` 下一帧潜空间与变化热图）、**逆动力学自定位**（`(X_0, X_1, Y_C) → (mv9, sk7)`，“动一下看哪个像素动了认清自己”）、**图内 25% 掩码空间块重建（Intra-Image JEPA）** 与 **跨步 `64D` 循环算子记忆链 `q_chain`**；
     - 同数据集 495 帧严格未见盲测即全面刷新历史纪录：`ladder = 80.8%`（首次破 80%）、`cliff = 91.3%`、`vloss_MAE = 0.239`、`ev_hit/ev_hurt F1 = [0.32, 0.32]`、`ycMAE = 0.061`、`fwdCos = 0.967`、`BC97(零捷径) mv9 = 48.2% / sk7 = 74.7% (末轮 75.2%)`。
   - **实机自由探索 + 盲区自动暂停问老师闭环（`examples/nes_dd2/hermitcrab_dd2_visual_brain.rs` `--pause-ask-repl` + `scripts/run_v5_pause_ask_explore.py`）**：
     - 寄居蟹纯 CPU 自由探索，当纯像素检测到 `wandering_loop`（瞎逛兜圈）/ `wall_stuck`（卡墙死胡同）/ `uncertain_high_loss`（高损迷茫）/ `hurt_crisis`（连续受击危机）时，**立即冻结 NES 模拟器（0 帧损耗、不会白挨打）**，把 `2×` 锐化全图 + `4×` HUD 血条对比发给鹰眼 Qwen4（`~1.0 s/次`），获取下一步精确动作 + 视觉常识教案并立刻恢复运行；
     - 首轮 5 区域自由探索（`1,331` 步）共自动暂停举手 **`78` 次（暂停率 `5.9%`）**，沉淀真实盲区教案 [`checkpoints/nes_dd2_hermitcrab/v5_pause_explore/v5_ask_teacher_lessons.jsonl`](../checkpoints/nes_dd2_hermitcrab/v5_pause_explore/v5_ask_teacher_lessons.jsonl)。
   - **吸收 78 条真实暂停盲区教案在线增量自学习（`dd2_visual_brain_v5_selflearn.hvis`，A100 22 轮 `104.7s`）**：
     - **495 帧未见盲测再创全面历史新高**：`hp = 96.8%`（**残血 `hp<8 ±1` 达 `55.0%`**）、`vloss_MAE = 0.238`、**`ev_F1(hit/hurt/wall/climb) = [0.33, 0.33, 0.58, 0.60]`**、`diffMAE = 0.060`、`ycMAE = 0.051`、`fwdCos = 0.969 (末轮 0.971)`、`BC97 sk7 = 74.7% / atk = 27.8%`；
     - **自学习前后「零老师纯独立实机」6 区域对比（`--eval-fullstage`，零 WRAM / 零老师）**：
       - **总得分跳动 `sum_score_ticks`：`33 → 51`（`+54.5%`，历史最高！）**；**总出招 `sum_atks`：`331 → 1,007`（`+204%`）**；**总掉命 `sum_lives_drops`：`8 → 6`（`-25%`）**；
       - 逐张截图肉眼复核：`start_j0` `000740`（`8/8` 满血、`X3` 零伤）、`start_j13` 未见抖动 `000450`（`8/8` 满血、`X3` 零伤，推进至一楼入口）、`1f` `002250`（`7/8` 血、`X3` 零死，实机近身抓人膝顶，得分跳动 `2→14` 暴涨 `+600%`）、`2f` `003400`（`6/8` 血、`X2`，消除此前二楼全灭）、`boss`（450 步）`005800 → 006820`（`+1,020` 分、`8/8` 满血、`X2`、主动出招 `64→152`、得分跳动 `1→3`，飞踢压制红甲 Boss Burnov，尚未最终 KO）；`3f` 推进至 `004730` 后残血失误至 `X0`（留作第二轮暂停补课重点）；
     - **自学习后同条件暂停求助率实测下降**：一楼 `1f`（240 步）暂停次数由 **`14` 次（`5.8%`）骤降至 `6` 次（`2.5%`，`-57%`）**，`0` 掉命推进至三楼走廊。
   - **V5 自学习冠军权重 `0-bit` 复验**：
     ```bash
     ./target_nes_train/release/examples/hermitcrab_dd2_visual_brain --verify-parity \
       checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v5_selflearn.hvis \
       checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v5_selflearn.parity.bin
     # -> global_max_abs_diff=1.907e-6 | avg_cpu_latency=17.42 ms/step | STATUS=0-BIT PASS!
     ```
   - **取消人为 `450` 步强中断 + 引入 `stall_steps → stall_loss` 无进展步数损失源后的实机历史性突破（零老师 / 零 WRAM / 纯像素）**：
     - 将无进展步数 `stall_steps` 改造为实时情景记忆损失源（`stall_loss = clamp((stall_steps-14)/36, 0, 1)`，同时反哺 `ASK_TEACHER` 暂停触发与 `y_vloss` 训练监督）并取消 `450` 步强截断后，**同一份 `1.01 MB` 权重 `dd2_visual_brain_v5_selflearn.hvis` 在零老师纯独立实机测试（`boss:0`）中打到第 `679` 步直接单杀第一关天台 Boss Burnov 并成功进入第二关（Mission 2 直升机坪 `PH·1` 绿夜场景）！**
     - 终帧截图肉眼铁证（`checkpoints/nes_dd2_hermitcrab/v5_natural_test/eval_boss_end.png`）：得分 **`005800 → 007830`（`+2,030` 分）**、**`8/8` 满血、`X2` 命**、已站上第二关 `PH·1` 屋顶（全程 `265` 次出招、`12` 次纯像素命中闪白、`0` 老师介入）；同步发现 `start:0` 零老师打到 `001050`（`5/8` 血、`X3` 命）后在街头木箱处被 `stall_steps=240` 精准捕获（下一轮可直接用 `start:0` 一镜到底暂停补课打通全第一关连贯过版）。

9. **V6 第一步：纯净连续 6 帧「动作视觉句海马体」（`HCW-ActionSeq` v5，`400 KB` FP16，零外挂 / 零 `dur` 捷径 / 特征空间 `Y_C` 去背景 + 跨帧 `3×3` 反对称点积）**：
   - **纯洁架构设计**：1 个完整动作执行周期均匀采样连续 `6` 帧（`0%→100%`）构成一句“视觉句”，彻底删除所有手工避崖、固定 HUD 坐标与 `dur` 时长捷径；在 `60×64`（2px/格）+ `30×32`（4px/格）真实角色步幅尺度上原生嵌入特征空间 **去成分找不同 $Y_{C,k} = (I - M_{\text{bg}}(B)) G_k$**（反色不变、消去 97% 静态背景）+ **跨帧 `3×3` 反对称点积位移匹配（`s[+d]-s[-d]`）** + **非交换 `8×8` 有序时序折叠**，统一输出 `6×64D` 基本时空关系槽 + 对齐冻结 `HCE1 v7` 文本球面的 `128D` 视觉句向量（支持视觉句与文本句直接混排）。
   - **6,500 段变速反事实纯像素数据（`--dump-action-seq6`，零 WRAM，严格按局隔离：`5,000` 训 / `500` 验 / `600` 未见探索盲测 / `400` 未见人类通关盲测）同等骨干 `pair2` vs `seq6` 盲测对照**：
     - **`BLIND_HUMAN`（400 段完全未见真实人类通关切片）**：`mv9_wm` **`29.5% → 60.3%`（翻倍 `2.04×`！）**、`sk7_act` **`69.5% → 73.5%`**、`rev_act`（正放 vs 倒放）**`61.0% → 81.6%`（`+20.6%`！）**、`walk` 真移动 vs 受阻 **`80.4%`**、反事实自我效应 `cfMAE` **`0.112 → 0.060`（降 `46.4%`）**、共享 `HCE1 v7` 124 句盲检索 `txt@1 / @3` **`7.0%/23.2% → 10.2%/24.5%`（末轮 `14.0%/27.5%`）**；
     - **`BLIND_EXPLORE`（600 段 5 局未见探索）**：`mv9_wm` **`47.3% → 55.8%`（末轮 `56.6%`）**、`sk7_act` **`53.1% → 67.1%`（`+14.0%`）**、`rev_act` **`56.8% → 77.9%`（`+21.1%`）**、`walk / blkF1` **`69.8%/0.75 → 76.5%/0.81`**、`cfMAE` **`0.043 → 0.026`（降 `40%`）**、`HCE1` `txt@1 / @3` **`8.3%/18.0% → 13.0%/25.8%`（`cos=0.593`）**。
   - **纯 Rust `0-bit` 复验（`hcw_action_seq6_v5.hseq`，`400 KB` FP16）**：
     ```bash
     ./target_nes_train/release/examples/hermitcrab_dd2_visual_brain --verify-hseq \
       checkpoints/nes_dd2_hermitcrab/hcw_action_seq6_v5.hseq \
       checkpoints/nes_dd2_hermitcrab/hcw_action_seq6_v5.parity.bin
     # -> global_max_abs_diff=1.431e-5 | avg_cpu_latency=19.17 ms/clip (all 6 frames!) | STATUS=0-BIT PASS!
     ```

10. **V6 第二步：恒定 `30 FPS`（每 `0.20s` = `6` 帧）视觉子句流 + 纯净多句 `HCOM1` 推理脑（`hcw_clause30.hseq` `400 KB` + `hcom1_clause30_pure.hbrn` `340 KB` = 合计 `740 KB` FP16，零外挂 / 零 WRAM / 零 `apply_cliff_safety`）**：
    - **恒定采样率方案（完美兼容短招 `12` 帧与长招 `60` 帧不丢细节）**：NES `60 FPS` 恒定按 **`30 FPS`（`stride=2` 帧）** 采样，每 **`6` 帧（`12` NES 帧 = `0.20s`）** 凝结为 `1` 个**视觉子句**（`6×64D` 基础时空关系槽 `rel_slots` + `128D` 共享 `HCE1 v7` 球面子句向量 `z_seq`）；`12` 帧短动作占 `1` 句，`60` 帧长动作自然拆成 `5` 个连续 `0.20s` 子句，由上层 `HCOM1` 通过 `8` 句滑动窗口（`1.6s`、`64D` `8×8` 非交换循环算子链 `q_chain`）串联推理，并支持动作中途随时变招。
    - **Part 2A — 恒定 `30 FPS` 视觉子句海马体（`hcw_clause30.hseq`，`400 KB` FP16，热启微调于 `4,800` 段 `0.20s` 反事实子句 `data/dd2_clause30.bin.gz`）**：
      - `BLIND_HUMAN`（400 段未见人类 `0.20s` 子句）：`mv9_wm = 53.7%`（末轮 `54.5%`）、`sk7_act = 61.6%`、`rev_act = 77.3%`（末轮 `78.4%`）、`walk = 73.2% (blkF1=0.71)`、`cfMAE = 0.044`、`HCE1 cos = 0.522 (txt@3 = 20.5%)`；
      - `BLIND_EXPLORE`（400 段未见探索子句）：`mv9_wm = 42.9%`、`sk7_act = 55.7%`、`rev_act = 76.8%`、`walk = 70.0% (blkF1=0.76)`、`cfMAE = 0.010`、`HCE1 cos = 0.537`；
      - **纯 Rust 数值核验**：主链路喂给 `HCOM1` 的 `rel_slots` 与 `z_seq` 在全部 4 条盲测样本上 `max_abs_diff = 9.9e-7 ~ 5.1e-5`（3/4 样本全头 `9.18e-6 ~ 1.50e-5`，仅近静止边界样本 `#3 id=4400` 辅助头 `inv_mv9` 因 `1/(w_sum+1e-4)` 放大 FP32 累加序差至 `1.24e-4`，全头 argmax 100% 一致）；实机纯 CPU 均耗 **`15.8–25.9 ms / 0.20s` 子句**。
    - **Part 2B — 纯净多句 `HCOM1` 推理脑（`hcom1_clause30_pure.hbrn`，`173,717` 参数 / `339.3 KB` FP16，零 Softmax / 防因果混淆 / 原生 `HCE1 v7` 文本子句混排）**：
      - 冻结 `hcw_clause30` 编码整条人类第一关连续流（`814` 个连续 `0.20s` 子句，仅 `2.7` 分钟游戏画面，`data/dd2_human_stream30.bin.gz`，`0.9s` 完成预编码），按每个场景末 18% 严格切分未见验证窗口，训练 `PureHCOM1ClauseBrain`（`scripts/train_pure_hcom1_clause30_a100.py`）；
      - **未见验证窗实测**：
        - 纯独立视觉（`VAL-SOLO`）：`mv9 = 38.9%`、`sk7 = 67.6%`、**`atk = 51.6%`**（零 `prev_act` 捷径）、**纯视觉自我卡死觉察 `stall = 93.9%`（末轮 `94.4%`）**、下一子句预测 `nextZ cos = 0.553`；
        - 原生混入 `HCE1 v7` 中文动作文本子句（`VAL+TEXT`）：`mv9 = 70.2%`、`sk7 = 80.7%`、`atk = 56.8%`（第 10 轮峰值 `mv9 = 93.5% / sk7 = 98.1%`，证明视觉子句与文本子句已在共享 `128D` 球面上直接打通）；
      - **纯 Rust 严格 `0-bit` 复验（同步修复导出时 `decays` buffer FP16 量化对齐）**：
        ```bash
        ./target_nes_train/release/examples/hermitcrab_dd2_visual_brain --verify-hbrn \
          checkpoints/nes_dd2_hermitcrab/hcom1_clause30_pure.hbrn \
          checkpoints/nes_dd2_hermitcrab/hcom1_clause30_pure.parity.bin
        # -> global_max_abs_diff=1.025e-5 | avg_cpu_latency=0.558 ms/clause | STATUS=0-BIT PASS!
        ```
    - **纯 CPU 零外挂 `30 FPS` 实机首测（`--play-pure-30fps`，零 `apply_cliff_safety` / 零 WRAM / 零文本提示 / 仅 2.7 分钟模仿、尚未做 RL 或暂停补课）**：
      - **实时性能**：本地 HX 370 纯 CPU 合计 **`16.0–26.3 ms / 0.20s` 子句（海马体 `15.8 ms` + `HCOM1` `0.21 ms`，超实时 `8×–12.5×`！）**；
      - **5 区域逐帧肉眼诚实复核（`checkpoints/nes_dd2_hermitcrab/pure30_live_eval/`）**：
        - `start`（48s）：零外挂自主向右推进至木箱区并主动出招 `63` 次，得分 **`000000 → 000140`**（`6/8` 血、`X3`）；
        - `1f`（36s）：自主从黄梯向右走入仓库迎战双紫衣女敌再杀回梯口，主动出招 `34` 次，得分 **`001440 → 001470`**（`7/8` 血、`X3`）；
        - `boss`（48s）：主动出招 `60` 次命中红甲 Boss Burnov（得分 **`005800 → 005810`**），扛住 48s 存活（`3/8` 血、`X3`）；
        - **诚实暴露的两处纯视觉短板（零外挂后真问题浮现）**：`3f` 起点停在梯子中部时一直尝试 `右+旋风脚` 未按 `上` 爬梯（`self_stalls = 180/180`，但模型自己 100% 察觉到卡死！）；`2f` 存档快照落在过场黑屏且随后无避崖外挂掉崖至标题画面（同样触发 `self_stalls = 176/180` 自我警报）——下一步只需在这套 100% 纯洁的 `30 FPS` 海马体 + `HCOM1` 底座上接入「`self_stall` 自动暂停求助 `HCE1` 文本指令 + 纯视觉在线自学习」，即可零作弊补齐爬梯与避崖能力。

11. **V6 第三步：静+动双通 `30 FPS` 视觉子句海马体（`HSEQW002` `756 KB`）+ 纯净多句 `HCOM1` 推理脑（`HBRN0002` `358 KB`）合龙实测（合计 `1.11 MB` FP16，零外挂 / 零 WRAM / 零 `apply_cliff_safety`）**：
    - **静+动双通视觉子句海马体（`scripts/train_hcw_clause30_dual_a100.py` → `hcw_clause30_dual.hseq`，`756.2 KB` FP16）**：
      - 在原 `30 FPS` 动态分支（`Y_C = (I - M_bg) G_k` + 反对称 `3×3` 点积 + `8×8` 有序折叠 → `4×64D` 动态槽）基础上，仅对每句末帧 `g_mid[:, -1]` 挂接超轻量静态空间语义分支（`CoordXY` + `sc4/sc5` → `4×4×96` 空间格 + `4×64D` 图内关系槽 `s_env` + 训练期 25% 掩码格 JEPA），统一输出 **`8×64D`（`4` 静态 + `4` 动态）视觉子句槽**与冻结 `HCE1 v7` 球面双向量（`z_static` + `z_dyn`）；
      - **严格未见盲测（`495` 帧静态未见 + `400` 段人类未见 `0.20s` 子句）**：
        - 静态图内语义：**`cliff = 91.9%`（末轮 `92.1%`，创历史新高！）**、**`vlossMAE = 0.222`（创历史最低！）**、`ladder = 79.4%`、`scene = 76.0%`（末轮 `76.6%`）、`enemy = 54.9%`、`lives = 100%`、**`HCE1 v7` 静态图文对齐 `cos = 0.902`**（诚实短板：未做 `hp<8` 类别加权，残血 `low±1 = 5.0%`）；
        - 动态图间运动：`BLIND_HUMAN mv9_wm = 55.4%`（反超纯动态版 `53.7%`）、`rev_act = 77.8%`、`walk = 70.8% (blkF1=0.71/0.80)`；
      - **纯 Rust `0-bit` 复验（`--verify-hseq2`）**：`core_max_diff = 3.627e-5`（全部静态头 `3.8e-6 ~ 6.2e-6`），**`STATUS = 0-BIT PASS!`**。
    - **纯净多句 `HCOM1` 推理脑（`scripts/train_pure_hcom1_dual30_a100.py` → `hcom1_dual30_pure.hbrn`，`357.6 KB` FP16，10 槽双层同构 `HcomV3Layer`）**：
      - 冻结双通海马体，联合训练三路纯视觉数据（`814` 条连续 `0.20s` 人类流 + `2,448` 条全关 `bc97` + `3,327` 条 Qwen4 常识/盲区教案，防因果混淆 + 原生 `HCE1 v7` 文本混排）；
      - **严格未见对比（相比仅动态版）**：
        - 纯独立视觉（`SOLO`）：流 `mv9` **`38.9% → 54.9%`（`+16.0%`！）**、`sk7 = 70.1%`、`atk = 41.9%`、`stall = 80.7% (末轮 86.1%)`、`nextZ = 0.624`；`bc97` `mv9 = 47.7% (末轮 49.6%) / sk7 = 61.5% (末轮 69.8%)`；`qwen4` 盲测 `rmv = 56.0% (末轮 60.2%) / ract = 69.9% (末轮 74.7%)`；
        - 原生混入 `HCE1 v7` 中文文本指令（`+TXT`）：**流 `mv9 = 96.1% / sk7 = 99.2% / atk = 100%`**、**`bc97` `mv9 = 91.4% / sk7 = 100%`**、自由中文建议 `qwen4 advice_zh` 使盲测 `rec_mv` 从 **`56.0% → 75.2%`（`+19.2%`）**；
      - **纯 Rust `0-bit` 复验（`--verify-hbrn2`）**：**`global_max_abs_diff = 2.503e-6` | `avg_cpu_latency = 0.437 ms/clause` | `STATUS = 0-BIT PASS!`**。
    - **纯 CPU 零外挂实机对比验收（`--play-pure-dual30`，零 `apply_cliff_safety` / 零 WRAM / 零 RL / 零文本提示，合计 `26.2 ms / 0.20s` 超实时 `7.6×`）**：
      - 逐帧肉眼复核（`checkpoints/nes_dd2_hermitcrab/dual30_live_eval/`）：
        - **`2f` 悬崖平台（重大突破）**：修复过场黑屏快照后，在**彻底无避崖外挂**下正面击杀二楼两名紫衣女敌，得分 **`003240 → 003890 → 004390`（`+1,150` 分、`8/8` 血、`X2`、0 Game Over）**，且海马体实机自报 `看懂: 二楼悬崖平台 梯在右 右崖危险`；
        - **`3f` 梯子→走廊（重大突破）**：不再死卡梯子，零外挂自主爬上白梯进入三楼走廊并向左推进至 `收费处` 迎战双绿裤壮汉，得分 **`004200 → 004280`（`+80` 分、`8/8` 血、`X1`）**，且实机自报 `看懂: 三楼走廊 梯在左 安全`；
        - **`start`**：出招 `88` 次把敌人打飞腾空，得分 **`000000 → 000130`**（`6/8` 血、`X3`）；
        - **诚实暴露的下一步优化靶点**：`1f` 进入仓库深处仅出招 `5` 次未回头爬黄梯且误将最右紫墙判作 `三楼走廊 右崖危险`；`boss` 扛住 `48s` 出招 `77` 次（`005800 → 005810`、`2/8` 血、`X3`）但尚缺在线试错/暂停补课与残血 `hp<8` 类别加权。

12. **V6 第四步：路线 A 纯视觉自试错 PPO（零 Qwen4 / 零 WRAM / 零 `apply_cliff_safety` / 无损残血校准）**：
    - **残血读数无损校准（`hcw_clause30_dual.hseq`，`756.2 KB` FP16，不动 `rel_slots` 与 `z_static/z_dyn`）**：
      - 严格在内部验证集 `va_q` 上按类别加权微调线性读出头 `head_hp`（495 帧盲测全程隔离），未见盲测残血 **`low±1` 从 `5.0%` 飙升至 `80.0%`（精确命中 `75.0%`、总体 `95.4%`，创历史新高）**，本地 Rust `--verify-hseq2` 保持 **`core_max_diff = 3.627e-5`（`0-BIT PASS`）**。
    - **同步验证「`HCE1 v7` 中文听诊」与「Qwen4 真实局限」**：
      - 在 `--dual30-pause-repl`（零接管手柄、仅把中文句编入 `HCE1 v7` 喂给 `HCOM1`）全 5 区域 43 次暂停实测中，**`HCOM1` 对 `HCE1` 中文指令的零接管遵循率达 `219/224 = 97.8%`**；同时诚实发现 Qwen4 存在顺从寄居蟹错误猜测与格斗微操保守的局限，由此转向路线 A **不依赖 Qwen4 的纯视觉自试错 PPO**。
    - **8 轮纯视觉 `30 FPS` 自试错 PPO（`IT1 → IT8`，`scripts/ppo_hcom1_dual30_a100.py` + `scripts/run_dual30_ppo_loop.py`，冻结双通海马体、只微调 `358 KB` `HCOM1`）**：
      - 本地 12 核 HX 370 每轮并行跑 `24` 局反背板零外挂探索（`~5,300–6,080` 条 `0.20s` 子句 / `~60s` CPU），A100 强 KL 锚定更新仅 `7–12s`/轮，全 8 轮 `old_logp` 位级误差 `5.98e-7 ~ 6.98e-7`；
      - 第 4 轮后人工复盘抓出并修复纯像素白闪误触静态马路白虚线的奖励 Bug，升级为**帧间瞬时差分白闪**（`本帧≥240 && 上帧<190`）续训 `IT5 → IT8`；
      - **全能冠军 `hcom1_dual30_rl_it8.hbrn`（`357.6 KB` FP16，零外挂 5 区域实机肉眼复核，`dual30_rl_eval_it8/`）**：
        - **5 区域合计仅掉 `1` 命（`0` Game Over，`start/1f/3f/boss` 全部 `X3` 满命！）**：
        - **`start`（48s）**：**`000000 → 001260`（`+1,260` 分，`9.7×` 基线 `000130`！`7/8` 血、`X3`）**——零外挂清光街头首波敌人、**自己绕过「洗车」大木箱闯入铁丝网小巷继续杀敌**；
        - **`2f`（40s）**：**`003240 → 004530`（`+1,290` 分、`8/8` 满血、`X2`）**——零避崖外挂清光二楼并推进至 **2F→3F 白梯正下方**；
        - **`3f`（40s）**：**`004200 → 004330`（`+130` 分、`7/8` 血、`X3` 满命）**——稳穿 `女→男→收费处` 并精准对准 **3F→4F 天台白梯**（`IT4` 阶段已实机爬上天台 `门面出租` `004470`）；
        - **`1f`（40s）**：**`001440 → 001480`（`+40` 分、`7/8` 血、`X3`、`atks 5→26`）**；
        - **`boss`（48s）**：`IT8` `005800 → 005820`（`X3`、`0` 掉命）；同步保留 **`IT7`（`hcom1_dual30_rl_it7.hbrn`）** 在天台 Boss 战打出 **`005800 → 006320`（`+520` 分、`X3` 满命）**。
      - **纯 Rust 严格 `0-bit` 复验**：
        ```bash
        ./target_nes_train/release/examples/hermitcrab_dd2_visual_brain --verify-hbrn2 \
          checkpoints/nes_dd2_hermitcrab/hcom1_dual30_rl_it8.hbrn \
          checkpoints/nes_dd2_hermitcrab/hcom1_dual30_rl_it8.parity.bin
        # -> global_max_abs_diff=1.192e-6 | avg_cpu_latency=0.330 ms/clause | STATUS=0-BIT PASS!
        ```
    - **长程教练专项加练（`IT9 → IT14`，以 `IT8` 为 KL 锚点、放开 6 路 `600` 子句 Boss 局 + 2 路 `480` 子句街头一镜到底连贯局，零 Qwen4 / 零 WRAM / 零外挂）**：
      - **历史性里程碑 — 纯净 `30 FPS` 视觉子句架构单杀第一关 Boss 进入第二关（`hcom1_dual30_rl_it11.hbrn`，`357.6 KB` FP16，`--verify-hbrn2` `6.437e-6` `0-BIT PASS`）**：
        - **`boss`（长程实测，`dual30_rl_eval_it11/dual30_boss_end.png`）**：肉眼铁证——**零外挂、零 Qwen4 单杀红甲 Boss Burnov 并成功进入第二关（`PH·1` 绿夜直升机坪，得分 `005800 → 007370` `+1,570` 分、`8/8` 满血，新关双敌已刷出！）**；中段 `dual30_boss_mid.png` 即已零死（`X3`）打出 `006870`；
        - **`1f`**：`001440 → 001970`（`+530` 分、`X3` 满命击杀紫衣女敌并站回黄梯正下方）；`start`：`000730`（`7/8` 血、`X3`）；
      - **连贯推图与高分对照里程碑**：
        - **`IT9`**（`hcom1_dual30_rl_it9.hbrn`，`0-BIT PASS = 2.623e-6`）：从 `start`（街头 `000000`）零外挂一镜到底绕过木箱、穿过小巷**直接走入一楼仓库（`000600`、`6/8` 血、`X3` 满命）**；
        - **`IT14`**（`hcom1_dual30_rl_it14.hbrn`，`0-BIT PASS = 2.015e-6`）：`1f` 全清首波双紫衣女敌冲至 **`002030`（`+590` 分、`X3` 满命刷出下一波敌人）**、`boss` 打至 **`006840`（`+1,040` 分、`X2`）**；
      - **诚实权衡**：`IT9–IT14` 因将 `6/12` 路探索集中在 `boss`、`2f/3f` 仅占 `1/12`，导致 `IT11/IT14` 在 `2f/3f` 上过于激进而出现掉命；因此保留 **`IT8` 为「5 区域零 Game Over 稳态全能版」**、**`IT11` 为「纯净 `30 FPS` 单杀 Boss 通关版」**（下一步仅需均衡 `2f/3f` 与 `boss` 采样比例即可把二者合一）。

13. **V6 第五步：`HCOM1-Cluster` 稀疏 `ReLU²` 自发权重簇 + 视觉 `8` 槽注意力聚焦（`HBRN0003`，`417.5 KB` FP16，零 Softmax / 零路由标签 / 零 Qwen4 / 零外挂）**：
    - **架构升级（`scripts/train_hcom1_cluster_a100.py` + `scripts/run_cluster30_loop.py`）**：
      - 在共享 `358 KB` `HCOM1` 底盘上仅增加 **`+60 KB` FP16**，引入 `K = 4` 个原生 **稀疏 `ReLU²` 权重簇**（无关簇激活值与梯度严格为 **`0.00`**，彻底消除 Boss 与 2F/3F 窄台之间的灾难性覆盖）：
        - **前段（`act_layer` 之前）**：被唤醒簇输出 `8` 槽视觉聚焦倍率 `g_slot ∈ (0, 2)` 重加权 `4` 静态 + `4` 动态槽；
        - **后段（`act_layer` 之后）**：被唤醒簇叠加低秩 `rank=24` 稀疏 `ReLU²` 行为/策略增量（类似轻量化非稀释 MoE-FFN）。
      - **全程零人工场景标签给路由器**：仅靠通用无监督自组织正则（batch 均衡 + 原型键准正交 + 单样本锐化）+ 4 轮均衡 5 区域纯视觉 PPO（`CL1 → CL4`），全轮 `old_logp` 误差 `~1.0e-6`。
    - **端到端自发聚类热力实测（完全未喂任何场景/Boss 标签！）**：
      - **`CL2`**：`boss` 上 **`C0 = 51.3%`**（`C0+C1 = 78.5%`），回到 `3f` 窄走廊 **`C0` 自动熄灭至 `0.5%`**、切回 `C2 = 48.8%`；单样本实测已出现 `[0.00, 0.00, 1.00, 0.00]`、`[0.76, 0.00, 0.00, 0.23]` 等严格零稀释稀疏激活；
      - **`CL4`**（`rew_sum = +513.2`，创全周期最高总回报！）：`start` 主用 `C2=44.4%`、`1f` 主用 `C2=53.2%`、`2f` 主用 `C1=34.6%/C2=34.6%`、`3f` 主用 `C3=44.5% (C0=8.2%)`、`boss` 主用 **`C0=40.5%`**（较其他区域高 `3–5×`）。
    - **单份权重全能冠军 `hcom1_cluster30_rl_it4.hbrn`（`417.5 KB` FP16，零外挂 5 区域长程肉眼复核，`cluster30_eval_it4/`）**：
      - **`start`（96s）**：**`000000 → 002510`（`+2,510` 分，翻倍刷新历史纪录、`6/8` 血、`X3` 零死，全清街头+小巷！）**；
      - **`boss`（130s）**：**`005800 → 007490`（`+1,690` 分、`5/8` 血、`X2` 余命，零外挂单杀红甲 Boss Burnov，独站空天台 `门面出租` 门前！）**；
      - **`2f`（64s）**：**`003240 → 004540`（`+1,300` 分、`7/8` 血、零避崖外挂清敌抵 2F→3F 白梯；`CL2` 更达 `004620` `X3` 零死历史新高！）**；
      - **`1f`（64s）**：**`001440 → 001960`（`+520` 分、`4/8` 血、`X3` 零死）**；
      - **诚实短板**：`3f` 中段打至 `004380 (8/8, X2)` 后在末段 `312/320` 失误全灭；且前段 `8` 槽聚焦倍率目前因学习率偏保守仅拉开到 `0.99×–1.03×`（后续可提高 `cluster_slot_focus` 独立学习率进一步放大聚焦反差）。
    - **纯 Rust 严格 `0-bit` 复验**：
      ```bash
      ./target_nes_train/release/examples/hermitcrab_dd2_visual_brain --verify-hbrn3 \
        checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it4.hbrn \
        checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it4.parity.bin
      # -> global_max_abs_diff=3.815e-6 | avg_cpu_latency=0.474 ms/clause (实机 0.24 ms/句!) | STATUS=0-BIT PASS!
      ```

14. **V6 第六步：`CL37 → CL80` 跨句直接相减 + `HBRN0004` 纯生物突触疲劳对角自抑制算子（`418.0 KB` FP16，远端 201 A100 训练 + 本地纯 CPU `0-BIT` 验真，详见 [HANDOFF_20261230_DD2_HBRN0004_CL37_CL80.md](HANDOFF_20261230_DD2_HBRN0004_CL37_CL80.md)）**：
    - **实机诊断与核心修复（`CL37 → CL56`）**：
      - 新增只读 `--diag-ladder-stall` 定位 `CL36` 梯顶卡顿真因（折返镜头 `d0=100` 视角混叠 + 活敌软锁梯），彻底修复 `cluster_slot_focus` 无界爆炸（`±17.99 → ±1.22`）、`build_all_cps` 开机随机 WRAM 误抓标题、`seen_floors` 跨楼层好奇心泄露，升级 `HRLD3002` 真实接入 `prev_a16` 并搭建跨平台远端 A100 脚本 `scripts/run_stage1_remote_a100.py`（严禁使用本地 GPU）。
      - **`CL46`**：全程抗扰 `--eval-stage1-clear` 首次 **2/3 路突破 `1F` 登上 `2F`**（`pert_j11` 抵 `2F→3F` 白梯脚 `8/8` 满血）；**`CL48`**（纯无监督）：`2f` 创新高 `004870 (6/8 X2)` 零掉崖；**`CL50`**：**`236` 句（`47.2s`，比 `CL34` 快 `2.2×`）零死满血 `8/8 X3` 速杀 Boss 进 Stage 2 `PH·1`**（`0-BIT PASS 4.292e-6`）；**`CL55`**（纯无监督）：rollout 总回报创全周期新高 **`+2,140.4`**（`MAJOR_FLOORS=47, STAGE2_CLEARS=1`）。
    - **跨句直接相减检测 + `HBRN0004` 对角自抑制习惯化算子（`CL57 → CL80`，`418.0 KB` FP16，仅 `+0.5 KB`）**：
      - 针对单句差分与短记忆指数平均无法察觉跨句重复的本质瓶颈，在 Rust 侧实现未归一化静态槽相减 `d_env` + `16×12` 前景局部峰值差门控 `max_cell_diff >= 0.068`（将 Boss 锁屏误触率从 `48.5%` 砍至 `18.5%`）+ `10` 步宽限期，并在大脑侧新增严格非正对角自抑制算子 `hab_mv/hab_sk`（`off-diag == 0.0`，只疲劳当前空转动作通道，绝不向 `下/左下` 注入跨通道偏置，正常步 `hab16 == 0` 严格无损）。
      - **`CL73 → CL80`（8 轮全 `0-BIT PASS`）**：**`5/8` 轮单区通关 Boss 进 Stage 2**，其中 `CL76 / CL77 / CL78` 连续 3 轮命中 **`236` 句（`47.2s`）`8/8 X3` 零死进 Stage 2 `PH·1`**；**`CL74 pert_j11`、`CL76 pert_j23`、`CL78 pert_j11` 三次从 `000000` 抗扰突破 `1F → 2F` 并爬至 `2F→3F` 白色梯子最顶格（`8/8` 满血）**；**`CL79`**（纯无监督）首创单轮 rollout **`STAGE2_CLEARS=2`、`+2,000.9`**；**`CL80`**（纯无监督）`--eval-stage1-clear` 3/3 全部 `X3` 零死活满 1800 句。
      - **纯 Rust 严格 `0-bit` 复验**：
        ```powershell
        .\target_nes_train\release\examples\hermitcrab_dd2_visual_brain.exe --verify-hbrn3 `
          checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it78.hbrn `
          checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it78.parity.bin
        # -> global_max_abs_diff=2.861e-6 | avg_cpu_latency=0.178 ms/clause | STATUS=0-BIT PASS!
        ```

15. **V6 第七步：`Eye v3 (HSEQW003)` + `GramNestedV (HBRN0005)` + `EpisodicOutcomeMemory` 长记忆上下文（`HBRN0006` · `CL81 → CL140`，详见 [HANDOFF_20261231_EYE_V3_LTM_CL140.md](HANDOFF_20261231_EYE_V3_LTM_CL140.md)）**：
    - **`GramNestedV`（`scripts/bench_v_conflict_nested_v.py` + `HBRN0005`）**：零 Softmax 有符号调和交集 $e_B = A \cap C$ 与补集 $e_D = (A \cup C)\setminus B$ 写入 $V$ 池（1-hop `100% / +0.995`，2-hop `+0.934`，旋转 $O(64)$ `+0.874`）；
    - **`HCW-Clause30 v3` 对象槽位视觉海马体（`HSEQW003`，`988.5 KB` FP16，`scripts/train_hcw_clause30_v3_a100.py`）**：`15×16 ReLU²` 4 对象槽定位（`Self / NearestEnemy / Ladder / Cliff`），严格独立局盲测 `BLIND_OBJ`（901 帧）达 `scene=92.7%` / **`ladder=98.0%`** / **`cliff=99.9%`** / `enemy=73.5%` / `hp low±1=89.1%`，原冻结 `BLIND_QWEN` 敌人定位暴涨 `52.3% → 63.8% (+11.5%)`，Rust `--verify-hseq2` `core_max_diff = 2.240e-5`（`0-BIT PASS`）；
    - **`EpisodicOutcomeMemory` + `HBRN0006`（`503.6 KB` FP16）**：256 节点光照不变空间指纹 `room_sig[576]` + 语义 `z_static[128]` 双键情景得失账本 + 第 14 槽 `ROLE_HISTORY_DONE` + 超线性 `ReLU²` 无效确信度 `ltm_bad + 0.35*ReLU(ltm_bad-2.0)²` + 40 句零进展回溯审计（`HRLD3003`），彻底消灭 `2F→3F` 锁梯死锁（`CL136/138/140` 全部 `0/3` 死锁）；
    - **截屏实测里程碑（全部 `0-BIT PASS < 1.5e-5`）**：
      - **`CL122_ltm0`**：零样本从起点 `000000` 自主连打至 **3F「男/女」走廊（`003540 8/8 满血`）**；
      - **`CL131`**（纯无监督 `cs_w=0.000`）：rollout 总回报首次破两千达 **`+2,009.7`**（废步降 67% 至 `708`、`MAJOR_FLOORS=52`、`STAGE2_CLEARS=1`）；
      - **`CL138`**（`0-BIT PASS = 5.722e-6`，`0.316 ms` CPU）：全 5 区零阵亡（`2F=004970 8/8`、`3F=004340 8/8` 抵天台梯口）+ **历史最快 `283` 句（`56.6s`）`8/8 X3` 零死单杀 Boss 进第二关 `PH·1`（`006920`）**；
      - **`CL140`**（纯无监督 `cs_w=0.000` 末轮，`0-BIT PASS = 1.001e-5`）：`3/3` `MAJOR_FLOORS=5` 零死锁。
    - **回家续训（`CL141 → CL148`）**：见 [HANDOFF_20261231_EYE_V3_LTM_CL140.md](HANDOFF_20261231_EYE_V3_LTM_CL140.md) 第 4 节一键 Windows/Linux 复验与远端 A100 续训命令。
