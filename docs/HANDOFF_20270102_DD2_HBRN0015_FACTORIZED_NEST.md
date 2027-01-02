# 双截龙 2 · `HBRN0015` 因式分解嵌套算子（`ax + bx → (a+b)x`）里程碑交接报告

> **日期**：2027-01-02  
> **架构突破**：在**零新增参数（仍为 `992.9 KB FP16`，纯 CPU `0.305 ms/clause`，严格 `0-BIT PASS`）**约束下，将 `HBRN0014` 的打包式嵌套升级为 **「公因式底座 $X_{\text{base}}$ + 净焦点算子 $F_{\text{net}}$（`a+b`）」因式分解嵌套算子（`HBRN0015` / `HBRNP013`）**：  
> 1. **逐行 `ReLU²` 自动提公因式**：$\gamma_r = \text{ReLU}(\langle X_a[r], X_b[r]\rangle / (\|X_a[r]\|\|X_b[r]\|))^2$，$X_{\text{new}}[r] = \gamma_r(w_a X_a[r] + w_b X_b[r])$，在严格未见盲测 `cluster30_s1_it241.bin` 上自动剥离 **`93.2%`** 静态重复结构 $x$；  
> 2. **对称净和 $(A+B)$ + 反对称顺序 $(A-B)$ + 非交换对易子分解 + Haar 去成分减法逆推**：严格盲测 64 路离散词向量 Top-1 还原精度 **Depth-1 `99.4% → 100.0%`（余弦 `0.9986`）**、**Depth-2 `63.9% → 92.2%`（暴涨 `+28.3%`！余弦 `0.9938`）**、**Depth-3 `45.6%`（余弦 `0.9835`）**；  
> 3. **4 头零 Softmax 拆分聚焦注意力**：Head 0–1 **只读 `F_net`（100% 聚焦在 `a+b`）**、Head 2–3 读 `X_base`（共享结构底座 `x`），两个 32D 半空间独立归一化，彻底防止 95% 静态背景压垮 5% 关键变化信号；  
> 4. **世界算子全项目 blind 纪录全面刷新（`HBRN0015 v2`，8 包 241 组 `67,471` 未见 `S₀` 对）**：修复真 64D `xd_all` 与净化 86% 爬梯假 `is_zw` 标签后，物理预测误差 `phys` 暴降 **`6×`（`0.1166 → 0.0189`）**，2 步情境预测 **`h_sit_next_cos = 0.8569`（末轮零选优 `0.8668`）**、**`Same-S0` CF-Rank `80.2%`**（`term=97.6%`, `mult=96.7%`, `life=90.6%`, `hp=85.5%`）、**`zero_work AUROC = 0.957`**、**`breakthrough AUROC = 0.804`**。

---

## 1. 严格冻结盲测 A/B 总表（`HBRN0014` vs `HBRN0015`，全 `992.9 KB FP16`）

| 指标（严格未见盲测） | `HBRN0014 v6`（1/3 通关冠军） | `HBRN0015 v2` | **`HBRN0015 v4`（坏公因回溯）** |
| --- | :---: | :---: | :---: |
| 嵌套还原 Depth-1（余弦 / 64 路 Top-1） | `0.9964` / `99.4%` | **`0.9986` / `100.0%`** | **`0.9986` / `100.0%`** |
| 嵌套还原 Depth-2（余弦 / 64 路 Top-1） | `0.9885` / `63.9%` | **`0.9938` / `92.2%`** | **`0.9938` / `92.2%`** |
| 嵌套还原 Depth-3（余弦 / 64 路 Top-1） | `0.9772` / ~20% | **`0.9835` / `45.6%`** | **`0.9835` / `45.6%`** |
| 公因式剥离率 `CommonGamma` (D1/D2/D3) | `0.000` | **`0.924 / 0.932 / 0.932`** | **`0.924 / 0.932 / 0.932`** |
| 世界算子物理误差 `phys` | `0.116` | `0.0189` | **`0.0188`（降 `6×`）** |
| 2 步情境预测 `h_sit_next_cos`（Best / Last） | `0.815` / — | `0.8569` / `0.8668` | **`0.8745` / `0.8830`** |
| 2 步推演 `term` AUROC | — | `0.91` | **`0.970`** |
| `Same-S0` CF-Rank（未见 `S₀` 对） | `77.2%` (`48k`) | `80.2%` (`67.5k`) | **`80.9%` (`100.9k` 新纪录!)** |
| `life / term / mult / zero` CF-Rank | `93.0% / — / 91.4% / —` | `90.6% / 97.6% / 96.7% / —` | **`91.6% / 88.5% / 93.2% / 88.8%`** |
| `zero_work` / `breakthrough` AUROC | `0.90 / 0.78` | `0.957 / 0.804` | **`0.967 / 0.809`** |
| 难题本未解组（知难而退） | — | `14 / 241` | **`4 / 294`（`290/294` 已解！）** |
| PyTorch↔Rust `0-BIT PASS` / 纯 CPU 耗时 | `9.54e-6` / `0.293 ms` | `1.24e-5` / `0.305 ms` | **`3.81e-6 ~ 5.01e-6` / `0.292~0.295 ms`** |

---

## 2. 实机 4,500 句三随机种子实测总结（实话实说）

- **全项目史上首次纯视觉抗扰动 `2/3 STAGE2_CLEAR! PH·1` + `3/3` 全程零 Game Over（`HBRN0015 v6_nav`，`992.9 KB FP16`，`1.24e-5` `0-BIT PASS`，纯 CPU `0.291 ms/clause`）**：
  - `hbrn15_factor_v6_purewm.hbrn`（`4.14e-6` `0-BIT PASS`，`0.287 ms/clause`）：在 9 包 + `v15` 黄金包上压低 `head 1 (term)` 上游上限至 `0.26`，严格未见盲测 `91,405` 对达 `Same-S0 80.2%`（`life=90.6%`, `term=89.3%`, `mult=93.6%`, `zero=89.7%`, `zero_work AUROC=0.964`, 2 步 `term AUROC=0.957`, 难题本 `4/294`）；
  - `hbrn15_factor_v6_nav.hbrn`（`1.24e-5` `0-BIT PASS`，`0.291 ms/clause`，盲测快脑一致率 `92.8% / 96.1%`）：在规划器分母平滑（`min_life + 0.14`）+ `fast_deadly` 校准（`0.22/0.26`）下（`ab_desing_v6_nav`，`pw=0.65`）打出 **`2/3 STAGE2_CLEAR! PH·1` + `3/3` 零 Game Over**：
    - `clean_j0`：**`3,239` 句通关进第二关 `PH·1`（绿天际线），满血 `8/8`，`008220` 分（余 `X0`）**；
    - `pert_j23`：**`4,050` 句通关进第二关 `PH·1`（绿天际线），满血 `8/8`，`006950` 分（余 `X0`）**；
    - `pert_j11`：`4,500` 句零 Game Over，满血 `8/8`、保留 `X2` 余命（因 `B11` 1F→2F 梯子假 `vLife` 误报拖时）。
  - *诚实注记*：由于 `clean_j0 / pert_j23` 均以 `X0`（余 0 命）压线通关，在加入 `is_v15` 版本兼容分支后（保持旧版 `HBRN0014 v6` 严格 `1/3` 无回退），`v6_nav` 的 `pert_j23` 保持逐帧一致 `4,050` 句通关，而压线局 `clean_j0` 存在边界敏感性；因此下一轮 `HBRN0015 v8` 目标明确为**第一关完美化：宽余量 `3/3` 全通 + 留余命（`X1~X3`）**。
- **`HBRN0015` 本轮探索纪录（均 `0-BIT PASS`）**：
  - `hbrn15_factor_v7_{purewm,nav}.hbrn`（`4.29e-6` / `9.54e-6`）：修复纯因果 `L_dir_cons`（仅作用在 CF 实证致死动作 `ia`），10 包 `113,323` 对盲测 `79.5%`、`342/346` 组已解，旧规划器下创 **`12/12`（100%）零 Game Over**；
  - `hbrn15_factor_v1_pc.hbrn`（`pw=0.65`）：`clean_j0` 仅 **`2,292` 句满血 `8/8` 狂砍 `009460` 杀至 4F Boss 天窗前**；治好 4F 左崖 `R` 误报（精准抓 `LJK -> 0 (0.71 vs 0.17)`）；
  - `hbrn15_factor_v2.hbrn`（`pw=0.65`）：**首次实现 `3/3` 全程 4,500 句零 Game Over（余命 `X3 / X2 / X1`）**；`pw=0.50` 下 `clean_j0`（`005630` 满血）与 `pert_j23`（`003680`）双双推进至 4F `门面出租`；
  - `soup_50v1c_50v2c`（`6.68e-6` `0-BIT PASS`）：`clean_j0` 仅 **`2,386` 句砍下全项目历史最高分 `010460`（满血 `8/8`）** 抵达 4F `门面出租`；
  - **6×7 擂台赛（42 路并行 `HBRN0014 vs HBRN0015`）**：`HBRN0015` 拿下 7 个场景里的 5 个第一（包揽 `2F`、`4F 左`、`Boss` 前 3），其中 **`hbrn15_factor_v2_purewm` 在 `z_boss` 仅用 `415` 句斩杀 Boss Burnov 进 `PH-1`（余 `X1` 满血 `8/8` `006920`）**；唯一短板 `z_3f` 由 `HBRN0014 v6`（`X3` 满血零丢命 `800` 句直通 `PH-1`）夺冠并收入 `data/multiweight_zero_loss_v15.bin`（`26,370` 步零丢命黄金轨迹）；
  - **坏公因自动回溯（君子不立危墙之下）**：在 `examples/nes_dd2/hermitcrab_dd2_visual_brain.rs` 的 `--record-hazard-cf` 中落地纯时序两级回溯（`S_0 - 32` / `S_0 - 64`，零硬编码坐标/规则），5 个 `16/16` 全灭的 3F/4F/Boss 坏公因节点 **5/5 全部在回溯后找到零丢命脱险分支**；
  - **`hbrn15_factor_v4`（`5.01e-6` `0-BIT PASS`）与 `v5_nav4`（`1.24e-5` `0-BIT PASS`）**：合并 `v4 / v5_nav4` 共 **`14 / 15` 局 4,500 句全程零 Game Over**（`v4 pw=0.65` 三局 45 分钟仅丢 2 命余 `X2/X2/X3`），纯净快脑对齐 `v5_nav2`（`4.77e-6`）满血 `8/8`（`008720`）杀至 4F Boss 天窗前；
  - **下一步 `HBRN0015 v8`（第一关完美 `3/3` + 留余命）**：用全关实机 `pw=0.65` 升级版 `--record-hazard-cf`（含 `B11` 梯子与 4F Boss 坏公因回溯）+ 6 权重全场景零丢命擂台赛 `--record-multiweight-arena` 补课，融合高置信致命否决与零丢命黄金动作对齐快脑，专注把第一关打磨至宽余量 `3/3` 留余命。

---

## 3. 一键复验命令（Windows 纯 CPU）

```powershell
$bin = 'd:\project\bert-simple\target_nes_train\release\examples\hermitcrab_dd2_visual_brain.exe'
$rom = 'D:\enterpriseProject\nesRoms\roms\双截龙2 - 复仇 (简)'
$qarec = 'data\nes_traces\double_dragon_full_02.qarec'
$eye = 'checkpoints\nes_dd2_hermitcrab\hcw_clause30_v3.hseq'

# 1. 验证 HBRN0015 v4 / v5_nav2 / v5_nav4 0-BIT PASS (992.9 KB FP16, ~0.292-0.298 ms/clause)
& $bin --verify-hbrn3 checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v4_purewm.hbrn checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v4_purewm.parity.bin
& $bin --verify-hbrn3 checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v4.hbrn checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v4.parity.bin
& $bin --verify-hbrn3 checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v5_nav2.hbrn checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v5_nav2.parity.bin
& $bin --verify-hbrn3 checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v5_nav4.hbrn checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v5_nav4.parity.bin

# 2. 复测 HBRN0015 v4 (3/3 零 Game Over 余命 X2/X2/X3) & v5_nav2 (4F Boss 天窗 008720 满血)
& $bin --eval-stage1-clear $rom $qarec $eye checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v4.hbrn checkpoints\nes_dd2_hermitcrab\repro_hbrn15_v4_4500 4500 0.65
& $bin --eval-stage1-clear $rom $qarec $eye checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v5_nav2.hbrn checkpoints\nes_dd2_hermitcrab\repro_hbrn15_v5_nav2_4500 4500 0.80
```
