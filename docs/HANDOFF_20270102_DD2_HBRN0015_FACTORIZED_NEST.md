# 双截龙 2 · `HBRN0015` 因式分解嵌套算子（`ax + bx → (a+b)x`）里程碑交接报告

> **日期**：2027-01-02  
> **架构突破**：在**零新增参数（仍为 `992.9 KB FP16`，纯 CPU `0.305 ms/clause`，严格 `0-BIT PASS`）**约束下，将 `HBRN0014` 的打包式嵌套升级为 **「公因式底座 $X_{\text{base}}$ + 净焦点算子 $F_{\text{net}}$（`a+b`）」因式分解嵌套算子（`HBRN0015` / `HBRNP013`）**：  
> 1. **逐行 `ReLU²` 自动提公因式**：$\gamma_r = \text{ReLU}(\langle X_a[r], X_b[r]\rangle / (\|X_a[r]\|\|X_b[r]\|))^2$，$X_{\text{new}}[r] = \gamma_r(w_a X_a[r] + w_b X_b[r])$，在严格未见盲测 `cluster30_s1_it241.bin` 上自动剥离 **`93.2%`** 静态重复结构 $x$；  
> 2. **对称净和 $(A+B)$ + 反对称顺序 $(A-B)$ + 非交换对易子分解 + Haar 去成分减法逆推**：严格盲测 64 路离散词向量 Top-1 还原精度 **Depth-1 `99.4% → 100.0%`（余弦 `0.9986`）**、**Depth-2 `63.9% → 92.2%`（暴涨 `+28.3%`！余弦 `0.9938`）**、**Depth-3 `45.6%`（余弦 `0.9835`）**；  
> 3. **4 头零 Softmax 拆分聚焦注意力**：Head 0–1 **只读 `F_net`（100% 聚焦在 `a+b`）**、Head 2–3 读 `X_base`（共享结构底座 `x`），两个 32D 半空间独立归一化，彻底防止 95% 静态背景压垮 5% 关键变化信号；  
> 4. **世界算子全项目 blind 纪录全面刷新（`HBRN0015 v2`，8 包 241 组 `67,471` 未见 `S₀` 对）**：修复真 64D `xd_all` 与净化 86% 爬梯假 `is_zw` 标签后，物理预测误差 `phys` 暴降 **`6×`（`0.1166 → 0.0189`）**，2 步情境预测 **`h_sit_next_cos = 0.8569`（末轮零选优 `0.8668`）**、**`Same-S0` CF-Rank `80.2%`**（`term=97.6%`, `mult=96.7%`, `life=90.6%`, `hp=85.5%`）、**`zero_work AUROC = 0.957`**、**`breakthrough AUROC = 0.804`**。

---

## 1. 严格冻结盲测 A/B 总表（`HBRN0014` vs `HBRN0015`，全 `992.9 KB FP16`）

| 指标（严格未见盲测） | `HBRN0014 v6`（1/3 通关冠军） | `HBRN0015 v1` | **`HBRN0015 v2`** |
| --- | :---: | :---: | :---: |
| 嵌套还原 Depth-1（余弦 / 64 路 Top-1） | `0.9964` / `99.4%` | **`0.9986` / `100.0%`** | **`0.9986` / `100.0%`** |
| 嵌套还原 Depth-2（余弦 / 64 路 Top-1） | `0.9885` / `63.9%` | **`0.9938` / `92.2%`** | **`0.9938` / `92.2%`** |
| 嵌套还原 Depth-3（余弦 / 64 路 Top-1） | `0.9772` / ~20% | **`0.9835` / `45.6%`** | **`0.9835` / `45.6%`** |
| 公因式剥离率 `CommonGamma` (D1/D2/D3) | `0.000` | **`0.924 / 0.932 / 0.932`** | **`0.924 / 0.932 / 0.932`** |
| 世界算子物理误差 `phys` | `0.116` | `0.117` | **`0.0189`（降 `6×`）** |
| 2 步情境预测 `h_sit_next_cos`（Best / Last） | `0.815` / — | `0.820` / `0.820` | **`0.8569` / `0.8668`** |
| `Same-S0` CF-Rank（未见 `S₀` 对） | `77.2%` (`48k`) | `78.6%` (`56k`) | **`80.2%` (`67.5k`)** |
| `term / mult / life / hp` CF-Rank | `— / 91.4% / 93.0% / 82.2%` | `82.9% / 95.7% / 86.3% / 84.5%` | **`97.6% / 96.7% / 90.6% / 85.5%`** |
| `zero_work` / `breakthrough` AUROC | `0.90 / 0.78` | `0.918 / 0.800` | **`0.957 / 0.804`** |
| PyTorch↔Rust `0-BIT PASS` / 纯 CPU 耗时 | `9.54e-6` / `0.293 ms` | `7.63e-6` / `0.310 ms` | **`1.24e-5 ~ 1.72e-5` / `0.305 ms`** |

---

## 2. 实机 4,500 句三随机种子实测总结（实话实说）

- **当前实机通关冠军仍为已归档的 `HBRN0014 v6` / `v5_purewm`（`1/3 STAGE2_CLEAR! PH-1`）**。
- **`HBRN0015` 本轮实机表现（均为 `0/3` 通关，但打出多项历史新高并定位出最终单点）**：
  - `hbrn15_factor_v1_pc.hbrn`（`pw=0.65`）：`clean_j0` 仅 **`2,292` 句满血 `8/8` 狂砍 `009460` 杀至 4F Boss 天窗前**；治好 4F 左崖 `R` 误报（精准抓 `LJK -> 0 (0.71 vs 0.17)`）；
  - `hbrn15_factor_v2.hbrn`（`pw=0.65`）：**首次实现 `3/3` 全程 4,500 句零 Game Over（余命 `X3 / X2 / X1`）**；`pw=0.50` 下 `clean_j0`（`005630` 满血）与 `pert_j23`（`003680`）双双推进至 4F `门面出租`；
  - `soup_50v1c_50v2c`（`6.68e-6` `0-BIT PASS`）：`clean_j0` 仅 **`2,386` 句砍下全项目历史最高分 `010460`（满血 `8/8`）** 抵达 4F `门面出租`；
  - **看图锁定的最后单点根因**：在 4F `门面出租` 左崖最后 1 像素上，`HBRN0015` 的 `WorldOp` 每次都能精准喊出 `LJK/L -> 0 (pLife = 0.68 ~ 0.76 vs 0.15)`，但因 `score_cand` 把原地停步 `0` 的评分排在“向右远离悬崖 `R`”之前，角色被刹停在崖边最后 1 像素上原地不动，下一句稍有未否决的 `L` 或受击即坠崖。

---

## 3. 一键复验命令（Windows 纯 CPU）

```powershell
$bin = 'd:\project\bert-simple\target_nes_train\release\examples\hermitcrab_dd2_visual_brain.exe'
$rom = 'D:\enterpriseProject\nesRoms\roms\双截龙2 - 复仇 (简)'
$qarec = 'data\nes_traces\double_dragon_full_02.qarec'
$eye = 'checkpoints\nes_dd2_hermitcrab\hcw_clause30_v3.hseq'

# 1. 验证 HBRN0015 v2 与 v2_purewm 0-BIT PASS (992.9 KB FP16, ~0.305 ms/clause)
& $bin --verify-hbrn3 checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v2_purewm.hbrn checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v2_purewm.parity.bin
& $bin --verify-hbrn3 checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v2.hbrn checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v2.parity.bin

# 2. 复测 HBRN0015 v2 (3/3 零 Game Over 余命 X3/X2/X1) & v1_pc (clean_j0 2292 句 009460 杀至 Boss 天窗前)
& $bin --eval-stage1-clear $rom $qarec $eye checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v2.hbrn checkpoints\nes_dd2_hermitcrab\repro_hbrn15_v2_4500 4500 0.65
& $bin --eval-stage1-clear $rom $qarec $eye checkpoints\nes_dd2_hermitcrab\hbrn15_factor_v1_pc.hbrn checkpoints\nes_dd2_hermitcrab\repro_hbrn15_v1pc_4500 4500 0.65
```
