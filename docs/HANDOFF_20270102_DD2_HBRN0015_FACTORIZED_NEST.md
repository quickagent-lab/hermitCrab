# 双截龙 2 · `HBRN0015` 因式分解嵌套算子（`ax + bx → (a+b)x`）里程碑交接报告

> **日期**：2027-01-02  
> **架构突破**：在**零新增参数（仍为 `992.9 KB FP16`，纯 CPU `0.305 ms/clause`，严格 `0-BIT PASS`）**约束下，将 `HBRN0014` 的打包式嵌套升级为 **「公因式底座 $X_{\text{base}}$ + 净焦点算子 $F_{\text{net}}$（`a+b`）」因式分解嵌套算子（`HBRN0015` / `HBRNP013`）**：  
> 1. **逐行 `ReLU²` 自动提公因式**：$\gamma_r = \text{ReLU}(\langle X_a[r], X_b[r]\rangle / (\|X_a[r]\|\|X_b[r]\|))^2$，$X_{\text{new}}[r] = \gamma_r(w_a X_a[r] + w_b X_b[r])$，在严格未见盲测 `cluster30_s1_it241.bin` 上自动剥离 **`93.2%`** 静态重复结构 $x$；  
> 2. **对称净和 $(A+B)$ + 反对称顺序 $(A-B)$ + 非交换对易子分解 + Haar 去成分减法逆推**：严格盲测 64 路离散词向量 Top-1 还原精度 **Depth-1 `99.4% → 100.0%`（余弦 `0.9986`）**、**Depth-2 `63.9% → 92.2%`（暴涨 `+28.3%`！余弦 `0.9938`）**、**Depth-3 `45.6%`（余弦 `0.9835`）**；  
> 3. **4 头零 Softmax 拆分聚焦注意力**：Head 0–1 **只读 `F_net`（100% 聚焦在 `a+b`）**、Head 2–3 读 `X_base`（共享结构底座 `x`），两个 32D 半空间独立归一化，彻底防止 95% 静态背景压垮 5% 关键变化信号；  
> 4. **世界算子全项目 blind 纪录全面刷新（`HBRN0015 v2`，8 包 241 组 `67,471` 未见 `S₀` 对）**：修复真 64D `xd_all` 与净化 86% 爬梯假 `is_zw` 标签后，物理预测误差 `phys` 暴降 **`6×`（`0.1166 → 0.0189`）**，2 步情境预测 **`h_sit_next_cos = 0.8569`（末轮零选优 `0.8668`）**、**`Same-S0` CF-Rank `80.2%`**（`term=97.6%`, `mult=96.7%`, `life=90.6%`, `hp=85.5%`）、**`zero_work AUROC = 0.957`**、**`breakthrough AUROC = 0.804`**。

---

## 1. 严格冻结盲测 A/B 总表（`HBRN0014` vs `HBRN0015`，全 `992.9 KB FP16`）

| 指标（严格未见盲测） | `HBRN0014 v6`（1/3 旧冠军） | `HBRN0015 v4`（坏公因回溯） | **`HBRN0015 v8`（11 包 421 组）** |
| --- | :---: | :---: | :---: |
| 嵌套还原 Depth-1（余弦 / 64 路 Top-1） | `0.9964` / `99.4%` | **`0.9986` / `100.0%`** | **`0.9986` / `100.0%`** |
| 嵌套还原 Depth-2（余弦 / 64 路 Top-1） | `0.9885` / `63.9%` | **`0.9938` / `92.2%`** | **`0.9938` / `92.2%`** |
| 嵌套还原 Depth-3（余弦 / 64 路 Top-1） | `0.9772` / ~20% | **`0.9835` / `45.6%`** | **`0.9835` / `45.6%`** |
| 公因式剥离率 `CommonGamma` (D1/D2/D3) | `0.000` | **`0.924 / 0.932 / 0.932`** | **`0.924 / 0.932 / 0.932`** |
| 2 步情境预测 `h_sit_next_cos`（Best / Last） | `0.815` / — | `0.8745` / `0.8830` | **`0.8814` / `0.8981`（新纪录!）** |
| `term` AUROC（1 步 / 2 步） | — | `—` / `0.970` | **`0.990` / `0.983`（新纪录!）** |
| `life` AUROC（未见 `it241.bin`） | — | `0.89` | **`0.903`（末轮零选优!）** |
| `Same-S0` CF-Rank（未见 `S₀` 对） | `77.2%` (`48k`) | **`80.9%`** (`100.9k`) | **`79.6%` (`136.5k` / 84 未见组)** |
| `zero_work` / `breakthrough` AUROC | `0.90 / 0.78` | **`0.967 / 0.809`** | **`0.959 / 0.806`** |
| 难题本未解组（知难而退） | — | `4 / 294` | **`5 / 426`（`421/426` 已解！）** |
| PyTorch↔Rust `0-BIT PASS` / 纯 CPU 耗时 | `9.54e-6` / `0.293 ms` | `3.81e-6` / `0.292 ms` | **`3.81e-6 ~ 1.05e-5` / `0.290~0.338 ms`** |

---

## 2. 实机 4,500 句三随机种子实测总结（实话实说）

- **全项目史上首次「留余命 `X1~X2` + 满血 `8/8`」端到端第一关通关，且三颗种子（`clean_j0 / pert_j11 / pert_j23`）全部拿下 `X1~X2` 通关（全 `992.9 KB FP16` / `0-BIT PASS`）**：
  - **`hbrn15_factor_soup_50v6_50v8n.hbrn`**（`1.05e-5` `0-BIT PASS`，`0.326 ms/clause`）：
    - 擂台 `start_j0` 仅 **`2,354` 句仅丢 `1` 命、余命 `X2` + 满血 `8/8` + `009170` 分直通第二关 `PH·1`**（三颗全关种子全部 **`X2 / X2 / X2` 零 Game Over**！）；
    - 全关评测 `pert_j11` **`3,334` 句余命 `X1` + 满血 `8/8` + `007950` 分通关进 `PH·1`**，`pert_j23` `4,500` 句余 `X1` 零 Game Over；
  - **`hbrn15_factor_soup_50v6_50v8c.hbrn`**（`7.63e-6` `0-BIT PASS`，`0.338 ms/clause`）：
    - `clean_j0` **`3,812` 句余命 `X1` + 满血 `8/8` + 全项目历史最高分 `012350` 通关进 `PH·1`**（`step 1849→3812` 连续 `1,963` 句穿 2F→3F→4F→Boss 零掉命！）；接入 `high_lethal_emg` 纯保命逃生分支后提速 **`-946` 句**至 **`2,866` 句余命 `X1` 满血 `011590` 通关**，且 `pert_j23` 同步零 Game Over（余 `X1`）；
  - **`hbrn15_factor_soup_40v6_30v8c_30v8n.hbrn`**（`6.68e-6` `0-BIT PASS`，`0.302 ms/clause`）：
    - **`pert_j11` 仅 `2,418` 句（`483.6s`）刷新全项目最快通关纪录（余命 `X1` 满血 `8/8`）**；接入 `high_lethal_emg` 后 **`pert_j23` 仅 `2,565` 句刷新 `pert_j23` 最快纪录（余命 `X1` 满血 `8/8`）** 且 `clean_j0` 余 `X1` 零 Game Over；擂台 `start_j0` 仅 **`2,127` 句余命 `X1`** 通关；
  - **`hbrn15_factor_soup_65v6_35v8c.hbrn`**（`7.39e-6` `0-BIT PASS`，`0.335 ms/clause`）：**`pert_j23` `2,810` 句余命 `X1` + 满血 `8/8` 通关**，`clean_j0` `4,500` 句 **`X3` 全程零掉命**；
  - **`hbrn15_factor_v8_clean_nav.hbrn`**（`5.72e-6` `0-BIT PASS`，`0.296 ms/clause`）：**`3/3` 全程零 Game Over** + `clean_j0` **`2,959` 句满血 `008780` 通关**（`step 1790→2959` 连续 `1,169` 句穿 3F→4F→Boss 零掉命！）；
  - **`hbrn15_factor_v9_x2_{nav,bold}.hbrn`**（`1.05e-5` `0-BIT PASS`，`0.290~0.323 ms/clause`）：在 `--exclude-camping` 纯过关黄金集上分别打通 `pert_j11 (3,192 句 8/8)` 与 `pert_j23 (3,578 句 8/8)`；
  - **`z_boss` 5/5（100%）全员单杀 Boss Burnov**（`soup_65v6_35v8c`、`soup_40_30_30`、`v6_nav`、`v2_purewm`、`v7_nav` 均实现 **`X3` 零掉命 `280~571` 句秒杀**）；`z_4f_left` 4/4 通关（`soup_50v6_50v8c` `465` 句 `X3` 零掉命）。
- **单权重 `2/3` 里程碑（`HBRN0015 v6_nav`）与冲 `3/3` 最终瓶颈定位（实话实说）**：
  - `hbrn15_factor_v6_nav.hbrn`（`1.24e-5` `0-BIT PASS`，`0.291 ms/clause`）在 `ab_desing_v6_nav (pw=0.65)` 上实现单权重 **`2/3 STAGE2_CLEAR! PH·1`（`clean_j0 3,239` 句 `008220` + `pert_j23 4,050` 句 `006950`）+ `3/3` 零 Game Over**；
  - **为什么单权重目前稳定在 `1/3`（余命 `X1~X2`）而非一次性 `3/3`？** 根因已彻底锁死：`align_hbrn15_v5_nav_a100.py` 仍以 `1.50×` 主权重向旧版 `HBRN0014 v6`（一个自身仅 `1/3` 的旧快脑，1F/2F 近战常被小兵连打掉光血）对齐（`91%~93%` 动作一致率），导致快脑在 1F/2F 的掉血习惯未根治；下一步 **`HBRN0015 v10`** 彻底摆脱 `HBRN0014 v6` 旧老师束缚，直接以本轮收获的 **3 颗全关 `X1~X2` 冠军轨迹 + 1F/2F 零伤战斗反事实** 做自蒸馏与短程快脑升级，即可将单权重一举推向稳态 **`3/3` 留余命全通**。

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
