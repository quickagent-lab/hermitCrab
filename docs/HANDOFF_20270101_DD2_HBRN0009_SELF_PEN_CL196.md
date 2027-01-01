# 双截龙 2 · `HBRN0009` 视觉相减自惩戒 + 持续脱困里程碑交接（`CL181 → CL196`）

- **日期**：2027-01-01
- **核心模型**：`PureHCOM1ClusterBrain`（`HBRN0009`，`615.2 KB FP16`，`~0.24–0.27 ms/句` 纯 CPU Rust，零 Softmax、零 WRAM、零 `16×12` 马赛克、零 `ev5/ltm32`、零假楼层/假房间奖励）
- **归档权重（全部通过本地纯 CPU `--verify-hbrn3` 严格 `0-BIT PASS`）**：
  - `checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it194.hbrn`（`0-BIT PASS`，端到端 `pert_j23` 从 `000000` 首次打上 **Stage-1 Boss 屋顶 `B11`**，全 5 分区 100% 存活，`STAGE2_CLEARS=2`）
  - `checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it195.hbrn`（`0-BIT PASS`，`cs=0.000` 纯无监督刷新全项目最快 Boss 单杀纪录 **`264 [S2!]` = `52.8s`**，进 Stage 2 `PH-1` 时 **`X3` 满命 + `8/8` 满血**，`STAGE2_CLEARS=2`）
  - `checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it196.hbrn`（`0-BIT PASS`，`cs=0.000` 纯无监督，`2F` 滚动采样 **`2400/2400` 零死亡**，全 5 分区 100% 存活，`STAGE2_CLEARS=2`，在线 `breakout:futile = 3.05×`，`clean_j0/pert_j23` 均不再死挂梯顶）

## 1. 本阶段核心改动
1. **通用纯视觉相减自惩戒 + 持续脱困（`scripts/train_hcom1_cluster_a100.py`）**：
   - 基于连续视觉句相减 `||x[t] - x[t-1]||` 自动检测静止无效重复（`is_futile`）与后续 `1..14` 句内的持续换动作脱困（`is_breakout`），对无效重复动作施加直接自惩戒 `l_self_pen`、对成功换招推进施加正强化 `l_breakout`（并在无效/脱困步置 `kl_w = 0`，避免旧习惯拉回）。
2. **纯视觉锁梯反事实样本导出（`examples/nes_dd2/hermitcrab_dd2_visual_brain.rs --export-ladder-lock-lesson`）**：
   - 从真实 `CL178` 锁梯现场导出 `data/locked_ladder_counterfactual.bin`（`24 eps / 1,056 steps`），纯像素无 WRAM。

## 2. 关键实测指标（全部经 PNG 截图核验）
| 权重 | `cs_w` | `0-BIT` 最大误差 | 5 分区存活 (`start/1f/2f/3f/boss`) | 确定性 Boss | 在线 `STAGE2_CLEARS` / `2F` / `lives_drops` | `--eval-stage1-clear` 实图进展 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `CL192` | `>0` | `8.7e-6` | 稳健 | 存活 | `lives_drops=2`（历史最低） | `2F` 梯口（`003890`） |
| `CL193` | `>0` | `9.2e-6` | `480/320/320/320/650` (100%) | `650` 存活 | `breakout:futile = 3.0×` | — |
| **`CL194`** | `>0` | `9.5e-6` | **`480/320/320/320/650` (100%)** | `650` 存活 | **`STAGE2_CLEARS=2`**，`total_rew=+160` | **`pert_j23` 从 `000000` 打上 `3F (step1800)` → Boss 屋顶 `B11 (step2400, 004440)`**，延测至 `2673` 句（`1044` 击） |
| **`CL195`** | **`0.000`** | `8.9e-6` | 强击杀 | **`264 [S2!]` (`52.8s`, `X3 8/8`)** | **`STAGE2_CLEARS=2`**，`total_rew=+170`，`score_ticks=314` | `clean_j0` `1F` 满命 `X3 (003550)` 超时 |
| **`CL196`** | **`0.000`** | `1.13e-5` | **`480/320/320/320/650` (100%)** | `650` (`C0=83.6%`) | **`STAGE2_CLEARS=2`**，**`2F=2400/2400` (0 死)**，`breakout:futile=3.05×` | 不再挂梯顶：`clean_j0` `2F (003150 X2 8/8)`、`pert_j23` `2F (004840 X1 7/8)` |

## 3. 遗留根因与下一阶段方向
- 静态卡死自惩戒仅属**事后反射（撞顶才退）**，未在**梯子底下决定上梯前（`t_pre`）**抽出「**为什么无效**（这层怪未清 vs 已清）」的因果前置条件。
- 下一阶段：在 Rust 引擎实现**自动错题本倒带存档读档分支机（`--auto-counterfactual-replay`）**，从同一出错前节点 `S₀` 分叉跑多路对照实验，配合**更大窗口纯视觉 KV Cache（支持 256–512 句覆盖整层楼上下文）** + 同 `S₀` 组内「去成分找不同」前置条件对比，让大脑在行动前直接预判因果前置条件。

## 4. 本地纯 CPU 一键复验
```powershell
.\target_nes_train\release\examples\hermitcrab_dd2_visual_brain.exe --verify-hbrn3 checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it195.hbrn checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it195.parity.bin
.\target_nes_train\release\examples\hermitcrab_dd2_visual_brain.exe --play-pure-cluster30 "D:\enterpriseProject\nesRoms\roms\双截龙2 - 复仇 (简)" "data\nes_traces\double_dragon_full_02.qarec" "checkpoints\nes_dd2_hermitcrab\hcw_clause30_v3.hseq" "checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it195.hbrn" "checkpoints\nes_dd2_hermitcrab\cluster30_eval_it195" long
```
