# HermitCrab 双截龙 2（DD2）· `HBRN0009` 零手工事件纯视觉句子 KV Cache + 局部因果归因里程碑（`CL165 → CL180`）

> **日期**：2027-01-01  
> **状态**：**全部 `0-BIT PASS`（`4.7e-6 ~ 6.7e-6`，`0.238 ~ 0.273 ms/句`，`615.2 KB FP16`）**  
> **核心铁律**：100% 纯像素视觉句子、零 Softmax、零 WRAM、零 `16×12` 马赛克、零手工 HUD 事件框（`hp_drop`/`lv_drop`/`score`）、零假楼层/假房间代理奖、零手工 `ltm32` 桶、零 `gamma=0.96` 全局连坐。

---

## 1. 架构与范式演进（`HBRN0008 → HBRN0009`）

### 1.1 `HBRN0008`（`CL165 → CL172`）暴露的历史漏洞与教训
- 初版 4-Head ZERO-Softmax 关系 KV Cache（`149D`，带手工 `ev5`）在严格盲测 `it147–148` 上已取得 `LifeDrop AUROC = 0.864` / `Loop AUROC = 0.994`，`CL168` 从起点抗扰动登 `2F`，`CL169` 零掉崖打到 `2F→3F` 梯脚且满血（`004840`）并录得 `STAGE2_CLEARS=1`。
- 但逐帧核查 `CL172` 截图时暴露了旧训练环的 **3 个根因漏洞**：
  1. **`16×12` 马赛克假楼层奖励泄露**：`seen_floors`（`mf_cos < 0.20` 发 `+14.0 × 5`）与 `seen_rooms`（`+1.5 × 80`）把横向走过 `1F` 梯子钻进最右侧黄砖双门死胡同误判为“新楼层”，导致在 `1F` 观光赏钱高于过关大奖；
  2. **手工 HUD 像素框代替模型自学习**：`ev5` 与旧 `ltm32` 仍依赖外挂 `hp_lit_px` / `lives_rgb` / `score_rgb` 抠框；
  3. **`gamma=0.96` 倒灌 + `rz - rz.mean()` 串台**：将单一动作的假奖或失误连坐到前后几十句，并直接刷共享感知主干引起跨句遗忘。

### 1.2 `HBRN0009`（`CL173 → CL180`）彻底净化方案
1. **纯 `144D` 视觉句子 KV Cache（零 `ev5`、零 `16×12`、零 `ltm32`）**：
   - 每步仅缓存纯视觉关系三元组 `[x_a(64), dx = x_{t+1} - x_t (64), a16_exec(16)]`（`144D`，salience = `||dx|| >= 0.45`，32 近邻 + 32 显著驱逐）；
   - Rust 推理主链（`examples/nes_dd2/hermitcrab_dd2_visual_brain.rs`）在 `HBRN0009` 模式下完全跳过 `playfield_room_sig_16x12`、`seen_floors`、`seen_rooms`、`max_white_flash`、`bg_diff`、手工 `ltm32` 与 `ev5`，rollout `rew` 仅记录真实终局（`Stage 2` 过关 `+100` / `Game Over` `-10`）。
2. **零手工事件纯 `Game Over` 时间倒计时自监督（TTG）**：
   - 仅利用每局最终是否 `Game Over` 及距终局剩余句数（`p_fast` 2.4s + `p_slow` 9.0s，死得越快权重越高）+ `2F` 掉崖快死对照录像（`data/cliff_2f_counterfactual.bin`）；
   - **严格未见盲测 `it147–148`（`N = 18,268`，全程零 `hp_drop`/`lv_drop` 训练标签）实测**：
     - 冻结 `Eye v3` 整屏保真度线性探针：`lv_drop = 0.914`、`hp_drop = 0.824`、`score = 0.765`；
     - 纯 `144D` 零事件 `kv0` 盲测：**`LifeDrop AUROC = 0.850`**、**`MultiHit+ = 0.843`**、**`VisLoop = 0.897`**；
     - 自发涌现单调危险层级：`Safe (-0.114) < 1Hit (-0.095) < Multi (-0.090) << LifeDrop (+0.326)`；
     - 4 头全活 `[1.00, 1.00, 0.99, 1.00]`，多尺度跨度 `[4.0, 4.4, 5.9, 30.7]` 句，`kv_g` 自发张开至 **`+0.647 ~ +0.656`**。
3. **局部因果归因（零 `gamma=0.96` 连坐、零 `rz - rz.mean()` 串台）+ 冻结共享感知主干**：
   - `GoalOp` 仅由纯净第一关正向前进视觉链 + 真实 `Stage 2` 过关 vs 自博弈纯视觉重访死路训练（`1F` 黄砖死胡同划入负例 `D`）；
   - `compute_local_causal_adv` 仅对触发 `p_ttg` 骤升的前几句、陷入/跳出纯视觉重访的局部句、以及沿干净 `GoalOp` 安全推进的局部句施加归因，无关中性句子梯度严格为 `0`；
   - PPO 冻结感知主干（`vis_* / think_layer / goal_core`），高学习率更新 KV Cache + 稀疏 `ReLU²` 权重簇 + `GoalOp` 桥接层。

---

## 2. 已归档 `0-BIT PASS` 冠军权重（`HBRN0009`，`615.2 KB FP16`）

| 权重 | 模式 | 位级最大误差 / CPU 耗时 | 实机与截图实测表现 |
| --- | --- | --- | --- |
| `hcom1_cluster30_rl_it176.{hbrn,parity.bin,pt}` | 在线闭环 (`cs=0.008`) | `4.783e-6` / `0.245 ms` | Rollout `STAGE2_CLEARS=1`；`2F 320/320`；Boss `C0=91.9%` `650/650`；全关 `pert_j23` 从 `000000` 清 `1F` 爬上 `2F` 零掉崖一路推进至 **`2F→3F` 梯顶（`X2, 7/8 HP, 002140`）** |
| `hcom1_cluster30_rl_it178.{hbrn,parity.bin,pt}` | 在线闭环 (`cs=0.004`) | `5.156e-6` / `0.258 ms` | Rollout `STAGE2_CLEARS=1`；`2F 320/320`；Boss `C0=85.1%` `650/650`；全关 `pert_j23` 从 `000000` 零掉崖满血推进至 **`2F→3F` 梯顶（`X2, 8/8 HP, 001980`）**，`clean_j0` 直爬 `1F→2F` 梯顶（`X3, 002160`） |
| `hcom1_cluster30_rl_it180.{hbrn,parity.bin,pt}` | **纯无监督 (`cs=0.000`)** | `5.960e-6` / `0.238 ms` | **纯无监督零外挂单杀 Boss Burnov 真正进入 Stage 2 `PH-1`（`clauses=587 [S2!], 007020, X2, 8/8 HP, C0=78.8%`）**；全关 `pert_j23` 从 `000000` 零掉崖打到 `2F` 蓝门（`004000, 6/8 HP`） |

---

## 3. 下一阶段目标（`CL181+`：内在自我惩戒 + 锁梯反事实对比）

截图确认当前全关 `0/3 → 3/3` 仅剩最后一个共性卡点：`CL176/CL178` 均已零掉崖抵达 `1F→2F` 或 `2F→3F` 梯顶，但因当前层仍有残余敌人导致游戏锁死梯顶，人物持续按「上」挂满 480s。下一阶段将引入通用的**相减识无效 → 内在自我惩戒（`l_self_pen`）**（连续执行同一动作但 `x_{t+k} - x_t ≈ 0` 时直接自我抑制该无效动作并强化破局换招）+ 锁死梯顶纯视觉反事实对比课程，继续冲刺全关 `3/3` 抗扰动通关。

---

## 4. 一键纯 CPU 复验命令

```powershell
$vbin = "d:\project\bert-simple\target_nes_train\release\examples\hermitcrab_dd2_visual_brain.exe"
# 1. 位级一致性 0-BIT PASS 校验 (CL180)
& $vbin --verify-hbrn3 checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it180.hbrn checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it180.parity.bin
# 2. 五区纯视觉实机评测 (含 CL180 Boss 单杀进 Stage 2!)
& $vbin --play-pure-cluster30 "D:\enterpriseProject\nesRoms\roms\双截龙2 - 复仇 (简)" data\nes_traces\double_dragon_full_02.qarec checkpoints\nes_dd2_hermitcrab\hcw_clause30_v3.hseq checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it180.hbrn checkpoints\nes_dd2_hermitcrab\cluster30_eval_it180 long
```
