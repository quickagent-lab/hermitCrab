# HermitCrab NES 双截龙 2（纯视觉 `30-FPS` 双通道海马体 + 稀疏 `ReLU²` 权重簇大脑 `CL1 → CL36`）训练交接报告

> **交接日期**：2026-12-30  
> **架构路线**：`HCW-Clause30-Dual`（`HSEQW002`，`756.2 KB` FP16）+ `HCOM1-Cluster`（`HBRN0003`，`417.5 KB` FP16），**整套模型仅 `1.17 MB` FP16、`~26 ms / 0.20s` 句子纯 CPU 运行**。  
> **铁律自检**：100% 纯像素输入（零 WRAM 特征/零 WRAM 奖励）、零 Softmax、零 `apply_cliff_safety` / 零梯子悬崖硬编码覆盖、零 Qwen4 依赖、零场景路由标签（`4` 个权重簇完全自发涌现）、全权重本地纯 CPU **`0-BIT PASS (< 1e-4)`**。

---

## 1. 当前核心成果与已归档冠军权重（全部随本次提交入库）

所有核心权重与位级校验金标位于 `checkpoints/nes_dd2_hermitcrab/`（共约 `7.6 MB`，均已本地纯 CPU 验证 `0-BIT PASS`）：

| 组件 / 轮次 | 权重文件（含 `.hseq`/`.hbrn` + `.parity.bin` + `.pt`） | 体积 (FP16) | 位级误差 (`--verify-*`) | 核心实测表现（均已逐张肉眼看图验真） |
| --- | --- | --- | --- | --- |
| **冻结视觉海马体（双通道静态+动态 `30-FPS`）** | `checkpoints/nes_dd2_hermitcrab/hcw_clause30_dual.{hseq,parity.bin,pt}` | `756.2 KB` | **`3.627e-5` (`0-BIT PASS`)** | 每 `0.20s` 吃 `6` 帧 `30-FPS` 像素，输出 `4` 静 + `4` 动（去成分找不同）=`8×64D` 槽位 + 对齐 `HCE1 v7` 的 `z_static/z_dyn[128]`；盲测 `cliff=91.9%`、`ladder=79.4%`、`low_HP±1=80.0%`、`rev_act=77.8%` |
| **大脑 `CL4`（Boss 单杀锚点）** | `checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it4.{hbrn,parity.bin,pt}` | `417.5 KB` | **`3.815e-6` (`0-BIT PASS`)** | 首个权重簇 Boss 单杀版本：`boss=007490 (5/8 X2)` 击杀伯诺夫、`start=002510 (6/8 X3)`；用于导出 `6×` 扰动自博弈 Boss 回放锚点 |
| **大脑 `CL34`（最强 5 区全满贯 + 单杀通关冠军）** | `checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it34.{hbrn,parity.bin,pt}` | `417.5 KB` | **`3.517e-6` (`0-BIT PASS`)** | **纯无监督收尾（`cs_w=0.000`）**：PPO 总奖 **`+1,907.2` 历史最高**（`MAJOR_FLOORS=8`）；5 区贪心实测 **`0` Game Over**：`1f=002140 (7/8 X3)`、`2f=004560 (8/8 满血到白梯脚)`、`3f=004410 (8/8 X2 爬到 3F→4F 白梯顶格)`、**`boss=523 句 (104.6s) 单杀伯诺夫进入第二关 `PH·1` 绿夜停机坪（`007860`，`8/8` 满血 `X2`）**；抗干扰 `pert_j23` 从 `000000` 打穿 `1F` 折返抓上黄梯（`003360 7/8 X2`） |
| **大脑 `CL36`（最新续训前沿：已爬到 `1F→2F` 黄梯最顶格）** | `checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it36.{hbrn,parity.bin,pt}` | `417.5 KB` | **`3.576e-6` (`0-BIT PASS`)** | 修复折返爬梯 `min_up ≥ 240` 后首轮即生效：从 `000000` 一路打穿街头 + 双砖门死胡同，**自主折返左走找回 `B11` 黄梯并一路爬至最顶格（`2F` 紫色地板已在头顶卷出，`002330 7/8 X2`）**；`CL37` 采样已达 `MAJOR_FLOORS=6, rew=+1342.9` |
| **通用金标参考** | `checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_v0.parity.bin` | `18.7 KB` | — | `train_hcom1_cluster_a100.py --parity-ref` 使用的固定输入样本 |

---

## 2. 核心架构设计与创新（为什么有效）

### 2.1 视觉海马体：`HCW-Clause30-Dual` (`HSEQW002`)
- **输入**：连续 `0.20s` 内以 `30-FPS` 采样的 `6` 帧 `128×120` RGB 图像；
- **双通道分离**：
  - **静态空间通道（`4×64D`）**：提取背景布局、梯子、悬崖边缘、血条、Boss 形态（对齐 `HCE1 v7` 语义空间 `z_static[128]`）；
  - **动态去成分找不同通道（`4×64D`）**：对连续帧做 `frame[t] - frame[t-1]` 与高通门控抑制 `97%` 静态背景，只聚焦 `3%` 角色/敌人位移与出招运动（`z_dyn[128]`）；
- **保持冻结**：视觉海马体已经完成无损低血量校准（`low±1 = 80.0%`）与 Rust 位级对齐（`3.627e-5`），**下个 AI 无需重训视觉海马体**，专注迭代大脑 `HCOM1-Cluster` 即可。

### 2.2 算子大脑：`HCOM1-Cluster` (`HBRN0003`)
- **双层非交换算子主干**：`think_layer` + `act_layer`（严格零 Softmax、零盲残差）；
- **零标注自发涌现稀疏 `ReLU²` 权重簇（`K=4`, `rank=24`, 仅 `+60 KB`）**：
  - `q_ctx = smooth_unit(router_q(x_think))`
  - `a_c = ReLU(dot(q_ctx, smooth_unit(cluster_keys[c])) + cluster_bias[c])^2`（未命中簇严格 `0.00` 激活、零反向梯度干扰）
  - **前置 `8`-槽位视觉注意力再聚焦（Stage A）**：每个簇学出独立的静态/动态视觉槽位倍率 `g_s ∈ (0, 2)`，在 `act_layer` 之前实时调节眼睛看地形还是看敌人；
  - **后置低秩专家残差（Stage B）**：加权输出 `mv9`（9 方向）与 `sk7`（7 招式）。
- **零场景标签下真实涌现的分工结果（`CL10 → CL36` 稳定保持）**：
  - **`C0` = 天台 Boss 专属簇**：`boss` 段激活 **`52.8% – 77.7%`**（`CL35` 峰值 `77.7%`，`3f` 仅 `2%–8%`）；
  - **`C1` = `2F` 窄崖/梯子地形簇**：`2f` 段激活 **`41.4% – 62.6%`**，自动把静态地形槽位聚焦拉高到 **`1.20x – 1.30x`**；
  - **`C2` / `C3` = 街头与 `1F`/`3F` 群战簇**：`3f` 段动态槽位聚焦拉高到 **`1.22x – 1.28x`**。

### 2.3 纯像素无作弊强化学习信号（全部在 `hermitcrab_dd2_visual_brain.rs`）
1. **双层光照不变纯像素新楼层好奇心（`playfield_room_sig_16x12`）**：对主画面 `0..192` 下采样 `16×12` 并按通道做 z-score（对亮度/对比度扰动数学完全不变），`max_cos < 0.62` 奖 `+1.50`（水平卷轴推进，上限 `80`），**`max_cos < 0.30` 一次性重奖 `+14.00`**（实测跨楼层余弦 `1F↔2F=0.002`、`2F↔3F=0.029`、`3F↔4F=-0.124`，绝对不可刷分，零 WRAM）；
2. **Stage-2 绿夜天际线像素验收（`is_stage2_green_skyline`）**：已修正 NES 真实绿色 `(14, 137, 0)` 阈值（`g > 120 && g > r+60 && g > b+60 && green_px >= 900`），触发通关奖励 `+80.0`；
3. **抗干扰扰动（训练与评测全程开启）**：每局随机叠加起始帧抖动 + 线性亮度/对比度扰动（`gain ∈ [0.93, 1.07]`、`bias ∈ [-0.025, +0.025]`）；
4. **物理验真的偏位/死胡同折返爬梯常识包 + 自博弈 Boss 锚点（`--export-ladder-cs`）**：
   - 修复了之前 `up=120` 提前截断 bug（改用折返后现拍 `pre_climb_sig` + `min_up ≥ 240`），`8/8` 条折返轨迹（含 `1F` 最右双砖门紫斜墙死胡同 `234` 帧左走 + `240` 帧满爬登顶 `2F` 并左移避崖、`1F` 最左黄网折返、`2F→3F`、`3F→4F`）均经模拟器物理验真登顶并做 `6×` 扰动增强；
   - 与 `CL34` 自博弈 Boss 单杀样本共同构成 `data/stage1_master_v3_cs.bin`，PPO 中随轮次递减直至归零（最后 2 轮 `cs_w=0.000` 纯无监督自博弈）。

---

## 3. 诚实复盘：目前距离「抗干扰一局通关第一关」只差最后哪半步？

**现状**：
- **4 个分段能力已全部各自打通**：
  - `start → 1F`：抗干扰清穿街头 + 双砖门（`004210 X3` 零死）；
  - `1F → 2F`：`CL36` 已在从 `000000` 连打的 `clean_j0` 中**自主折返并爬到 `1F→2F` 黄梯最顶格（`2F` 地板已在头顶出现）**；
  - `2F → 3F`：`CL27` / `CL34` 在采样中已多次爬上 `3F`（`MAJOR_FLOORS=1..2`），`CL34` 贪心 `2f` 满血 `004560` 蹲在白梯脚；
  - `3F → 4F`：`CL34` 贪心 `3f` 满血 `004410 X2` 已爬到 `3F→4F` 白梯最顶格；
  - `4F Boss → Stage 2`：**`CL32` 与 `CL34` 均在贪心纯视觉实测中单杀伯诺夫进入第二关 `PH·1`（`007860 8/8 X2`）**。
- **尚未达成的目标**：`--eval-stage1-clear`（从 `000000` 开始 `3` 路抗干扰一气呵成连打到 Stage 2 `PH·1`）目前仍是 **`0/3`**。

### 下个 AI 接手后的 **3 个最高杠杆排查与突破点（按优先级排序）**

1. **【首要必查 · 5 秒验证】检查 `CL36` 停在 `1F→2F` 黄梯最顶格（`s1_clear_cl36/s1_clean_j0_end.png`）的精确原因！**
   - `CL36` 在 `clean_j0` 已经把 `2F` 紫地板卷出来了，**只差最后 ~10 像素登顶 `2F`**，且注意图中 `B11` 蓝色卷帘门仍是**关闭状态**！
   - 下个 AI 第一件事：打印 `CL36` `clean_j0` 第 `1600..1800` 句的 `(mv9, sk7, 玩家y/楼层)`（仅用于诊断，不喂模型），确认到底是：
     - **情况 A（只是 `CL36` 刚学 1 轮还差一点持续按 `上`）**：直接继续跑 `CL37 → CL42`（用已经生成的 `data/stage1_master_v3_cs.bin`）大概率 2–3 轮内就能一举冲上 `2F → 3F → 4F`！
     - **情况 B（`B11` 卷帘门未开 / 还有漏网小兵未触发导致 NES 游戏逻辑锁住黄梯顶端，或者爬上梯顶后立刻往左/下掉回来了）**：如果是卷帘门波次没清完，在 `start` 推进里确保触发并清空 `B11` 卷帘门刷出的 2 名敌人；如果是在梯顶停住/来回上下抖动，看下一点！

2. **【核心架构杠杆】把 `prev_a16`（上一步动作）与 `stall`（碰壁/无变化状态）真正喂进 `PureHcom1ClusterBrain`！**
   - **重要发现**：`HCOM1-Cluster` (`HBRN0003`) 的权重里**已经建好了 `act_in_proj(prev_a16)`（16D 上一动作编码）**，但当前 Rust 的 `run_rollout_cluster30_rl` 和 `run_eval_stage1_clear` 全都传的 **`zero_a16 = [0.0; 16]`**！
   - 导致贪心 `argmax` 一旦在空房或梯子某格陷入确定性不动点循环（例如原地跳踢砖墙、或在黄梯半山腰停住），因为看不到「我刚才连续 5 步按了同样的动作且画面没推进」，就死循环卡满 `1800` 步；而在随机采样（`temp=0.60`）里它却能轻松打破循环并爬上每一层！
   - **极低成本零作弊升级**：把 `prev_a16` 填成真实上一句 `(one_hot(mv9)[0..9], one_hot(sk7)[9..16])`（或在 `s_hist` 中保留最近动作编码 + 纯视觉 `stall` 指示位），连同轻量 `temp=0.25` 仅在连续 `stall >= 12` 时的自主脱困探索，能彻底根治确定性死循环！

3. **【防退化保护】保留 `CL34` 的 `2f` 稳健度与 `boss` 单杀能力**
   - `CL36` 虽然把 `1F` 爬梯拉到了最顶格，但 `2f` 贪心评测掉回 `22` 步（右崖失足）。原因：`stage1_master_v3_cs.bin` 的 `2f` 样本只有爬梯段、缺「`2F` 刚出生时立刻左走远离右崖 + 打完二楼小兵」的稳健片段。
   - **建议补强**：在 `--export-ladder-cs` 里顺手把 `CL34` 自己的 **`2f` 满血打穿片段（`004560 8/8`）** 与 **`boss` 523 句单杀片段（`007860 8/8 [S2!]`）** 一起作为自博弈精英锚点（Zero Human / Zero Qwen4），并用 `--ref-pt hcom1_cluster30_rl_it34.pt` 稳住 KL 锚点，就能同时保持 `1F` 满爬 + `2F` 零掉崖 + `3F` 登顶 + `Boss` 单杀！

---

## 4. 下个 AI 接手即跑：完整环境与复现命令

### 4.1 关键路径与两份 Rust 文件注意！
- **本地机器**：Linux（Ryzen AI 9 HX 370 12C/24T，32 GB RAM，纯 CPU Rust 采样/评测/位级验真，无本地 GPU/PyTorch）。
- **远程训练机（201）**：`root@10.10.10.201`，远程目录 `/root/hermitCrab_v2`，空闲 80GB A100 为 **`CUDA_VISIBLE_DEVICES=1`**。密码不写入仓库，运行自动化脚本前由环境变量注入：
  ```bash
  export HC_201_PASS='<询问用户或从当前会话获取的201密码>'
  ```
- **ROM 与录屏（仅用于构建检查点与物理验真，严禁作弊）**：
  - ROM：`'/home/goodtime/Downloads/QuickAgent-Retro-Games-FC-GBA/FC-NES/双截龙2 - 复仇 (简)'`
  - 人类 Stage-1 录屏：`data/nes_traces/double_dragon_full_02.qarec`
- **⚠️ Rust 编译铁律（两份独立文件，不是软链接！）**：
  - 仓库源码：`examples/nes_dd2/hermitcrab_dd2_visual_brain.rs`
  - Cargo 实际编译位置：`/home/goodtime/Documents/project/codex-workspace-mcp/crates/qa-plugin-nes/examples/hermitcrab_dd2_visual_brain.rs`
  - **每次改完仓库源码，必须先 `cp` 再 `cargo build`**：
  ```bash
  cp examples/nes_dd2/hermitcrab_dd2_visual_brain.rs \
     /home/goodtime/Documents/project/codex-workspace-mcp/crates/qa-plugin-nes/examples/hermitcrab_dd2_visual_brain.rs && \
  CARGO_HOME=/home/goodtime/Documents/project/codex-workspace-mcp/target/.cargo-home \
    cargo build --manifest-path /home/goodtime/Documents/project/codex-workspace-mcp/Cargo.toml \
    --offline --release -p qa-plugin-nes --example hermitcrab_dd2_visual_brain \
    --target-dir /home/goodtime/Documents/project/hermitCrab/target_nes_train
  ```

### 4.2 一键纯 CPU 位级验真 & 实机评测（复现 `CL34` / `CL36`）
```bash
VBIN=./target_nes_train/release/examples/hermitcrab_dd2_visual_brain
ROM='/home/goodtime/Downloads/QuickAgent-Retro-Games-FC-GBA/FC-NES/双截龙2 - 复仇 (简)'
QAREC=data/nes_traces/double_dragon_full_02.qarec
HSEQ2=checkpoints/nes_dd2_hermitcrab/hcw_clause30_dual.hseq

# 1. 位级一致性验收 (0-BIT PASS)
$VBIN --verify-hseq2 $HSEQ2 checkpoints/nes_dd2_hermitcrab/hcw_clause30_dual.parity.bin
$VBIN --verify-hbrn3 checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it34.hbrn checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it34.parity.bin
$VBIN --verify-hbrn3 checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it36.hbrn checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it36.parity.bin

# 2. 复现 CL34 5区全满贯 + 单杀 Boss 进入第二关 PH·1
$VBIN --play-pure-cluster30 "$ROM" "$QAREC" "$HSEQ2" \
  checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it34.hbrn \
  checkpoints/nes_dd2_hermitcrab/repro_cl34 long

# 3. 3路抗干扰全关连打评测 (clean_j0 / pert_j11 暗 / pert_j23 亮)
$VBIN --eval-stage1-clear "$ROM" "$QAREC" "$HSEQ2" \
  checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it36.hbrn \
  checkpoints/nes_dd2_hermitcrab/repro_s1_cl36
```

### 4.3 一键从 `CL36` 续训 `CL37 → CL42`（需设置 `HC_201_PASS`）
```bash
# 先确保 CL34/CL36 .pt 已在 201 对应目录（目前 201 上已有 it1..it36 全部 .pt）
HC_201_PASS='<password>' python3 -u scripts/run_stage1_clear_sprint.py \
  --start-round 37 --rounds 6 --skip-baseline \
  --init-hbrn checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it36.hbrn \
  --init-pt checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it36.pt \
  --ref-pt checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it34.pt \
  --cs-bin data/stage1_master_v3_cs.bin \
  --boss-anchor-hbrn checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it34.hbrn \
  --cs-weight 0.30 --cs-decay 0.68 \
  --temp 0.60 --lr 2.5e-4 --kl-coef 0.08
```
> **重要提醒**：`scripts/run_stage1_clear_sprint.py`、`scripts/train_hcom1_cluster_a100.py` 与 `examples/nes_dd2/hermitcrab_dd2_visual_brain.rs` 均已去敏并入库，下个 AI 接手后严禁在任何代码/文档中写死密码，也严禁放开任何 WRAM / 规则作弊。
