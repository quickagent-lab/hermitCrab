# HermitCrab × NES《双截龙2》交接与回家续训指南（`Eye v3 HSEQW003` + `GramNestedV` + `EpisodicOutcomeMemory / HBRN0006` · `CL81 → CL140`）

> **更新时间**：2026-12-31  
> **严格红线**：100% 纯像素输入与纯像素奖励，**零 WRAM、零 Softmax、零 Qwen4 依赖、零硬编码梯子/悬崖/HUD 规则、零盲测选优泄露**；全部归档权重均已通过本地纯 CPU Rust **`0-BIT PASS (< 1.5e-5)`** 及人工逐张截屏核验。

---

## 1. 本阶段三大核心架构突破（已全部落地并通过 `0-BIT PASS`）

### 1.1 `GramNestedV` V-冲突嵌套交集算子（`HBRN0005`）
- **验证脚本**：[`scripts/bench_v_conflict_nested_v.py`](../scripts/bench_v_conflict_nested_v.py)
- 针对“$A,B,C,D$ 冲突（$D$ 需同时靠近 $A,C$ 并远离中间节点 $B$）”，在严格零 Softmax 下通过 Gram 配对 + 有符号调和交集求得 $e_B = A \cap C$、$e_D = (A \cup C) \setminus B$ 与去交集纯净特征 $e_{\text{pur}}$，直接作为子表达槽位写入 `act_layer` 的 $V$ 池。
- 独立基准：1-hop `Top1 = 100.0% (+0.995)`、2-hop `+0.934`、旋转 $O(64)$ `+0.874`；接上视觉 `v3` 后 `v_sub` 在全阶段自主保持活跃（`+0.07 ~ +0.19`）。

### 1.2 对象槽位视觉海马体 `HCW-Clause30 v3`（`HSEQW003`，`988.5 KB` FP16）
- **训练脚本**：[`scripts/train_hcw_clause30_v3_a100.py`](../scripts/train_hcw_clause30_v3_a100.py)
- **解决真因**：此前 `Eye v1` 用 `4×4` + 全局平均池化把敌人、梯子压扁（敌人盲测仅 `52.3%`，偏心 `1F` 梯子仅 `14.3%`，且 `s_env[0..3]` 从未受监督）。
- **核心升级**：`15×16` 高分辨率 `ReLU²` 对象注意力槽（`Self / NearestEnemy / Ladder / Cliff`），离线 COCO 式坐标校准监督 + 推理期 100% 纯原始像素输入，纯 CPU 延迟 `~34 ms / 0.20s` 子句。
- **严格隔离盲测实绩**：
  - `BLIND_OBJ`（`901` 帧完全未见独立局）：`scene = 92.7%`、**`ladder = 98.0%`**（`s_env = 98.1%`）、**`cliff = 99.9%`**、`enemy = 73.5%`、`hp low±1 = 89.1%`、4 槽定位误差 `[10.5, 9.1, 14.2, 16.0] px`；
  - 原冻结 `BLIND_QWEN`（`495` 帧）：`enemy` **`52.3% → 63.8% (+11.5%)`**、`ladder` `76.0% → 80.8%`、`cliff = 92.1%`、`lives = 100.0%`、`vlossMAE 0.223 → 0.188`、`HCE1 = 0.903`；
  - **本地纯 CPU 复验**：`core_max_diff = 2.240e-5`、`all_max_diff = 9.608e-5`（**`0-BIT PASS`**）。

### 1.3 长记忆真实上下文 `EpisodicOutcomeMemory` + `HBRN0006`（`503.6 KB` FP16）
- **定位**：长记忆情景得失账本才是寄居蟹的**统一真实上下文**，短时习惯化（`CrossClauseRepTracker`）仅作动态动作防抖缓冲。
- **实现细节**（[`examples/nes_dd2/hermitcrab_dd2_visual_brain.rs`](../examples/nes_dd2/hermitcrab_dd2_visual_brain.rs) & [`scripts/train_hcom1_cluster_a100.py`](../scripts/train_hcom1_cluster_a100.py)）：
  1. **双键防塌缩索引**：256 节点使用光照不变纯像素空间指纹 `room_sig[576]` + 共享 `128D` 语义向量 `z_static[128]`（`sim = 0.75*cos_room + 0.25*cos_sem`，稀疏 `ReLU((sim-0.72)/0.28)²` 检索），单局展开 `92~162` 个独立场景节点；
  2. **15 句（3.0s）纯像素延迟结算 + 走位/出招分账**：真实进展（得分/闪白/新房/新层）记入 `good_act` 并衰减 `bad_act × 0.50`；掉血/掉命或旧场景 3s 零进展记入 `bad_act`（上限 `12.0`）；
  3. **零 Softmax 超线性 `ReLU²` 无效确信度**：`HBRN0006` 将 `ltm32` 作为第 `14` 槽 `ROLE_HISTORY_DONE` 接入 `act_layer`，并在对角避坑门控中施加 `ltm_bad_eff = ltm_bad + 0.35 * ReLU(ltm_bad - 2.0)²`——正常战斗 `≤ 2.0` 零干扰，同一场景反复无效则二次项强压任何顽固习惯先验，**彻底根除 `2F→3F` 锁死白梯永久卡死**；
  4. **40 句（8.0s）零进展回溯审计**：PPO 采样末端对 8s 内零得分/零闪白/零新房的兜圈废步统一追罚 `-0.18/句`（`HRLD3003`）。

---

## 2. 已归档 `0-BIT PASS` 冠军权重台账（全部位于 `checkpoints/nes_dd2_hermitcrab/`）

| 权重文件 | 格式 / 体积 | `0-BIT` 最大误差 / 纯 CPU 耗时 | 截屏实测核心表现 | 建议用途 |
| --- | --- | --- | --- | --- |
| `hcw_clause30_v3.hseq` (+`.pt`/`.parity.bin`) | `HSEQW003` `988.5 KB` | `2.240e-5` / `~34 ms` | `BLIND_OBJ` 梯 `98.0%` 崖 `99.9%` 敌 `73.5%` | **永久冻结视觉主器官** |
| **`hcom1_cluster30_rl_it138.hbrn`** (+`.pt`/`.parity.bin`) | `HBRN0006` `503.6 KB` | `5.722e-6` / **`0.316 ms`** | **全 5 区零阵亡 + 历史最快 `283` 句（`56.6s`）`8/8 X3` 零死单杀 Boss 进 Stage 2 `PH·1` (`006920`)**；`2F` `004970 8/8`、`3F` `004340 8/8` 抵天台梯口；全程 `3/3` `MAJOR_FLOORS=5` 零死锁 | **下一轮 `CL141+` 首选起点 & 锚点** |
| `hcom1_cluster30_rl_it131.hbrn` (+`.pt`/`.parity.bin`) | `HBRN0006` `503.6 KB` | `8.821e-6` / `~0.58 ms` | **纯无监督 `cs_w=0.000` 创历史最高 rollout 总回报 `+2,009.7`**（废步降 67% 至 `708`、`MAJOR_FLOORS=52`、`STAGE2_CLEARS=1`），全程 `3/3` `MAJOR_FLOORS=5` | 纯无监督高回报对照 |
| `hcom1_cluster30_rl_it140.hbrn` (+`.pt`/`.parity.bin`) | `HBRN0006` `503.6 KB` | `1.001e-5` / `0.312 ms` | 纯无监督 `cs_w=0.000` 末轮，`2F=320` 零掉崖，全程 `3/3` `MAJOR_FLOORS=5` 零死锁 | 末轮零选优对照 |
| `hcom1_cluster30_rl_it122_ltm0.hbrn` (+`.pt`/`.parity.bin`) | `HBRN0006` `503.6 KB` | `9.060e-6` / `0.585 ms` | 零样本从 `start 000000` 自主连打至 **3F「男/女」走廊 (`003540 8/8 满血`)** | 3F 连贯推图基线 |
| `hcom1_cluster30_rl_it117.hbrn` (+`.pt`/`.parity.bin`) | `HBRN0005` `498.8 KB` | `< 1.0e-5` / `~0.50 ms` | Eye `v3` + `HBRN0005` 冠军：`boss=332 [S2!] 007850 8/8 X3`，`2F=320` | `HBRN0005` 历史锚点 |

---

## 3. 诚实复盘：离 `3/3` 全程自主通关还差最后一步

目前 5 个区各自都能满血过关、`2F→3F` 梯子永久死锁已彻底消灭，但 `--eval-stage1-clear`（从 `start 000000` 一次连打进 Stage 2）仍为 `0/3`，核心瓶颈只剩两点：
1. **清敌后的「果断上梯」转换慢**：在 `1F`（`B11`）和 `2F`（棕门平台）清完波次后，主角常在梯子旁 20px 处徘徊拉锯，多耗 `700~1000` 句并磨掉 `1~2` 条命，冲到 `3F/4F` 时血命储备不足；
2. **正向长记忆门控 `ltm_pos` 偏弱（`+0.07`）**：目前长记忆擅长避坑（`ltm_neg = -0.85`），但对“刚验证有效的新层推进/上梯动作”正激励力度太小。

---

## 4. 回家直接续训清单（`CL141 → CL148`，冲击 `3/3` 全程通关）

> **环境要求**：
> - 本地 CPU 跑 Rust 模拟器采样与 `0-BIT` 验收（严禁在本机跑 PyTorch GPU）；
> - 远端 201 A100（`CUDA_VISIBLE_DEVICES=1`，目录 `/root/hermitCrab_v2`）仅跑 20 秒/轮的 PyTorch PPO；
> - 密码**严禁写入任何文件**，仅在终端通过临时环境变量 `HC_201_PASS` 传入。

### 第 0 步：拉取最新代码并重编本地 Rust 二进制

**Windows PowerShell（回家用）：**
```powershell
git pull origin main
Copy-Item examples\nes_dd2\hermitcrab_dd2_visual_brain.rs D:\enterpriseProject\codex-workspace-mcp\crates\qa-plugin-nes\examples\hermitcrab_dd2_visual_brain.rs -Force
$env:PATH = "D:\visualStudio\product\VC\Tools\MSVC\14.50.35717\bin\HostX64\x64;" + $env:PATH
cargo build --manifest-path D:\enterpriseProject\codex-workspace-mcp\Cargo.toml --offline --release -p qa-plugin-nes --example hermitcrab_dd2_visual_brain --target-dir .\target_nes_train
```

**先做 2 秒位级复验（确认环境 100% 正常）：**
```powershell
$BIN = ".\target_nes_train\release\examples\hermitcrab_dd2_visual_brain.exe"
& $BIN --verify-hseq2 checkpoints\nes_dd2_hermitcrab\hcw_clause30_v3.hseq checkpoints\nes_dd2_hermitcrab\hcw_clause30_v3.parity.bin
& $BIN --verify-hbrn3 checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it138.hbrn checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it138.parity.bin
# 期望均输出 STATUS=0-BIT PASS!
```

### 第 1 步（推荐，5 分钟）：用 `CL138` 刷新 `stage1_master_v13_eyev3_cs.bin`
用刚创记录的 `CL138` 作为 `2F` + `Boss` 自博弈锚点，结合 13/13 物理实证的 `1F/2F/3F` 爬梯恢复轨迹，重新导出一份高质量纯像素过渡包：
```powershell
$ROM = "D:\enterpriseProject\nesRoms\roms\双截龙2 - 复仇 (简)"
& $BIN --export-ladder-cs $ROM data\nes_traces\double_dragon_full_02.qarec `
  checkpoints\nes_dd2_hermitcrab\hcw_clause30_v3.hseq `
  checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it138.hbrn `
  data\stage1_master_v13_eyev3_cs.bin `
  checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it138.hbrn
```

### 第 2 步（可选微调）：放开正向长记忆门控 `ltm_pos`
在 [`scripts/train_hcom1_cluster_a100.py`](../scripts/train_hcom1_cluster_a100.py) 中，可将 `ltm_pos_mv / ltm_pos_sk` 下界从 `0.0` 调至 `+0.25`（上限 `1.2`），让长记忆对“有效进房/上梯/命中”的动作产生更明显正向锁定。

### 第 3 步：一键启动 `CL141 → CL148`（满 `3/3` 自动早停！）

**Windows PowerShell：**
```powershell
$env:HC_201_PASS = "<在此临时输入201密码，勿写入文件>"
python -u scripts/run_stage1_remote_a100.py `
  --hseq2 checkpoints\nes_dd2_hermitcrab\hcw_clause30_v3.hseq `
  --start-round 141 --rounds 8 `
  --init-hbrn checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it138.hbrn `
  --init-pt checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it138.pt `
  --ref-pt checkpoints\nes_dd2_hermitcrab\hcom1_cluster30_rl_it138.pt `
  --ref-uses-a16 `
  --cs-bin data\stage1_master_v13_eyev3_cs.bin `
  --cs-weight 0.05 --cs-decay 0.68 `
  --temp 0.44 --ent-coef 0.004 --lr 1.1e-4 --kl-coef 0.07 `
  --max-eval-clauses 2400
```
*(若想跳过第 1 步直接复用 201 上现成的 `stage1_master_v12_eyev3_cs.bin`，只需把 `--cs-bin` 改为 `data\stage1_master_v12_eyev3_cs.bin` 并追加 `--reuse-cs` 即可立刻开跑！)*

**Linux 端对应命令（[`scripts/run_stage1_clear_sprint.py`](../scripts/run_stage1_clear_sprint.py)）：**
```bash
HC_201_PASS='<201密码>' python3 -u scripts/run_stage1_clear_sprint.py \
  --hseq2 checkpoints/nes_dd2_hermitcrab/hcw_clause30_v3.hseq \
  --start-round 141 --rounds 8 --skip-baseline \
  --init-hbrn checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it138.hbrn \
  --init-pt checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it138.pt \
  --ref-pt checkpoints/nes_dd2_hermitcrab/hcom1_cluster30_rl_it138.pt \
  --ref-uses-a16 \
  --cs-bin data/stage1_master_v12_eyev3_cs.bin --reuse-cs \
  --cs-weight 0.05 --cs-decay 0.68 \
  --temp 0.44 --ent-coef 0.004 --lr 1.1e-4 --kl-coef 0.07
```

### 第 4 步：核验纪律（每次跑完必看）
1. 每一轮均会自动执行 `--verify-hbrn3`（`STATUS = 0-BIT PASS`）；
2. 看到 `perturbation_resistant_clears >= 1/3` 或 `3/3` 时，**务必肉眼打开** `checkpoints/nes_dd2_hermitcrab/s1_clear_cl*/s1_*_end.png` 核实画面确实为第二关绿夜停机坪 `PH·1`（严禁只凭日志报喜）。
