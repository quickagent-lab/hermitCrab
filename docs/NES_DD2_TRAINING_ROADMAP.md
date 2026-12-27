# 寄居蟹（HermitCrab）全器官权重归档与《双截龙2》下一阶段真梯度训练路线图

> **更新日期**：2026-12-27  
> **仓库定位**：`64D / 8×8` 非交换算子大脑 + 临时 `64×64` 动态矩阵门禁双向夹逼 + 共享 `128D` 球面多器官（文本耳 `HCE1` / 认字视觉眼 `HCW2` / 情绪激素「感」/ `1 MB` 情景上下文）。

---

## 一、已入库现役核心权重总表（纯 CPU，零外部依赖）

本次已将核心现役权重（总计约 `18 MB`）及对应 `ref_parity.json` 全部归档推至本仓库 `checkpoints/`：

| 模块 | 权重路径 | 体积 | 核心指标 / 定位 |
| --- | --- | :---: | --- |
| **文本语义耳朵 (`HCE1 v7`)** | `checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1` | `6.20 MB` | 独立温和正交干扰约束；QuickAgent 蓝图 Top-1 `94%`/Top-3 `100%`，40 题极短零撞字 `60.0%`，`0-bit PASS` (`1.85 ms`) |
| **鹰眼视觉器官 (`HCW2 v7`)** | `checkpoints/hippo2_widget_hcw2_v7/hippo2_widget_hcw2_v7.hcw2` | `7.10 MB` | `256×64` 保笔画 + Windows 真字体 + CTC 逐字认字；未见真屏认字 `73.9%`（反色 `74.1%`），100 题文档截图 RAG 认字 `81.5%` / Top-5 `81.0%`，`0-bit PASS` |
| **纯文本大脑 (`HCOM1 v1 R5c`)** | `checkpoints/hcom1_text_r5c/hcom1_text_r5c.hcom1` | `649.2 KB` | 零泄露纯 `8×8` 算子大脑基线；`NEWPROJ 97.5%` / `REAL 82.6%` / `0.583 ms` |
| **夹逼大脑 (`HCOM1 v2 Clamped`)** | `checkpoints/hcom1_text_r5c_clamped/hcom1_text_r5c_clamped.hcom1` | `780.0 KB` | 实装临时 `64×64` 双向夹逼 → 结晶回 `8×8` → `drop(live=0)`；`NEWPROJ 99.0% / F1 99.4% / trap 99.6%`，`0.905 ms` |
| **动态门禁大脑 (`HCOM1 v3`)** | `checkpoints/hcom1_text_r5c_v3_dyngate/hcom1_text_r5c_v3_dyngate.hcom1` | `812.0 KB` | 低秩 `rank=8` 非对称动态矩阵门禁曲面 $T_k(X_0)$；$Z_1$ 稀疏 `81%–87%`，纯 CPU 提速至 **`0.806 ms`**，QuickAgent 默认优先挂载 |
| **多模态夹逼大脑 (`HCOM1-MM v2/v3`)** | `checkpoints/hcom1_mm_v2_clamped/hcom1_mm_v2_clamped.hcom1`<br>`checkpoints/hcom1_mm_v3_dyngate/hcom1_mm_v3_dyngate.hcom1` | `780 KB`<br>`812 KB` | 同时吃 `HCE1 v7` 文本槽 + `HCW2` 视觉槽；未见真屏 4 类决策 `100%`，`REAL 84.0%`，`NEWPROJ 98.5%`，`0-bit PASS` |
| **场景理解语义槽 (`HCE1 v7`)** | `checkpoints/nes_dd2_hermitcrab/scene_guides_hce1v7.bin` | `2.0 KB` | 冻结 `HCE1 v7` 编码的 4 条自然中文场景说明书（战斗 / 推进 / 爬梯 / 深渊与 Boss） |
| **《双截龙2》小脑 `R3`（三段全通）** | `checkpoints/nes_dd2_hermitcrab/dd2_hcom_v3_evolved_r3.hnes` | `37.1 KB` | `18.5 KB` FP16；街头 6 杀破门 + 仓库连爬两道铁梯清二层女兵 + 天台 `40/40` 秒杀红胖子通关 |
| **《双截龙2》小脑 `R7`（人体激素 0 掉命）** | `checkpoints/nes_dd2_hermitcrab/dd2_hcom_v3_hormone_r7.hnes` | `38.6 KB` | 动态多巴胺/皮质醇 + 深渊暗洞视觉；一镜到底 **`0` 掉命（×3 满命）** 连杀 `14` 人杀上三层天台（`prog=856.2`） |
| **《双截龙2》小脑 `R9`（1 MB 情景库）** | `checkpoints/nes_dd2_hermitcrab/dd2_hcom_v3_oneshot_r9.hnes` | `38.6 KB` | 实装 `1 MB (4,096 步)` 情景记忆 + 持久思考链 $Q_t$；100% 确定性连杀 `18` 人、5 招齐飞抓最后白梯（`prog=939.6`） |
| **《双截龙2》对象级小脑 (`HOBJV302`)** | `checkpoints/nes_dd2_hermitcrab/dd2_obj_bc_fast.hnes`（BC 冷启）<br>`checkpoints/nes_dd2_hermitcrab/dd2_obj_evolved.hnes`（演化版） | `322.6 KB`<br>`322.6 KB` | 纯像素对象级 `(dx, dy)` + 冻结 `HCE1 v7` 场景槽 + 5 阶段单调尺；单程已杀入关底红胖子天台（`prog=1334.6 / 18 杀`），且上一轮在标准起点与未见 `+13f` 抖动起点同步满血上三层（`prog=942.4`，五招全部实战命中） |

---

## 二、《双截龙2》已验证的零作弊原则与关键工程踩坑

1. **严格零 WRAM 输入作弊**：推理期大脑**严禁读取 WRAM 坐标/血量**，仅消费原始 `256×240` RGB 帧 + 冻结 `HCE1 v7` 场景说明向量 + 自身动态激素与 `1 MB` 情景上下文；WRAM 仅作训练期的奖励尺与痛觉老师。
2. **纯像素对象检测器 4 条实拍验证避坑规则**（见 `examples/nes_dd2/hermitcrab_dd2_obj_brain.rs`）：
   - **主角 Billy 蓝衣**：必须严卡 `b > 0.68 && r < 0.24 && g < 0.44 && (b - g) > 0.32`，排除街头紫色马路（`r > 0.35`）和小兵青色牛仔裤（`g > 0.48`）；同时允许背身爬梯（`b_sum >= 5.5` 时不强求正面肤色）。
   - **敌人肤色块防道具误报**：要求 `s_blob >= 3.5 || (s_blob >= 2.0 && m_blob > 0.35)`，彻底过滤地上静止的金色掉落铁链。
   - **双铁梯（黄梯 / 白梯）识别**：检测 `12–16px` 窄列双亮杆 + 纯黑/暗影空隙与亮横档交替 `>= 10` 次；排除宽蓝卷帘门时严禁把仓库深蓝砖墙误当卷帘门。
   - **深渊感官**：专门统计主角脚下 `dark_void_ratio`，让大脑看懂高台下方黑虚空的坠楼风险。
3. **《双截龙2》第一关 5 阶段精确单调 WRAM 进度尺（仅训练评估用）**：
   - `Phase 0` 街头：`0x00D1 ∈ {0, 1}` → `0..280`
   - `Phase 1` 仓库 1F & 黄梯：`0x00D1 == 2, 0x00D2 < 165` → **必须将 `0x00D0` 封顶在 `64`**（否则大脑会被奖励骗着跑过黄梯撞死在 `0x00D0=255` 右侧死角！）
   - `Phase 2` 二层 & 白梯：`0x00D2: 165 → 240` → `520..770`
   - `Phase 3` 三层左行 & 第三道梯：上三层瞬间 **`0x00D2` 会从 `240` 回绕跳成 `104`**，随后 `0x00D0` 向左从 `226 → 72` 再爬梯 `0x00D2: 104 → 223` → `780..1110`
   - `Phase 4` 关底天台：`0x0048` 跃升至 `127 → 247`（50 HP 小 Boss + 40 HP 红胖子 Boss）→ `1120..1450`
   - `Phase 5` 通关：`0x0037 >= 128` → `2000.0`

---

## 三、为什么 ES 在 8.2 万参数撞墙？下一阶段必胜训练方案

### 1. 复盘 ES 瓶颈
- **无梯度 ES（进化策略）**是对全部 `82,578` 参数同时加随机噪声、只看整局总分估方向，**不追责具体哪一步对或错**；因此在 `GEN 1` 冲到 `J0 = 1334.6` 后，连续 11 代难以再靠盲猜同时抬升 `J0` 和 `J13`。

### 2. 下一阶段核心方案：**「本地 28 核 Rust 采轨迹 + 201 A100 真梯度 PPO / DAgger 闭环」**

将最耗时的 6502 模拟留在本地 28 核 Rust，把最需要真梯度精确追责的参数更新交给 201 A100 PyTorch（与现有 `HOBJV302` 参数布局 **100% 位级对齐**，单轮迭代仅需 **~30 秒**，10–20 轮即可打穿双起点真通关）：

#### 第 1 步：给 `hermitcrab_dd2_obj_brain.rs` 增加 `--collect-rollouts` 子命令
- 并行在 28 核上以 **稀疏二次概率采样**（替代死板 `argmax`，保留合理探索并体现情绪呼吸）跑 `56` 局随机抖动起点（`jitter ∈ {0, 5, 9, 13, 17, 21}` 帧随机混合，彻底杜绝背板！）；
- 每一步记录紧凑二进制轨迹 `(vis_slots[8×12], rhy[18], guide[128], mv_idx, sk_idx, old_logp_mv, old_logp_sk, step_reward, done)` 落盘为 `rollouts_iter_k.bin`（~15 MB，`gzip` 后约 `4 MB`，1 秒传上 201）；
- **单步奖励直接挂载人体动态激素（多巴胺 ↔ 皮质醇）**：
  - 推进新阶段、换招命中、击杀敌人 → 即时正奖 × `adventure_scale(dopamine)`；
  - 掉血、掉命、空场挥空、单招连复读 → 即时负奖 × `pain_scale(cortisol)`；
  - 这样 **每一拍动作对/错都有精确的即时信用分配**。

#### 第 2 步：在 201 A100 跑真梯度 PPO + BC 防遗忘锚定（`scripts/train_dd2_obj_ppo_a100.py`）
- 载入当前 `HOBJV302` 权重（起步即用 `dd2_obj_bc_fast.hnes` 或 `dd2_obj_evolved.hnes`），外挂一个小 `ValueHead (64 -> 1)` 估计状态价值 $V(s_t)$；
- 用 **GAE ($\gamma=0.99, \lambda=0.95$)** 计算每一步精确优势 $A_t$，用 **PPO Clipped Surrogate Loss**（$\epsilon = 0.2$）+ **策略熵正则**（鼓励拳脚 / 跳踢 / 旋风脚 / 飞膝 / 升龙五招均衡，天然反赖招）+ **`0.15×` 真录像 BC 防遗忘锚定**（防止 RL 忘掉爬梯与基本走位），执行 `4` 个 epoch 的真梯度反向传播（A100 耗时仅 **~8 秒**）；
- 导出新版 `HOBJV302` `.hnes` 权重传回本地，循环第 1 步。

#### 第 3 步：严格反背板双起点验收 + 本地 `nes.video_record` 4× 原声录屏
1. **硬验收门槛**（全部纯像素零 WRAM、零随机确定性或低温度）：
   - 标准起点 `jitter = 0f` → **`FULL STAGE-1 cleared = true`**
   - 未见随机抖动起点 `jitter = +13f` → **`FULL STAGE-1 cleared = true`**
   - 至少 3 种以上招式实战命中（无单一赖招垄断）。
2. **本地一键录 4× 带 8-bit 原声音效通关大片**（已就绪，零外部 `ffmpeg`）：
   - 用 QuickAgent 内置 `nes` 插件加载 ROM → `nes.video_record({ op: "start", path: "videos/hermitcrab_dd2_true_oneshot_4x_audio.mp4", scale: 4, include_audio: true })` → 按冠军一镜到底逐帧操作实时跑完进入第二章 → `nes.video_record({ op: "stop" })`。

---

## 四、快速复现命令

```bash
# 1. 验证纯 CPU 文本耳 / 大脑 v3 / 鹰眼视觉 0-bit 位级一致性
hermitcrab_rs/target/release/hermitcrab_memory_engine.exe --verify-hce1 checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1 --parity-json checkpoints/hippo1_clause_256d_v7/ref_parity.json
hermitcrab_rs/target/release/hermitcrab_memory_engine.exe --verify-hcom1 checkpoints/hcom1_text_r5c_v3_dyngate/hcom1_text_r5c_v3_dyngate.hcom1 --parity-json checkpoints/hcom1_text_r5c_v3_dyngate/ref_parity.json
hermitcrab_rs/target/release/hermitcrab_memory_engine.exe --verify-hcw2 checkpoints/hippo2_widget_hcw2_v7/hippo2_widget_hcw2_v7.hcw2 --parity-json checkpoints/hippo2_widget_hcw2_v7/ref_parity.json

# 2. 在 QuickAgent 宿主仓编译并验证对象级《双截龙2》大脑（使用独立 target_dir 防锁冲突）
cargo build --release -p qa-plugin-nes --example hermitcrab_dd2_obj_brain --target-dir D:\project\bert-simple\target_nes_train
D:\project\bert-simple\target_nes_train\release\examples\hermitcrab_dd2_obj_brain.exe --eval "<DD2_ROM>" "data/nes_traces/double_dragon_full_02.qarec" "checkpoints/nes_dd2_hermitcrab/dd2_obj_evolved.hnes"
```
