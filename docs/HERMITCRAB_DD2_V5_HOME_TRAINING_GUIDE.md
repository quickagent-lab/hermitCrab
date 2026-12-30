# HermitCrab V5（`HVIS0003`）《双截龙2》纯视觉自学习回家训练指南

> **适用版本**：HermitCrab V5（`HVIS0003`，`527,957` 参数 / `1.01 MB` 权重核心 / `2.3 MB` 含语义自解释词典，纯 CPU `17.4 ms/步`，`0-BIT PASS`）
> **架构红线**：严格 **零 WRAM 输入、零 WRAM 奖励、零 Softmax**，100% 纯像素视觉输入 + 原生 `HCOM1` 算子「找不同」（$Y_C = (I - M_{\text{bg}})X$）+ 世界模型自监督 + 实机「暂停问老师（`ASK_TEACHER`）」+ 无进展步数损失源（`stall_steps → stall_loss`）。

---

## 1. 当前最新进度与已沉淀资产

### 1.1 实机里程碑（已肉眼核验终帧截图）
- **历史性突破（零老师单杀第一关 Boss 并进入第二关）**：
  - 使用权重 `checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v5_selflearn.hvis`，取消人为 `450` 步强中断并启用 `stall_steps → stall_loss` 后，在 **全程零老师（`--allow-pause 0`）、零 WRAM、纯像素纯 CPU** 下，寄居蟹单杀第一关天台 Boss Burnov 并成功进入 **第二关（Mission 2 直升机坪 `PH·1` 绿夜场景）**。
  - 终帧实证：`checkpoints/nes_dd2_hermitcrab/v5_natural_test/eval_boss_end.png`（得分 `005800 → 007830`，`8/8` 满血，`X2` 命，`265` 次出招，`12` 次纯像素命中闪白）。
- **495 帧严格未见盲测纪录（`dd2_visual_brain_v5_selflearn.hvis`）**：
  - `hp = 96.8%`（残血 `hp<8 ±1 = 55.0%`）、`vloss_MAE = 0.238`、`ev_F1(hit/hurt/wall/climb) = [0.33, 0.33, 0.58, 0.60]`、`找不同 ycMAE = 0.051`、`前向世界模型 fwdCos = 0.969 (末轮 0.971)`、`BC97(零捷径) sk7 = 74.7% / atk = 27.8%`。
- **一镜到底通关（`start:0` 从 `000000` 到第二关）还差最后一步**：
  - 刚刚已经跑完 Round-2 全程自由探索与暂停补课，**新增收集了高价值跨层盲区教案**：
    - `checkpoints/nes_dd2_hermitcrab/v5_pause_explore/v5_ask_teacher_lessons.jsonl`：**`78` 条**（Round-1 五区域基础盲区）；
    - `checkpoints/nes_dd2_hermitcrab/v5_r2_oneshot_explore/v5_ask_teacher_lessons.jsonl`：**`227` 条**（其中 `3f` 走廊→爬梯上天台→打 Boss 共 **`87` 条极高质量**；同文件内早期 `start` 撞木箱记录建议过滤掉）；
    - `checkpoints/nes_dd2_hermitcrab/v5_r2_bridge_explore/v5_ask_teacher_lessons.jsonl`：**`316` 条**（已启用「绕木箱/对梯子路线常识 + 上次失败动作自动纠偏」后采集的 `start:0 + 1f:0 + 2f:0` 跨层教案）。
  - **你回家直接执行下方「第 4 节」即可把这些刚采好的教案训进 `v5_r2.hvis`，马上测试零老师一镜到底通关！**

---

## 2. 回家训练所需环境清单

整个体系对算力要求**极其友好**（模型仅 `52.8 万` 参数！），家用电脑即可飞速训练与实机运行：

### 2.1 硬件要求
| 用途 | 最低配置 | 推荐配置 | 实测耗时参考 |
| --- | --- | --- | --- |
| **神经网络训练 / 在线自学习**（PyTorch） | 任意 NVIDIA GPU（**≥ 6 GB 显存**，如 RTX 2060/3060/4060）或纯 CPU | RTX 3060 / 4070 / 4090 或 A100（**单卡即可，占用显存 < 4 GB**） | A100 24 轮增量自学习仅需 **~1.8 分钟**；家用 RTX 4060/4070 约 **3–6 分钟** |
| **实机 NES 推理 & 自由探索**（Rust） | 任意普通多核 CPU（无需 GPU！） | 4 核以上 x86_64 CPU（Linux / WSL2 / Windows） | 纯 CPU 推理 **`17.4 ms/步`**，跑完一局 Boss 战约 `30 秒` |
| **在线「暂停问老师」视觉大模型** | 任意兼容 OpenAI Chat Completions Vision API 的视觉模型接口 | 本地 vLLM/Ollama 跑 Qwen-VL / Qwen4，或远程直连内网/公网多模态 API | 每次暂停问答约 `1.0–2.5 秒`（期间模拟器完全冻结，不掉血） |
| **文本 Embedding 服务（仅新增教案首次向量化时需要）** | 任意兼容 OpenAI `/v1/embeddings` 的中文 Embedding 模型（如 `bge-m3` / `Qwen3-Embedding`） | 本地 Ollama / vLLM / SentenceTransformers 轻服务，或复用服务器 `8010` 端口 | 400 条教案向量化 < `3 秒`，结果会自动缓存成 `.pt` 文件 |

### 2.2 软件与依赖环境

1. **Python 环境（训练 + 暂停问老师驱动）**：
   - Python `3.10+`
   - 核心包（注意：我们的训练脚本 **零 NumPy 依赖**，只用 PyTorch + Pillow！）：
     ```bash
     # 1. 创建虚拟环境（推荐）
     python3 -m venv .venv_hc
     source .venv_hc/bin/activate

     # 2. 安装带 CUDA 的 PyTorch（按你家显卡驱动选 cu121 / cu124）
     pip install torch --index-url https://download.pytorch.org/whl/cu124

     # 3. 安装 Pillow（图像处理）
     pip install pillow
     ```
2. **Rust 编译环境（仅当你修改 `.rs` 代码时才需要重编；若直接用现成二进制则免编译）**：
   - `rustc` / `cargo`（当前构建版本 `1.98.1`，1.80+ 均可）
   - 宿主模拟器和例程源码位于 `codex-workspace-mcp/crates/qa-plugin-nes/examples/hermitcrab_dd2_visual_brain.rs`（同步备份在本仓 `examples/nes_dd2/hermitcrab_dd2_visual_brain.rs`）。

---

## 3. 回家前需要带走 / 同步的数据与文件

只要保证家里机器上有以下 **5 样资产**，就能 100% 脱离公司内网独立开训：

| 序号 | 资产内容 | 位置（公司本机 / 201 服务器） | 大小估算 | 说明 |
| :---: | --- | --- | :---: | --- |
| 1 | **本仓库代码** | `/home/goodtime/Documents/project/hermitCrab`（`git pull`） | 轻 | 含 `scripts/train_dd2_visual_v5_a100.py`、`train_dd2_visual_commonsense_a100.py`、`train_dd2_visual_v3_a100.py`、`export_dd2_visual_brain.py`、`run_v5_pause_ask_explore.py` |
| 2 | **基础视觉常识 + BC97 数据集** | 201 服务器 `/root/hermitCrab_v2/data/dd2_qwen4_commonsense/` | ~550 MB | 含 `qwen4_commonsense_v4.jsonl`（3,249 对）、`frames/`（全部基础帧 PNG）、`bc97_dataset.bin`（2,448 条全第一关 9×7 轨迹）、`qwen4_emb128_v3_cache.pt` |
| 3 | **V5 当前冠军权重（PyTorch + Rust）** | 201 服务器 `dd2_visual_brain_v5_selflearn.pt` + 本机 `checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v5_selflearn.hvis` | ~5 MB | 增量自学习的热启动底模（`.pt`）与现役实机权重（`.hvis`） |
| 4 | **已采集的暂停问老师教案包（621 条）** | 本机 `checkpoints/nes_dd2_hermitcrab/v5_pause_explore/`、`v5_r2_oneshot_explore/`、`v5_r2_bridge_explore/` | ~20 MB | 含所有 `ask_*.png` 截图与 `v5_ask_teacher_lessons.jsonl` |
| 5 | **实机运行所需 NES 文件 & 可执行程序** | ROM（《双截龙2》NES ROM）+ `data/nes_traces/double_dragon_full_02.qarec`（182 MB）+ 已编好的 `target_nes_train/release/examples/hermitcrab_dd2_visual_brain`（8 MB） | ~190 MB | 若家里是 Linux x86_64，二进制可直接拷走免编译运行；Windows 需在 `qa-plugin-nes` 下 `cargo build --release` |

> **快速打包命令（在公司机器上执行一次即可装 U 盘/同步盘带走）**：
> ```bash
> tar -czf hermitcrab_v5_home_kit.tar.gz \
>   checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v5_selflearn.hvis \
>   checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v5_selflearn.parity.bin \
>   checkpoints/nes_dd2_hermitcrab/v5_pause_explore \
>   checkpoints/nes_dd2_hermitcrab/v5_r2_oneshot_explore \
>   checkpoints/nes_dd2_hermitcrab/v5_r2_bridge_explore \
>   data/nes_traces/double_dragon_full_02.qarec \
>   target_nes_train/release/examples/hermitcrab_dd2_visual_brain
> ```
> 再从 201 服务器把 `/root/hermitCrab_v2/data/dd2_qwen4_commonsense/` 与 `dd2_visual_brain_v5_selflearn.pt` 一起同步到家里数据目录即可。

---

## 4. 回家怎么训：标准 4 步自学习飞轮（可直接复制执行）

### Step 1：清洗并合并多轮「暂停问老师」盲区教案

过滤掉 `v5_r2_oneshot_explore` 里早期还没加“绕木箱提示”前的 `start` 重复记录，只保留 **Round-1 全区（78 条）+ `3f→天台→Boss`（87 条）+ 升级版跨层 `start/1f/2f`（316 条）= `481` 条纯金教案**，并把对应 `ask_*.png` 软链/汇总到同一个目录：

```bash
python3 - <<'PY'
import json, shutil
from pathlib import Path

out_dir = Path("checkpoints/nes_dd2_hermitcrab/v5_r2_merged_lessons")
out_dir.mkdir(parents=True, exist_ok=True)

sources = [
    (Path("checkpoints/nes_dd2_hermitcrab/v5_pause_explore"), None),          # 全部 78 条
    (Path("checkpoints/nes_dd2_hermitcrab/v5_r2_oneshot_explore"), "ask_3f_"), # 仅保留 87 条 3f->Boss
    (Path("checkpoints/nes_dd2_hermitcrab/v5_r2_bridge_explore"), None),       # 全部 316 条升级版跨层教案
]

merged = []
lid = 60000
for idx, (src_dir, prefix_filter) in enumerate(sources):
    jp = src_dir / "v5_ask_teacher_lessons.jsonl"
    if not jp.exists():
        continue
    for line in jp.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if prefix_filter and not r["curr"].startswith(prefix_filter):
            continue
        p0_new = f"r{idx}_{r['prev']}"
        p1_new = f"r{idx}_{r['curr']}"
        shutil.copy2(src_dir / r["prev"], out_dir / p0_new)
        shutil.copy2(src_dir / r["curr"], out_dir / p1_new)
        r["id"] = lid
        r["prev"] = p0_new
        r["curr"] = p1_new
        merged.append(r)
        lid += 1

(out_dir / "v5_ask_teacher_merged.jsonl").write_text(
    "\n".join(json.dumps(x, ensure_ascii=False) for x in merged) + "\n", encoding="utf-8"
)
print(f"[MERGED] {len(merged)} clean online blind-spot lessons -> {out_dir}")
PY
```

### Step 2：GPU 在线增量自学习训练（仅需 2–6 分钟）

使用 [train_dd2_visual_v5_a100.py](file:///home/goodtime/Documents/project/hermitCrab/scripts/train_dd2_visual_v5_a100.py) 从 `dd2_visual_brain_v5_selflearn.pt` 热启动增量学习：
- 自动混合 `3,249` 条基础常识回放 + `2,448` 条全第一关 `BC97` + 新增 `481` 条暂停教案（自动 `4×` 过采样，并将 `stall_loss` 融入 `y_vloss` 目标）；
- 同时运行原生 `HCOM1` 算子「找不同」$Y_C = (I - M_{\text{bg}})X$、前向世界模型、逆动力学与 25% 掩码 JEPA 自监督；
- 严格只在验证集挑 `best_state`，495 帧未见盲测集仅在训练彻底结束后一次性评估，自动导出 `.hvis`（FP16）和 `.parity.bin`。

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/train_dd2_visual_v5_a100.py \
  --data-dir data/dd2_qwen4_commonsense \
  --jsonl data/dd2_qwen4_commonsense/qwen4_commonsense_v4.jsonl \
  --bc97-bin data/dd2_qwen4_commonsense/bc97_dataset.bin \
  --extra-ask-jsonl checkpoints/nes_dd2_hermitcrab/v5_r2_merged_lessons/v5_ask_teacher_merged.jsonl \
  --extra-frames-dir checkpoints/nes_dd2_hermitcrab/v5_r2_merged_lessons \
  --init-pt checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v5_selflearn.pt \
  --out-pt checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v5_r2.pt \
  --out-hvis checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v5_r2.hvis \
  --emb-url http://127.0.0.1:8010/v1/embeddings \
  --epochs 24 --batch-size 64 --lr 6e-4
```

> **家用显存提示**：
> - 8 GB 以上显卡（RTX 3060/4060/4070/4090）直接 `--batch-size 64` 即可；若为 6 GB 显存，改为 `--batch-size 32`。
> - 若家里没起 `/v1/embeddings` 服务，可用 Ollama（如 `ollama pull bge-m3` 后指向 `http://127.0.0.1:11434/v1/embeddings`）或任意 OpenAI 兼容 embedding 服务。

### Step 3：纯 CPU 严格 `0-bit` 位级一致性验收

任何新导出的 `.hvis` 权重必须先过位级一致校验（`global_max_abs_diff < 1e-4`）：

```bash
./target_nes_train/release/examples/hermitcrab_dd2_visual_brain --verify-parity \
  checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v5_r2.hvis \
  checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v5_r2.parity.bin
# 期望输出：global_max_abs_diff < 5e-6 | avg_cpu_latency ~17-20 ms/step | STATUS=0-BIT PASS!
```

### Step 4：零老师无截断实机验收 & 继续滚雪球

1. **关掉老师（`--allow-pause 0`），无步数强中断（`:0`）直接验收**：
   ```bash
   ROM="/path/to/双截龙2.nes"
   QAR="data/nes_traces/double_dragon_full_02.qarec"

   # 一镜到底挑战（从 000000 街头打到自然通关或 Game Over）+ 天台单杀复核
   python3 -u scripts/run_v5_pause_ask_explore.py \
     --vbin ./target_nes_train/release/examples/hermitcrab_dd2_visual_brain \
     --rom "$ROM" --qarec "$QAR" \
     --hvis checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v5_r2.hvis \
     --out-dir checkpoints/nes_dd2_hermitcrab/v5_r2_solo_test \
     --allow-pause 0 \
     --zones "start:0,boss:0"
   ```
   - 跑完后直接打开 `v5_r2_solo_test/` 下的 `eval_start_stage*.png` 和 `eval_start_end.png`、`eval_boss_end.png` 肉眼核验每一层的得分、血条和最终是否站上第二关 `PH·1` 屋顶！
2. **如果 `start:0` 还在某一层卡住，立刻开一轮新的「暂停问老师」补课（Round 3）**：
   ```bash
   python3 -u scripts/run_v5_pause_ask_explore.py \
     --vbin ./target_nes_train/release/examples/hermitcrab_dd2_visual_brain \
     --rom "$ROM" --qarec "$QAR" \
     --hvis checkpoints/nes_dd2_hermitcrab/dd2_visual_brain_v5_r2.hvis \
     --out-dir checkpoints/nes_dd2_hermitcrab/v5_r3_explore \
     --api-url "http://<你的视觉大模型地址>/v1/chat/completions" \
     --model "<你的视觉模型名>" \
     --allow-pause 1 \
     --zones "start:0"
   ```
   然后把新产出的 `v5_r3_explore/v5_ask_teacher_lessons.jsonl` 追加进 Step 1 的合并列表，重复 Step 2 → Step 3 → Step 4 即可！

---

## 5. 关键机制与调优防踩坑备忘

1. **为什么不要设小步数强中断**：
   - 步数只用来算 **无进展步数 `stall_steps`**（只要得分跳动、纯像素命中闪白或楼层推进，立刻清零；超过 `14` 步无进展即线性产生 `stall_loss ∈ [0, 1]` 写入情景记忆惩罚当前重复动作，超过 `22` 步自动暂停问老师）；
   - 只要在持续推进就绝不强掐，直到纯像素检测到 **进入第二关绿夜直升机坪（`stage_clear`）** 或 **真实掉完 3 命（`game_over`）**。
2. **每轮自学习都要“新盲区 + 老基础回放”混合训练**：
   - 千万不要只用几十条新暂停教案单独微调，否则会遗忘前几层或忘掉 Boss 连招；用 `train_dd2_visual_v5_a100.py` 的 `--extra-ask-jsonl` + `--init-pt` 配合较低学习率（`--lr 5e-4 ~ 6e-4`，`20–24` 轮）最稳。
3. **老师质量决定上限**：
   - `run_v5_pause_ask_explore.py` 已内置 **2× 锐化全图 + 4× 上下帧 HUD 血条高清对比 + 蓝衣 Billy / 红甲 Burnov 区分规则 + 绕木箱/对梯子路线常识 + 上次失败动作自动纠偏**；家里如果换别的视觉模型当老师，只要兼容 OpenAI Vision API 即可无缝接入。
4. **若你回家后修改了 Rust 代码需要重编**：
   ```bash
   cp examples/nes_dd2/hermitcrab_dd2_visual_brain.rs \
      /path/to/codex-workspace-mcp/crates/qa-plugin-nes/examples/hermitcrab_dd2_visual_brain.rs
   cd /path/to/codex-workspace-mcp
   cargo build --release -p qa-plugin-nes --example hermitcrab_dd2_visual_brain \
     --target-dir /path/to/hermitCrab/target_nes_train
   ```
