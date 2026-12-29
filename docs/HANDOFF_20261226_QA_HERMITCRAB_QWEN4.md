# 交接记录 · QuickAgent 进程内 `qa-hermitcrab` + `201 Qwen4` 自问自答闭环

> **R23 双槽检索**：[结果与复验](hermitcrab-relations/r23/README.md)。统一候选：双槽探针 39.36%，独立 144.51 KiB 轻量头 27.34%，原生 12.79%。未部署。构建 r23_tap 后运行 `python3 -B scripts/hermitcrab_relations/r23_audit.py docs/hermitcrab-relations/r23`。

> **R22 冻结关系读出**：[报告与复验](hermitcrab-relations/r22/README.md)。同题八选一：末层目标探针 48.44%，q_gap 探针 42.58%，原生匹配 12.79%。仅诊断，未改正式权重。构建 r22_tap 后运行 `python3 -B scripts/hermitcrab_relations/r22_audit.py docs/hermitcrab-relations/r22`。

> **R21 分级诊断**：[结果与复验](hermitcrab-relations/r21/README.md)。冻结结构路线 L0 同物检索 17.97%，L1 反求 11.33%（去初态 12.11%），未证实单步收益。未改权重。构建 r20_probe、r21_ladder 后执行 `python3 -B scripts/hermitcrab_relations/r21_audit.py docs/hermitcrab-relations/r21`。

> **R20 感知诊断**：[结果与复验](hermitcrab-relations/r20/README.md)。结构编码单项还原 80.92%，八选一缺口 Top-1 13.15%，未证实优于数字串；未部署。构建 r20_probe 后执行 `python3 -B scripts/hermitcrab_relations/r20_audit.py docs/hermitcrab-relations/r20`。

> **R19 冻结主脑试验**：[报告与复验](hermitcrab-relations/r19/README.md)。HCE1 v7 + HCOM1 text v3 同题补齐后解出 0.65885，R18 joint 为 0.66178。未达到迁移判据，正式权重不变。构建 r19_frozen 后运行 `python3 -B scripts/hermitcrab_relations/r19_audit.py docs/hermitcrab-relations/r19`。

> **R18 隔离调度试验**：[结果与复验](hermitcrab-relations/r18/README.md)。同板补齐后解出 0.271 → 0.666，三个种子全选固定预留；不代表 HCOM1 v3 升级。复验：`python3 -B scripts/hermitcrab_relations/r18_audit.py docs/hermitcrab-relations/r18`。

> **R17 隔离试验**：[报告、权重与复验](hermitcrab-relations/r17/README.md)。每板新增正确题 1.249 对结构组 1.042；补齐知识后解出 0.252 对 0.271。未接入生产模型。复验：`python3 -B scripts/hermitcrab_relations/r17_audit.py docs/hermitcrab-relations/r17`。

> **日期**：2026-12-26

## 已验证事实

1. **进程内挂载**：`D:\enterpriseProject\codex-workspace-mcp\crates\qa-hermitcrab` 已以 Rust crate（feature `experimental-smart-search`）直接编进 `quickagent-iced.exe`（`PID 13712`，`14:28:54` 编译版），返回 `engine: "hermitcrab-rust-inprocess"`、`transport: "in-process"`（无独立 `.exe` 子进程）。
2. **老师配置生效**：`teacher: { enabled: true, mode: "ask_when_uncertain", model: "qwen4-35b-a3b" }`，直连 `http://10.10.10.201:12891/v1`（`max_model_len: 262144`，AWQ-4bit TP=2）。
3. **初始化与实弹闭环（`codex-workspace-mcp` 工作区）**：
   - 持久化库：`C:\Users\Admin\AppData\Roaming\QuickAgent\smart_search_brain\ws_cee809ca1125.sqlite`（SQLite WAL）。
   - `smart_search.train_from_blueprint` 耗时 `1.19s`：同步 `78` 模块 / `64` 关系（`active_records=142`, `clauses=1025`, `trajectories=64`, `vocab_size=17999`, `online_train_steps=22680`）。
   - 自信题（`软件图标为什么放弃了乘风改用一叶`）：`1.76ms`，`confident=true`，Top-1 `QLeafIconProposal --supersedes--> BreezeIconProposal`（0 老师调用）。
   - 生词题（`没有独显的机器上，下雨动效怎么降级显示`）：首次 `1.66ms`、`confident=false`（`ambiguous_top2`, `oov=["独显"]`），自动入队 `tq:325e4ff0634f` → 后台 worker 调 `201 Qwen4` 自验通过落盘（`status='learned'`, `active_records=143`, `online_train_steps=24120`, `trajectories=66`）→ 复查 `1.63ms`、`confident=true`、Top-1 `code.desktop_iced.gpu_guard.WindowsGpuGuard`（`score=20.05`），并推出 `独显→软件渲染模式 (cos=0.742)`、`下雨动效→WeatherAmbience 环境光降级 (cos=0.749)`。
   - 空库安全拦截：初始化前入队的 `tq:b97d9dcaa06f` 被正确标为 `rejected`（未污染库）。
4. **独立 `--teacher-bench` 复核（临时目录，未碰正式库）**：
   - 补课前 `Top-1=8/12, Top-3=11/12`（自主举手 `6/12`）；`201 Qwen4` `6/6` 合法 JSON（均 `807ms`），通过 `4` / 拒收 `2`（`Q02/Q04`）/ 回退 `0`；
   - 补课后原蓝图 `Top-3=12/12`、全库 `Top-1=10/12, Top-3=12/12`（`P50=1.91ms`）；4 道未见换说法盲测原蓝图 `3/4`、全库 `4/4`。

## 待办

- **冷启新工作区自动同步**：`blueprint/package.rs` 与 `blueprint/archivist.rs` 已挂后台更新钩子；若希望从未同步过的新工作区在 QuickAgent 启动时自动调 `spawn_background_blueprint_train`，可在清理完 `codex-workspace-mcp` 当前 WIP 后补接并重编。
- **按需同步其他工作区**（如 `D:\project\bert-simple`）。
- **可选排查**：`--teacher-bench` 中 `Q02`（`MarkdownImagePathGuard`）与 `Q04`（`WindowsArcadePackaging`）被自验拒收的具体条件。
