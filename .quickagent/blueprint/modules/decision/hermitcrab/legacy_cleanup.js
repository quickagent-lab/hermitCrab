class Legacy3DCleanupBoundary {
  static kind = "decision";
  static tags = ["hermitcrab", "repo_scope", "legacy_cleanup", "3d_removal", "architecture_boundary", "agents_md", "rust_core", "one_brain_multi_organs"];
  static anchors = ["AGENTS.md", "hermitcrab_rs/src/lib.rs", "hermitcrab_rs/src/v2/mod.rs", "hermitcrab_rs/src/hippocampus_v2/mod.rs", "hermitcrab_rs/src/memory_engine.rs", "hermitcrab_rs/src/bin/hermitcrab_memory_engine.rs"];
  static rules = [
    "仓库已彻底移除旧 3D 桥 / 3D 房 / SO(3) 坐标桥、贝塞尔推理、旧洋葱、呼吸实验、小学语文 1–6 年级与旧 512D 写手线：bert_simple/ 整目录、根目录 22 份旧 3D / Grammar / FFN 历史文档、docs/ 下旧 3D 与小学语文/韩信文档、旧蓝图模块 grade1_qa.js 均已删除，不要按旧路径查找或恢复这些实现。",
    
    "AGENTS.md 是仓库级铁律：现行架构是 64D / 8×8 非交换算子大脑 + 一脑多官（HCE1 耳 + HCW2 认字眼 + memory_engine SQLite RAG），不按领域分房，也不再包含 3D 房 / SO(3) 桥描述；新文档与新代码遵循这套口径。",
    "旧 3D 时代的关系房、SO(3) 坐标桥、M4 工作台等提案及其锚点文件已随清理消失，只能作为历史研究记录，不能当作现行实现或可查路径引用。", "hermitcrab_rs/src 的现代核心为 lib.rs、v2/{mod,math64,clamped_relay}.rs、hcom1_operator.rs、reasoning_layer.rs、memory_engine.rs、hippocampus_v2/{mod,clause_hippo_256,vision_hippo,nli_cross}.rs、bin/hermitcrab_memory_engine.rs；旧 v2/outer_blocks.rs、v2/scratchpad.rs、v2/projector_logic.rs、src/matrix81_learning_sim.rs、hippocampus_v2/bert512.rs 与 real_recursive_flywheel/ 均已不存在。v2/clamped_relay.rs（64×64 双向夹逼中继）不属旧 3D 线，已恢复回工作区并接入 HCOM1 v2（详见 V2MatrixTiers）。"
  ];
  static summary = "清理后的仓库边界：旧 3D 桥 / SO(3) / 贝塞尔 / 小学语文 / 旧 512D 写手线代码、测试、脚本与文档已彻底删除（含 bert_simple/ 与旧蓝图模块 grade1_qa.js），Rust 引擎收敛为现代核心文件（64D / 8×8 算子大脑 + 恢复并接入 HCOM1 v2 的 v2/clamped_relay.rs 临时夹逼中继 + HCE1 / HCW2 / HNLI 感知器官 + memory_engine SQLite RAG），AGENTS.md 已重写为现行架构铁律。";
  static provenance = [{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":34,"seq":8617,"note":"archivist update","updated_at":"2026-12-27T07:29:57.964437400+00:00"},{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":35,"seq":9104,"note":"archivist update","updated_at":"2026-12-27T07:57:59.866152400+00:00"}];
}