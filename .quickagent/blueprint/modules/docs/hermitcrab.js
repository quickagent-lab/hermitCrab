export class ReadmeMathPaper {
  static tags = ["hermitcrab", "readme", "documentation", "bilingual", "paper_style", "naming", "math_formulation", "dual_license"];
  static kind = "document";
  static domain = "docs";
  static anchors = ["README.md"];
  static rules = ["项目正式名称是 HermitCrab（寄居蟹）；README.md 与面向用户的文档统一使用该名称，历史别名 bert_simple 已从 README 移除，改写文档时不要回退到旧名。", "README.md 采用中英双语、论文式结构组织内容：摘要 / Abstract、核心公理与架构、逐模块数学剖析、纯 CPU 实测基准、已知边界与反作弊审计、仓库导航与复验命令、许可与版权声明。", "文档叙述须与实现口径一致：HCE1 表面编码器保留标准 Softmax 注意力，『零 Softmax』只适用于 HCOM1 算子大脑，不能混写。", "改写 README 时保留已知边界与反作弊审计结论（语料同主题近义改写重合、选优只用内部验证集），不要把它们改写成已消除或已保证。", "仓库现存 Rust 数学实现是 hermitcrab_rs/src 的现代核心文件（lib.rs、v2/mod.rs、v2/math64.rs、hcom1_operator.rs、reasoning_layer.rs、memory_engine.rs、hippocampus_v2/{mod,clause_hippo_256,vision_hippo,nli_cross}.rs、bin/hermitcrab_memory_engine.rs）以及 scripts/train_hippo1_v7_orth_a100.py 与 scripts/train_hcom1_text_flywheel_a100.py；改动这些实现时需同步更新 README 对应章节。旧 3D 线文件（math3d.rs、v2/projector_logic.rs、v2/inner_algebra.rs、v2/hierarchical_folding.rs）已从仓库删除，文档不得再引用它们。"];
  static summary = "寄居蟹（HermitCrab）的 README 为中英双语、论文式数学实现剖析文档：统一正式命名并弃用 bert_simple，按摘要→核心公理→逐模块数学剖析→CPU 基准→边界与审计→仓库导航→许可声明的结构编写，数学内容对应仓库已有实现文件。";
  static provenance = [{"task_id":"task_814a097e5744fb54a94fc1910f8174c9","turn":2,"seq":371,"note":"archivist update","updated_at":"2026-12-27T05:54:17.953006+00:00"},{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":31,"seq":6243,"note":"archivist update","updated_at":"2026-12-27T06:14:46.994145400+00:00"}];
}
