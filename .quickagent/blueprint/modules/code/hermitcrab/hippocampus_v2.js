class ClauseHippo256 {
  static kind = "module";
  static tags = ["rust", "hippocampus", "hce1", "surface_encoder", "architecture"];
  static anchors = ["hermitcrab_rs/src/hippocampus_v2/clause_hippo_256.rs", "hermitcrab_rs/src/memory_engine.rs::HermitCrabMemoryEngine::attach_clause_hippo_256"];
  static rules = [
    
    "HCE1（ClauseHippo256）内部句子编码器使用标准 Softmax 注意力与残差，只负责单句编码，不承担跨句推理。",
    "『零 Softmax / 零盲残差 / 零大 FFN』只适用于 HCOM1 算子大脑；描述 HCE1 耳朵与 HCOM1 大脑的架构口径时必须分开，不能混用。", "clause 表面编码器挂载入口是 HermitCrabMemoryEngine::attach_clause_hippo_256(Arc<ClauseHippo256>)，可选、只读共享权重；旧的 attach_hippo_512(Arc<Hippocampus512>) 兼容分支已随旧 512D 线移除。"
  ];
  static summary = "HCE1（ClauseHippo256）clause 表面编码器：memory_engine 可选挂载的只读句子编码权重，内部使用标准 Softmax 注意力与残差。";
  static provenance = [{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":31,"seq":6243,"note":"archivist update","updated_at":"2026-12-27T06:14:47.022555100+00:00"}];
}