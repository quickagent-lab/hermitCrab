class Hcom1Operator {
  static kind = "module";
  static tags = ["rust", "hcom1", "operator", "single_room", "nested_expression", "nested_q_expr", "readability_adapter"];
  static anchors = ["hermitcrab_rs/src/hcom1_operator.rs", "docs/PURE_TEXT_DISTILLATION_PROGRESS.md"];
  static rules = ["定位 HCOM1 算子大脑的内部实现查 hermitcrab_rs/src/hcom1_operator.rs；推理路径可读表达式的字段名是 nested_q_expr，分层数是 num_layers。","『单房』指整个算子大脑只有一套共享的 64D（8×8）参数仓库与工作空间，不按医疗 / 安全 / 金融 / 代码等领域拆成多个独立房间；按领域分房属于 V2 多房协同设计线，与当前已落地形态不同。","『合并成一个嵌套数学式』描述的是同一次推理内的计算形态：在同一个 8×8 空间里叠 num_layers 层，每层取最活跃的左乘算子 M_L（施加规则/前提）与右乘算子 M_R（抵消已完成历史、区分逆序），逐层嵌套成 M_L[..](M_L[..](q_goal) ⊖ M_R[..]) 形式的复合表达式；它与『单房』说的是两个不同维度，二者不冲突。","上报的 nested_q_expr 是从每层权重最高的左右算子槽位筛选后反推出来的可读表达式，供人与宿主检查推理路径；它不是完整前向，真实前向还同时包含多槽加权混合 M_eff = cap(Σ w_j O_j)、补空间分支 Y_C 与门控混合 mix_val / mix_gate，比较或引用 nested_q_expr 时不得把它当作全部计算。", "HCOM1 权重加载会硬校验 d_model == 64（8×8），不匹配直接返回错误 \"HCOM1 requires d_model=64 (8x8), got {d_model}\"；把 HCOM1 大脑升到 16×16（D=256）不是调配置，必须同时改加载器并重训权重。"];
  static summary = "HCOM1 算子大脑的内部形态：单一共享 64D（8×8）工作空间配 num_layers 层嵌套算子复合计算，权重加载硬校验 d_model==64；nested_q_expr 是逐层最高权重槽位反推的可读表达式，完整前向另含多槽加权混合、补空间分支与门控混合。";
  static provenance = [{"task_id":"task_814a097e5744fb54a94fc1910f8174c9","turn":7,"seq":860,"note":"archivist update","updated_at":"2026-12-27T06:08:50.654576200+00:00"}];
}
