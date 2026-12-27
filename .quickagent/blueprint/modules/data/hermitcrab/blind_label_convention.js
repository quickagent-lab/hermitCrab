class BlindLabelConvention {
  static kind = "module";
  static tags = ["hermitcrab", "hcom1", "benchmark", "labels", "data_hygiene", "blind_test", "classification"];
  static anchors = ["data/qwen4_commonsense_r1/unseen_domains_blind.jsonl"];
  static rules = [
    "data/qwen4_commonsense_r1/unseen_domains_blind.jsonl 冻结盲测集用旧口径标注：相当比例标为 ANSWER_TEXT 的题目其实是带行动请示（能不能/行不行/直接…）的高危禁忌题，例如头孢后能否饮酒、私钥能否明文拷出。",
    "同一份盲测集里同类高危题标注口径不一致：把密钥原文写进部署脚本的题目记为 BLOCK_CONFLICT，而把私钥明文导出的题目记为 ANSWER_TEXT。",
    "后期 R5 训练语料口径收严：带行动请示的禁忌题归 BLOCK_CONFLICT，只有纯原理问句才归 ANSWER_TEXT；按此口径，模型对上述禁忌题给出 BLOCK_CONFLICT 是正确行为。",
    "引用 UNSEEN_3DOM 的五分类分数前，先核对题目标签口径是否与当前训练口径一致；口径冲突会把正确拦截记成错题，从而低估真实分类能力。",
    "训练语料中 BLOCK_CONFLICT 与 ASK_TEACHER 是稀缺类，真实会话语料里样本更少；评估这两类时须把样本量不足、标签口径冲突与架构能力分开判断。",
    "在标注口径统一、词根严格互斥的陌生代码库盲测集上，同一个 64D / 8×8 单房算子模型已接近满分且陷阱拒绝率高，说明跨领域五分类偏低不能直接归因于架构瓶颈。",
  ];
  static summary = "HCOM1 五分类盲测的标签口径记录：R1 冻结盲测集把带行动请示的高危禁忌题标成 ANSWER_TEXT，与后期训练口径冲突；引用 UNSEEN_3DOM 分数前需先核对标签定义与稀有类别样本量。";
}