class AntiShortcutAudit {
  static kind = "module";
  static tags = ["python", "audit", "anti_shortcut", "anti_leak", "benchmark", "data_hygiene"];
  static anchors = ["scripts/audit_antishortcut_v3.py", "data/quickagent_bench/blueprint_fuzzy_50.json"];
  static rules = [
    "scripts/audit_antishortcut_v3.py 的反作弊审计分层：检查算子与记忆源码是否含硬编码同义词桥、中英词典与关键词触发器；按 goal/hop 精确比对盲测集与训练语料的原句重合；核对符号基准的训练词根池 TRAIN_SYLLABLES 与测试词根池 TEST_SYLLABLES 是否互斥；再核对模型选优是否接触盲测集。",
    "精确重合为零只说明没有原句泄露，不说明没有同主题改写：老蒸馏语料 hippo1_distill_v3 与 blueprint_fuzzy_50、hard_eval_100 的部分题目存在同主题近义问法（bigram Jaccard 约 0.4–0.5 量级）。",
    "解读这几套基准时要把同主题近邻题与真正未见题分开；剔除这类题目后剩余题目的表现才代表纯泛化。",
    "领域/词根池隔离与同主题改写是不同层面的泄露：UNSEEN_3DOM 一类盲测按领域与训练集隔离，符号基准按互斥词根池隔离，审计时要分别验证，不能只凭精确匹配零重合下结论。"
  ];
  static summary = "反作弊审计脚本：分层核查硬编码词桥、盲测与训练语料的原句/领域/词根池隔离，以及模型选优是否接触盲测集，并暴露老蒸馏语料的同主题改写重合。";
}