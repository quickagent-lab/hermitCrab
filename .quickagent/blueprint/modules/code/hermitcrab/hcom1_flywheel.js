class Hcom1TextFlywheelTrainer {
  static kind = "module";
  static tags = ["python", "training", "hcom1", "flywheel", "model_selection", "anti_leak"];
  static anchors = ["scripts/train_hcom1_text_flywheel_a100.py", "scripts/train_hcom1_text_flywheel_a100.py::main"];
  static rules = ["scripts/train_hcom1_text_flywheel_a100.py 训练 HCOM1 算子大脑权重；best_state 只按从训练集切出的内部干净验证集挑选（--val-ratio 默认 0.10，score 为 VAL_CS、VAL_REAL、VAL_CODE 三者的 dec+F1 之和），三套冻结盲测集不参与选优。", "内部验证集切分：普通样本按 --seed 派生的随机数打乱后切出；三胞胎按 triplet_id 整组隔离，同一组不会同时落入 fit 与 val；代码验证集用 TRAIN_SYLLABLES 生成 300 条，测试词根池 TEST_SYLLABLES 只用于盲测。", "三套冻结盲测（UNSEEN_3DOM_BLIND / REAL_SESSIONS_BLIND / NEWPROJ_CODE_RAG）只在训练循环结束后一次性评估：先输出末轮零选优基线，再加载 best_state 输出选优版报告，两份结果可直接对照。", "--rebalance-real-rare 只在真实会话训练 fit 切分里重采样稀缺类：BLOCK_CONFLICT 追加 1 份（合计 ×2）、ASK_TEACHER 追加 3 份（合计 ×4）；验证与盲测切分不重采样。", "对照：scripts/train_hippo1_v7_orth_a100.py（HCE1 v7）选优同样只用验证集，盲测指标只做观察记录。"
    
    
    
    
  ];
  static summary = "HCOM1 文本飞轮训练脚本（A100）：从训练集切出内部干净验证集挑选 best_state，三套冻结盲测集只在训练结束后一次性评估并附末轮零选优基线；可轻量重采样真实会话稀缺类。";
  static provenance = [{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":10,"seq":1657,"note":"archivist update","updated_at":"2026-12-27T03:46:20.435907900+00:00"}];
}