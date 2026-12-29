class NesDd2Conflict12 {
  static kind = "module";
  static domain = "code";
  static tags = ["python","nes","double_dragon_2","hermitcrab","sequence_model","conflict_detector","counterfactual_label","frozen_parent","offline_only"];
  static anchors = [
    "scripts/dd2_sequence/conflict12.py",
    "scripts/dd2_sequence/conflict12.py::frozen",
    "scripts/dd2_sequence/conflict12.py::Conflict",
    "scripts/dd2_sequence/conflict12.py::make",
    "scripts/dd2_sequence/conflict12.py::main",
    "scripts/dd2_sequence/audit_conflict12.py",
    "scripts/dd2_sequence/audit_conflict12.py::audit",
  ];
  static summary = "《双截龙2》序列大脑第十二轮「因果冲突检测器」离线模块（scripts/dd2_sequence/conflict12.py / audit_conflict12.py）：在完全冻结的第八轮 nested 视觉之上训练一个 68→32→1 的小 MLP，输入只用第 t 步可得的信息（当前 64 维视觉、上一步两路预测、帧差均值、该步 wake 门控），标签是「上一步的结论在第 t 步是否被推翻」，用带 pos_weight=3 的 BCEWithLogits 训练并落盘 conflict.pt 与 fit.json，audit 脚本按 precision / recall / f1 在 valid 与 held（rows('held') + build）上评测；只离线消费事件缓存，未接入 play.rs，也不接管手柄。";
  static rules = [
    "模块构成与冻结前提（scripts/dd2_sequence/conflict12.py / audit_conflict12.py）：Conflict 是 68→32→1 的 MLP（nn.Sequential(Linear(64+2+1+1,32), ReLU, Linear(32,1))，forward 对末维 squeeze）；frozen() 直接按路径加载 D.parent/'dd2-round8'/'events'/'last'/'nested.pt' 到 Nested().eval().requires_grad_(False)，不校验 WEIGHTS 摘要——conflict12.WEIGHTS 与 fit.json 里的 weights 只是记录值，不是强制校验（与 expression9.frozen() 的摘要断言口径不同）；输出目录 OUT = Path(os.environ.get('DD2_R12_OUT', D.parent/'dd2-round12'))/'conflict'。",
    "检测器的输入与标签口径（conflict12.make）：特征 68 维 = 当前视觉 x(64) + 上一步预测 prev(2，取自 net 输出) + 帧差均值 delta.mean(-1)(1) + 该步 wake 门控 gates(1)，其中 delta[:,1:] = (x[:,1:] − x[:,:-1]).abs()、prev[:,1:] = out[:,:-1]；标签 target[:,1:] = ((out[:,:-1,...,0] >= 0) != y[:,1:])，即第 t 步只回答「上一步的结论在第 t 步是否被推翻」。特征只用 t 步可得的当前画面、上一步预测、帧间变化与门控，目标用同一步的真实观察，因此是因果监督而非泄漏未来。",
    "数据源与评测口径：train / valid 走 event_cache.read(split)，held 走 rows('held') + build（与第十一轮一致的留出集口径）；audit_conflict12.audit(split) 读 fit.json 与 conflict.pt，以 p = model(x) >= 0 与 y 计算 tp / pos / actual 及 precision = tp/max(1,pos)、recall = tp/max(1,actual)、f1 = 2·tp/max(1,pos+actual)，结果写入 OUT/(split+'.json') 并把 fit.json 的 weights 与 changed 一并带出。",
    "训练配方（conflict12.main）：AdamW lr=0.002、12 轮、批 2048、BCEWithLogits 且 pos_weight=3.0（正类稀缺加权），torch.set_num_threads(2)、torch.manual_seed(121212)；每轮记录 train / valid 损失，保存 conflict.pt 后立即重载并逐张量断言相等，fit.json 记录 weights / epochs / changed（权重实际变动元素数）/ parameters / train / valid 样本数。",
    "边界：冲突检测器只离线消费事件缓存，没有 play.rs 入口、不进入感受槽或策略，也未接管任何手柄动作；它对应第十轮提案「先只训练预测残差 / 失效判断 / 回溯起点」的第一步，第十三轮 rewrite13.py 才把它接到第九轮表达式图的局部重算上。",
  ];
}