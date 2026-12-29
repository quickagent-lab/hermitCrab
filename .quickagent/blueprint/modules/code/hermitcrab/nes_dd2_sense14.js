class NesDd2Sense14 {
  static kind = "module";
  static domain = "code";
  static tags = ["python","pytorch","nes","double_dragon_2","hermitcrab","dd2_sequence","conflict","sense","tendency","offline_only"];
  static anchors = [
    "scripts/dd2_sequence/sense14.py",
    "scripts/dd2_sequence/sense14.py::Tendency",
    "scripts/dd2_sequence/sense14.py::Tendency.__init__",
    "scripts/dd2_sequence/sense14.py::Tendency.forward",
    "scripts/dd2_sequence/sense14.py::load_xy",
    "scripts/dd2_sequence/sense14.py::train",
    "scripts/dd2_sequence/sense14.py::evaluate",
    "scripts/dd2_sequence/sense14.py::main",
  ];
  static summary = "《双截龙2》序列大脑第十四轮「把第十二轮冲突倾向有界接入既有感官槽」离线脚本（scripts/dd2_sequence/sense14.py）：在完全冻结的第八轮视觉大脑上用 conflict12 的 68 维特征训练 68→24→2 的 Tendency 小网络，把 2 维倾向乘 0.055 写入 30D 感受向量的最后两维并断言偏移上限，不改按键、未接入 play.rs。";
  static rules = [
    "模块职责与依赖（scripts/dd2_sequence/sense14.py）：把第十二轮冻结的冲突检测器输出接进既有的 30D 感受槽。训练与评测数据都来自 conflict12.make（68 维特征 = 当前视觉 x(64) + 上一步预测 prev(2) + 帧差均值 delta.mean(-1)(1) + 该步 wake 门控 gate(1)），视觉大脑用 conflict12.frozen() 冻结（按路径加载第八轮 nested.pt，requires_grad_(False)）；输出目录 OUT = Path(os.environ.get('DD2_R14_OUT', 'outputs/dd2-round14'))/'sense'。整条链路只离线运行，不改 sense.bin、不改 play.rs、不产生任何手柄动作。",
    "Tendency 网络与目标构造（sense14.Tendency / load_xy）：Tendency 为 nn.Sequential(Linear(68,24), Tanh, Linear(24,2))；gate = x[:, -1:].clamp(0,1)，target = stack((y, maximum(y, gate)))，即第一通道是冲突标签本身、第二通道是「冲突或门控已开」；损失为 BCE with logits，AdamW lr=0.002、12 轮、批 2048，torch.set_num_threads(1)、随机种子 141414；每轮把 train / valid 损失记进 fit.json。",
    "权重持久化纪律（sense14.train）：保存 OUT/'tendency.pt' 后立即 torch.load 回来逐张量断言相等，并统计相对初始权重发生变化的元素数 changed 与参数总数 parameters，连同 train / valid 样本数写入 fit.json。",
    "有界感受注入（sense14.evaluate）：按 prob[:,0] >= 0.5 报 precision / recall / f1；同时把倾向写进 30D 感受向量的最后两维 memory[:,28] = 0.055*prob[:,0]、memory[:,29] = 0.055*prob[:,1]，并断言 max|memory| <= 0.055、action_override = 0——感受只作内部倾向、不在输出端覆盖按键，符合情绪职责边界公理。注意索引 28/29 与 sense 器官里重复感知的两路 EMA 是同一槽位，本轮产出的是离线张量，尚未与 sense.bin 的在线记忆合并。",
    "结果口径（sense14.main）：valid 与 held 各评一次，results.json 记录 split / n / tp / fp / fn / precision / recall / f1 / max_offset / mean_offset / action_override，两个 split 的 memory 张量另存为 valid_memory.pt 与 held_memory.pt（不进 results.json）。",
    "边界：本轮只证明「冲突倾向可以作为有界感受偏移离线产出」，未接入实时控制器、未改 play.rs 的 sense 模式，也不代表闭环轨迹上的行为改善。",
  ];
}