class NesDd2Direction15 {
  static kind = "module";
  static domain = "code";
  static tags = ["python","pytorch","nes","double_dragon_2","hermitcrab","dd2_sequence","conflict","direction_gate","offline_only"];
  static anchors = [
    "scripts/dd2_sequence/direction15.py",
    "scripts/dd2_sequence/direction15.py::load_model",
    "scripts/dd2_sequence/direction15.py::episode",
    "scripts/dd2_sequence/direction15.py::main",
  ];
  static summary = "《双截龙2》序列大脑第十五轮「只门控是否继续当前方向」离线脚本（scripts/dd2_sequence/direction15.py）：复用第十二轮冻结的冲突倾向模型与同一套 68 维特征，对留出局已录好的按键轨迹逐步打分，冲突概率达阈值（0.90）的步只清零方向位、保留攻击与跳跃位，并把门控后的 actions.bin 与 gate.json 落盘；它是预计算轨迹上的离线门控，不是在线闭环，也未接入 play.rs 实时控制器。";
  static rules = [
    "模块职责与依赖（scripts/dd2_sequence/direction15.py）：第十五轮「只门控是否继续当前方向」的离线脚本。load_model() 用 Conflict().eval() 加载第十二轮 D.parent/'dd2-round12'/'conflict'/'conflict.pt' 并配 conflict12.frozen()（冻结的第八轮 nested，按路径加载、不校验摘要）；输出目录 OUT = Path(os.environ.get('DD2_R15_OUT', 'outputs/dd2-round15'))/'direction'；只处理 event_cache 的 held 局（rows('held') + build），不写 play.rs 入口、不产生任何实时控制。",
    "特征与触发口径（direction15.episode）：与 conflict12 / rewrite13 同口径的 68 维特征 [x, prev, delta.mean(-1), gates] 喂 Conflict，sigmoid 后在 tile 维 amax 得到每步冲突概率 prob；阈值 THRESHOLD = 0.90，且只在 step >= 2 时才可能触发（前两步不门控）。改动 conflict12.make 的特征口径时这三处（conflict12、rewrite13、direction15）须同步。",
    "只清方向位（关键约束）：DIRECTION_BITS = 16 | 32 | 64 | 128（上/下/左/右）；某步触发时把该步动作区间 [cursor, end) 内的方向位清零（edited[i] &= ~DIRECTION_BITS），攻击与跳跃位保持不变。步长取自 trace.f32 第 82 列 durations（每步 88 个 f32），并断言 frame_count <= len(original) 与 cursor == frame_count；轨迹尾部多出的 tail_frames 帧不触碰；另断言所有改动帧 (original ^ edited) & ~DIRECTION_BITS == 0，并在 gate.json 记录 direction_only = true 与 action_override = 0。",
    "输出（direction15.episode）：每局在 OUT/<局目录名>/ 写 actions.bin（门控后的按键序列）与 gate.json，字段含 name / steps / frames / threshold / fired / fired_steps / changed_frames / direction_only / action_override / tail_frames / original（原始 actions.bin 路径）。",
    "边界与提案：门控作用在已录好的轨迹按键上，属于离线预计算而非在线闭环，也未接入 play.rs 的实时 Rust 控制器，因此不能据此宣称实机行为已被接管；下一步提案是把它改成在线闭环，并要求「持续预测残差 + 当前方向无进展 + 无新危险事件」同时成立后才暂停当前方向（属待验证提案）。",
  ];
}