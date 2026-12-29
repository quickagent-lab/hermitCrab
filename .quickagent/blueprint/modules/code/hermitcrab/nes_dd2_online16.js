class NesDd2Online16 {
  static kind = "module";
  static domain = "code";
  static tags = ["python","pytorch","nes","double_dragon_2","hermitcrab","dd2_sequence","conflict","direction_gate","causal_gate","offline_only"];
  static anchors = [
    "scripts/dd2_sequence/online16.py",
    "scripts/dd2_sequence/online16.py::load_models",
    "scripts/dd2_sequence/online16.py::causal_prob",
    "scripts/dd2_sequence/online16.py::gate_episode",
    "scripts/dd2_sequence/online16.py::main"
  ];
  static summary = "《双截龙2》序列大脑第十六轮「因果保守方向门控」离线脚本（scripts/dd2_sequence/online16.py）：复用第十二轮冻结的冲突检测器与同一套 68 维特征，对留出局已录好的按键轨迹逐步打分，只有连续两步冲突且该步无推进、无受伤/掉命时才把该步方向位清零（攻击与跳跃位不动），并内置未来帧扰动自检；输出门控后的 actions.bin 与 gate.json，仍是离线 teacher-forced 回放，未接入 play.rs 实时控制器，也未验证闭环收益。";
  static rules = [
    "模块职责与依赖（scripts/dd2_sequence/online16.py）：第十六轮「因果保守方向门控」离线脚本。load_models() 用 conflict12.frozen().eval() 得到冻结的第八轮 nested，并用 Conflict().eval() 载入第十二轮 D.parent/'dd2-round12'/'conflict'/'conflict.pt'（map_location='cpu'、weights_only=True）；输出目录 OUT = Path(os.environ.get('DD2_R16_OUT', 'outputs/dd2-round16'))/'online'；只处理 event_cache 的 held 局（rows('held') + build），不写 play.rs 入口、不产生任何实时控制。",
    "特征与因果自检（online16.causal_prob）：与 conflict12 / rewrite13 / direction15 同口径的 68 维特征 [x, prev, delta.mean(-1), gates] 喂 Conflict，sigmoid 后在 tile 维 amax 得到每步冲突概率 prob；阈值 THRESHOLD = 0.90。函数内自带未来扰动自检：时间窗长度 >= 4 时把第 3 步之后的帧取反（1.0 - altered）重算全链，断言 prob[:, :cut+1] >= THRESHOLD 的布尔结果逐位相同——它只断言阈值化后的前缀判定一致，不是原始概率逐位相等，因此不能当作「概率值完全因果」的证明。改动 conflict12.make 的特征口径时 conflict12 / rewrite13 / direction15 / online16 四处须同步。",
    "触发条件与只清方向位（online16.gate_episode）：比 direction15 的单阈值触发更保守——只有 step >= 2、连续两步冲突（streak >= 2）、该步无推进（trace[step, 83] == 0）且无受伤/掉命（trace[step, 84] == 0 且 trace[step, 85] == 0）四条同时成立时，才把该步动作区间 [cursor, end) 的方向位清零（edited[i] &= ~DIRECTION_BITS，DIRECTION_BITS = 16 | 32 | 64 | 128），攻击与跳跃位保持不变。步长取自 trace.f32 第 82 列 durations（每步 88 个 f32），断言 covered <= len(original) 与 cursor == covered，尾部 tail_frames 不触碰；另断言所有改动帧 (original ^ edited) & ~DIRECTION_BITS == 0，并在 gate.json 记录 direction_only = true、future_labels_used = false、action_override = 0。",
    "输出（online16.gate_episode / main）：每局在 OUT/<局目录名>/ 写 actions.bin（门控后的按键序列）与 gate.json（字段含 name / steps / frames / covered / tail_frames / threshold / fired / changed_frames / fired_steps / direction_only / future_labels_used / action_override）；main() 把 episodes / episodes_count / changed_frames / fired 汇总写入 OUT/summary.json。",
    "边界与提案：门控仍作用在已录好的轨迹按键上（离线 teacher-forced 回放），未接入 play.rs 的实时 Rust 控制器；动作位审计与内置 NES 回放只验证链路可跑与方向位约束，尚未证明能提高通关率或降低受伤率。下一阶段提案是把同一门控应用到实时闭环的下一步动作，并统计停滞率、掉血、掉命与推进距离，指标无改善则不扩大接管范围（属待验证提案）。",
  ];
}