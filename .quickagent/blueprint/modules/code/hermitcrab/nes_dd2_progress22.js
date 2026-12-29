class NesDd2Progress22 {
  static kind = "module";
  static domain = "code";
  static tags = ["python","numpy","nes","double_dragon_2","hermitcrab","dd2_sequence","progress_probe","frame_shift","negative_result","offline_only"];
  static anchors = [
    "scripts/dd2_sequence/progress_probe22.py",
    "scripts/dd2_sequence/progress_probe22.py::shift_error",
    "scripts/dd2_sequence/progress_probe22.py::episode",
    "scripts/dd2_sequence/progress_probe22.py::run",
    "docs/DD2_ROUND22_HANDOFF.md",
  ];
  static summary = "《双截龙2》序列大脑第二十二轮「全局画面平移是否代表有效推进」离线探针（scripts/dd2_sequence/progress_probe22.py）：在裁剪后的灰度 playfield 上对相邻帧做全局位移搜索（dy∈[-5,5]、dx∈[-7,7]）取重叠区平均绝对差最小的位移为平移量，按低残差筛出稳定平移步，再与 trace.f32 的动作索引与得分/掉血/掉命事件列交叉统计；已核实结论是全局画面平移与真实有效进展相关性弱（HUD 事件更多出现在静止步），因此未训练弱标签 progress head、未改默认控制器、未扩大 held，下一步提案转向对象级连续跟踪后用对象间相对位置变化定义有效推进。";
  static rules = [
    "模块职责与依赖（scripts/dd2_sequence/progress_probe22.py）：第二十二轮「全局画面平移是否代表有效推进」的离线探针。只从 workspace.D 下的 D/'clips'/<split>_* 局目录读取 frames.u16 与 trace.f32（并断言 len(frames) == len(trace) + 1），不加载任何模型权重、不改 play.rs、不产生训练产物；结果落盘到 D/'progress_probe22.json'，主入口对 train / valid / held 三个 split 各跑一遍 run()。",
    "平移搜索口径（progress_probe22.shift_error / episode）：把 frames.u16 按 (-1, 3, 120, 128) 重塑并除以 1020 后对三通道求均值得到灰度图，取 playfield 裁剪区 rows 8..112、cols 8..120 以避开 HUD 与画面边缘；在 dy ∈ [-5, 5]、dx ∈ [-7, 7] 的 11×15 候选位移里取重叠区平均绝对差 shift_error 最小的 (dx, dy) 作为该步全局平移，同时保留未对齐的 raw 平均差。每步再从 trace.f32（每步 88 个 f32）取第 80 列移动动作索引、81 列绝招索引与 83/84/85 列的得分 / 掉血 / 掉命事件列，拼成 9 列行数组。",
    "判据与统计口径（progress_probe22.run）：motion = |dx| + |dy| > 0；clean_motion = motion 且最小平移残差 err < 0.08（只有低残差才算稳定平移）；HUD 事件取得分 / 掉血 / 掉命三列之和。每个 split 输出 steps / motion / clean_motion / raw_q / err_q（0.5, 0.9, 0.99 分位）与 dx_q / dy_q（0.1, 0.5, 0.9 分位）、motion_hud（稳定平移步中带 HUD 事件的步数）、still_hud（静止步中带 HUD 事件的步数）与 action_motion（各移动动作索引 0..8 的稳定平移步数）。",
    "已核实结论（负结果）：全局画面平移与真实有效进展相关性弱——held 中能检测到稳定平移的步只占少数，且 HUD 事件（得分 / 掉血 / 掉命）更多出现在静止步而非平移步，所以「画面在移动」不能代表角色推进、路线有效或可达空间增加。据此没有训练弱标签 progress head、没有修改默认控制器、没有扩大 held 集；该探针输出不应被当作推进信号接入门控或训练。",
    "边界与提案：探针只度量整幅画面的刚体平移，无法区分主角、敌人、平台 / 梯子与镜头自身的运动，属于离线诊断而非任何在线控制输入；下一步提案是先做对象级连续跟踪（分离主角 / 敌人 / 平台梯子 / 镜头运动），再用对象之间相对位置变化定义「有效推进」替代全局画面变化（属待验证提案）。",
  ];
}