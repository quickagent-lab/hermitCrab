class NesDd2TrainingRoadmap {
  static kind = "proposal";
  static domain = "decision";
  static tags = ["docs","nes","double_dragon_2","hermitcrab","training_roadmap","handoff","ppo","dagger","proposal"];
  static anchors = ["docs/NES_DD2_TRAINING_ROADMAP.md"];
  static rules = [
    "docs/NES_DD2_TRAINING_ROADMAP.md 是《双截龙2》寄居蟹线的训练交接路线图：汇总现役各器官权重（文本耳 HCE1 v7、鹰眼 HCW2 v7、单房大脑 HCOM1 v1 R5c / v2 Clamped / v3 Dyn-Gate 与 HCOM1-MM v2 / v3、《双截龙2》里程碑 .hnes）及其复验命令、纯像素对象检测避坑规则、《双截龙2》第一关 5 阶段单调进度尺与 ES 盲猜瓶颈复盘。",
    "下一阶段训练路线（提案，尚未实现）：先在本地多核 Rust 采随机抖动轨迹，再把轨迹送到 A100 用真梯度 PPO/DAgger 更新，随后做双起点通关验收，最后在本地用 nes.video_record 录 4× 原声 MP4 做视觉验收。"
  ];
  static summary = "《双截龙2》寄居蟹线训练交接路线图（docs/NES_DD2_TRAINING_ROADMAP.md）：汇总现役各器官权重与复验命令、纯像素对象检测避坑规则、第一关 5 阶段单调进度尺与 ES 盲猜瓶颈复盘，并给出下一阶段『本地 Rust 采随机抖动轨迹 → A100 真梯度 PPO/DAgger 更新 → 双起点通关验收 → nes.video_record 录屏』的提案步骤。";
}