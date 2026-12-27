class VisionHippoV3 {
  static kind = "module";
  static tags = ["rust","hippocampus","vision","hcv1","encoder","cpu","training_script","distillation"];
  static anchors = ["hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs","scripts/train_vision_hippo_v3_a100.py"];
  static rules = [
    "hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs 是视觉海马体 HCV1 的纯 CPU Rust 实现（权重带 HCV1 头），与 HCE1 文本 clause 编码器（clause_hippo_256.rs）是两套独立底座，版本号各自演进。",
    "scripts/train_vision_hippo_v3_a100.py 训练的 HCV1 v3 只用 256×256 的 PIL 合成界面作为输入；把真实 1080p 屏幕整屏缩到 256×256 会把小字压成马赛克，因此 v3 不适用于真实桌面的整屏编码。",
    "引用视觉海马体能力或性能口径前先确认对象是 HCV1（视觉）还是 HCE1（文本），不要把 HCE1 的能力与校验口径套到 HCV1 上。", "hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs 同时承载两套视觉权重格式：HCV1（整屏编码）与 HCW1（局部控件切片 WidgetVisionEncoder），加载时各自校验 magic 与版本号，两套格式的头布局不能互读。"
  ];
  static summary = "HCV1 视觉海马体：hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs 的纯 CPU 图像编码器，配合 scripts/train_vision_hippo_v3_a100.py 在 256×256 PIL 合成界面上训练 v3，整屏缩放会压缩真实桌面的小字。";
  static provenance = [{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":28,"seq":4387,"note":"archivist update","updated_at":"2026-12-27T05:36:33.886313200+00:00"}];
}