class Hcw2VisionOrgan {
  static kind = "module";
  static tags = ["rust","hippocampus","vision","hcw2","encoder","cpu","ctc","ocr","widget_crop","fp16","parity"];
  static anchors = ["hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::HCW2VisionOrgan","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::HCW2VisionOrgan::load_hcw2","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::HCW2VisionOrgan::encode_widget_rgb","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::HCW2VisionOrgan::verify_frozen_0bit","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::HCW2WidgetOutput","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::Conv2dRect","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::build_1d_pe_rs","hermitcrab_rs/src/bin/hermitcrab_memory_engine.rs::run_verify_hcw2_parity","hermitcrab_rs/src/bin/hermitcrab_memory_engine.rs::run_demo_eye_brain_mouth"];
  static rules = [
  "HCW2（v6）视觉器官是 vision_hippo.rs 里独立于 HCV1（整屏）与 HCW1（v4 控件切片）的第三套权重格式：magic `HCW2`、HCW2_VERSION = 1，load_hcw2 先校验 magic 与版本号；HCW1/HCV1/HCW2 三套头布局不能互读。",
  
  "HCW2 字符表随权重写入：导出先写 id_to_char 表（index 0 为空串 blank，其后为长度 + UTF-8 字节），Rust 侧用同一表还原字符串，改字符表顺序会同时影响 Python 导出与 Rust 解码。",
  "HCW2WidgetOutput 字段为 seen_text、vec_128d（对齐冻结 HCE1 v7 的 128D 单位球面）、action_logits、state_logits、action_id/action、state_id/state；向量侧沿用零 Softmax 的稀疏 ReLU² 池化 + proj_widget。",
  "0-bit 冻结校验：load_hcw2 末尾算 FNV-1a 风格 checksum 存为 frozen_ck（Conv2dRect::fnv 对权重按 step_by(31) 采样），verify_frozen_0bit() 每次重算比对；不相等即视为权重被改动。",
  "定位 HCW2 加载与纯像素读字查 HCW2VisionOrgan::load_hcw2 / encode_widget_rgb，定位 Python 训练与导出查 scripts/train_vision_hcw2_ocr_a100.py，二进制侧位级验收与闭环演示查 run_verify_hcw2_parity / run_demo_eye_brain_mouth。", "HCW2 读字路径：输入 IN_W×IN_H RGB 控件切片（(v/255 − 0.5) × 2，通道优先；几何头随权重文件写入并由加载器 read_u32 逐字段读入，例如 v6 权重是 192×48 / d_model=192，v7 鹰眼权重是 256×64 / d_model=224 / 6 层，同一格式承载不同分辨率），经 conv1/conv2/conv3 三级 stride=2 卷积保 1px 汉字笔画，再由 conv_col 压成 1 行水平阅读列，加 build_1d_pe_rs 的 1D 位置编码后过 num_layers 层 Pre-RMSNorm 注意力，末层 RMSNorm 后 ctc_head 逐列 argmax 贪心 CTC 解码（index 0 为 blank，跳过 blank 与连续重复 id）得到 seen_text。"
];
  static summary = "HCW2 视觉器官（v6 与 v7 鹰眼共用同一 HCW2 v1 线格式，几何由权重头决定）：vision_hippo.rs 的纯 CPU Rust 实现，用三级 stride=2 卷积保笔画 + CTC 贪心解码直接从原始像素读出控件文字 seen_text，同时输出对齐冻结 HCE1 v7 球面的 128D 向量与 action/state 分类，并做 0-bit 冻结校验。";
  static provenance = [{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":41,"seq":10042,"note":"archivist update","updated_at":"2026-12-27T08:58:49.612831900+00:00"}];
}