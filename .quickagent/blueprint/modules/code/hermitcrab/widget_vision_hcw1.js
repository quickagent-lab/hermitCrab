class Hcw1WidgetEncoder {
  static kind = "module";
  static tags = ["rust","hippocampus","vision","hcw1","encoder","cpu","widget_crop","fp16","parity"];
  static anchors = ["hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::WidgetVisionEncoder","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::WidgetVisionEncoder::load_hcw1","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::WidgetVisionEncoder::encode_widget_rgb","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::WidgetVisionEncoder::encode_widgets_batch","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::WidgetVisionEncoder::ground_widget_intent","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::WidgetVisionEncoder::verify_frozen_0bit"];
  static rules = [
    "HCW1 二进制格式：4 字节 magic `HCW1` + u32 版本（当前 1）+ 几何头（in_w、in_h、c_mid、d_model、num_layers、num_heads、ffn_dim、out_dim、num_actions、num_states）+ conv1/conv2 各自的 (out_c, in_c, kh, kw, stride, pad) 与 FP16 权重，加载时校验 magic、版本号、d_model % num_heads == 0；token 网格为 (in_h/16) × (in_w/16)。",
    "推理几何：输入是保持长宽比 letterbox 过的 160×64 RGB 控件切片（归一化 (v/255 − 0.5) × 2，按通道优先排列），conv1(3→32, k=5, s=4, pad=2) 后接 0.5·ReLU²，conv2(32→192, k=4, s=4) 得到 4×10=40 个 token，加 0.25 倍二维正弦位置编码，4 层 Pre-RMSNorm Transformer（4 头），末层 RMSNorm 后做带正门控的 ReLU² 注意力池化（pool_q，不加 Softmax），proj_widget 投到 128D 并 L2 归一化，另有 6 类 action_head 与 6 类 state_head。",
    "枚举固定：WIDGET_STATE_NAMES = [enabled, input_box, tab, toggle, selected, danger]，越界索引回退 enabled；action 名取自 ACTION_NAMES，越界回退 click。改枚举顺序须与训练脚本 STATE2ID/ACT2ID 同步。",
    "输出与接地：encode_widget_rgb 返回 EncodedWidget{vec_128d, action_logits, state_logits, action_id/action, state_id/state}；encode_widgets_batch 用 rayon 并行编码整屏切片；ground_widget_intent 对候选控件做纯点积排序，取最高分与次高分为 best_cos/second_cos，控件为空或 best_cos < min_cos 时返回 found=false——这一步同样不引入 Softmax。",
    "0-bit 冻结校验：load_hcw1 末尾用 FNV-1a 风格 checksum 遍历全部参数存为 frozen_ck，verify_frozen_0bit() 每次重算比对，不相等即视为权重被改动。",
    "HCW1 的 128D 向量对齐的是冻结 HCE1 v7 球面，与 HCV1 v3 的整屏编码不是同一套权重与性能口径，引用结论时不要互相套用。",
  ];
  static summary = "HCW1 v4 局部控件切片视觉海马体：vision_hippo.rs 的纯 CPU Rust WidgetVisionEncoder，读 HCW1 权重把 160×64 RGB 控件切片编码成对齐冻结 HCE1 v7 球面的 128D 向量，附 6 类 action/state 分类头，并在同屏候选中做无 Softmax 点积接地。";
}