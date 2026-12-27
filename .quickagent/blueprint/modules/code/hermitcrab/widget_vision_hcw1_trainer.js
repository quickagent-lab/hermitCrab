class Hcw1Trainer {
  static kind = "module";
  static tags = ["python","vision","hcw1","training_script","distillation","anti_shortcut","hce1_v7","fp16","parity","a100"];
  static anchors = ["scripts/train_vision_hcw1_v4_a100.py","data/vision_som_v4/raw_capture/manifest.json"];
  static rules = [
    "scripts/train_vision_hcw1_v4_a100.py 是 HCW1 v4 控件切片编码器训练器：读 data/vision_som_v4/distilled_widgets.jsonl，用 train_vision_hippo_a100.py 的 FrozenHCE1Encoder 把全部唯一意图一次性编码为冻结 HCE1 v7 128D 向量，再把每个控件切片按长宽比 letterbox 缩到 160×64（用图像顶行均值色补齐，避免破坏字形）缓存进内存后按屏分组。",
    "切分与选优纪律：train 屏先按预设名打乱再切出 --val-presets 个预设作内部验证集（默认 8），split=blind_unseen 的屏单独成盲测集；best_state 只按内部验证集得分 top1 + 0.5×反色 top1 + 0.25×act_acc 挑选，盲测屏仅在训练结束后各评一次，报告里保留 best / last / FP16 量化后三份盲测与反色盲测结果。",
    "模型与损失：与 Rust 侧 HCW1 同构（conv1 3→32 k5s4 + 0.5·ReLU²、conv2 32→192 k4s4 得 4×10 token、0.25×二维正弦 PE、4 层 Pre-RMSNorm Transformer 4 头 d_ff=384、带正门控的 ReLU² 注意力池化 pool_q、proj_widget 192→128 并 L2 归一化、action/state 各 6 类头）；总损失 = 批内全局对称 InfoNCE(τ=0.07) + 1.5×同屏 hard negative 对比损失(τ=0.06，含正例余弦 ≥0.58、正负间隔 ≥0.40、同屏 hard negative ≤0.12 的平方铰链) + 0.4×action CE + 0.3×state CE，每个优化步拼接 4 个屏的控件成批。",
    "防捷径增强 augment_pil 在训练期随机做整图反色（约两成概率）、亮度 0.75–1.25、对比度 0.75–1.30、饱和度 0.4–1.5 与随机通道置换，逼模型依赖字形与布局而不是明暗主题或颜色。",
    "标签映射 map_state：link 归到 enabled、disabled 归到 danger、未知值回退 enabled；ACTIONS/STATES 的枚举顺序必须先与 Rust 端 ACTION_NAMES 和 WIDGET_STATE_NAMES 对齐，改一边就要同步改另一边。",
    "导出与位级对齐：export_hcw1 依次写 magic/版本/几何头与 FP16 权重，随后 quantize_model_fp16_inplace 把所有参数就地四舍五入到 FP16 再转回 FP32，并从该状态模型（盲测屏前 3 个屏的首个控件）导出 ref_parity.json（字段 rgb_u8_b64、expected_vec_128d、expected_action_logits、expected_state_logits），供 Rust 端 --verify-hcw1 做位级比对；权重、ref_parity.json 与 train_report.json 都落在 out-dir（默认 checkpoints/hippo2_widget_hcw1_v4）。",
  ];
  static summary = "HCW1 v4 训练与导出脚本：用冻结 HCE1 v7 意图向量监督 160×64 控件切片编码器（ConvStem + 4 层 Transformer + 无 Softmax 池化 → 128D），内部验证集选优、盲测零偷看、反色与通道扰动防捷径、同屏 hard negative，导出 .hcw1 FP16 权重与逐位对齐的 ref_parity.json。";
}