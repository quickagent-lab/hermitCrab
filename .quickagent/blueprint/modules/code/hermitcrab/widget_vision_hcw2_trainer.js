class Hcw2OcrTrainer {
  static kind = "module";
  static tags = ["python","vision","hcw2","training_script","ctc","ocr","anti_leak","hce1_v7","fp16","a100","synthetic_data"];
  static anchors = ["scripts/train_vision_hcw2_ocr_a100.py","scripts/train_vision_hcw2_ocr_a100.py::HCW2VisionOrgan","scripts/train_vision_hcw2_ocr_a100.py::SyntheticCTCDataset","scripts/train_vision_hcw2_ocr_a100.py::collate_ctc","scripts/train_vision_hcw2_ocr_a100.py::ctc_greedy_decode","scripts/train_vision_hcw2_ocr_a100.py::edit_distance","scripts/train_vision_hcw2_ocr_a100.py::write_conv2d_rect","scripts/train_vision_hcw2_ocr_a100.py::export_hcw2","scripts/train_vision_hcw2_ocr_a100.py::quantize_fp16_inplace","scripts/train_vision_hcw2_ocr_a100.py::evaluate_hcw2_screens"];
  static rules = [
  "scripts/train_vision_hcw2_ocr_a100.py 是 HCW2 v6 两阶段零泄露训练器：阶段 1 用 SyntheticCTCDataset 渲染 192×48 多字体中/英/代码短语做 CTC 认字 + 冻结 HCE1 v7 语义对齐（语料 collect_literacy_phrases 与 blind_unseen 屏的 ocr_text 黑名单隔离）；阶段 2 在真实桌面 Qwen4 蒸馏控件图上带 CTC 回放精调，best_state 只按内部验证屏挑选，blind_unseen 屏终评一次（含全图反色压力测试）。",
  "导出契约 export_hcw2：magic `HCW2` + u32 版本 + 几何头（in_w、in_h、seq_len、d_model、num_layers、num_heads、d_ff、out_dim、num_actions、num_states、词表长度）+ id_to_char 词表（index 0 为空串 blank，其后为长度 + UTF-8 字节）+ conv1/conv2/conv3/conv_col（write_conv2d_rect 逐层写 oc/ic/kh/kw/sh/sw/ph/pw 与 FP16 权重）+ 各层 norm/wq/wk/wv/wo/ffn1/ffn2 + final_norm + ctc_head + pool_q + proj_widget + action_head + state_head；quantize_fp16_inplace 导出前把参数截到 FP16 精度。",
  "SyntheticCTCDataset 在明/暗配色与 button/input_box/toggle/tab 原型间随机、字体大小按字数自适应、约 20% 概率整图反色，配色与文本语义无关以防捷径；collate_ctc 把变长字符 id 拍平成 CTC targets/target_lens。",
  "ctc_greedy_decode 与 Rust 侧同规则（index 0 = blank，跳过 blank 与连续相同 id），edit_distance 用标准 DP 计算字符错误率 CER。",
  "evaluate_hcw2_screens 同时报告纯视觉 proj_widget Top-1/Top-3、纯像素 CTC 字符准确率与 exact match，以及 Eye-to-Ear 路径：用眼睛自己读出的 seen_text 经冻结 HCE1 v7 编码后与视觉向量按 0.45/0.55 融合，全程不引入外部 OCR/UIA。",
  "该脚本复用 train_vision_hippo_a100.py 的 FrozenHCE1Encoder / RMSNorm / VisEncBlock / write_f16_tensor / write_linear_hcv1 / write_u32，以及 train_vision_hcw1_v4_a100.py 的 ACTIONS/STATES、augment_pil、img_to_tensor、letterbox_crop、map_state 与 train_vision_hcw1_v5_pretrain_a100.py 的 collect_literacy_phrases / discover_fonts / norm_key；改这些共享实现会同步影响 HCW2。"
];
  static summary = "HCW2 v6 训练脚本：阶段 1 用 192×48 合成多字体短语做 CTC 纯像素认字与冻结 HCE1 v7 对齐，阶段 2 在真实桌面蒸馏控件图上带 CTC 回放精调，导出 FP16 .hcw2 与 ref_parity.json，内部验证屏选优、blind_unseen 终评一次。";
}