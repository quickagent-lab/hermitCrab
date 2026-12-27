class Hcw1V5Pretrainer {
  static kind = "module";
  static tags = ["python","vision","hcw1","training_script","pretraining","ocr","anti_leak","hce1_v7","fp16","a100","synthetic_data"];
  static anchors = ["scripts/train_vision_hcw1_v5_pretrain_a100.py","scripts/train_vision_hcw1_v5_pretrain_a100.py::discover_fonts","scripts/train_vision_hcw1_v5_pretrain_a100.py::collect_literacy_phrases","scripts/train_vision_hcw1_v5_pretrain_a100.py::SyntheticWidgetLiteracyDataset","scripts/train_vision_hcw1_v5_pretrain_a100.py::main"];
  static rules = [
    "阶段 1 语料 collect_literacy_phrases 从 HCE1 训练语料（data/hippo1_distill_v3/train.jsonl、data/real_sessions_distilled/hce1_real_train.jsonl、data/qwen4_commonsense_r2/hce1_commonsense_v6_train.jsonl）抽取 2–18 字的中/英/代码短短语与可选改写对；blind_unseen 屏的 ocr_text 先经 norm_key（去空白、转小写）做成黑名单，凡等值或与黑名单中 ≥3 字符条目互为子串的候选一律丢弃。",
    "discover_fonts 只在固定候选列表 CJK_FONT_CANDIDATES（Noto Sans/Serif CJK、wqy-microhei、DroidSansFallbackFull）里筛出服务器上实际存在的字体，找不到任何字体即抛 RuntimeError，不自动扫描系统字体目录；字体对象按 (path, size) 缓存复用。",
    "SyntheticWidgetLiteracyDataset 按需实时渲染 160×64（IN_W×IN_H）合成控件图：明暗背景各约一半，四类控件原型 button/input_box/toggle/tab 按 0.42/0.26/0.14/0.18 权重抽样，输入框原型画成上方标签加下方描边输入框的两行表单，配色随机且刻意与文本语义无关，逼模型依赖字形而非颜色。",
    "阶段 2 在 data/vision_som_v4/distilled_widgets.jsonl 的真图控件上精调，每步回放阶段 1 认字批次防认字退化；选优纪律沿用 v4：best_state 只按内部验证集挑选，blind_unseen 屏只在训练结束后评一次（含全图反色压力测试）。",
    "关键默认参数：--data-dir data/vision_som_v4、--hce1 checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1、--out-dir checkpoints/hippo2_widget_hcw1_v5、--max-phrases 24000、--pretrain-epochs 25、--finetune-epochs 80、--val-presets 8。",
    "脚本直接 import train_vision_hcw1_v4_a100.py 的 WidgetVisionEncoder、letterbox_crop、augment_pil、evaluate_screens、export_hcw1、quantize_model_fp16_inplace、img_to_tensor、map_state 与 ACTIONS/STATES/IN_W/IN_H：模型几何、action/state 枚举与 ref_parity.json 契约同 v4 与 Rust 侧 HCW1 一致，改 v4 的这些实现或枚举会同步影响本脚本。",
    "只读复用冻结 HCE1 v7（FrozenHCE1Encoder）把短语与真图意图编成 128D 目标向量，不修改 HCE1 权重。",
  ];
  static summary = "HCW1 v5 两阶段训练脚本：阶段 1 用 6 种 CJK 字体实时渲染 160×64 合成控件图，以冻结 HCE1 v7 的 128D 向量监督零泄露认字预训练（blind_unseen OCR 文本黑名单隔离）；阶段 2 在蒸馏真图上精调并回放认字批次防遗忘，内部验证集选优、盲测终评一次，导出 FP16 .hcw1 与 ref_parity.json。";
}