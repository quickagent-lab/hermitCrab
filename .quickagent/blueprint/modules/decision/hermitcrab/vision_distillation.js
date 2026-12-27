class VisionHippoV4DistillationProposal {
  static kind = "proposal";
  static tags = ["hermitcrab","vision","hcv1","proposal","distillation","multimodal_teacher","som_labeling","desktop_automation","anti_shortcut"];
  static anchors = ["scripts/train_vision_hippo_v3_a100.py","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs", "scripts/capture_real_desktop_som.py", "scripts/distill_qwen4_vision_som.py", "scripts/train_vision_hcw1_v5_pretrain_a100.py", "scripts/train_vision_hcw2_ocr_a100.py", "hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::HCW2VisionOrgan"];
  static rules = [
    
    "提案的架构取舍：放弃把 1080p 全屏硬压到 256×256，改为控件局部高清切片编码为主力、整窗粗定位为兜底；局部切片按原分辨率裁出候选控件框再编码，整窗网格路径只服务于没有 UIA 树的游戏、Canvas 与远程桌面。",
    "提案的标注方式：用 SoM（Set-of-Mark）把候选控件框编号画在截图上交给多模态教师，一次产出每个控件的多条口语化意图、操作类型（click / double_click / type_text / toggle_check / scroll / close_cancel）以及状态与禁忌条件。",
    "提案要求保留防捷径纪律：继续对训练图做随机颜色与位置扰动，并用同图中最相似的干扰控件做 hard negative，避免模型背下按钮位置或颜色这类捷径；另留一批未见软件作为冻结视觉盲测集。",
    "提案的接入闭环：大模型只下高层自然语言指令，本地视觉编码器负责控件定位、HCOM1 负责前置条件与禁忌校验、成功后把轨迹沉淀为记忆；置信度低或证据不足时截图交给大模型接管并补学新界面。",
    "Qwen4 是多模态模型，其图像输入接口可作为视觉蒸馏的教师来源；端点可用性、延迟与配额须现场实测，不写成固定数值。", "提案的防捷径纪律已具象到 HCW1 v4 训练器：训练期随机反色/亮度/对比度/通道扰动，加同屏 hard negative 对比损失与直接余弦边距；选优只看按预设名切出的内部验证集，blind_unseen 屏只做终局一次性评估（含全图反色压力测试）。", "落地状态：真实桌面离屏采图（scripts/capture_real_desktop_som.py）、Qwen4 SoM 自动标注（scripts/distill_qwen4_vision_som.py）、控件切片编码器 HCW1 v4 训练与导出（scripts/train_vision_hcw1_v4_a100.py，含 Rust 侧 HCW1 加载与位级验收）、多字体认字预训练加真图混合精调（scripts/train_vision_hcw1_v5_pretrain_a100.py）均已落地；整窗粗定位路径仍属提案。", "落地状态补充：在 HCW1 v5 之后又落地了 HCW2 v6 视觉器官——把粗暴 stride=4×4 换成三级 stride=2 卷积保笔画，并加 CTC 认字头（字符表复用冻结 HCE1 v7）让眼睛直接从原始像素读出控件文字 seen_text；训练脚本 scripts/train_vision_hcw2_ocr_a100.py 与 Rust 侧 HCW2VisionOrgan 均已落地。整窗粗定位路径仍属提案。"
  ];
  static summary = "提案与落地状态：把 HCV1 视觉蒸馏从 256×256 合成界面升级为真实桌面可用版本——控件局部高清切片为主、整窗粗定位兜底；采图、Qwen4 SoM 标注、HCW1 v4 控件切片编码器训练以及多字体认字预训练（HCW1 v5 两阶段脚本）均已落地，整窗定位仍属提案。";
  static provenance = [{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":27,"seq":4026,"note":"archivist update","updated_at":"2026-12-27T05:21:55.345656200+00:00"},{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":28,"seq":4387,"note":"archivist update","updated_at":"2026-12-27T05:36:33.842159400+00:00"},{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":29,"seq":4607,"note":"archivist update","updated_at":"2026-12-27T05:55:02.111472700+00:00"},{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":30,"seq":4788,"note":"archivist update","updated_at":"2026-12-27T06:08:09.379460300+00:00"}];
}