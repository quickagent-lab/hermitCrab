class OneBrainMultipleOrgansLoop {
  static kind = "proposal";
  static tags = ["hermitcrab","vision","architecture","eye_brain_mouth","multi_organ","hcom1","hce1_v7","hcw2","role_vision_obj","role_text_rule"];
  static anchors = ["hermitcrab_rs/src/bin/hermitcrab_memory_engine.rs::run_demo_eye_brain_mouth","hermitcrab_rs/src/hippocampus_v2/vision_hippo.rs::HCW2VisionOrgan","scripts/train_vision_hcw2_ocr_a100.py", "scripts/train_hcom1_multimodal_a100.py"];
  static rules = [
  "架构分工：视觉只是器官（HCW2 眼负责纯像素读字 seen_text + 128D 向量 + action/state），表层语言编码是 HCE1 v7 耳，推理与规则整合是 HCOM1 脑，输出表达是嘴；器官各管自己的感知，跨器官的规则整合、裁决与汇报由大脑统一完成。",
  "闭环接线已在 run_demo_eye_brain_mouth 落地：眼读到的 seen_text 经耳 HCE1 encode_key 编码后与眼睛视觉向量按 0.45/0.55 融合成 ROLE_VISION_OBJ 槽位，与 ROLE_TEXT_RULE 安全规范槽一并交给 brain.reason(q_goal, &slots)，再按裁决结果（BLOCK_CONFLICT / ACT_PREREQ / 其他）生成嘴巴中文汇报，并打印 nested_q_expr 与眼/耳/脑三个器官的 verify_frozen_0bit() 结果。",
  "目标控件由纯点积选定：用 q_goal 与各 ROLE_VISION_OBJ 槽位向量逐一点积取最大者作为嘴巴要汇报的目标控件，不引入额外学习头。", "多模态联合训练脚本已落地为 scripts/train_hcom1_multimodal_a100.py（HCOM1-MM）：冻结 HCE1 v7 耳与 HCW2 v6 眼只做编码，把真实桌面切片的 ROLE_VISION_OBJ 视觉槽与 ROLE_TEXT_RULE 文本槽一起送进同一个 64D/8x8 大脑训练，让大脑能针对视觉槽给出 ACT_DIRECT / ACT_PREREQ / BLOCK_CONFLICT / ASK_TEACHER 裁决，并要求纯文本槽能力不退化；选优只用内部验证集，导出 .hcom1 与 parity JSON。"
  
];
  static summary = "一脑多官（眼→耳→脑→嘴）闭环：HCW2 眼纯像素读字、HCE1 v7 耳编码目标与规则、HCOM1 脑以 ROLE_TEXT_RULE + ROLE_VISION_OBJ 槽位做裁决、嘴用中文汇报；闭环已在纯 CPU 演示中接线，视觉槽的多模态联合训练脚本已落地为 scripts/train_hcom1_multimodal_a100.py。";
  static provenance = [{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":32,"seq":8467,"note":"archivist update","updated_at":"2026-12-27T07:05:55.917440600+00:00"}];
}