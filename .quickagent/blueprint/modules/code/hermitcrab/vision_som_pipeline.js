class RealDesktopSomCapture {
  static kind = "module";
  static tags = ["python","vision","som_labeling","desktop_capture","headless_repl","dataset","blind_split","hcv1"];
  static anchors = ["scripts/capture_real_desktop_som.py"];
  static rules = [
    "scripts/capture_real_desktop_som.py 是视觉蒸馏第 1 步：驱动 quickagent-iced.exe --headless-repl --backend tiny-skia，用按行 JSON 协议（stdin 写一行 op、stdout 读一行响应）依次下发 theme / resize / scale / state / screenshot / dump_tree / quit，采图过程不弹窗。",
    "候选控件框取自 dump_tree 节点树：跳过 kind 为 container 与 scrollable 的节点，按 screenshot 返回的实际 scale 换算像素坐标并裁剪到画布内，丢弃 w<14 或 h<12、宽超过画布 72% 或高超过 45%、文本超过 48 字的节点，再按 IoU>0.65 去重，最后按 focusable/text_input 优先、短标签次之排序截取前 max_widgets 个（默认 16）。",
    "训练/盲测隔离写在预设常量里：TRAIN_PRESETS 与 BLIND_UNSEEN_PRESETS 互不相交，blind_unseen 只作冻结盲测集不得混入训练；VIEWPORTS 覆盖多分辨率与多 DPI（1.0 与 1.25）。",
    "每个控件记录像素 bbox 与相对像素宽高归一化的 cx/cy/bw/bh 及 mark_id，manifest.json 按 screen_id/split/preset/theme/image/pixel_width/pixel_height/scale/widgets 落盘，并把 raw_capture 目录打成 tar.gz 便于单文件上传到训练机。", "下发 op 的顺序是 resize → scale → state → theme；theme 必须放在 state 之后，因为切 state 预设会重置主题，先设主题会被覆盖回浅色，深色图要靠最后一步 theme 才拿得到。", "候选控件框取自 dump_tree 节点树：跳过 kind 为 container 与 scrollable 的节点，按 screenshot 返回的实际 scale 换算像素坐标并裁剪到画布内，裁剪后小于 12×10 像素的丢弃；丢弃 w<14 或 h<12、宽超过画布 72% 或高超过 45% 的节点，kind=text 的节点文本为空或超过 48 字也跳过；再按 IoU>0.65 去重，最后按 focusable/text_input 优先、短标签次之排序截取前 max_widgets 个（默认 16）。", "脚本 docstring 仍写 48 个预设、8 个未见预设，与代码常量的实际规模（TRAIN_PRESETS 约 70 个、BLIND_UNSEEN_PRESETS 10 个）不一致；判断采图规模以代码常量为准。"
    
  ];
  static summary = "视觉蒸馏第 1 步：零弹窗驱动 quickagent-iced 的 headless-repl 采真实桌面多分辨率/多 DPI 截图，从 dump_tree 节点树按尺寸与 IoU 去重抽候选控件框，训练与 blind_unseen 预设严格分离，落盘 manifest.json 与 tar.gz。";
  static provenance = [{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":28,"seq":4387,"note":"archivist update","updated_at":"2026-12-27T05:36:19.141868100+00:00"}];
}

class Qwen4VisionSomDistiller {
  static kind = "module";
  static tags = ["python","vision","som_labeling","distillation","multimodal_teacher","anti_shortcut","dataset","hcv1"];
  static anchors = ["scripts/distill_qwen4_vision_som.py"];
  static rules = [
    
    "两张图用途不同：送教师的 SoM 叠加图按最大边 1280 用 LANCZOS 缩放并转 JPEG quality 88 的 data URI，落盘的控件切片保持原分辨率不缩放，供 HCV1 v4 编码器使用。",
    "防捷径在提示词与后处理两端同时执行：提示词禁止颜色词、绝对位置词与框编号；落盘前再用 LEAKAGE_RE 过滤一遍含颜色、方位、编号或 [n] 形式的意图，命中即丢弃并计入 leaked_filtered，剩余意图为空的控件整条丢弃。",
    "枚举收敛：action 必须属于 {click, double_click, type_text, toggle_check, scroll, close_cancel}，state 必须属于 {enabled, disabled, selected, danger, input_box, toggle, tab, link}，越界值回退为 click / enabled；interactive=false 的编号控件被跳过。",
    "教师调用固定 temperature=0.1、max_tokens=2200、enable_thinking=False 并要求纯 JSON 输出；extract_json 先剥掉 </think> 段与 Markdown 代码块围栏，再取首个 { 到最后一个 } 之间的内容解析。",
    "并发用 ThreadPoolExecutor（--workers 默认 6），输出 distilled_widgets.jsonl（每行含 screen_id/split/preset/theme/som_image/crop_image/bbox/norm_box/kind/ocr_text/role/action/state/intents/risk_or_prereq/screen_summary）、summary.json，以及 som_images/ 与 crops/ 目录下的图。", "scripts/distill_qwen4_vision_som.py 是视觉蒸馏第 2 步（在带本地 Qwen4 多模态服务的机器上运行，默认端点 http://127.0.0.1:12891/v1、模型 qwen4-35b-a3b）：读 raw_capture/manifest.json，为每张图生成 SoM 编号框图和原分辨率控件切片；切片按控件 bbox 向外扩 pad_x=16、pad_top 为 28（focusable/text_input，用于带上输入框上方的表单标签）或 14（其他控件）、pad_bot=14，扩后坐标裁剪到画布内并写入 crop_bbox。", "提示词要求教师按视觉上下文排除两类编号控件：纯静态装饰标题、以及位于半透明弹窗遮罩后面被灰暗遮挡不可点击的控件，一律 interactive=false 且 intents 留空；导出时 interactive=false 的控件整条跳过。",
  ];
  static summary = "视觉蒸馏第 2 步：给真实桌面截图画 SoM 编号框并导出原分辨率控件切片，并发调用本地 Qwen4 多模态教师产出 action/state/口语意图与风险前置条件，提示词加 LEAKAGE_RE 双重拦截颜色/位置/编号捷径词，落盘 distilled_widgets.jsonl 与 summary.json。";
  static provenance = [{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":28,"seq":4387,"note":"archivist update","updated_at":"2026-12-27T05:36:24.473218+00:00"}];
}