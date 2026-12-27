class NesDd2PromoVideo {
  static kind = "module";
  static domain = "code";
  static tags = ["python","nes","double_dragon_2","promo_video","ffmpeg","pillow","h264","presentation","hermitcrab"];
  static anchors = [
    "scripts/render_dd2_promo_video.py",
    "scripts/render_dd2_promo_video.py::make_card",
    "scripts/render_dd2_promo_video.py::decorate_frame",
    "scripts/render_dd2_promo_video.py::encode_mp4",
    "scripts/render_dd2_promo_video.py::main"
  ];
  static summary = "《双截龙2》通关宣传片渲染脚本（scripts/render_dd2_promo_video.py）：把已录好的通关 PNG 帧序列按幕拼成 1024×1048 的 H.264 MP4——游戏区用 NEAREST 无损放大保像素刀切，顶部 88 像素 HUD 条放中文幕名与绿色状态徽标，总高取偶数以适配 yuv420p，像素以 rawvideo rgb24 经 stdin 直灌 ffmpeg（libx264 / preset medium / crf 18 / +faststart / 30fps）；快进靠整幕丢帧而非改帧率，片头幕间与片尾用纯色文字卡定格，渲染后再导出 preview PNG 做视觉验收。";
  static rules = [
    "scripts/render_dd2_promo_video.py 只做「成片合成」，不含任何游戏或推理逻辑：输入是按幕分目录的通关 PNG 帧序列（第一幕街头→仓库、第二幕连爬铁梯、第三幕天台 Boss），产出两支成片——三幕完整版 hermitcrab_dd2_stage1_showcase.mp4 与 Boss 绝杀原速短片 hermitcrab_dd2_boss_clear.mp4；改画面表现只需改 decorate_frame / encode_mp4，不影响小脑推理链路。",
    "成片画布 1024×1048 = 游戏区 1024×960 + 顶部 HUD 88 像素（H_TOT = H_GAME + H_HUD）；总高必须为偶数才能配 libx264 的 yuv420p 编码，调整 HUD 高度时要同步保持总高为偶数。",
    "游戏帧用 PIL 的 Image.Resampling.NEAREST 放大到 1024×960 以保像素刀切边缘；HUD 条固定在顶部，中英混排幕名左对齐（anchor=\"lm\"），绿色状态徽标右对齐（anchor=\"rm\"）并贴在右边缘，两者分列左右才不会在长幕名下撞字。",
    "帧序列统一以 rawvideo rgb24 经 subprocess 的 stdin 直灌 ffmpeg：输入侧 -f rawvideo -vcodec rawvideo -s WxH -pix_fmt rgb24 -r fps，输出侧 -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -movflags +faststart；-s 的宽高必须与 decorate_frame 产出的像素尺寸一致，否则编码在帧尺寸不匹配时直接失败。",
    "变速用「整幕按步长丢帧」实现：同一幕的 PNG 列表按 full[::2]、lad[::3] 抽样得到 2x / 3x 快进，Boss 幕不抽样以保 1.0x 原速；时间轴始终按恒定 30fps 编码，不靠改帧率做变速，避免播放器兼容问题。",
    "片头、幕间卡与片尾用 make_card 生成纯色底居中文字卡并重复 yield 固定帧数（帧数 / fps 即定格秒数），不依赖第三方字幕工具；Boss 幕把右上徽标切成 STAGE 1 CLEAR! 的判定是 i > len(boss_pngs) - 110 的硬编码帧偏移，改幕长需同步调整该偏移。",
    "字体优先用 Windows 微软雅黑 msyhbd.ttc / msyh.ttc，缺失时回退到系统 CJK 字体（wqy-zenhei.ttc）；没有可用的 CJK 字体回退会让 HUD 中文渲染成方块。",
    "渲染结束用同一个 decorate_frame 导出 preview PNG 缩略图（如第二幕爬梯中段与 Boss 绝杀帧）做视觉验收，是发现右上徽标撞字、字幕裁切或乱码最省成本的手段。", "HUD 与片头片尾卡对外口径统一写「HermitCrab 18.5KB 纯 CPU · 8x8 非交换算子 + 临时 64×64 动态矩阵门禁夹逼 · 零大模型 / 零显卡 / 零脚本外挂」，三处文案是同一条宣称，改模型描述时要同步更新，避免成片与 README 口径打架。"
  ];
  static provenance = [{"task_id":"task_60895d3ee62f64a5d551854d941a31c3","turn":68,"seq":18533,"note":"archivist update","updated_at":"2026-12-27T13:10:50.100155200+00:00"}];
}
