class NesDd2WramProbe {
  static kind = "module";
  static domain = "code";
  static tags = ["python","nes","double_dragon_2","qarec","hermitcrab","wram","reverse_engineering","signal_discovery","script"];
  static anchors = ["scripts/discover_dd2_wram.py","scripts/wram_detail_dd2.py","scripts/wram_detail_dd2.py::get_ram","scripts/wram_detail_dd2.py::get_mask"];
  static summary = "《双截龙2》第一关 WRAM 进度信号反推脚本组（scripts/discover_dd2_wram.py 与 scripts/wram_detail_dd2.py）：纯标准库解析 QAREC001 录像，用经验阈值扫描关卡/房间/卷轴字节，再用『按键方向 × ΔWRAM 一致性』反推 P1 水平/竖直坐标地址。";
  static rules = [
    "scripts/discover_dd2_wram.py 与 scripts/wram_detail_dd2.py 是《双截龙2》第一关 WRAM 进度信号反推脚本，仅用 Python 标准库 struct 解析 data/nes_traces/double_dragon_full_02.qarec：跳过 8 字节魔数、u32 版本、带 u32 长度的系统名与 ROM 名后读 <IIBI 的 width/height/channels/ram_len，单帧记录步长 = 16 + width*height*channels + ram_len，帧头按 <QHHHH 解出帧号与 1P..4P 掩码，WRAM 位于记录起点 +16+画面字节之后、长度 ram_len。",
    "按键位口径：get_mask(i) 取 <QHHHH 的第二个 u16 并 & 0xFF，即只保留 P1 的低 8 位；方向位沿用 Rt=128、Lt=64、Dn=32、Up=16。",
    "探针地址是经验集而非通用映射：0x041E 为 1P 血量、0x0420/0x0421 为敌人血量、0x0432 命数、0x0037 过关切章、0x0041/0x0042/0x0043 关卡/子区域、0x0071..0x0074 卷轴 X/Y，另查看 0x0486/0x048C/0x045C/0x00C7 等候选进度与坐标字节；换 ROM 或换录像需重新扫描确认。",
    "discover_dd2_wram.py 每 30 帧（0.5 秒）抽样整段录像，用『首个 0x041E ≥ 90 且 0x0420 > 0 的抽样点』判为进入战斗，随后在战斗区间上遍历全部 ram_len 字节筛候选：房间/阶段字节要求取值去重数 2–10、首末值不同且跳变次数 1–12；卷轴 X 字节要求取值跨度 ≥100、正步进（1 ≤ Δ ≤ 40）不少于 8 次且正步进 > 负步进（−40 ≤ Δ ≤ −1）×2.5。这些是经验阈值，不是通用判据。",
    "wram_detail_dd2.py 的输入相关字节定位法：get_ram(i) 取第 i 帧 WRAM 切片、get_mask(i) 取该帧 P1 按键；把间隔抽样的 ΔWRAM 与 2 帧前的按键掩码配对，只在 −12 ≤ Δ ≤ 12 且 Δ ≠ 0 时计数，并要求水平轴『按 Rt 时增 + 按 Lt 时减』同时成立（rt_inc+lt_dec ≥ 60、rt_inc > rt_dec×3、lt_dec > lt_inc×3），竖直轴用 up_dec+dn_inc ≥ 15 的同类两倍判据（屏幕 Y 向上减小），才判为 P1 坐标候选地址。"
  ];
}
