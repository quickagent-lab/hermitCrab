#!/usr/bin/env python3
"""Render crisp 1024x1040 pixel-art H.264 promo MP4 videos for HermitCrab 18.5KB DD2 Agent."""
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

WORK = Path("/tmp/dd2_promo_build")
OUT_DIR = Path("/root/hermitCrab_v2/videos")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_BOLD = "/tmp/win_fonts/msyhbd.ttc"
FONT_REG = "/tmp/win_fonts/msyh.ttc"
if not Path(FONT_BOLD).is_file():
    FONT_BOLD = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    FONT_REG = FONT_BOLD

f_title = ImageFont.truetype(FONT_BOLD, 34)
f_sub = ImageFont.truetype(FONT_REG, 22)
f_hud = ImageFont.truetype(FONT_BOLD, 21)
f_badge = ImageFont.truetype(FONT_BOLD, 20)
f_tag = ImageFont.truetype(FONT_REG, 18)

W, H_GAME = 1024, 960
H_HUD = 88
H_TOT = H_GAME + H_HUD  # 1024 x 1048 (even dims for yuv420p)


def make_card(title: str, sub1: str, sub2: str) -> Image.Image:
    im = Image.new("RGB", (W, H_TOT), (14, 17, 26))
    d = ImageDraw.Draw(im)
    # Subtle accent bar
    d.rectangle([80, 340, W - 80, 344], fill=(56, 189, 248))
    d.rectangle([80, 680, W - 80, 684], fill=(56, 189, 248))
    d.text((W // 2, 420), title, fill=(248, 250, 252), font=f_title, anchor="mm")
    d.text((W // 2, 505), sub1, fill=(125, 211, 252), font=f_hud, anchor="mm")
    d.text((W // 2, 575), sub2, fill=(203, 213, 225), font=f_sub, anchor="mm")
    return im


def decorate_frame(png_path: Path, act_label: str, right_badge: str) -> Image.Image:
    raw = Image.open(png_path).convert("RGB")
    game = raw.resize((W, H_GAME), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (W, H_TOT), (15, 19, 29))
    d = ImageDraw.Draw(canvas)
    # Top HUD bar
    d.rectangle([0, 0, W, H_HUD], fill=(15, 19, 29))
    d.line([(0, H_HUD - 2), (W, H_HUD - 2)], fill=(56, 189, 248), width=2)
    d.text((22, 26), f"HermitCrab 18.5KB 纯CPU  |  {act_label}", fill=(248, 250, 252), font=f_hud, anchor="lm")
    d.text((22, 62), "8x8 非交换算子 + 临时 64x64 动态矩阵门禁夹逼  ·  纯看像素零外挂  ·  零大模型 / 零显卡", fill=(148, 163, 184), font=f_tag, anchor="lm")
    d.text((W - 22, 26), right_badge, fill=(74, 222, 128), font=f_badge, anchor="rm")
    canvas.paste(game, (0, H_HUD))
    return canvas


def encode_mp4(frames_iter, out_mp4: Path, fps: int = 30):
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H_TOT}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    cnt = 0
    for im in frames_iter:
        proc.stdin.write(im.tobytes())
        cnt += 1
    proc.stdin.close()
    err = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(err.decode("utf-8", errors="replace")[-1000:])
    print(f"[ENCODED] {out_mp4} | frames={cnt} ({cnt/fps:.1f}s) | size={out_mp4.stat().st_size/1048576:.2f} MB", flush=True)


def main():
    full_pngs = sorted((WORK / "full").glob("*.png"))
    lad_pngs = sorted((WORK / "ladder").glob("*.png"))
    boss_pngs = sorted((WORK / "boss").glob("*.png"))
    print(f"Inputs: full={len(full_pngs)} ladder={len(lad_pngs)} boss={len(boss_pngs)}", flush=True)

    # 1. Pure 26.5s Boss Clear Short Promo (1.0x real speed!)
    def boss_stream():
        intro = make_card(
            "18.5 KB 纯 CPU 寄居蟹 · 自主轰杀《双截龙2》一关 Boss",
            "HCOM1 v3 (8x8 算子 + 临时 64x64 动态矩阵门禁夹逼)",
            "纯看屏幕像素 · 零大模型 · 零显卡 · 旋风脚 + 升龙点炮近无伤通关",
        )
        for _ in range(45):  # 1.5s intro
            yield intro
        for i, p in enumerate(boss_pngs):
            badge = "STAGE 1 CLEAR!" if i > len(boss_pngs) - 110 else "1.0x 原速实拍"
            yield decorate_frame(p, "天台关底红胖子 Boss 战", badge)
        outro = make_card(
            "STAGE 1 CLEAR · 40/40 满血轰杀通关",
            "模型总重仅 18.5 KB (FP16) · 纯 CPU < 0.2 ms/步",
            "GitHub: hahaliangchen/hermitCrab  |  QuickAgent 内置引擎",
        )
        for _ in range(60):  # 2.0s outro
            yield outro

    boss_mp4 = OUT_DIR / "hermitcrab_dd2_boss_clear.mp4"
    encode_mp4(boss_stream(), boss_mp4, fps=30)

    # 2. Full 3-Act Stage-1 Showcase (~70s: Street->Warehouse + Double Ladder Climb + Boss Clear!)
    def full_stream():
        intro = make_card(
            "18.5 KB 纯 CPU 寄居蟹 · 自主摸索打通《双截龙2》第一关",
            "一颗仅 9,489 参数的小脑：街头破门 → 连爬两道铁梯 → 绝杀 Boss",
            "无大模型 · 无显卡 · 无脚本外挂 · 反赖招多招连击自主进化",
        )
        for _ in range(60):  # 2.0s
            yield intro

        # Act 1: Street -> Warehouse (take every 2nd frame for punchy 2x speed, ~26s)
        c1 = make_card("第一幕：街头激战 · 0 掉命连杀 6 人破门进仓库", "纯看像素自主走位、旋风脚与升龙点炮换招连击", "18.5 KB 单脑实机零随机推理")
        for _ in range(36):
            yield c1
        for p in full_pngs[::2]:
            yield decorate_frame(p, "第一幕：街头连杀6人破门进仓 (2x)", "0掉命 · 满血进仓")

        # Act 2: Warehouse -> Double Ladder Climb -> Rooftop (take every 3rd frame for crisp ~25s)
        c2 = make_card("第二幕：自主识别铁梯 · 连爬两层清兵冲天台", "空场收拳疾走找梯 → 爬黄梯清二层女兵 → 抓白梯冲天台", "无坐标外挂 · 纯像素几何定位")
        for _ in range(36):
            yield c2
        for p in lad_pngs[::3]:
            yield decorate_frame(p, "第二幕：连爬两道铁梯清二层 (3x)", "自主爬梯冲天台")

        # Act 3: Rooftop Boss Clear (1.0x real speed, full glory!)
        c3 = make_card("第三幕：关底红胖子 Boss 战 · 近无伤轰杀通关", "旋风脚 + 升龙点炮 40/40 满血绝杀 · 直通第二章", "1.0x 原速实机实拍")
        for _ in range(36):
            yield c3
        for i, p in enumerate(boss_pngs):
            badge = "STAGE 1 CLEAR!" if i > len(boss_pngs) - 110 else "1.0x 原速实拍"
            yield decorate_frame(p, "第三幕：旋风脚 + 点炮绝杀 Boss", badge)

        outro = make_card(
            "全流程纯 CPU 自主通关 · 仅 18.5 KB (FP16)",
            "8x8 非交换算子 + 临时 64x64 动态矩阵门禁夹逼 (用完即释放 live=0)",
            "HermitCrab 寄居蟹 · 一脑多官超轻量智能体底座",
        )
        for _ in range(75):
            yield outro

    full_mp4 = OUT_DIR / "hermitcrab_dd2_stage1_showcase.mp4"
    encode_mp4(full_stream(), full_mp4, fps=30)

    # Save 2 preview thumbnails from the encoded frames for quick visual quality verification
    decorate_frame(lad_pngs[len(lad_pngs)//2], "第二幕：连爬两道铁梯清二层 (3x)", "自主爬梯冲天台").save(OUT_DIR / "preview_hud_1.png")
    decorate_frame(boss_pngs[-130], "第三幕：旋风脚 + 点炮绝杀 Boss", "STAGE 1 CLEAR!").save(OUT_DIR / "preview_hud_2.png")


if __name__ == "__main__":
    main()
