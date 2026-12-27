#!/usr/bin/env python3
"""
Step 2 (runs on 201 A100 server next to local Qwen4 multimodal vLLM):
  1. Draws crisp Set-of-Mark (SoM) numbered bounding boxes onto each real desktop screenshot
     and saves original-resolution high-DPI widget crops for HCV1 v4.
  2. Sends each SoM image + widget candidate table to local `qwen4-35b-a3b` multimodal teacher
     (http://127.0.0.1:12891/v1) concurrently with strict anti-shortcut rules.
  3. Filters out any position/color/mark-number leakage words and persists:
       - `distilled_widgets.jsonl` (aligned ready for HCE1 v7 + HCV1 v4 + HCOM1)
       - `som_preview/*.png` (sample annotated images for native visual inspection)
       - `summary.json`
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import re
import time
from collections import Counter
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont

VALID_ACTIONS = {"click", "double_click", "type_text", "toggle_check", "scroll", "close_cancel"}
VALID_STATES = {"enabled", "disabled", "selected", "danger", "input_box", "toggle", "tab", "link"}

# Strictly block absolute-position, color, or SoM-mark-number shortcut leakage in intents!
LEAKAGE_RE = re.compile(
    r"(红色|蓝色|绿色|黄色|橙色|紫色|灰色|白色|黑色|左上角|右上角|左下角|右下角|最左边|最右边|顶部|底部|下方|上方|左侧|右侧|编号|红框|绿框|第\d+个|\[\d+\])"
)


def load_font(size: int = 16):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_som_and_crops(
    img_path: Path,
    widgets: list[dict],
    som_out: Path,
    crop_dir: Path,
    screen_id: str,
) -> tuple[str, list[dict]]:
    im = Image.open(img_path).convert("RGB")
    pw, ph = im.size

    # Save crisp original-resolution crops (+12px context padding) for HCV1 v4 local encoder
    enriched = []
    for w in widgets:
        x0, y0, x1, y1 = w["bbox"]
        pad_x = 16
        pad_top = 28 if w["kind"] in ("focusable", "text_input") else 14
        pad_bot = 14
        cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_top)
        cx1, cy1 = min(pw, x1 + pad_x), min(ph, y1 + pad_bot)
        crop_name = f"{screen_id}_m{w['mark_id']:02d}.png"
        crop_path = crop_dir / crop_name
        im.crop((cx0, cy0, cx1, cy1)).save(crop_path)
        w2 = dict(w)
        w2["crop"] = f"crops/{crop_name}"
        w2["crop_bbox"] = [cx0, cy0, cx1, cy1]
        enriched.append(w2)

    # Render SoM overlay
    som = im.copy()
    draw = ImageDraw.Draw(som)
    font = load_font(15)
    palette = [(230, 38, 38), (0, 150, 210), (210, 110, 0), (160, 40, 210)]
    for w in enriched:
        mid = w["mark_id"]
        x0, y0, x1, y1 = w["bbox"]
        col = palette[(mid - 1) % len(palette)]
        draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
        tag = str(mid)
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        lx0 = max(0, x0)
        ly0 = max(0, y0 - th - 6) if y0 >= th + 8 else min(ph - th - 6, y0 + 2)
        draw.rectangle([lx0, ly0, lx0 + tw + 8, ly0 + th + 4], fill=col)
        draw.text((lx0 + 4, ly0 + 1), tag, fill=(255, 255, 255), font=font)

    som_out.parent.mkdir(parents=True, exist_ok=True)
    som.save(som_out)

    # Encode JPEG (max side 1280) for fast high-clarity Qwen4 multimodal inference
    send_im = som
    if max(pw, ph) > 1280:
        ratio = 1280.0 / max(pw, ph)
        send_im = som.resize((int(pw * ratio), int(ph * ratio)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    send_im.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", enriched


def build_prompt(screen: dict, widgets: list[dict]) -> str:
    lines = []
    for w in widgets:
        txt = w["text"] or "(无文本图标/输入框)"
        lines.append(f"  [{w['mark_id']}] kind={w['kind']} text={txt}")
    widget_list = "\n".join(lines)
    return f"""你是一位资深桌面 GUI 自动化标注专家。请仔细查看这张带有编号红/蓝框（Set-of-Mark）的桌面软件界面截图（页面场景：{screen['preset']}，主题：{screen['theme']}），为下面列出的编号控件生成高质量、无捷径泄露的语义标注。

待标注控件清单：
{widget_list}

严格要求：
1. 结合截图里的**实际视觉上下文**判断每个编号控件的真实用途：如果某个编号只是纯静态装饰标题，**或者当前存在半透明弹窗遮罩而该编号位于弹窗后面被遮挡的灰暗背景区域不可点击**，请把 `interactive` 设为 `false`，`intents` 留空数组。
2. 对每个可操作控件，生成 `3` 到 `4` 条**自然口语中文或中英混合操作意图**（如“打开设置页”“新建一个对话”“输入要搜索的关键词”“关闭当前弹窗”）。
3. **绝对禁止捷径泄露**：`intents` 中严禁出现任何颜色词（红/蓝/绿/黑/白等）、绝对位置词（左上角/右上角/左侧/顶部/下方等）或框编号（如“[3]”“第3个”“红框”）。
4. `action` 必须从以下 6 个枚举中选一个：`click`, `double_click`, `type_text`, `toggle_check`, `scroll`, `close_cancel`。
5. `state` 从以下枚举选一个：`enabled`, `disabled`, `selected`, `danger`, `input_box`, `toggle`, `tab`, `link`。
6. `risk_or_prereq`：如果点击该控件有风险（如删除/执行命令/覆盖）或有前置条件，用 1 句极简中文写明；否则为空字符串 `""`。
7. 只输出合法 JSON 对象，不要输出 Markdown 代码块或任何多余解释，格式如下：
{{
  "screen_summary": "一句话概括当前界面用途",
  "items": [
    {{
      "mark_id": 1,
      "interactive": true,
      "role": "按钮/输入框/标签页/菜单项/开关",
      "action": "click",
      "state": "enabled",
      "intents": ["自然口语意图1", "自然口语意图2", "自然口语意图3"],
      "risk_or_prereq": ""
    }}
  ]
}}"""


def extract_json(raw: str) -> dict:
    s = raw.strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    l = s.find("{")
    r = s.rfind("}")
    if l >= 0 and r > l:
        s = s[l : r + 1]
    return json.loads(s)


def call_qwen4_mm(api_url: str, model: str, data_uri: str, prompt: str) -> tuple[dict, float]:
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }
        ],
        "temperature": 0.1,
        "max_tokens": 2200,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp = requests.post(f"{api_url.rstrip('/')}/chat/completions", json=payload, timeout=90)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return extract_json(content), (time.perf_counter() - t0) * 1000.0


def process_one(screen: dict, raw_dir: Path, out_dir: Path, api_url: str, model: str) -> dict:
    sid = screen["screen_id"]
    img_path = raw_dir / screen["image"]
    som_path = out_dir / "som_images" / f"{sid}_som.png"
    crop_dir = out_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    data_uri, enriched = draw_som_and_crops(img_path, screen["widgets"], som_path, crop_dir, sid)
    prompt = build_prompt(screen, enriched)

    try:
        parsed, ms = call_qwen4_mm(api_url, model, data_uri, prompt)
    except Exception as e:
        return {"screen_id": sid, "ok": False, "error": str(e)}

    by_id = {w["mark_id"]: w for w in enriched}
    cleaned_items = []
    leaked_filtered = 0

    for it in parsed.get("items") or []:
        mid = it.get("mark_id")
        if mid not in by_id:
            continue
        if not it.get("interactive", False):
            continue
        act = str(it.get("action", "click")).strip()
        if act not in VALID_ACTIONS:
            act = "click"
        st = str(it.get("state", "enabled")).strip()
        if st not in VALID_STATES:
            st = "enabled"
        raw_intents = [str(x).strip() for x in (it.get("intents") or []) if isinstance(x, str) and len(str(x).strip()) >= 2]
        clean_intents = []
        seen_in = set()
        for intent in raw_intents:
            if LEAKAGE_RE.search(intent):
                leaked_filtered += 1
                continue
            if intent not in seen_in:
                seen_in.add(intent)
                clean_intents.append(intent)
        if not clean_intents:
            continue

        w = by_id[mid]
        cleaned_items.append({
            "screen_id": sid,
            "split": screen["split"],
            "preset": screen["preset"],
            "theme": screen["theme"],
            "screen_image": screen["image"],
            "som_image": f"som_images/{sid}_som.png",
            "crop_image": w["crop"],
            "pixel_width": screen["pixel_width"],
            "pixel_height": screen["pixel_height"],
            "mark_id": mid,
            "kind": w["kind"],
            "ocr_text": w["text"],
            "bbox": w["bbox"],
            "norm_box": [w["cx"], w["cy"], w["bw"], w["bh"]],
            "role": str(it.get("role", "")).strip(),
            "action": act,
            "state": st,
            "intents": clean_intents,
            "risk_or_prereq": str(it.get("risk_or_prereq", "")).strip(),
            "screen_summary": str(parsed.get("screen_summary", "")).strip(),
        })

    return {
        "screen_id": sid,
        "split": screen["split"],
        "ok": True,
        "latency_ms": round(ms, 1),
        "raw_widgets": len(enriched),
        "kept_widgets": len(cleaned_items),
        "leaked_filtered": leaked_filtered,
        "items": cleaned_items,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/vision_som_v4/raw_capture")
    ap.add_argument("--out-dir", default="data/vision_som_v4")
    ap.add_argument("--api-url", default="http://127.0.0.1:12891/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    print(f"[DISTILL SOM] loaded {len(manifest)} screens, workers={args.workers}, api={args.api_url}")

    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, s, raw_dir, out_dir, args.api_url, args.model) for s in manifest]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            r = f.result()
            results.append(r)
            if r["ok"]:
                print(
                    f"  [{i:2d}/{len(manifest)}] {r['screen_id']:32s} | kept={r['kept_widgets']:2d}/{r['raw_widgets']:2d} | "
                    f"leak_drop={r['leaked_filtered']} | {r['latency_ms']:.0f}ms"
                )
            else:
                print(f"  [{i:2d}/{len(manifest)}] [FAIL] {r['screen_id']}: {r['error']}")

    all_items = []
    act_cnt = Counter()
    state_cnt = Counter()
    split_cnt = Counter()
    risk_cnt = 0
    total_intents = 0
    total_leak_dropped = 0
    ok_screens = 0
    latencies = []

    for r in sorted(results, key=lambda x: x["screen_id"]):
        if not r["ok"]:
            continue
        ok_screens += 1
        latencies.append(r["latency_ms"])
        total_leak_dropped += r["leaked_filtered"]
        for it in r["items"]:
            all_items.append(it)
            act_cnt[it["action"]] += 1
            state_cnt[it["state"]] += 1
            split_cnt[it["split"]] += 1
            total_intents += len(it["intents"])
            if it["risk_or_prereq"]:
                risk_cnt += 1

    jl_path = out_dir / "distilled_widgets.jsonl"
    with jl_path.open("w", encoding="utf-8") as fw:
        for it in all_items:
            fw.write(json.dumps(it, ensure_ascii=False) + "\n")

    summary = {
        "screens_total": len(manifest),
        "screens_ok": ok_screens,
        "widgets_total": len(all_items),
        "intents_total": total_intents,
        "risk_or_prereq_widgets": risk_cnt,
        "leaked_intents_filtered": total_leak_dropped,
        "by_split": dict(split_cnt),
        "by_action": dict(act_cnt),
        "by_state": dict(state_cnt),
        "avg_qwen4_ms": round(sum(latencies) / max(1, len(latencies)), 1),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== VISION SOM DISTILL SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
