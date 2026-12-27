#!/usr/bin/env python3
"""
Step 1: Zero-window offscreen real desktop UI capture + pixel-exact widget box extractor.
Drives `quickagent-iced.exe --headless-repl` across 48 diverse real UI presets (light/dark,
multi-resolution, multi-DPI), splits 8 unseen presets into a strict held-out `blind_unseen` set,
and saves PNGs + raw widget metadata for 201 Qwen4 SoM visual distillation.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tarfile
import time
from pathlib import Path

DEFAULT_EXE = r"D:\enterpriseProject\codex-workspace-mcp\dist\QuickAgent-0.2.5-smart-rag-Windows-x64-portable\quickagent-iced.exe"

TRAIN_PRESETS = [
    "hero", "weather", "sky_dawn", "sky_day", "chat_weather_blocks",
    "sky_dusk", "sky_night", "rain_glass", "winter_snow", "composer_multiline",
    "search", "chat_mode", "row_menu", "plan_open", "plan_chat",
    "flow", "flow_blueprint", "flow_many_turns", "perm_menu", "model_menu",
    "scroll_away", "right_changes", "right_preview", "tool_json_and_table",
    "shared_chat_main", "shared_chat_side", "chat_process_tool", "chat_process_reasoning",
    "chat_visual_reasoning", "chat_user_question", "chat_markdown_image",
    "right_markdown_image", "chat_history_prepend", "chat_disclosure_anchor",
    "user_attachment_message", "copied_file_reference", "queued_messages",
    "right_preview_tabs", "right_preview_image", "right_preview_editor",
    "right_large_diff", "settings_general", "settings_models", "settings_edit_provider",
    "settings_model_directory", "shell_setup", "history_modal", "history_dates",
    "image_lightbox", "observer", "observer_edge_tab", "code_chat_office",
    "blueprint", "blueprint_inspector", "blueprint_agent", "skill_workbench",
    "git", "git_code_chat", "git_code_chat_sessions", "ssh",
    "ssh_terminal", "ssh_ai_terminal", "office", "db_studio",
    "db_studio_context", "interrupted", "office_g12", "plugins",
    "daily_report", "collapsed",
]

# Strictly held-out unseen screens (never mixed into training or val!)
BLIND_UNSEEN_PRESETS = [
    "risk_confirm",
    "workspace_modal",
    "settings_special",
    "ssh_server_modal",
    "git_branches",
    "db_diagnosis_ai_ppt",
    "skill_workbench_diff",
    "daily_report_picker",
    "daily_report_guide",
    "warm_cotton",
]

VIEWPORTS = [
    (1280, 800, 1.25),
    (1366, 768, 1.0),
    (1440, 900, 1.0),
    (1180, 760, 1.25),
]


def filter_widgets(nodes: list[dict], scale: float, pw: int, ph: int, max_widgets: int = 16) -> list[dict]:
    cands = []
    seen_boxes = []
    for n in nodes:
        kind = str(n.get("kind", ""))
        if kind == "container" or kind == "scrollable":
            continue
        x = float(n.get("x", 0.0)) * scale
        y = float(n.get("y", 0.0)) * scale
        w = float(n.get("width", 0.0)) * scale
        h = float(n.get("height", 0.0)) * scale
        if w < 14 or h < 12 or w > pw * 0.72 or h > ph * 0.45:
            continue
        x0 = max(0, int(round(x)))
        y0 = max(0, int(round(y)))
        x1 = min(pw, int(round(x + w)))
        y1 = min(ph, int(round(y + h)))
        if x1 - x0 < 12 or y1 - y0 < 10:
            continue
        txt = str(n.get("text", "") or "").strip()
        if kind == "text" and (not txt or len(txt) > 48):
            continue

        # Deduplicate overlapping boxes (IoU > 0.65)
        dup = False
        for bx0, by0, bx1, by1 in seen_boxes:
            ix0, iy0 = max(x0, bx0), max(y0, by0)
            ix1, iy1 = min(x1, bx1), min(y1, by1)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            area_a = (x1 - x0) * (y1 - y0)
            area_b = (bx1 - bx0) * (by1 - by0)
            if inter / max(1, area_a + area_b - inter) > 0.65:
                dup = True
                break
        if dup:
            continue
        seen_boxes.append((x0, y0, x1, y1))

        # Priority: focusable / text_input first, then concise UI labels/buttons
        prio = 0 if kind in ("focusable", "text_input") else (1 if 1 <= len(txt) <= 16 else 2)
        cands.append({
            "prio": prio,
            "kind": kind,
            "text": txt,
            "id": str(n.get("id", "") or ""),
            "bbox": [x0, y0, x1, y1],
            "cx": round((x0 + x1) / 2.0 / pw, 4),
            "cy": round((y0 + y1) / 2.0 / ph, 4),
            "bw": round((x1 - x0) / pw, 4),
            "bh": round((y1 - y0) / ph, 4),
        })

    # Balance selection across top/middle/bottom bands so modal action buttons at bottom stay included
    bands = [[], [], []]
    for c in cands:
        cy_norm = c["cy"]
        b_idx = 0 if cy_norm < 0.34 else (1 if cy_norm < 0.68 else 2)
        bands[b_idx].append(c)
    for b in bands:
        b.sort(key=lambda c: (c["prio"], abs(c["cx"] - 0.5), c["bbox"][1]))
    selected = []
    # Always prioritize focusable/inputs first across all bands, then round-robin bands
    focus_first = [c for c in cands if c["prio"] == 0]
    focus_first.sort(key=lambda c: (c["bbox"][1] // 60, c["bbox"][0]))
    used = set()
    for c in focus_first[: max_widgets // 2]:
        key = tuple(c["bbox"])
        if key not in used:
            used.add(key)
            selected.append(c)
    # Round-robin across bottom -> middle -> top bands so modal footer buttons are never squeezed out
    ptrs = [0, 0, 0]
    order = [2, 1, 0]
    while len(selected) < max_widgets:
        progressed = False
        for bi in order:
            b = bands[bi]
            while ptrs[bi] < len(b):
                c = b[ptrs[bi]]
                ptrs[bi] += 1
                key = tuple(c["bbox"])
                if key not in used:
                    used.add(key)
                    selected.append(c)
                    progressed = True
                    break
            if len(selected) >= max_widgets:
                break
        if not progressed:
            break
    for i, c in enumerate(selected, 1):
        c["mark_id"] = i
        del c["prio"]
    return selected


def send_op(proc, obj: dict) -> dict:
    proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("headless-repl closed unexpectedly")
    return json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=DEFAULT_EXE)
    ap.add_argument("--out-dir", default="data/vision_som_v4/raw_capture")
    ap.add_argument("--tar-out", default="data/vision_som_v4/raw_capture.tar.gz")
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "screens"
    img_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for p in TRAIN_PRESETS:
        for theme in ("light", "dark"):
            w, h, sc = rng.choice(VIEWPORTS)
            tasks.append(("train", p, theme, w, h, sc))
    for p in BLIND_UNSEEN_PRESETS:
        for theme in ("light", "dark"):
            w, h, sc = rng.choice(VIEWPORTS)
            tasks.append(("blind_unseen", p, theme, w, h, sc))

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [args.exe, "--headless-repl", "--backend", "tiny-skia", "--theme", "light", "--size", "1280x800"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    ready = json.loads(proc.stdout.readline())
    print(f"[CAPTURE] headless-repl ready: {ready}")

    manifest = []
    for idx, (split, preset, theme, vw, vh, scale) in enumerate(tasks, 1):
        try:
            r_rs = send_op(proc, {"op": "resize", "width": vw, "height": vh})
            r_sc = send_op(proc, {"op": "scale", "factor": scale})
            r_st = send_op(proc, {"op": "state", "name": preset})
            r_th = send_op(proc, {"op": "theme", "name": theme})
            if not (r_th.get("ok") and r_rs.get("ok") and r_sc.get("ok") and r_st.get("ok")):
                print(f"  [WARN] {preset}: op failed th={r_th.get('ok')} rs={r_rs.get('ok')} sc={r_sc.get('ok')} st={r_st.get('ok')}")
                continue
            img_name = f"{idx:03d}_{split}_{preset}_{theme}.png"
            img_path = (img_dir / img_name).resolve()
            shot = send_op(proc, {"op": "screenshot", "out": str(img_path)})
            if not shot.get("ok"):
                print(f"  [SKIP] {preset}: screenshot failed {shot}")
                continue
            res = shot["result"]
            pw = int(res["pixel_width"])
            ph = int(res["pixel_height"])
            actual_scale = float(res.get("scale", scale))
            tree = send_op(proc, {"op": "dump_tree", "max_nodes": 300})
            nodes = (tree.get("result") or {}).get("nodes") or []
            widgets = filter_widgets(nodes, actual_scale, pw, ph, max_widgets=20)
            if len(widgets) < 2:
                print(f"  [SKIP] {preset}: too few widgets ({len(widgets)})")
                continue
            manifest.append({
                "screen_id": f"scr_{idx:03d}_{preset}_{theme}",
                "split": split,
                "preset": preset,
                "theme": theme,
                "image": f"screens/{img_name}",
                "pixel_width": pw,
                "pixel_height": ph,
                "scale": actual_scale,
                "widgets": widgets,
            })
        except Exception as e:
            print(f"  [ERR] {preset}: {e}")

    try:
        send_op(proc, {"op": "quit"})
    except Exception:
        pass
    proc.wait(timeout=10)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Pack tar.gz for fast single-file upload to 201
    tar_path = Path(args.tar_out)
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(out_dir, arcname="raw_capture")

    n_train = sum(1 for m in manifest if m["split"] == "train")
    n_blind = sum(1 for m in manifest if m["split"] == "blind_unseen")
    n_widgets = sum(len(m["widgets"]) for m in manifest)
    print(
        f"[CAPTURE DONE] screens={len(manifest)} (train={n_train}, blind_unseen={n_blind}) | "
        f"widgets={n_widgets} | tar={tar_path} ({tar_path.stat().st_size/1024/1024:.2f} MB) | "
        f"elapsed={time.perf_counter()-t0:.1f}s"
    )


if __name__ == "__main__":
    main()
