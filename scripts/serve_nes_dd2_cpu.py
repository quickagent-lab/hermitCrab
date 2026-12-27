#!/usr/bin/env python3
"""Pure-CPU stateful 4-frame HermitCrabNesFighter (`dd2_fighter_v3.pt`, 647 KB) decoupled move+attack server."""
import base64, json, time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import torch
import torch.nn.functional as F
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_nes_dd2_fighter_v3_a100 import HermitCrabNesFighter, MOVE_MASKS, MOVE_NAMES, ATK_MASKS, ATK_NAMES

ckpt = torch.load("checkpoints/nes_dd2_hermitcrab/dd2_fighter_v3.pt", map_location="cpu")
model = HermitCrabNesFighter(dropout=0.0).eval()
sd = {k: v.float() for k, v in ckpt["state_dict"].items()}
model.load_state_dict(sd, strict=True)
ring = deque(maxlen=4)
print("[dd2-fighter-srv] READY pure-CPU HermitCrabNesFighter (647 KB) on :18923", flush=True)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(ln))
        if body.get("reset"):
            ring.clear()
        raw = base64.b64decode(body["rgba_b64"])
        w = int(body.get("width", 256))
        h = int(body.get("height", 240))
        img = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(h, w, 4)[:, :, :3].permute(2, 0, 1).float() / 255.0
        small = F.interpolate(img.unsqueeze(0), size=(60, 64), mode="area").squeeze(0)
        img_std = float(small.std().item())
        while len(ring) < 4:
            ring.append(small)
        ring.append(small)
        f0, f1, f2, f3 = list(ring)
        diff = (f3 - f1) * 2.0
        x = torch.cat([f0, f1, f2, f3, diff], dim=0).unsqueeze(0)

        t0 = time.perf_counter()
        with torch.no_grad():
            mv_log, atk_log, pain_log = model(x)
            mv_p = torch.softmax(mv_log[0], dim=-1)
            atk_p = torch.softmax(atk_log[0], dim=-1)
            pain = float(torch.sigmoid(pain_log[0]).item())

            mv_i = int(mv_p.argmax().item())
            atk_i = int(atk_p.argmax().item())
            # Trigger attack if sum of attack probs (A + B + A+B) >= 0.42 so fighter stays aggressive in combat range
            atk_fire_prob = float(1.0 - atk_p[0].item())
            if atk_i == 0 and atk_fire_prob >= 0.42:
                atk_i = int(atk_p[1:].argmax().item()) + 1

            pain_override = False
            if pain > 0.65 and atk_i == 0:
                atk_i = 3  # A+B jump/hurricane evade!
                pain_override = True

            mv_mask = MOVE_MASKS[mv_i]
            atk_mask = ATK_MASKS[atk_i]
        ms = (time.perf_counter() - t0) * 1000.0
        resp = json.dumps({
            "mv_mask": mv_mask,
            "atk_mask": atk_mask,
            "mv_name": MOVE_NAMES[mv_i],
            "atk_name": ATK_NAMES[atk_i],
            "atk_fire_p": round(atk_fire_prob, 3),
            "pain_prob": round(pain, 3),
            "pain_override": pain_override,
            "img_std": round(img_std, 4),
            "cpu_ms": round(ms, 2),
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

HTTPServer(("0.0.0.0", 18923), Handler).serve_forever()
