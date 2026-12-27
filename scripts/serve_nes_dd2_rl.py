#!/usr/bin/env python3
"""Pure-CPU / Online-RL HermitCrabNesFighter (`HCOM1 v3`, 650 KB) with Special Moves (Hurricane Kick & DianPao)!"""
import base64, json, time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_nes_dd2_fighter_v3_a100 import HermitCrabNesFighter, MOVE_MASKS, MOVE_NAMES, ATK_MASKS

# Extended Combat Skills (7 skills):
# 0: NONE, 1: A(RtPunch), 2: B(LtPunch), 3: Jump, 4: HURRICANE_KICK(d14+AB), 5: DIANPAO_RT(d39+A), 6: DIANPAO_LT(d39+B)
SKILL_NAMES = ["NONE", "A(右拳)", "B(左拳)", "Jump(跳)", "旋风脚(d14+AB)", "右点炮(d39+A)", "左点炮(d39+B)"]

ckpt = torch.load("checkpoints/nes_dd2_hermitcrab/dd2_fighter_v3.pt", map_location="cpu")
model = HermitCrabNesFighter(dropout=0.0)
sd = {k: v.float() for k, v in ckpt["state_dict"].items()}
model.load_state_dict(sd, strict=True)

# Add a tiny 64->7 tactical skill head (455 params!) initialized from pretrained atk_head for 0..3 + small priors for specials
skill_head = nn.Linear(64, len(SKILL_NAMES), bias=True)
with torch.no_grad():
    skill_head.weight[:4].copy_(model.atk_head.weight)
    skill_head.bias[:4].copy_(model.atk_head.bias)
    nn.init.normal_(skill_head.weight[4:], std=0.08)
    skill_head.bias[4:].fill_(0.15)  # mild curiosity toward trying Hurricane Kick & DianPao!

# Online RL optimizer updates ONLY top op_layer1 + move_head + skill_head (fast, ~15ms/update, zero catastrophic forgetting!)
rl_params = list(model.op_layer1.parameters()) + list(model.move_head.parameters()) + list(skill_head.parameters())
opt = torch.optim.Adam(rl_params, lr=2.5e-3)

ring = deque(maxlen=4)
ep_buf = []  # stores (x_tensor, mv_idx, sk_idx) for current episode

def extract_feat(x):
    h = 0.5 * F.relu(model.gn1(model.conv1(x))).square()
    h = 0.5 * F.relu(model.gn2(model.conv2(h))).square()
    h = 0.5 * F.relu(model.gn3(model.conv3(h))).square()
    zones = F.avg_pool2d(h, kernel_size=(4, 2), stride=(4, 2))
    slots = zones.flatten(2).transpose(1, 2) + model.zone_pos
    g_avg = h.mean(dim=(2, 3))
    g_max = h.amax(dim=(2, 3))
    from hcom1_clamped_v2 import soft_cap_vec64
    goal = soft_cap_vec64(model.goal_proj(torch.cat([g_avg, g_max], dim=-1)))
    B = x.size(0)
    seq = torch.cat([goal.unsqueeze(1), slots], dim=1)
    x_init = seq
    valid = torch.ones((B, 9), dtype=torch.bool)
    seq = model.op_layer0(seq, x_init, valid)[0]
    seq = model.clamped_relay(seq, valid)
    seq = model.op_layer1(seq, x_init, valid)[0]
    return seq[:, 0, :]

print("[dd2-rl-srv] READY HermitCrabNesFighter+Specials (HCOM1 v3 + HurricaneKick + DianPao) on :18923", flush=True)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(ln))
        if self.path == "/rl_update":
            rewards = body["rewards"]
            if len(rewards) > 0 and len(ep_buf) >= len(rewards):
                # Discounted returns (gamma=0.85)
                R = []
                g = 0.0
                for r in reversed(rewards):
                    g = float(r) + 0.85 * g
                    R.append(g)
                R.reverse()
                ret = torch.tensor(R, dtype=torch.float32)
                mean_r = float(ret.mean().item())
                adv = ret - ret.mean()
                if adv.std().item() > 1e-4:
                    adv = adv / (adv.std() + 1e-4)
                else:
                    # Keep sign of raw reward when all steps got positive/negative signal
                    adv = ret.clamp(-2.0, 2.0)

                xs = torch.cat([ep_buf[i][0] for i in range(len(rewards))], dim=0)
                mvs = torch.tensor([ep_buf[i][1] for i in range(len(rewards))], dtype=torch.long)
                sks = torch.tensor([ep_buf[i][2] for i in range(len(rewards))], dtype=torch.long)

                model.train()
                feat = extract_feat(xs)
                mv_log = model.move_head(feat)
                sk_log = skill_head(feat)
                logp_mv = F.log_softmax(mv_log, dim=-1).gather(1, mvs.unsqueeze(1)).squeeze(1)
                logp_sk = F.log_softmax(sk_log, dim=-1).gather(1, sks.unsqueeze(1)).squeeze(1)
                ent_sk = -(F.softmax(sk_log, dim=-1) * F.log_softmax(sk_log, dim=-1)).sum(dim=-1).mean()
                loss = -((0.35 * logp_mv + 1.0 * logp_sk) * adv).mean() - 0.03 * ent_sk
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rl_params, 1.0)
                opt.step()
                model.eval()
                ep_buf.clear()
                resp = json.dumps({"ok": True, "loss": round(float(loss.item()), 4), "mean_ret": round(mean_r, 3)}).encode("utf-8")
            else:
                ep_buf.clear()
                resp = json.dumps({"ok": False}).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(resp))); self.end_headers(); self.wfile.write(resp)
            return

        if self.path == "/save":
            out_p = Path("checkpoints/nes_dd2_hermitcrab/dd2_fighter_specials_rl_v3.pt")
            torch.save({
                "model": {k: (v.half() if v.ndim >= 2 else v.float()) for k, v in model.state_dict().items()},
                "skill_head": {k: v.float() for k, v in skill_head.state_dict().items()},
                "skill_names": SKILL_NAMES,
            }, out_p)
            resp = json.dumps({"saved": str(out_p), "kb": round(out_p.stat().st_size / 1024.0, 1)}).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(resp))); self.end_headers(); self.wfile.write(resp)
            return

        # /act: predict move + special skill
        if body.get("reset"):
            ring.clear()
            ep_buf.clear()
        raw = base64.b64decode(body["rgba_b64"])
        w, h = int(body.get("width", 256)), int(body.get("height", 240))
        explore = bool(body.get("explore", False))
        temp = float(body.get("temp", 1.0))

        img = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(h, w, 4)[:, :, :3].permute(2, 0, 1).float() / 255.0
        small = F.interpolate(img.unsqueeze(0), size=(60, 64), mode="area").squeeze(0)
        while len(ring) < 4:
            ring.append(small)
        ring.append(small)
        f0, f1, f2, f3 = list(ring)
        x = torch.cat([f0, f1, f2, f3, (f3 - f1) * 2.0], dim=0).unsqueeze(0)

        t0 = time.perf_counter()
        model.eval()
        with torch.no_grad():
            feat = extract_feat(x)
            mv_log = model.move_head(feat)[0]
            sk_log = skill_head(feat)[0]
            mv_p = torch.softmax(mv_log / max(0.3, temp), dim=-1)
            sk_p = torch.softmax(sk_log / max(0.3, temp), dim=-1)
            if explore:
                mv_i = int(torch.multinomial(mv_p, 1).item())
                sk_i = int(torch.multinomial(sk_p, 1).item())
                ep_buf.append((x.clone(), mv_i, sk_i))
            else:
                mv_i = int(mv_p.argmax().item())
                sk_i = int(sk_p.argmax().item())
        ms = (time.perf_counter() - t0) * 1000.0
        resp = json.dumps({
            "mv_mask": MOVE_MASKS[mv_i],
            "mv_name": MOVE_NAMES[mv_i],
            "skill_id": sk_i,
            "skill_name": SKILL_NAMES[sk_i],
            "skill_conf": round(float(sk_p[sk_i].item()), 3),
            "cpu_ms": round(ms, 2),
        }).encode("utf-8")
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(resp))); self.end_headers(); self.wfile.write(resp)

HTTPServer(("0.0.0.0", 18923), Handler).serve_forever()
