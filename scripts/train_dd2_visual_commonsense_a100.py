#!/usr/bin/env python3
"""Pure-Visual Qwen4 Common-Sense Distillation into HermitCrab (HCW-Game Vision Organ + Dual Isomorphic HCOM1 v3 Brain).

100% Pure-Pixel, ZERO WRAM, ZERO Hand-Coded RGB Thresholds, ZERO NumPy!
Architecture (`AGENTS.md` compliant):
1. Pure-Pixel Vision Organ (`HCWGameVision`):
   - Input: 8-channel 64x60 tensor = [RGB_curr (3), RGB_curr - RGB_prev (3, motion contingency!), CoordConv (x, y) (2)]
   - 4 stroke-preserving stride=2 Conv2d + channel-RMSNorm + ReLU layers -> 4x4x128 spatial feature map
   - Projects to 8 learned spatial visual tokens (8x64D) + 128D unit-sphere semantic vector `z_vis_sem`
2. Dual Isomorphic HCOM1 v3 Reasoning Brain (`Think-HCOM -> Act-HCOM`, ZERO Softmax!):
   - Exact Sparse ReLU^2 QK + 8x8 Non-Commutative Operator + 64x64 Rank-16 Clamped Relay + Rank-8 Dynamic Matrix Gate
   - `Think-HCOM` outputs:
     * 128D unit-sphere natural-language self-explanation embedding (aligned to Qwen4 Chinese descriptions via qwen3-embedding SVD-128!)
     * Pure-visual common-sense concepts: scene_type(7), enemy_dir(5), ladder_dir(4), cliff_danger(4), hud_hp(9), hud_lives(5)
     * Pure-visual causal event & loss judge: ev_hit/hurt/die/wall_stuck/climb + visual_loss_pred in [-1, 1]
   - `Act-HCOM` (100% identical HcomV3Layer!) steered by `Think-HCOM` outputs: rec_mv(5) + rec_act(3)
3. Anti-Leakage Discipline:
   - Contiguous temporal block split per source: 75% train / 10% internal val (best_state selection) / 15% strictly held-out blind test!
"""
import argparse
import json
import math
import struct
import time
import urllib.request
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

D = 64
N_HEADS = 4
HD = 16
GATE_RANK = 8
CLAMP_RANK = 16
NS_SLOTS = 10  # 8 learned spatial visual tokens + 1 executed-action token + 1 128D semantic-sphere token
SEM_DIM = 128
CLAMP_EPS_F = 1e-4
DYN_TAU_MIN = 0.001
DYN_TAU_MAX = 0.045
DYN_GATE_CAP = 2.0

SCENE_NAMES = ["街头", "一楼仓库", "二楼悬崖平台", "三楼走廊", "天台Boss区", "正在爬梯", "死亡/过渡"]
ENEMY_NAMES = ["无敌人", "敌偏左", "敌偏右", "贴身缠斗", "敌倒地"]
LADDER_NAMES = ["无梯子", "梯在左", "梯在右", "已对准/梯上"]
CLIFF_NAMES = ["安全", "左崖危险", "右崖危险", "已掉崖/死亡"]
MV_REC_NAMES = ["停", "上", "下", "左", "右"]
ACT_REC_NAMES = ["走位/爬梯", "拳脚攻击", "跳踢/旋风脚"]


def soft_cap64(x: torch.Tensor, r_max: float = 2.0) -> torch.Tensor:
    r = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + 1e-8)
    return x * (r_max / (r + r_max))


def smooth_unit(x: torch.Tensor) -> torch.Tensor:
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)


def mul_8x8_normed(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    c = torch.matmul(a.view(*a.shape[:-1], 8, 8), b.view(*b.shape[:-1], 8, 8)).reshape(*a.shape[:-1], 64)
    n = torch.sqrt((c * c).sum(dim=-1, keepdim=True) / 8.0 + 1e-6)
    return c / n


class ConvRMSBlock(nn.Module):
    """Lightweight CPU/Rust-friendly stride-2 Conv2d + Channel RMSNorm + ReLU."""
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1, bias=True)
        self.norm = nn.Parameter(torch.ones(1, c_out, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        rms = torch.sqrt((h * h).mean(dim=1, keepdim=True) + 1e-5)
        return F.relu((h / rms) * self.norm)


class HCWGameVision(nn.Module):
    """Pure-Pixel End-to-End Vision Organ (ZERO RGB heuristics, ZERO WRAM!).
    Input: [B, 8, 120, 128] = RGB_curr(3) + (RGB_curr - RGB_prev)(3) + CoordXY(2).
    Crisp 128x120 preserves 2px HUD HP bars, lives digits, sprites, ladders, and cliff edges!
    """
    def __init__(self):
        super().__init__()
        self.b1 = ConvRMSBlock(8, 24)     # 120x128 -> 60x64
        self.b2 = ConvRMSBlock(24, 48)    # 60x64   -> 30x32
        self.b3 = ConvRMSBlock(48, 80)    # 30x32   -> 15x16
        self.b4 = ConvRMSBlock(80, 112)   # 15x16   -> 8x8
        self.b5 = ConvRMSBlock(112, 128)  # 8x8     -> 4x4 (16 spatial cells x 128D)
        # Compress 4x4 grid (top-playfield 3x4 + bottom-HUD 1x4) -> 8 learned spatial tokens (8x64D)
        self.tok_pool = nn.Parameter(torch.randn(8, 16) * (0.5 / math.sqrt(16)))
        self.tok_proj = nn.Linear(128, D)
        self.tok_pos = nn.Parameter(torch.randn(8, D) * 0.08)
        # Global 128D unit-sphere semantic visual encoder (concat mean + bottom-HUD row + max -> 128D)
        self.sem_fc1 = nn.Linear(128 * 3, 192)
        self.sem_fc2 = nn.Linear(192, SEM_DIM)

    def forward(self, x8: torch.Tensor):
        f = self.b5(self.b4(self.b3(self.b2(self.b1(x8)))))  # [B, 128, 4, 4]
        B, C, H, W = f.shape
        cells = f.view(B, C, H * W).transpose(1, 2)  # [B, 16, 128]
        # 8 learned spatial tokens
        pooled = torch.einsum("kn,bnc->bkc", self.tok_pool, cells)  # [B, 8, 128]
        sv = soft_cap64(0.5 * F.relu(self.tok_proj(pooled) + self.tok_pos.unsqueeze(0)).square(), 2.0)
        # Global + HUD-aware 128D unit-sphere semantic projection
        g_mean = cells.mean(dim=1)
        g_max = cells.max(dim=1).values
        g_hud = f[:, :, -1, :].mean(dim=-1)  # bottom row captures P1 HP/lives/score HUD!
        h_sem = F.relu(self.sem_fc1(torch.cat([g_mean, g_max, g_hud], dim=-1)))
        z_vis_sem = smooth_unit(self.sem_fc2(h_sem))
        return sv, z_vis_sem


class HcomV3Layer(nn.Module):
    """100% Reusable HCOM1 v3 Reasoning Layer (ZERO Softmax, 8x8 Non-Commutative Operator + 64x64 Dynamic Clamped Relay)."""
    def __init__(self, n_slots: int = NS_SLOTS):
        super().__init__()
        self.n_slots = n_slots
        sc = 0.5 / math.sqrt(D)
        self.op_wq = nn.Parameter(torch.randn(D, D) * sc)
        self.op_wk = nn.Parameter(torch.randn(D, D) * sc)
        self.op_wv = nn.Parameter(torch.randn(D, D) * sc)
        self.op_wo = nn.Parameter(torch.randn(D, D) * sc)
        self.op_wl = nn.Parameter(torch.randn(D, D) * sc)
        self.op_wr = nn.Parameter(torch.randn(D, D) * sc)
        self.op_wc = nn.Parameter(torch.randn(D, D) * sc)
        self.op_norm = nn.Parameter(torch.ones(D))

        self.cr_wa = nn.Parameter(torch.randn(D, D) * sc)
        self.cr_wb = nn.Parameter(torch.randn(D, D) * sc)
        self.cr_q1 = nn.Parameter(torch.randn(D, D) * sc)
        self.cr_q2 = nn.Parameter(torch.randn(D, D) * sc)
        sr16 = math.sqrt(0.75 / math.sqrt(D * CLAMP_RANK))
        self.cr_l2_u = nn.Parameter(torch.randn(D, CLAMP_RANK) * sr16)
        self.cr_l2_v = nn.Parameter(torch.randn(CLAMP_RANK, D) * sr16)
        self.cr_r2_u = nn.Parameter(torch.randn(D, CLAMP_RANK) * sr16)
        self.cr_r2_v = nn.Parameter(torch.randn(CLAMP_RANK, D) * sr16)
        self.cr_p8 = nn.Parameter(torch.randn(8, D) * sc)
        self.cr_q8 = nn.Parameter(torch.randn(8, D) * sc)
        self.cr_gate_base = nn.Parameter(torch.tensor([0.50, 0.50], dtype=torch.float32))
        sr = math.sqrt(0.35 / math.sqrt(D * GATE_RANK))
        self.cr_ga1_u = nn.Parameter(torch.randn(D, GATE_RANK) * sr)
        self.cr_ga1_v = nn.Parameter(torch.randn(GATE_RANK, D) * sr)
        self.cr_gb1_u = nn.Parameter(torch.randn(D, GATE_RANK) * sr)
        self.cr_gb1_v = nn.Parameter(torch.randn(GATE_RANK, D) * sr)
        self.cr_ga2_u = nn.Parameter(torch.randn(D, GATE_RANK) * sr)
        self.cr_ga2_v = nn.Parameter(torch.randn(GATE_RANK, D) * sr)
        self.cr_gb2_u = nn.Parameter(torch.randn(D, GATE_RANK) * sr)
        self.cr_gb2_v = nn.Parameter(torch.randn(GATE_RANK, D) * sr)
        self.cr_fuse = nn.Parameter(torch.randn(D, D * 3) * (0.4 / math.sqrt(D * 3)))
        self.register_buffer("decays", torch.tensor([0.92 ** i for i in range(n_slots)], dtype=torch.float32).view(1, n_slots))

    def _low_rank(self, u: torch.Tensor, v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return soft_cap64((x @ v.t()) @ u.t(), DYN_GATE_CAP)

    def forward(self, x0: torch.Tensor, s_vecs: torch.Tensor) -> torch.Tensor:
        B = x0.size(0)
        q0 = F.linear(x0, self.op_wq).view(B, N_HEADS, HD)
        ks = F.linear(s_vecs, self.op_wk).view(B, self.n_slots, N_HEADS, HD)
        dots = (ks * q0.unsqueeze(1)).sum(dim=-1) / math.sqrt(HD)
        alphas = F.relu(dots).square().mean(dim=-1)
        asum = alphas.sum(dim=-1, keepdim=True)
        w_attn = torch.where(asum > 1e-6, alphas / (asum + 1e-8), torch.zeros_like(alphas))
        w_attn = torch.where(w_attn >= 1e-4, w_attn, torch.zeros_like(w_attn))

        v_pool = (F.linear(s_vecs, self.op_wv) * w_attn.unsqueeze(-1)).sum(dim=1)
        ml = F.linear(v_pool, self.op_wl)
        mr = F.linear(v_pool, self.op_wr)
        mc = F.linear(v_pool, self.op_wc)
        pl = mul_8x8_normed(ml, x0)
        pr = mul_8x8_normed(x0, mr)
        pc = mul_8x8_normed(pl, mc)
        ctx_op = torch.where(asum > 1e-6, (pl + pr + pc) * 0.333333, torch.zeros_like(x0))
        x1 = x0 + 0.5 * F.linear(ctx_op, self.op_wo)
        rms = torch.sqrt((x1 * x1).mean(dim=-1, keepdim=True) + 1e-5)
        x1 = (x1 / rms) * self.op_norm

        av = smooth_unit(F.linear(s_vecs, self.cr_wa))
        bv = smooth_unit(F.linear(s_vecs, self.cr_wb))
        wg = self.decays * (0.25 + 0.75 * (alphas / (asum + 1e-4)))
        z0 = torch.einsum("bs,bsr,bsc->brc", wg, av, bv)

        b1 = smooth_unit(F.linear(x1, self.cr_q1))
        b2_raw = F.linear(x1, self.cr_q2)
        b2 = smooth_unit(b2_raw - (b2_raw * b1).sum(dim=-1, keepdim=True) * b1)
        u1 = torch.bmm(z0, b1.unsqueeze(2)).squeeze(2)
        u2 = torch.bmm(z0, b2.unsqueeze(2)).squeeze(2)
        z_spot = torch.bmm(u1.unsqueeze(2), b1.unsqueeze(1)) + torch.bmm(u2.unsqueeze(2), b2.unsqueeze(1))
        z_inv = 1.0 / torch.sqrt((z_spot * z_spot).sum(dim=(1, 2), keepdim=True) + CLAMP_EPS_F ** 2)

        ga1 = self._low_rank(self.cr_ga1_u, self.cr_ga1_v, x1)
        gb1 = self._low_rank(self.cr_gb1_u, self.cr_gb1_v, x1)
        s1 = F.relu(self.cr_gate_base[0] + torch.bmm(ga1.unsqueeze(2), gb1.unsqueeze(1)))
        g2_1 = 0.5 * s1.square()
        t1 = DYN_TAU_MIN + (DYN_TAU_MAX - DYN_TAU_MIN) * (g2_1 / (1.0 + g2_1))
        z1 = F.relu(z_spot * z_inv - t1).square()

        m16 = torch.matmul(self.cr_l2_v.unsqueeze(0), z1)
        c16 = torch.matmul(m16, self.cr_r2_v.t().unsqueeze(0))
        u_raw = torch.matmul(torch.matmul(self.cr_l2_u.unsqueeze(0), c16), self.cr_r2_u.t().unsqueeze(0))
        u_inv = 1.0 / torch.sqrt((u_raw * u_raw).sum(dim=(1, 2), keepdim=True) + CLAMP_EPS_F ** 2)

        ga2 = self._low_rank(self.cr_ga2_u, self.cr_ga2_v, x1)
        gb2 = self._low_rank(self.cr_gb2_u, self.cr_gb2_v, x1)
        s2 = F.relu(self.cr_gate_base[1] + torch.bmm(ga2.unsqueeze(2), gb2.unsqueeze(1)))
        g2_2 = 0.5 * s2.square()
        t2 = DYN_TAU_MIN + (DYN_TAU_MAX - DYN_TAU_MIN) * (g2_2 / (1.0 + g2_2))
        z2 = F.relu(u_raw * u_inv - t2).square()

        m_clamp = soft_cap64(
            torch.matmul(torch.matmul(self.cr_p8.unsqueeze(0), z2), self.cr_q8.t().unsqueeze(0)).reshape(B, 64), 2.0
        )
        m_act = mul_8x8_normed(m_clamp, x1)
        v_fwd = soft_cap64(torch.bmm(z2.transpose(1, 2), x1.unsqueeze(2)).squeeze(2), 2.0)
        v_bwd = soft_cap64(torch.bmm(z2, x1.unsqueeze(2)).squeeze(2), 2.0)
        cat = torch.cat([m_act, v_fwd, v_bwd], dim=-1)
        return soft_cap64(x1 + 0.5 * F.linear(cat, self.cr_fuse), 2.0)


class HermitCrabVisualBrain(nn.Module):
    """End-to-End Pure-Pixel Vision Organ (HCW-Game) + Dual Isomorphic HCOM1 v3 Brain (Think-HCOM -> Act-HCOM)."""
    def __init__(self):
        super().__init__()
        self.vision = HCWGameVision()
        self.act_in_proj = nn.Linear(9 + 7, D)  # previous executed action (mv_one_hot + sk_one_hot)
        self.sem_in_proj = nn.Linear(SEM_DIM, D)
        self.w_goal = nn.Linear(D, D, bias=False)

        # Dual 100% Isomorphic HCOM1 v3 Layers!
        self.think_layer = HcomV3Layer(NS_SLOTS)
        self.act_layer = HcomV3Layer(NS_SLOTS)
        self.thk_mix_raw = nn.Parameter(torch.tensor([0.65], dtype=torch.float32))

        # Pure-Visual Common-Sense Concept & Loss Judge Readouts (from Think-HCOM!)
        self.head_scene = nn.Linear(D, 7)
        self.head_enemy = nn.Linear(D, 5)
        self.head_ladder = nn.Linear(D, 4)
        self.head_cliff = nn.Linear(D, 4)
        self.head_hp = nn.Linear(D, 9)
        self.head_lives = nn.Linear(D, 5)
        self.head_events = nn.Linear(D, 5)    # ev_hit, ev_hurt, ev_die, ev_wall_stuck, ev_climb
        self.head_vloss = nn.Linear(D, 1)     # pure-visual loss in [-1, +1]
        self.head_sem_think = nn.Linear(D, SEM_DIM)  # refined 128D semantic self-explanation vector!

        # Action recommendation heads (from Act-HCOM!)
        self.head_rec_mv = nn.Linear(D, 5)
        self.head_rec_act = nn.Linear(D, 3)

    def forward(self, x8: torch.Tensor, prev_act16: torch.Tensor):
        sv, z_vis_sem = self.vision(x8)  # [B, 8, 64], [B, 128]
        sa = soft_cap64(self.act_in_proj(prev_act16), 2.0)
        ss = soft_cap64(self.sem_in_proj(z_vis_sem), 2.0)
        s_vecs = torch.cat([sv, sa.unsqueeze(1), ss.unsqueeze(1)], dim=1)  # [B, 10, 64]

        g_in = 0.55 * sv.mean(dim=1) + 0.20 * sa + 0.25 * ss
        x0 = soft_cap64(self.w_goal(g_in), 2.0)

        # Layer 1: Think-HCOM (visual understanding + causal consequence + self-explanation!)
        x_think = self.think_layer(x0, s_vecs)
        z_think_sem = smooth_unit(z_vis_sem + 0.5 * self.head_sem_think(x_think))

        # Rational-quadratic thought bridge into Act-HCOM (ZERO Sigmoid/Softmax!)
        sm = F.relu(self.thk_mix_raw)
        g_mix = sm / (1.0 + sm)
        x0_act = (1.0 - g_mix) * x0 + g_mix * x_think

        # Layer 2: Act-HCOM (100% isomorphic!)
        x_act = self.act_layer(x0_act, s_vecs)

        # Smooth rational-bounded visual loss in [-1, 1]: y / (1 + |y|) (ZERO Tanh!)
        vl_raw = self.head_vloss(x_think).squeeze(-1)
        vloss = vl_raw / (1.0 + vl_raw.abs())

        return dict(
            z_vis_sem=z_vis_sem,
            z_think_sem=z_think_sem,
            scene=self.head_scene(x_think),
            enemy=self.head_enemy(x_think),
            ladder=self.head_ladder(x_think),
            cliff=self.head_cliff(x_think),
            hp=self.head_hp(x_think),
            lives=self.head_lives(x_think),
            events=self.head_events(x_think),
            vloss=vloss,
            rec_mv=self.head_rec_mv(x_act),
            rec_act=self.head_rec_act(x_act),
            g_mix=g_mix,
        )


def fetch_embeddings_128(texts, emb_url: str, cache_pt: Path):
    if cache_pt.exists():
        obj = torch.load(cache_pt, map_location="cpu")
        if obj["n"] == len(texts):
            return obj["emb128"], obj["basis"]
    print(f"[EMB] Encoding {len(texts)} Qwen4 Chinese descriptions via {emb_url}...", flush=True)
    with urllib.request.urlopen(emb_url.replace("/v1/embeddings", "/v1/models"), timeout=10) as r:
        mid = json.loads(r.read().decode())["data"][0]["id"]
    all_vecs = []
    for s in range(0, len(texts), 64):
        batch = texts[s:s + 64]
        req = urllib.request.Request(
            emb_url,
            data=json.dumps({"model": mid, "input": batch}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            res = json.loads(r.read().decode("utf-8"))
        for item in res["data"]:
            all_vecs.append(item["embedding"])
    mat = torch.tensor(all_vecs, dtype=torch.float32)  # [N, 4096]
    mat = mat - mat.mean(dim=0, keepdim=True)
    # Exact SVD onto 128D unit sphere S^{127} (HermitCrab's native shared semantic sphere!)
    _, _, Vh = torch.linalg.svd(mat, full_matrices=False)
    basis = Vh[:SEM_DIM].contiguous()  # [128, 4096]
    emb128 = smooth_unit(mat @ basis.t())
    torch.save({"n": len(texts), "emb128": emb128, "basis": basis}, cache_pt)
    print(f"[EMB] Compressed {mat.shape} -> {emb128.shape} on S^127, saved {cache_pt}", flush=True)
    return emb128, basis


def load_image_tensor_128x120(path: Path) -> torch.Tensor:
    im = Image.open(path).convert("RGB").resize((128, 120), Image.BILINEAR)
    buf = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).view(120, 128, 3).float() / 255.0
    return buf.permute(2, 0, 1).contiguous()  # [3, 120, 128]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out-pt", required=True)
    ap.add_argument("--emb-url", default="http://127.0.0.1:8010/v1/embeddings")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    frames_dir = data_dir / "frames"
    recs = [json.loads(l) for l in Path(args.jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if "qwen4" in r]
    recs.sort(key=lambda r: r["id"])
    N = len(recs)
    print(f"[DATA] Loaded {N} Qwen4 pure-visual common-sense transition pairs", flush=True)

    # 1. Encode Qwen4 Chinese descriptions -> 128D unit sphere
    captions = [
        f"{r['qwen4']['scene_zh']} {r['qwen4']['consequence_zh']} {r['qwen4']['advice_zh']}"
        for r in recs
    ]
    emb128, _ = fetch_embeddings_128(captions, args.emb_url, data_dir / "qwen4_emb128_cache.pt")

    # 2. Load 8-channel 128x120 crisp pure-pixel tensors (RGB_curr + motion_diff + CoordXY)
    t0 = time.time()
    ys_grid = torch.linspace(-1.0, 1.0, 120).view(1, 120, 1).expand(1, 120, 128)
    xs_grid = torch.linspace(-1.0, 1.0, 128).view(1, 1, 128).expand(1, 120, 128)
    coords = torch.cat([xs_grid, ys_grid], dim=0)  # [2, 120, 128]

    X = torch.empty((N, 8, 120, 128), dtype=torch.float32)
    A16 = torch.zeros((N, 16), dtype=torch.float32)
    y_scene = torch.empty(N, dtype=torch.long)
    y_enemy = torch.empty(N, dtype=torch.long)
    y_lad = torch.empty(N, dtype=torch.long)
    y_cliff = torch.empty(N, dtype=torch.long)
    y_hp = torch.empty(N, dtype=torch.long)
    y_lives = torch.empty(N, dtype=torch.long)
    y_ev = torch.empty((N, 5), dtype=torch.float32)
    y_vloss = torch.empty(N, dtype=torch.float32)
    y_rmv = torch.empty(N, dtype=torch.long)
    y_ract = torch.empty(N, dtype=torch.long)

    for i, r in enumerate(recs):
        p0 = load_image_tensor_128x120(frames_dir / r["prev"])
        p1 = load_image_tensor_128x120(frames_dir / r["curr"])
        X[i, 0:3] = p1
        X[i, 3:6] = (p1 - p0) * 2.0  # signed motion contingency!
        X[i, 6:8] = coords
        A16[i, min(8, r["mv_idx"])] = 1.0
        A16[i, 9 + min(6, r["sk_idx"])] = 1.0
        q = r["qwen4"]
        y_scene[i] = q["scene_type"]
        y_enemy[i] = q["enemy_dir"]
        y_lad[i] = q["ladder_dir"]
        y_cliff[i] = q["cliff_danger"]
        y_hp[i] = q["hud_hp"]
        y_lives[i] = q["hud_lives"]
        y_ev[i] = torch.tensor([q["ev_hit"], q["ev_hurt"], q["ev_die"], q["ev_wall_stuck"], q["ev_climb"]], dtype=torch.float32)
        y_vloss[i] = float(q["visual_loss"])
        y_rmv[i] = q["rec_mv"]
        y_ract[i] = q["rec_act"]
    print(f"[DATA] Packed {N} 8-ch 128x120 pixel tensors in {time.time()-t0:.1f}s", flush=True)

    # 3. STRICT ANTI-LEAKAGE CONTIGUOUS TEMPORAL SPLIT per source: 75% train / 10% val / 15% held-out BLIND test!
    by_src = {}
    for i, r in enumerate(recs):
        by_src.setdefault(r["src"], []).append(i)
    tr_idx, va_idx, te_idx = [], [], []
    for src, idxs in by_src.items():
        m = len(idxs)
        n_tr = int(m * 0.75)
        n_va = int(m * 0.85)
        tr_idx.extend(idxs[:n_tr])
        va_idx.extend(idxs[n_tr:n_va])
        te_idx.extend(idxs[n_va:])
    tr_idx = torch.tensor(tr_idx, dtype=torch.long)
    va_idx = torch.tensor(va_idx, dtype=torch.long)
    te_idx = torch.tensor(te_idx, dtype=torch.long)
    print(f"[SPLIT] train={len(tr_idx)} val={len(va_idx)} BLIND_TEST={len(te_idx)} | sources={ {k: len(v) for k, v in by_src.items()} }", flush=True)

    # Move dataset to GPU (1678 * 8 * 60 * 64 * 4 ~= 206 MB -> instant on 80GB A100!)
    X, A16, emb128 = X.to(device), A16.to(device), emb128.to(device)
    y_scene, y_enemy, y_lad, y_cliff = y_scene.to(device), y_enemy.to(device), y_lad.to(device), y_cliff.to(device)
    y_hp, y_lives, y_ev, y_vloss = y_hp.to(device), y_lives.to(device), y_ev.to(device), y_vloss.to(device)
    y_rmv, y_ract = y_rmv.to(device), y_ract.to(device)

    model = HermitCrabVisualBrain().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] HCW-Game + Dual Isomorphic HCOM1 v3: {n_params:,} params (~{n_params*2/1024:.1f} KB FP16)", flush=True)

    # Class-balanced pos_weight for rare critical visual events (ev_die, ev_hurt, ev_wall_stuck, ev_climb!)
    pos_cnt = y_ev[tr_idx].sum(dim=0).clamp(min=1.0)
    neg_cnt = (len(tr_idx) - pos_cnt).clamp(min=1.0)
    ev_pw = (neg_cnt / pos_cnt).clamp(1.0, 12.0)
    print(f"[EVENTS train pos counts] hit/hurt/die/wall/climb = {[int(x) for x in pos_cnt.tolist()]} | pos_w={[round(x,1) for x in ev_pw.tolist()]}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    def eval_split(idxs):
        model.eval()
        with torch.no_grad():
            o = model(X[idxs], A16[idxs])
            cos_sim = (o["z_think_sem"] * emb128[idxs]).sum(dim=-1).mean().item()
            sc_acc = (o["scene"].argmax(-1) == y_scene[idxs]).float().mean().item()
            en_acc = (o["enemy"].argmax(-1) == y_enemy[idxs]).float().mean().item()
            ld_acc = (o["ladder"].argmax(-1) == y_lad[idxs]).float().mean().item()
            cf_acc = (o["cliff"].argmax(-1) == y_cliff[idxs]).float().mean().item()
            hp_acc = ((o["hp"].argmax(-1) - y_hp[idxs]).abs() <= 1).float().mean().item()
            lv_acc = (o["lives"].argmax(-1) == y_lives[idxs]).float().mean().item()
            vl_mae = (o["vloss"] - y_vloss[idxs]).abs().mean().item()
            rm_acc = (o["rec_mv"].argmax(-1) == y_rmv[idxs]).float().mean().item()
            ra_acc = (o["rec_act"].argmax(-1) == y_ract[idxs]).float().mean().item()
            ev_pred = (o["events"] > 0.0).float()
            ev_f1s = []
            for j in range(5):
                tp = ((ev_pred[:, j] == 1) & (y_ev[idxs, j] == 1)).sum().item()
                fp = ((ev_pred[:, j] == 1) & (y_ev[idxs, j] == 0)).sum().item()
                fn = ((ev_pred[:, j] == 0) & (y_ev[idxs, j] == 1)).sum().item()
                f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
                ev_f1s.append(f1)
            score = cos_sim + 0.4 * (sc_acc + en_acc + ld_acc + cf_acc + rm_acc + ra_acc) / 6.0 - 0.5 * vl_mae
            return dict(
                score=score, cos=cos_sim, sc=sc_acc, en=en_acc, ld=ld_acc, cf=cf_acc,
                hp=hp_acc, lv=lv_acc, vl_mae=vl_mae, rm=rm_acc, ra=ra_acc, ev_f1=ev_f1s, out=o
            )

    best_val = -1e9
    best_state = None
    t_tr = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx))]
        lsum = 0.0; nb = 0
        for s in range(0, len(perm), args.batch_size):
            bi = perm[s:s + args.batch_size].to(device)
            # Gentle pure-pixel brightness/contrast jitter (NO horizontal flip since left/right directions matter!)
            xb = X[bi].clone()
            scale = 0.92 + 0.16 * torch.rand((xb.size(0), 1, 1, 1), device=device)
            xb[:, 0:3] = (xb[:, 0:3] * scale).clamp(0.0, 1.0)
            o = model(xb, A16[bi])

            # 1. Semantic 128D sphere alignment (cosine + InfoNCE-free hard-negative contrastive margin!)
            l_sem = (1.0 - (o["z_vis_sem"] * emb128[bi]).sum(dim=-1)).mean() + 1.5 * (1.0 - (o["z_think_sem"] * emb128[bi]).sum(dim=-1)).mean()
            # 2. Pure-visual common-sense concepts
            l_con = (
                F.cross_entropy(o["scene"], y_scene[bi], label_smoothing=0.03)
                + F.cross_entropy(o["enemy"], y_enemy[bi], label_smoothing=0.03)
                + F.cross_entropy(o["ladder"], y_lad[bi], label_smoothing=0.03)
                + 1.4 * F.cross_entropy(o["cliff"], y_cliff[bi], label_smoothing=0.03)
                + 0.7 * F.cross_entropy(o["hp"], y_hp[bi], label_smoothing=0.03)
                + 0.8 * F.cross_entropy(o["lives"], y_lives[bi], label_smoothing=0.03)
            )
            # 3. Pure-visual causal events & loss judge
            l_ev = F.binary_cross_entropy_with_logits(o["events"], y_ev[bi], pos_weight=ev_pw)
            l_vl = 2.5 * F.smooth_l1_loss(o["vloss"], y_vloss[bi])
            # 4. Action common-sense recommendation (Act-HCOM!)
            l_act = F.cross_entropy(o["rec_mv"], y_rmv[bi], label_smoothing=0.03) + F.cross_entropy(o["rec_act"], y_ract[bi], label_smoothing=0.03)

            loss = 2.0 * l_sem + l_con + 1.2 * l_ev + l_vl + l_act
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                model.thk_mix_raw.clamp_(0.05, 4.0)
            lsum += float(loss.item()); nb += 1
        sched.step()

        if ep in (1, 10, 20, 30, 40, args.epochs):
            vm = eval_split(va_idx)
            if vm["score"] > best_val:
                best_val = vm["score"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[EP {ep:2d}/{args.epochs}] ({time.time()-t_tr:4.1f}s) loss={lsum/nb:.3f} | VAL cos={vm['cos']:.3f} sc={vm['sc']*100:.1f}% en={vm['en']*100:.1f}% lad={vm['ld']*100:.1f}% cliff={vm['cf']*100:.1f}% hp±1={vm['hp']*100:.1f}% lv={vm['lv']*100:.1f}% | vloss_MAE={vm['vl_mae']:.3f} | mv={vm['rm']*100:.1f}% act={vm['ra']*100:.1f}% | g_mix={o['g_mix'].item():.3f}",
                flush=True,
            )
        else:
            vm = eval_split(va_idx)
            if vm["score"] > best_val:
                best_val = vm["score"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Evaluate LAST epoch AND BEST-VAL strictly ONCE on held-out UNSEEN BLIND TEST SET!
    last_te = eval_split(te_idx)
    model.load_state_dict(best_state)
    best_te = eval_split(te_idx)

    print("\n================ STRICT HELD-OUT UNSEEN BLIND TEST (ZERO LEAKAGE!) ================", flush=True)
    for tag, tm in [("BEST_VAL_CKPT", best_te), ("LAST_EPOCH_CTRL", last_te)]:
        print(
            f"[{tag}] cos={tm['cos']:.3f} | scene={tm['sc']*100:.1f}% enemy={tm['en']*100:.1f}% ladder={tm['ld']*100:.1f}% cliff={tm['cf']*100:.1f}% hp±1={tm['hp']*100:.1f}% lives={tm['lv']*100:.1f}% | vloss_MAE={tm['vl_mae']:.3f} | rec_mv={tm['rm']*100:.1f}% rec_act={tm['ra']*100:.1f}% | ev_F1(hit/hurt/die/wall/climb)={[round(x,2) for x in tm['ev_f1']]}",
            flush=True,
        )

    # Save checkpoint + train caption memory bank (only train captions in retrieval bank -> ZERO blind leakage!)
    out_p = Path(args.out_pt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tr_caps = [captions[i] for i in tr_idx.tolist()]
    tr_emb128 = emb128[tr_idx].detach().cpu()
    torch.save({
        "state_dict": best_state,
        "n_params": n_params,
        "train_captions": tr_caps,
        "train_emb128": tr_emb128,
        "blind_metrics": {k: v for k, v in best_te.items() if k != "out"},
    }, out_p)

    # Live Self-Explanation Demo on 6 UNSEEN BLIND screenshots (retrieving natural language purely from train bank via 128D sphere!)
    print("\n================ UNSEEN BLIND SCREENSHOT SELF-EXPLANATION (PURE PIXELS, ZERO WRAM!) ================", flush=True)
    bo = best_te["out"]
    sims = bo["z_think_sem"] @ tr_emb128.to(device).t()  # [N_blind, N_train]
    top_idx = sims.argmax(dim=-1).cpu().tolist()
    top_sim = sims.max(dim=-1).values.cpu().tolist()
    te_list = te_idx.tolist()
    # Pick 6 diverse unseen blind samples (e.g., cliff danger, wall stuck, ladder, boss, combat)
    picked = []
    for cond_name, fn in [
        ("掉崖死亡/高危悬崖", lambda r: r["qwen4"]["ev_die"] == 1 or r["qwen4"]["cliff_danger"] >= 2),
        ("挨打扣血", lambda r: r["qwen4"]["ev_hurt"] == 1 or r["qwen4"]["hud_hp"] <= 5),
        ("撞墙卡死", lambda r: r["qwen4"]["ev_wall_stuck"] == 1),
        ("梯子攀爬", lambda r: r["qwen4"]["ev_climb"] == 1 or r["qwen4"]["ladder_dir"] == 3),
        ("天台Boss", lambda r: r["src"] == "live_boss"),
        ("二楼悬崖平台", lambda r: r["src"] == "live_2f_cliff"),
    ]:
        for pos, gi in enumerate(te_list):
            if pos not in [p[1] for p in picked] and fn(recs[gi]):
                picked.append((cond_name, pos, gi))
                break
    for cond_name, pos, gi in picked:
        r = recs[gi]; q = r["qwen4"]
        pred_sc = SCENE_NAMES[int(bo["scene"][pos].argmax().item())]
        pred_en = ENEMY_NAMES[int(bo["enemy"][pos].argmax().item())]
        pred_ld = LADDER_NAMES[int(bo["ladder"][pos].argmax().item())]
        pred_cf = CLIFF_NAMES[int(bo["cliff"][pos].argmax().item())]
        pred_hp = int(bo["hp"][pos].argmax().item())
        pred_lv = int(bo["lives"][pos].argmax().item())
        pred_vl = float(bo["vloss"][pos].item())
        pred_mv = MV_REC_NAMES[int(bo["rec_mv"][pos].argmax().item())]
        pred_ac = ACT_REC_NAMES[int(bo["rec_act"][pos].argmax().item())]
        print(f"\n[盲测-{cond_name}] id={r['id']} ({r['src']}) 刚执行:{r['mv_name']}+{r['sk_name']}")
        print(f"  寄居蟹自理解: 场景={pred_sc} | 敌={pred_en} | 梯={pred_ld} | 崖={pred_cf} | 血={pred_hp}/8 命=X{pred_lv} | 纯视觉Loss={pred_vl:+.2f} | 建议={pred_mv}+{pred_ac}")
        print(f"  寄居蟹自然语言(128D球面检索 cos={top_sim[pos]:.2f}): {tr_caps[top_idx[pos]]}")
        print(f"  Qwen4真值对照: 场景={SCENE_NAMES[q['scene_type']]} | 敌={ENEMY_NAMES[q['enemy_dir']]} | 梯={LADDER_NAMES[q['ladder_dir']]} | 崖={CLIFF_NAMES[q['cliff_danger']]} | 血={q['hud_hp']}/8 命=X{q['hud_lives']} | Loss={q['visual_loss']:+.2f} | {q['scene_zh']} {q['consequence_zh']}")


if __name__ == "__main__":
    main()
