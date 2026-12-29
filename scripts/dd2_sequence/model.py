# Local V5 definitions extracted from scripts/train_dd2_visual_{commonsense,v5}_a100.py.
# forward starts at b5, because b1..b4 features are cached without gradients.
import math, torch
from torch import nn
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
        f = self.b5(x8)  # [B, 128, 4, 4]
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


class HermitCrabVisualBrainV5(nn.Module):
    """V5 (`HVIS0003`): HCW-Game + Dual Isomorphic HCOM1 v3 + Recurrent 64D q_chain + 8x8 Spot-the-Difference Head."""
    def __init__(self):
        super().__init__()
        self.vision = HCWGameVision()
        self.act_in_proj = nn.Linear(9 + 7, D)
        self.sem_in_proj = nn.Linear(SEM_DIM, D)
        self.w_goal = nn.Linear(D, D, bias=False)

        self.think_layer = HcomV3Layer(NS_SLOTS)
        self.act_layer = HcomV3Layer(NS_SLOTS)
        self.thk_mix_raw = nn.Parameter(torch.tensor([0.65], dtype=torch.float32))

        self.head_scene = nn.Linear(D, 7)
        self.head_enemy = nn.Linear(D, 5)
        self.head_ladder = nn.Linear(D, 4)
        self.head_cliff = nn.Linear(D, 4)
        self.head_hp = nn.Linear(D, 9)
        self.head_lives = nn.Linear(D, 5)
        self.head_events = nn.Linear(D, 5)
        self.head_vloss = nn.Linear(D, 1)
        self.head_sem_think = nn.Linear(D, SEM_DIM)
        self.head_diff8x8 = nn.Linear(D, 64)  # 8x8 Spot-the-Difference spatial change readout!

        self.head_rec_mv = nn.Linear(D, 5)
        self.head_rec_act = nn.Linear(D, 3)
        self.head_mv9 = nn.Linear(D, 9)
        self.head_sk7 = nn.Linear(D, 7)

    def forward(self, x8: torch.Tensor, prev_act16: torch.Tensor, q_chain: torch.Tensor = None):
        sv, z_vis_sem = self.vision(x8)
        sa = soft_cap64(self.act_in_proj(prev_act16), 2.0)
        ss = soft_cap64(self.sem_in_proj(z_vis_sem), 2.0)
        s_vecs = torch.cat([sv, sa.unsqueeze(1), ss.unsqueeze(1)], dim=1)

        g_in = 0.55 * sv.mean(dim=1) + 0.20 * sa + 0.25 * ss
        g_proj = self.w_goal(g_in)
        if q_chain is not None:
            x0 = soft_cap64(g_proj + 0.35 * q_chain, 2.0)
        else:
            x0 = soft_cap64(g_proj, 2.0)

        x_think = self.think_layer(x0, s_vecs)
        z_think_sem = smooth_unit(z_vis_sem + 0.5 * self.head_sem_think(x_think))

        sm = F.relu(self.thk_mix_raw)
        g_mix = sm / (1.0 + sm)
        x0_act = (1.0 - g_mix) * x0 + g_mix * x_think
        x_act = self.act_layer(x0_act, s_vecs)

        vl_raw = self.head_vloss(x_think).squeeze(-1)
        vloss = vl_raw / (1.0 + vl_raw.abs())

        return dict(
            sv=sv,
            act_goal=x0_act,
            slots=s_vecs,
            x_think=x_think,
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
            diff8x8=self.head_diff8x8(x_think),
            rec_mv=self.head_rec_mv(x_act),
            rec_act=self.head_rec_act(x_act),
            mv9=self.head_mv9(x_act),
            sk7=self.head_sk7(x_act),
            g_mix=g_mix,
        )
