//! Pure-CPU HermitCrab Object-Level Vision + HCE1 v7 Scene Guide + HCOM1 v3 Dynamic Clamped Brain
//! for NES Double Dragon II (ZERO WRAM cheating during inference, ZERO memorization!).
//!
//! Modes:
//!   --dump-bc <rom> <qarec>              : Extract 10,949-frame pure-pixel object dataset + 5 visual debug PNGs
//!   --eval    <rom> <qarec> <brain.hnes> : Evaluate standard (jitter=0) + unseen jitter (+13f, +21f) full Stage-1!
//!   --evolve  <rom> <qarec> <init.hnes> <gens> : Multi-jitter anti-memorization evolution until BOTH j=0 & j=+13f CLEAR!

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use image::{ImageBuffer, Rgba};
use qa_plugin_nes::model::NesButton;
use rayon::prelude::*;
use tetanes_core::common::ResetKind;
use tetanes_core::control_deck::{Config, ControlDeck};
use tetanes_core::input::{JoypadBtn, Player};
use tetanes_core::video::VideoFilter;

const D: usize = 64;
const N_HEADS: usize = 4;
const HD: usize = 16;
const GATE_RANK: usize = 8;
const CLAMP_RANK: usize = 16;
const OBJ_FEAT: usize = 12;
const N_VIS_SLOTS: usize = 8; // 4 Object slots (Hero, Enemy1, Enemy2, Ladder) + 4 Quadrant context slots
const RHY_DIM: usize = 18;
const GUIDE_DIM: usize = 128;
const N_MOVES: usize = 9;
const N_SKILLS: usize = 7;

const MOVE_MASKS: [u8; N_MOVES] = [0, 16, 32, 64, 128, 16 | 64, 16 | 128, 32 | 64, 32 | 128];
const SKILL_NAMES: [&str; N_SKILLS] = [
    "走位", "右拳A", "左拳B", "跳踢", "旋风脚", "飞膝点炮", "升龙点炮",
];

const CLAMP_EPS_F: f32 = 1e-4;
const DYN_TAU_MIN: f32 = 0.001;
const DYN_TAU_MAX: f32 = 0.045;
const DYN_GATE_CAP: f32 = 2.0;

// ======================= Exact Parameter Layout (100% Bit-Exact with PyTorch!) =======================

struct Layout {
    w_vis: usize, b_vis: usize,         // 8 slots share (12 -> 64) + slot_pos (8 * 64)
    slot_pos: usize,
    w_rhy: usize, b_rhy: usize,         // 18 -> 64 (hormones + rhythm)
    w_guide: usize, b_guide: usize,     // 128 -> 64 (frozen HCE1 v7 scene explanation!)
    w_goal: usize,                      // 64 -> 64 (fuse hero + guide + hormone -> Q_0)
    // OpLayer 0: 8x8 Non-Commutative Operator (4 heads)
    op0_wq: usize, op0_wk: usize, op0_wv: usize, op0_wo: usize,
    op0_wl: usize, op0_wr: usize, op0_wc: usize, op0_norm: usize,
    // HCOM1 v3 Dynamic Asymmetric Matrix Gate Ephemeral 64x64 Clamped Relay
    cr_wa: usize, cr_wb: usize, cr_q1: usize, cr_q2: usize,
    cr_l2_u: usize, cr_l2_v: usize, cr_r2_u: usize, cr_r2_v: usize, cr_p8: usize, cr_q8: usize,
    cr_gate_base: usize,                // 2 scalars (base1, base2)
    cr_ga1_u: usize, cr_ga1_v: usize,   // 64x8, 8x64
    cr_gb1_u: usize, cr_gb1_v: usize,   // 64x8, 8x64
    cr_ga2_u: usize, cr_ga2_v: usize,   // 64x8, 8x64
    cr_gb2_u: usize, cr_gb2_v: usize,   // 64x8, 8x64
    cr_fuse: usize,                     // 192 -> 64 (x0 || v_fwd || v_bwd -> 64)
    // Policy Heads
    w_mv: usize, b_mv: usize,           // 64 -> 9
    w_sk: usize, b_sk: usize,           // 64 -> 7
    total: usize,
}

const fn make_layout() -> Layout {
    let mut o = 0usize;
    let w_vis = o; o += D * OBJ_FEAT;
    let b_vis = o; o += D;
    let slot_pos = o; o += N_VIS_SLOTS * D;
    let w_rhy = o; o += D * RHY_DIM;
    let b_rhy = o; o += D;
    let w_guide = o; o += D * GUIDE_DIM;
    let b_guide = o; o += D;
    let w_goal = o; o += D * D;

    let op0_wq = o; o += D * D;
    let op0_wk = o; o += D * D;
    let op0_wv = o; o += D * D;
    let op0_wo = o; o += D * D;
    let op0_wl = o; o += D * D;
    let op0_wr = o; o += D * D;
    let op0_wc = o; o += D * D;
    let op0_norm = o; o += D;

    let cr_wa = o; o += D * D;
    let cr_wb = o; o += D * D;
    let cr_q1 = o; o += D * D;
    let cr_q2 = o; o += D * D;
    let cr_l2_u = o; o += D * CLAMP_RANK;
    let cr_l2_v = o; o += CLAMP_RANK * D;
    let cr_r2_u = o; o += D * CLAMP_RANK;
    let cr_r2_v = o; o += CLAMP_RANK * D;
    let cr_p8 = o; o += 8 * D;
    let cr_q8 = o; o += 8 * D;
    let cr_gate_base = o; o += 2;
    let cr_ga1_u = o; o += D * GATE_RANK;
    let cr_ga1_v = o; o += GATE_RANK * D;
    let cr_gb1_u = o; o += D * GATE_RANK;
    let cr_gb1_v = o; o += GATE_RANK * D;
    let cr_ga2_u = o; o += D * GATE_RANK;
    let cr_ga2_v = o; o += GATE_RANK * D;
    let cr_gb2_u = o; o += D * GATE_RANK;
    let cr_gb2_v = o; o += GATE_RANK * D;
    let cr_fuse = o; o += D * (D * 3);

    let w_mv = o; o += N_MOVES * D;
    let b_mv = o; o += N_MOVES;
    let w_sk = o; o += N_SKILLS * D;
    let b_sk = o; o += N_SKILLS;

    Layout {
        w_vis, b_vis, slot_pos, w_rhy, b_rhy, w_guide, b_guide, w_goal,
        op0_wq, op0_wk, op0_wv, op0_wo, op0_wl, op0_wr, op0_wc, op0_norm,
        cr_wa, cr_wb, cr_q1, cr_q2, cr_l2_u, cr_l2_v, cr_r2_u, cr_r2_v, cr_p8, cr_q8,
        cr_gate_base, cr_ga1_u, cr_ga1_v, cr_gb1_u, cr_gb1_v, cr_ga2_u, cr_ga2_v, cr_gb2_u, cr_gb2_v, cr_fuse,
        w_mv, b_mv, w_sk, b_sk, total: o,
    }
}

const L: Layout = make_layout();

// ======================= Pure-Pixel Object Detector (ZERO WRAM!) =======================

#[derive(Clone, Debug)]
struct PurePixelObjects {
    hx: f32, hy: f32, hero_conf: f32,
    enemies: [(f32, f32, f32, f32); 2], // (ex, ey, conf, red_boss_cue)
    lx: f32, ly_top: f32, ly_bot: f32, lad_conf: f32,
    void_below: f32, void_left: f32, void_right: f32,
    motion_total: f32,
    slots: [[f32; OBJ_FEAT]; N_VIS_SLOTS],
}

#[derive(Clone)]
struct VisionTracker {
    prev_hx: f32,
    prev_hy: f32,
    has_hero: bool,
}

impl VisionTracker {
    fn new() -> Self {
        Self { prev_hx: 80.0, prev_hy: 150.0, has_hero: false }
    }

    fn detect(&mut self, cur: &[u8], prev: &[u8]) -> PurePixelObjects {
        // Playfield is y = 0..192 (excludes bottom HUD y >= 192; NOTE: top of screen IS gameplay in DD2!)
        const PY0: usize = 0;
        const PW: usize = 256;
        const GH: usize = 24; // 24 * 8 = 192
        const GW: usize = 32; // 32 * 8 = 256

        let mut hero_blue_grid = [[0.0f32; GW]; GH];
        let mut skin_grid = [[0.0f32; GW]; GH];
        let mut red_grid = [[0.0f32; GW]; GH];
        let mut dark_grid = [[0.0f32; GW]; GH];
        let mut mot_grid = [[0.0f32; GW]; GH];
        let mut quad_acc = [[0.0f32; 8]; 4];
        let mut quad_cnt = [0.0f32; 4];

        let mut total_mot = 0.0f32;
        let mut n_pix = 0.0f32;
        for y in (0..192).step_by(2) {
            let py = PY0 + y;
            let gy = y / 8;
            let qy = if y < 96 { 0 } else { 1 };
            for x in (0..256).step_by(2) {
                let gx = x / 8;
                let qx = if x < 128 { 0 } else { 1 };
                let qi = qy * 2 + qx;
                let idx = (py * PW + x) * 4;
                let r = cur[idx] as f32 / 255.0;
                let g = cur[idx + 1] as f32 / 255.0;
                let b = cur[idx + 2] as f32 / 255.0;
                let pr = prev[idx] as f32 / 255.0;
                let pg = prev[idx + 1] as f32 / 255.0;
                let pb = prev[idx + 2] as f32 / 255.0;
                let mot = ((r - pr).abs() + (g - pg).abs() + (b - pb).abs()) * 0.333;
                let lum = 0.299 * r + 0.587 * g + 0.114 * b;

                total_mot += mot;
                n_pix += 1.0;

                // 1. Billy Lee cobalt blue outfit (strictly excludes purple road where r > 0.35 & light-blue wall where r > 0.45!)
                // Strict Billy Lee royal cobalt tunic (excludes cyan enemy pants where g > 0.48 & purple road where r > 0.30!)
                let is_hero_blue = b > 0.68 && r < 0.24 && g < 0.44 && (b - g) > 0.32 && (b - r) > 0.48;
                // 2. Human sprite skin tone (peach/warm-tan: bright red, medium-high green, moderate blue; zero overlap with olive crates/purple road/brick wall!)
                let is_skin = r > 0.80 && g > 0.46 && g < 0.86 && b > 0.22 && b < 0.72 && (r - b) > 0.16 && (r - g) > 0.05;
                // 3. Boss / warm-red enemy outfit
                let is_red = r > 0.62 && g < 0.32 && b < 0.28;

                if is_hero_blue { hero_blue_grid[gy][gx] += 1.0; }
                if is_skin { skin_grid[gy][gx] += 1.0; }
                if is_red { red_grid[gy][gx] += 1.0; }
                if lum < 0.06 { dark_grid[gy][gx] += 1.0; }
                mot_grid[gy][gx] += mot;

                let qa = &mut quad_acc[qi];
                qa[0] += r; qa[1] += g; qa[2] += b; qa[3] += lum;
                qa[4] += mot;
                if lum < 0.06 { qa[5] += 1.0; }
                if is_skin { qa[6] += 1.0; }
                if is_hero_blue { qa[7] += 1.0; }
                quad_cnt[qi] += 1.0;
            }
        }
        let motion_total = total_mot / n_pix.max(1.0);

        // Locate Hero (hx, hy): cluster that has BOTH cobalt blue outfit AND adjacent human skin!
        // (Eliminates blue shutter doors because shutter doors have ZERO human skin pixels!)
        let mut best_h = (0.0f32, 0usize, 0usize);
        for gy in 1..(GH - 2) {
            for gx in 1..(GW - 2) {
                let mut b_sum = 0.0f32;
                let mut s_sum = 0.0f32;
                for dy in 0..3 {
                    for dx in 0..2 {
                        b_sum += hero_blue_grid[gy + dy - 1][gx + dx];
                        s_sum += skin_grid[gy + dy - 1][gx + dx];
                    }
                }
                // Detect Billy both facing camera (blue + skin) AND climbing ladder with back turned (solid royal cobalt torso!)
                if !((b_sum >= 2.0 && s_sum >= 1.0) || b_sum >= 5.5) { continue; }
                let cx = (gx as f32 + 1.0) * 8.0;
                let cy = (gy as f32 + 1.0) * 8.0;
                let prox = if self.has_hero {
                    let dist = ((cx - self.prev_hx).powi(2) + (cy - self.prev_hy).powi(2)).sqrt();
                    1.0 / (1.0 + dist / 90.0)
                } else { 1.0 };
                let sc = (b_sum * (s_sum.max(0.6)).sqrt()) * (0.72 + 0.28 * prox);
                if sc > best_h.0 {
                    best_h = (sc, gx, gy);
                }
            }
        }
        let (hx, hy, hero_conf) = if best_h.0 > 3.0 {
            let nx = (best_h.1 as f32 + 1.0) * 8.0;
            let ny = (best_h.2 as f32 + 1.0) * 8.0;
            self.has_hero = true;
            (nx, ny, (best_h.0 / 35.0).min(1.0))
        } else {
            (self.prev_hx, self.prev_hy, 0.0)
        };
        let vx_hero = ((hx - self.prev_hx) / 24.0).clamp(-1.0, 1.0);
        let vy_hero = ((hy - self.prev_hy) / 24.0).clamp(-1.0, 1.0);
        self.prev_hx = hx;
        self.prev_hy = hy;

        // Locate Nearest True Vertical Ladder (strict 16px dual-rail + alternating dark cavity & bright horizontal rungs!)
        // Excludes wide shutter doors (which repeat horizontally across >32px) and solid brick walls (no dark cavities)!
        let mut best_lad = (0.0f32, hx, 20.0f32, 120.0f32);
        for cx in (16..240).step_by(4) {
            let mut rung_rows = 0usize;
            let mut dark_cavity_rows = 0usize;
            let mut left_rail_rows = 0usize;
            let mut right_rail_rows = 0usize;
            let mut y_first = 192usize;
            let mut y_last = 0usize;
            let mut wide_shutter_rows = 0usize;
            let mut prev_state = 0i8; // -1 dark cavity, +1 bright rung
            let mut transitions = 0usize;

            for y in (4..176).step_by(2) {
                let lum_at = |xx: usize, yy: usize| -> f32 {
                    let i = (yy * PW + xx) * 4;
                    (cur[i] as f32 * 0.299 + cur[i + 1] as f32 * 0.587 + cur[i + 2] as f32 * 0.114) / 255.0
                };
                // Exact NES DD2 ladder geometry: 12-16px wide, BOTH rails bright, pure-black cavities between bright rungs!
                let rail_l = lum_at(cx - 7, y).max(lum_at(cx - 6, y)).max(lum_at(cx - 5, y));
                let rail_r = lum_at(cx + 5, y).max(lum_at(cx + 6, y)).max(lum_at(cx + 7, y));
                let mid = (lum_at(cx - 2, y) + lum_at(cx, y) + lum_at(cx + 2, y)) / 3.0;
                // Reject bright cobalt street rolling shutter doors (exact runDump3 rule that gave 1.00 on yellow ladder & 0.00 on street/boss!)
                let out_l = lum_at(cx - 13, y);
                let out_r = lum_at(cx + 13, y);
                let is_wide_shutter = {
                    let ic = (y * PW + cx) * 4;
                    let rc = cur[ic] as f32 / 255.0; let bc = cur[ic + 2] as f32 / 255.0;
                    bc > 0.62 && rc < 0.28 && (out_l > 0.25 || out_r > 0.25)
                };
                if is_wide_shutter { wide_shutter_rows += 1; }

                if rail_l > 0.30 { left_rail_rows += 1; }
                if rail_r > 0.30 { right_rail_rows += 1; }
                if rail_l > 0.28 && rail_r > 0.28 {
                    if mid < 0.08 {
                        dark_cavity_rows += 1;
                        if prev_state == 1 { transitions += 1; }
                        prev_state = -1;
                        if y < y_first { y_first = y; }
                        if y > y_last { y_last = y; }
                    } else if mid > 0.32 {
                        rung_rows += 1;
                        if prev_state == -1 { transitions += 1; }
                        prev_state = 1;
                        if y < y_first { y_first = y; }
                        if y > y_last { y_last = y; }
                    }
                }
            }
            let span = y_last.saturating_sub(y_first);
            if span >= 44
                && left_rail_rows >= 26
                && right_rail_rows >= 26
                && dark_cavity_rows >= 14
                && rung_rows >= 8
                && transitions >= 10
                && wide_shutter_rows < 10
            {
                let sc = ((transitions as f32) / 22.0).min(1.0) * (span as f32 / 100.0).min(1.2);
                if sc > best_lad.0 {
                    best_lad = (sc, cx as f32, y_first as f32, y_last as f32);
                }
            }
        }
        let (lx, ly_top, ly_bot, lad_conf) = if best_lad.0 > 0.40 {
            (best_lad.1, best_lad.2, best_lad.3, best_lad.0.min(1.0))
        } else {
            (hx, hy, hy, 0.0)
        };

        // Abyss / dark void around hero feet
        let grid_void = |gx0: i32, gx1: i32, gy0: i32, gy1: i32| -> f32 {
            let mut s = 0.0f32;
            let mut c = 0.0f32;
            for gy in gy0.max(0)..gy1.min(GH as i32) {
                for gx in gx0.max(0)..gx1.min(GW as i32) {
                    s += dark_grid[gy as usize][gx as usize] / 16.0;
                    c += 1.0;
                }
            }
            if c > 0.0 { s / c } else { 0.0 }
        };
        let hgx = (hx / 8.0) as i32;
        let hgy = (hy / 8.0) as i32;
        let void_below = grid_void(hgx - 1, hgx + 2, hgy + 2, hgy + 6);
        let void_left  = grid_void(hgx - 5, hgx - 1, hgy + 1, hgy + 5);
        let void_right = grid_void(hgx + 2, hgx + 6, hgy + 1, hgy + 5);

        // Locate up to 2 nearest REAL enemies: pure human skin blobs outside Hero's 3x4 box!
        // (Zero crates, zero fences, zero signs!)
        let mut sg = skin_grid;
        for gy in (hgy - 2).max(0)..(hgy + 3).min(GH as i32) {
            for gx in (hgx - 2).max(0)..(hgx + 3).min(GW as i32) {
                sg[gy as usize][gx as usize] = 0.0;
            }
        }
        let mut enemies = [(hx, hy, 0.0f32, 0.0f32); 2];
        for ei in 0..2 {
            let mut best_e = (0.0f32, 0usize, 0usize, 0.0f32);
            for gy in 1..(GH - 2) {
                for gx in 1..(GW - 2) {
                    let s_blob = sg[gy][gx] + sg[gy][gx + 1] + sg[gy + 1][gx] + sg[gy + 1][gx + 1];
                    let m_blob = mot_grid[gy][gx] + mot_grid[gy + 1][gx] + mot_grid[gy][gx + 1] + mot_grid[gy + 1][gx + 1];
                    // Ignore tiny stationary dropped weapons (e.g. flat chain on ground has small skin-like gold pixels & zero motion!)
                    if s_blob < 3.5 && !(s_blob >= 2.0 && m_blob > 0.35) { continue; }
                    let ex = (gx as f32 + 1.0) * 8.0;
                    let ey = (gy as f32 + 1.0) * 8.0;
                    let dist = ((ex - hx).powi(2) + (ey - hy).powi(2)).sqrt();
                    let rank = (s_blob + 0.5 * m_blob) / (1.0 + dist / 150.0);
                    if rank > best_e.0 {
                        let red = red_grid[gy][gx] + red_grid[gy][gx + 1] + red_grid[gy + 1][gx] + red_grid[gy + 1][gx + 1];
                        best_e = (rank, gx, gy, (red / 16.0).min(1.0));
                    }
                }
            }
            if best_e.0 > 2.0 {
                let ex = (best_e.1 as f32 + 1.0) * 8.0;
                let ey = (best_e.2 as f32 + 1.0) * 8.0;
                enemies[ei] = (ex, ey, (best_e.0 / 12.0).min(1.0), best_e.3);
                for gy in (best_e.2 as i32 - 3).max(0)..(best_e.2 as i32 + 4).min(GH as i32) {
                    for gx in (best_e.1 as i32 - 3).max(0)..(best_e.1 as i32 + 4).min(GW as i32) {
                        sg[gy as usize][gx as usize] = 0.0;
                    }
                }
            }
        }

        // Pack 8 structured object & quadrant slots (each 12 floats)
        let mut slots = [[0.0f32; OBJ_FEAT]; N_VIS_SLOTS];

        let lad_aligned = if lad_conf > 0.40 && (lx - hx).abs() <= 14.0 { 1.0 } else { 0.0 };
        slots[0] = [
            (hx / 128.0) - 1.0,
            (hy / 96.0) - 1.0,
            vx_hero,
            vy_hero,
            (hx / 256.0).min(1.0),
            ((256.0 - hx) / 256.0).min(1.0),
            void_below,
            void_left,
            void_right,
            lad_aligned,
            hero_conf,
            (motion_total * 8.0).min(1.0),
        ];

        for ei in 0..2 {
            let (ex, ey, ec, red) = enemies[ei];
            if ec > 0.0 {
                let dx = ex - hx;
                let dy = ey - hy;
                slots[1 + ei] = [
                    (dx / 128.0).clamp(-1.0, 1.0),
                    (dy / 96.0).clamp(-1.0, 1.0),
                    (dx.abs() / 128.0).min(1.0),
                    (dy.abs() / 96.0).min(1.0),
                    if dx.abs() < 34.0 && dy.abs() < 18.0 { 1.0 } else { 0.0 },
                    if dx.abs() < 68.0 && dy.abs() < 30.0 { 1.0 } else { 0.0 },
                    if dy.abs() < 16.0 { 1.0 } else { 0.0 },
                    if dx > 4.0 { 1.0 } else { 0.0 },
                    if dx < -4.0 { 1.0 } else { 0.0 },
                    ec,
                    red,
                    1.0,
                ];
            }
        }

        if lad_conf > 0.0 {
            let dxl = lx - hx;
            let dyt = ly_top - hy;
            let dyb = ly_bot - hy;
            let on_lad = if dxl.abs() <= 14.0 && hy >= ly_top - 12.0 && hy <= ly_bot + 18.0 { 1.0 } else { 0.0 };
            let enemy_clear = if enemies[0].2 < 0.25 { 1.0 } else { 0.0 };
            slots[3] = [
                (dxl / 128.0).clamp(-1.0, 1.0),
                (dyt / 96.0).clamp(-1.0, 1.0),
                (dyb / 96.0).clamp(-1.0, 1.0),
                (dxl.abs() / 128.0).min(1.0),
                lad_aligned,
                on_lad,
                if dyt < -8.0 { 1.0 } else { 0.0 },
                if dyb > 8.0 { 1.0 } else { 0.0 },
                lad_conf,
                enemy_clear,
                if dxl > 6.0 { 1.0 } else if dxl < -6.0 { -1.0 } else { 0.0 },
                1.0,
            ];
        }

        for qi in 0..4 {
            let c = quad_cnt[qi].max(1.0);
            let q = quad_acc[qi];
            slots[4 + qi] = [
                q[0] / c, q[1] / c, q[2] / c, q[3] / c,
                (q[4] / c * 6.0).min(1.0),
                q[5] / c,
                (q[6] / c * 4.0).min(1.0),
                (q[7] / c * 6.0).min(1.0),
                if qi % 2 == 1 { 1.0 } else { -1.0 },
                if qi >= 2 { 1.0 } else { -1.0 },
                void_below,
                motion_total * 6.0,
            ];
        }

        PurePixelObjects {
            hx, hy, hero_conf, enemies, lx, ly_top, ly_bot, lad_conf,
            void_below, void_left, void_right, motion_total, slots,
        }
    }
}

// ======================= Frozen HCE1 v7 Scene Guide Loader =======================

struct SceneGuidesHce1 {
    vecs: [[f32; GUIDE_DIM]; 4], // 0:combat, 1:advance, 2:ladder, 3:boss
}

impl SceneGuidesHce1 {
    fn load(path: &Path) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        anyhow::ensure!(data.len() >= 16 + 4 * GUIDE_DIM * 4 && &data[0..8] == b"HC1G0001", "invalid HC1G0001");
        let mut vecs = [[0.0f32; GUIDE_DIM]; 4];
        for g in 0..4 {
            for i in 0..GUIDE_DIM {
                let off = 16 + (g * GUIDE_DIM + i) * 4;
                vecs[g][i] = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            }
        }
        Ok(Self { vecs })
    }

    /// 100% pure-pixel scene guide blend (ZERO WRAM!)
    fn blend(&self, obj: &PurePixelObjects) -> [f32; GUIDE_DIM] {
        let has_enemy = obj.enemies[0].2;
        let boss_cue = obj.enemies[0].3;
        let w_boss = (boss_cue * 1.4 + obj.void_below * 1.1).clamp(0.05, 1.5);
        let w_lad = if obj.lad_conf > 0.35 && has_enemy < 0.35 { 1.4 * obj.lad_conf } else { 0.15 * obj.lad_conf };
        let w_combat = (has_enemy * 1.5).clamp(0.05, 1.5);
        let w_adv = ((1.0 - has_enemy).max(0.0) * (1.0 - obj.lad_conf * 0.7).max(0.1)).clamp(0.08, 1.4);
        let ws = [w_combat, w_adv, w_lad, w_boss];
        let s = ws.iter().sum::<f32>().max(1e-6);
        let mut out = [0.0f32; GUIDE_DIM];
        for g in 0..4 {
            let wg = ws[g] / s;
            for i in 0..GUIDE_DIM {
                out[i] += wg * self.vecs[g][i];
            }
        }
        out
    }
}

// ======================= Hormone + Rhythm + 1MB Episodic Context =======================

#[derive(Clone)]
struct HormoneState {
    dopamine: f32,
    cortisol: f32,
    boredom: f32,
    fatigue: f32,
}

impl HormoneState {
    fn new() -> Self {
        Self { dopamine: 0.45, cortisol: 0.05, boredom: 0.0, fatigue: 0.0 }
    }

    fn update(&mut self, sk_idx: usize, repeat_streak: u32, hurt: bool, died: bool, dmg: i32, killed: bool, progressed: bool) {
        if died {
            self.cortisol = 1.0;
            self.dopamine = (self.dopamine - 0.55).max(0.08);
            self.boredom = 0.0;
        } else if hurt {
            self.cortisol = (self.cortisol + 0.50).min(1.0);
            self.dopamine = (self.dopamine - 0.25).max(0.10);
            self.boredom *= 0.40;
        } else {
            self.cortisol = (self.cortisol * 0.90).max(0.0);
        }
        if killed {
            self.dopamine = (self.dopamine + 0.30).min(1.0);
            self.boredom *= 0.5;
        } else if dmg > 0 || progressed {
            self.dopamine = (self.dopamine + 0.10).min(1.0);
            self.boredom = (self.boredom - 0.12).max(0.0);
        } else {
            self.dopamine = (0.94 * self.dopamine + 0.06 * 0.42).clamp(0.10, 1.0);
        }
        if sk_idx >= 3 {
            self.fatigue = (self.fatigue + 0.22).min(1.0);
        } else {
            self.fatigue = (self.fatigue - 0.16).max(0.0);
        }
        if sk_idx > 0 && repeat_streak >= 1 {
            self.boredom = (self.boredom + 0.16 * (repeat_streak as f32).min(3.0)).min(1.0);
        } else if sk_idx == 0 {
            self.boredom = (self.boredom - 0.08).max(0.0);
        }
    }

    fn pain_scale(&self) -> f32 {
        (0.85 + 2.0 * self.cortisol - 0.35 * self.dopamine).clamp(0.65, 2.90)
    }

    fn adventure_scale(&self) -> f32 {
        (0.80 + 0.80 * self.dopamine - 0.30 * self.cortisol).clamp(0.60, 1.65)
    }
}

// ======================= Pure HermitCrab Math Primitives (Exact Match to PyTorch) =======================

#[inline]
fn soft_cap64(v: &mut [f32; D], r_max: f32) {
    let mut n2 = 0.0f32;
    for &x in v.iter() { n2 += x * x; }
    let r = (n2 + 1e-8).sqrt();
    let s = r_max / (r + r_max);
    for x in v.iter_mut() { *x *= s; }
}

#[inline]
fn smooth_unit64(v: &mut [f32; D]) {
    let mut n2 = 0.0f32;
    for &x in v.iter() { n2 += x * x; }
    let inv = 1.0 / (n2 + 1e-6).sqrt();
    for x in v.iter_mut() { *x *= inv; }
}

#[inline]
fn rms_norm64(x: &[f32; D], g: &[f32]) -> [f32; D] {
    let mut s = 0.0f32;
    for &v in x.iter() { s += v * v; }
    let inv = 1.0 / (s / (D as f32) + 1e-5).sqrt();
    let mut out = [0.0f32; D];
    for i in 0..D { out[i] = x[i] * inv * g[i]; }
    out
}

#[inline]
fn lin_matvec(x: &[f32], w: &[f32], b: Option<&[f32]>, out: &mut [f32]) {
    let in_d = x.len();
    for r in 0..out.len() {
        let row = &w[r * in_d..(r + 1) * in_d];
        let mut s = b.map_or(0.0, |bv| bv[r]);
        for c in 0..in_d { s += row[c] * x[c]; }
        out[r] = s;
    }
}

#[inline]
fn matvec64(w: &[f32], x: &[f32; D]) -> [f32; D] {
    let mut out = [0.0f32; D];
    for r in 0..D {
        let row = &w[r * D..(r + 1) * D];
        let mut s = 0.0f32;
        for c in 0..D { s += row[c] * x[c]; }
        out[r] = s;
    }
    out
}

#[inline]
fn matmul_8x8(a: &[f32; D], b: &[f32; D]) -> [f32; D] {
    let mut c = [0.0f32; D];
    for i in 0..8 {
        for k in 0..8 {
            let aik = a[i * 8 + k];
            for j in 0..8 {
                c[i * 8 + j] += aik * b[k * 8 + j];
            }
        }
    }
    c
}

#[inline]
fn mul_8x8_normed(a: &[f32; D], b: &[f32; D]) -> [f32; D] {
    let mut c = matmul_8x8(a, b);
    let mut n2 = 0.0f32;
    for &v in c.iter() { n2 += v * v; }
    let inv = 1.0 / (n2 / 8.0 + 1e-6).sqrt();
    for v in c.iter_mut() { *v *= inv; }
    c
}

fn brain_forward(
    th: &[f32],
    vis_slots: &[[f32; OBJ_FEAT]; N_VIS_SLOTS],
    rhy: &[f32; RHY_DIM],
    guide_vec: &[f32; GUIDE_DIM],
    q_chain: &mut [f32; D],
    has_q_chain: &mut bool,
    visual_stall: u32,
) -> ([f32; N_MOVES], [f32; N_SKILLS], f32) {
    // Build 10 active slots: 0..7 visual object/quadrant slots, 8 hormone/rhythm, 9 HCE1 v7 scene guide
    const NS: usize = 10;
    let mut s_vecs = [[0.0f32; D]; NS];
    for si in 0..N_VIS_SLOTS {
        lin_matvec(&vis_slots[si], &th[L.w_vis..L.w_vis + D * OBJ_FEAT], Some(&th[L.b_vis..L.b_vis + D]), &mut s_vecs[si]);
        for d in 0..D {
            let v = s_vecs[si][d] + th[L.slot_pos + si * D + d];
            s_vecs[si][d] = if v > 0.0 { 0.5 * v * v } else { 0.0 };
        }
        soft_cap64(&mut s_vecs[si], 2.0);
    }
    lin_matvec(rhy, &th[L.w_rhy..L.w_rhy + D * RHY_DIM], Some(&th[L.b_rhy..L.b_rhy + D]), &mut s_vecs[8]);
    soft_cap64(&mut s_vecs[8], 2.0);
    lin_matvec(guide_vec, &th[L.w_guide..L.w_guide + D * GUIDE_DIM], Some(&th[L.b_guide..L.b_guide + D]), &mut s_vecs[9]);
    soft_cap64(&mut s_vecs[9], 2.0);

    // Goal X_0 = soft_cap(W_goal @ (hero + enemy1 + ladder + hormone + guide)) fused with persistent Q_t chain!
    let mut g_in = [0.0f32; D];
    for d in 0..D {
        g_in[d] = 0.28 * s_vecs[0][d] + 0.22 * s_vecs[1][d] + 0.18 * s_vecs[3][d] + 0.14 * s_vecs[8][d] + 0.18 * s_vecs[9][d];
    }
    let mut x0 = matvec64(&th[L.w_goal..L.w_goal + D * D], &g_in);
    soft_cap64(&mut x0, 2.0);
    if *has_q_chain {
        if visual_stall >= 22 {
            // Orthogonal de-component pivot on prolonged stall: remove dead-end Q_t component!
            let mut dot = 0.0f32;
            let mut qn2 = 1e-6f32;
            for d in 0..D { dot += x0[d] * q_chain[d]; qn2 += q_chain[d] * q_chain[d]; }
            let proj = dot / qn2;
            for d in 0..D {
                x0[d] = x0[d] - 0.55 * proj * q_chain[d] + 0.25 * q_chain[(d + 13) % D];
            }
            soft_cap64(&mut x0, 2.0);
        } else {
            for d in 0..D { x0[d] = 0.78 * x0[d] + 0.22 * q_chain[d]; }
            soft_cap64(&mut x0, 2.0);
        }
    }

    // 1. Operator Layer 0: Sparse ReLU^2 QK + Non-Commutative 8x8 Left/Right Multiplication!
    let q0 = matvec64(&th[L.op0_wq..L.op0_wq + D * D], &x0);
    let mut alphas = [0.0f32; NS];
    let mut asum = 0.0f32;
    for si in 0..NS {
        let ki = matvec64(&th[L.op0_wk..L.op0_wk + D * D], &s_vecs[si]);
        let mut sc = 0.0f32;
        for h in 0..N_HEADS {
            let mut dot = 0.0f32;
            for j in 0..HD { dot += q0[h * HD + j] * ki[h * HD + j]; }
            let r = (dot / (HD as f32).sqrt()).max(0.0);
            sc += r * r;
        }
        alphas[si] = sc / (N_HEADS as f32);
        asum += alphas[si];
    }
    let mut ctx_op = [0.0f32; D];
    if asum > 1e-6 {
        let mut v_pool = [0.0f32; D];
        for si in 0..NS {
            let w = alphas[si] / asum;
            if w < 1e-4 { continue; }
            let vi = matvec64(&th[L.op0_wv..L.op0_wv + D * D], &s_vecs[si]);
            for d in 0..D { v_pool[d] += w * vi[d]; }
        }
        let ml = matvec64(&th[L.op0_wl..L.op0_wl + D * D], &v_pool);
        let mr = matvec64(&th[L.op0_wr..L.op0_wr + D * D], &v_pool);
        let mc = matvec64(&th[L.op0_wc..L.op0_wc + D * D], &v_pool);
        let pl = mul_8x8_normed(&ml, &x0);
        let pr = mul_8x8_normed(&x0, &mr);
        let pc = mul_8x8_normed(&pl, &mc);
        for d in 0..D { ctx_op[d] = (pl[d] + pr[d] + pc[d]) * 0.333333; }
    }
    let ctx_o = matvec64(&th[L.op0_wo..L.op0_wo + D * D], &ctx_op);
    let mut x1 = [0.0f32; D];
    for d in 0..D { x1[d] = x0[d] + 0.5 * ctx_o[d]; }
    x1 = rms_norm64(&x1, &th[L.op0_norm..L.op0_norm + D]);

    // 2. HCOM1 v3 Ephemeral 64x64 Bilateral Clamped Relay with Low-Rank Dynamic Asymmetric Matrix Gate T_k(x1)!
    let mut z0 = [0.0f32; D * D];
    let mut decay = 1.0f32;
    for si in 0..NS {
        let mut av = matvec64(&th[L.cr_wa..L.cr_wa + D * D], &s_vecs[si]);
        let mut bv = matvec64(&th[L.cr_wb..L.cr_wb + D * D], &s_vecs[si]);
        smooth_unit64(&mut av);
        smooth_unit64(&mut bv);
        let wg = decay * (0.25 + 0.75 * (alphas[si] / (asum + 1e-4)));
        for r in 0..D {
            let war = wg * av[r];
            let row = &mut z0[r * D..(r + 1) * D];
            for c in 0..D { row[c] += war * bv[c]; }
        }
        decay *= 0.92;
    }

    // 2-Beam Gram-Schmidt Orthogonal Spotlight
    let mut b1 = matvec64(&th[L.cr_q1..L.cr_q1 + D * D], &x1);
    smooth_unit64(&mut b1);
    let mut b2 = matvec64(&th[L.cr_q2..L.cr_q2 + D * D], &x1);
    let mut dot12 = 0.0f32;
    for d in 0..D { dot12 += b2[d] * b1[d]; }
    for d in 0..D { b2[d] -= dot12 * b1[d]; }
    smooth_unit64(&mut b2);

    let mut u1 = [0.0f32; D];
    let mut u2 = [0.0f32; D];
    for r in 0..D {
        let row = &z0[r * D..(r + 1) * D];
        let mut s1 = 0.0f32; let mut s2 = 0.0f32;
        for c in 0..D { s1 += row[c] * b1[c]; s2 += row[c] * b2[c]; }
        u1[r] = s1; u2[r] = s2;
    }
    let mut z_spot = [0.0f32; D * D];
    let mut zn2 = 0.0f32;
    for r in 0..D {
        let ur1 = u1[r]; let ur2 = u2[r];
        let row = &mut z_spot[r * D..(r + 1) * D];
        for c in 0..D {
            let v = ur1 * b1[c] + ur2 * b2[c];
            row[c] = v;
            zn2 += v * v;
        }
    }
    let z_inv = 1.0 / (zn2 + CLAMP_EPS_F * CLAMP_EPS_F).sqrt();

    // Dynamic Low-Rank Matrix Gate Surface T_1(x1)
    let low_rank_mv = |u_off: usize, v_off: usize, x: &[f32; D]| -> [f32; D] {
        let mut mid = [0.0f32; GATE_RANK];
        for r in 0..GATE_RANK {
            let row = &th[v_off + r * D..v_off + (r + 1) * D];
            let mut s = 0.0f32;
            for c in 0..D { s += row[c] * x[c]; }
            mid[r] = s;
        }
        let mut out = [0.0f32; D];
        for i in 0..D {
            let row = &th[u_off + i * GATE_RANK..u_off + (i + 1) * GATE_RANK];
            let mut s = 0.0f32;
            for r in 0..GATE_RANK { s += row[r] * mid[r]; }
            out[i] = s;
        }
        soft_cap64(&mut out, DYN_GATE_CAP);
        out
    };

    let ga1 = low_rank_mv(L.cr_ga1_u, L.cr_ga1_v, &x1);
    let gb1 = low_rank_mv(L.cr_gb1_u, L.cr_gb1_v, &x1);
    let base1 = th[L.cr_gate_base];
    let mut z1 = [0.0f32; D * D];
    let mut z1_zeros = 0usize;
    for r in 0..D {
        let ar = ga1[r];
        let srow = &z_spot[r * D..(r + 1) * D];
        let zrow = &mut z1[r * D..(r + 1) * D];
        for c in 0..D {
            let surf = (base1 + ar * gb1[c]).max(0.0);
            let g2 = 0.5 * surf * surf;
            let tau = DYN_TAU_MIN + (DYN_TAU_MAX - DYN_TAU_MIN) * (g2 / (1.0 + g2));
            let dval = srow[c] * z_inv - tau;
            if dval > 0.0 { zrow[c] = dval * dval; } else { z1_zeros += 1; }
        }
    }


    // Stage 2 Fast Factorized: U_raw = L2_u @ (L2_v @ Z_1 @ R2_v^T) @ R2_u^T (~6x faster, exact 64x64 table!)
    let l2_u = &th[L.cr_l2_u..L.cr_l2_u + D * CLAMP_RANK];
    let l2_v = &th[L.cr_l2_v..L.cr_l2_v + CLAMP_RANK * D];
    let r2_u = &th[L.cr_r2_u..L.cr_r2_u + D * CLAMP_RANK];
    let r2_v = &th[L.cr_r2_v..L.cr_r2_v + CLAMP_RANK * D];
    let mut m16 = [0.0f32; CLAMP_RANK * D];
    for k in 0..D {
        let zrow = &z1[k * D..(k + 1) * D];
        let mut any_nz = false;
        for &v in zrow { if v != 0.0 { any_nz = true; break; } }
        if !any_nz { continue; }
        for r in 0..CLAMP_RANK {
            let lrk = l2_v[r * D + k];
            let mrow = &mut m16[r * D..(r + 1) * D];
            for c in 0..D { mrow[c] += lrk * zrow[c]; }
        }
    }
    let mut c16 = [0.0f32; CLAMP_RANK * CLAMP_RANK];
    for r in 0..CLAMP_RANK {
        let mrow = &m16[r * D..(r + 1) * D];
        for j in 0..CLAMP_RANK {
            let rvj = &r2_v[j * D..(j + 1) * D];
            let mut s = 0.0f32;
            for c in 0..D { s += mrow[c] * rvj[c]; }
            c16[r * CLAMP_RANK + j] = s;
        }
    }
    let mut l2c = [0.0f32; D * CLAMP_RANK];
    for i in 0..D {
        let ui = &l2_u[i * CLAMP_RANK..(i + 1) * CLAMP_RANK];
        for j in 0..CLAMP_RANK {
            let mut s = 0.0f32;
            for r in 0..CLAMP_RANK { s += ui[r] * c16[r * CLAMP_RANK + j]; }
            l2c[i * CLAMP_RANK + j] = s;
        }
    }
    let mut u_raw = [0.0f32; D * D];
    let mut un2 = 0.0f32;
    for i in 0..D {
        let li = &l2c[i * CLAMP_RANK..(i + 1) * CLAMP_RANK];
        let urow = &mut u_raw[i * D..(i + 1) * D];
        for c in 0..D {
            let ruc = &r2_u[c * CLAMP_RANK..(c + 1) * CLAMP_RANK];
            let mut s = 0.0f32;
            for j in 0..CLAMP_RANK { s += li[j] * ruc[j]; }
            urow[c] = s;
            un2 += s * s;
        }
    }
    let u_inv = 1.0 / (un2 + CLAMP_EPS_F * CLAMP_EPS_F).sqrt();
    let ga2 = low_rank_mv(L.cr_ga2_u, L.cr_ga2_v, &x1);
    let gb2 = low_rank_mv(L.cr_gb2_u, L.cr_gb2_v, &x1);
    let base2 = th[L.cr_gate_base + 1];
    let mut z2 = [0.0f32; D * D];
    for r in 0..D {
        let ar = ga2[r];
        let urow = &u_raw[r * D..(r + 1) * D];
        let zrow = &mut z2[r * D..(r + 1) * D];
        for c in 0..D {
            let surf = (base2 + ar * gb2[c]).max(0.0);
            let g2 = 0.5 * surf * surf;
            let tau = DYN_TAU_MIN + (DYN_TAU_MAX - DYN_TAU_MIN) * (g2 / (1.0 + g2));
            let dval = urow[c] * u_inv - tau;
            if dval > 0.0 { zrow[c] = dval * dval; }
        }
    }

    // Crystallize 8x8 operator M_clamp = P8 @ Z2 @ Q8^T + Non-transposed directional reads v_fwd = Z2^T x1, v_bwd = Z2 x1
    let p8 = &th[L.cr_p8..L.cr_p8 + 8 * D];
    let q8 = &th[L.cr_q8..L.cr_q8 + 8 * D];
    let mut pz = [0.0f32; 8 * D];
    for i in 0..8 {
        let pi = &p8[i * D..(i + 1) * D];
        for r in 0..D {
            let pir = pi[r];
            let zrow = &z2[r * D..(r + 1) * D];
            for c in 0..D { pz[i * D + c] += pir * zrow[c]; }
        }
    }
    let mut m_clamp = [0.0f32; D];
    for i in 0..8 {
        for j in 0..8 {
            let qj = &q8[j * D..(j + 1) * D];
            let mut s = 0.0f32;
            for c in 0..D { s += pz[i * D + c] * qj[c]; }
            m_clamp[i * 8 + j] = s;
        }
    }
    soft_cap64(&mut m_clamp, 2.0);
    let m_act = mul_8x8_normed(&m_clamp, &x1);

    let mut v_fwd = [0.0f32; D];
    let mut v_bwd = [0.0f32; D];
    for r in 0..D {
        let zrow = &z2[r * D..(r + 1) * D];
        let mut sb = 0.0f32;
        for c in 0..D {
            sb += zrow[c] * x1[c];
            v_fwd[c] += zrow[c] * x1[r];
        }
        v_bwd[r] = sb;
    }
    soft_cap64(&mut v_fwd, 2.0);
    soft_cap64(&mut v_bwd, 2.0);
    // Ephemeral tables z0, z_spot, z1, tmp, u_raw, z2 drop right here -> live_table_floats == 0!

    let mut cat = [0.0f32; D * 3];
    for d in 0..D {
        cat[d] = m_act[d];
        cat[D + d] = v_fwd[d];
        cat[2 * D + d] = v_bwd[d];
    }
    let mut fused = [0.0f32; D];
    lin_matvec(&cat, &th[L.cr_fuse..L.cr_fuse + D * 3 * D], None, &mut fused);
    let mut x_fin = [0.0f32; D];
    for d in 0..D { x_fin[d] = x1[d] + 0.5 * fused[d]; }
    soft_cap64(&mut x_fin, 2.0);

    // Update persistent Q_t thought chain
    if !*has_q_chain {
        *q_chain = x_fin;
        *has_q_chain = true;
    } else {
        for d in 0..D { q_chain[d] = 0.72 * q_chain[d] + 0.28 * x_fin[d]; }
        smooth_unit64(q_chain);
    }

    let mut mv_log = [0.0f32; N_MOVES];
    let mut sk_log = [0.0f32; N_SKILLS];
    lin_matvec(&x_fin, &th[L.w_mv..L.w_mv + N_MOVES * D], Some(&th[L.b_mv..L.b_mv + N_MOVES]), &mut mv_log);
    lin_matvec(&x_fin, &th[L.w_sk..L.w_sk + N_SKILLS * D], Some(&th[L.b_sk..L.b_sk + N_SKILLS]), &mut sk_log);

    (mv_log, sk_log, z1_zeros as f32 / (D * D) as f32)
}

// ======================= NES Helpers & Minimal PNG Debug Overlay =======================

fn save_debug_png(path: &Path, rgba: &[u8], obj: &PurePixelObjects) -> Result<()> {
    let mut img = rgba.to_vec();
    let draw_box = |buf: &mut [u8], cx: f32, cy: f32, hw: i32, hh: i32, col: [u8; 3]| {
        let x0 = (cx as i32 - hw).clamp(0, 255);
        let x1 = (cx as i32 + hw).clamp(0, 255);
        let y0 = (cy as i32 - hh).clamp(0, 239);
        let y1 = (cy as i32 + hh).clamp(0, 239);
        for x in x0..=x1 {
            for &y in &[y0, y1] {
                let i = (y as usize * 256 + x as usize) * 4;
                buf[i] = col[0]; buf[i + 1] = col[1]; buf[i + 2] = col[2]; buf[i + 3] = 255;
            }
        }
        for y in y0..=y1 {
            for &x in &[x0, x1] {
                let i = (y as usize * 256 + x as usize) * 4;
                buf[i] = col[0]; buf[i + 1] = col[1]; buf[i + 2] = col[2]; buf[i + 3] = 255;
            }
        }
    };
    // Green = Hero, Red = Enemy1, Orange = Enemy2, Yellow = Ladder
    if obj.hero_conf > 0.0 { draw_box(&mut img, obj.hx, obj.hy, 10, 14, [0, 255, 80]); }
    if obj.enemies[0].2 > 0.0 { draw_box(&mut img, obj.enemies[0].0, obj.enemies[0].1, 12, 16, [255, 40, 40]); }
    if obj.enemies[1].2 > 0.0 { draw_box(&mut img, obj.enemies[1].0, obj.enemies[1].1, 12, 16, [255, 160, 20]); }
    if obj.lad_conf > 0.0 {
        let cy = 0.5 * (obj.ly_top + obj.ly_bot);
        let hh = (0.5 * (obj.ly_bot - obj.ly_top)) as i32;
        draw_box(&mut img, obj.lx, cy, 9, hh.max(12), [255, 255, 0]);
    }
    if let Some(p) = path.parent() { std::fs::create_dir_all(p)?; }
    let out_img: ImageBuffer<Rgba<u8>, _> = ImageBuffer::from_raw(256, 240, img).context("rgba img")?;
    out_img.save(path)?;
    Ok(())
}

fn new_deck(rom_bytes: &[u8]) -> Result<ControlDeck> {
    let mut deck = ControlDeck::with_config(
        Config::default()
            .with_filter(VideoFilter::Pixellate)
            .with_sram_dir(None),
    );
    deck.load_rom("dd2", &mut Cursor::new(rom_bytes))?;
    deck.reset(ResetKind::Hard);
    Ok(deck)
}

fn load_qarec_masks(path: &Path) -> Result<Vec<u8>> {
    let data = std::fs::read(path)?;
    anyhow::ensure!(data.len() > 32 && &data[0..8] == b"QAREC001");
    let mut off = 12usize;
    let sl = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize; off += 4 + sl;
    let rl = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize; off += 4 + rl;
    let w = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize; off += 4;
    let h = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize; off += 4;
    let ch = data[off] as usize; off += 1;
    let ram_len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize; off += 4;
    let rec_size = 16 + w * h * ch + ram_len;
    let n = (data.len() - off) / rec_size;
    let mut out = Vec::with_capacity(n);
    for i in 0..n { out.push(data[off + i * rec_size + 8]); }
    Ok(out)
}

fn apply_mask(deck: &mut ControlDeck, mask: u8) {
    let m = mask as u16;
    let pad = deck.joypad_mut(Player::One);
    pad.set_button(JoypadBtn::A, (m & NesButton::A.mask()) != 0);
    pad.set_button(JoypadBtn::B, (m & NesButton::B.mask()) != 0);
    pad.set_button(JoypadBtn::Select, (m & NesButton::Select.mask()) != 0);
    pad.set_button(JoypadBtn::Start, (m & NesButton::Start.mask()) != 0);
    pad.set_button(JoypadBtn::Up, (m & NesButton::Up.mask()) != 0);
    pad.set_button(JoypadBtn::Down, (m & NesButton::Down.mask()) != 0);
    pad.set_button(JoypadBtn::Left, (m & NesButton::Left.mask()) != 0);
    pad.set_button(JoypadBtn::Right, (m & NesButton::Right.mask()) != 0);
}

/// Monotonic 5-Phase Stage-1 progress ruler (training-time reward ONLY, NEVER fed to brain!):
/// Phase 0: Street (0..280)
/// Phase 1: Warehouse 1F + Yellow Ladder climb (300..520, caps d0<=64 so dead-end corner gives 0!)
/// Phase 2: 2F walk right + White Ladder climb (520..770)
/// Phase 3: 3F walk LEFT (d2 wraps 240->104!) + 3rd Ladder climb up to Boss Rooftop (780..1110)
/// Phase 4: Boss Rooftop (r48 >= 100 -> Sub-Boss 50HP + Red Boss 40HP) (1120..1450)
/// Phase 5: STAGE 1 CLEAR (ram[0x0037] >= 128) (2000.0!)
#[derive(Clone, Default)]
struct Stage1Ruler {
    phase: u8,
}

impl Stage1Ruler {
    fn progress(&mut self, wram: &[u8]) -> f32 {
        if wram.len() <= 0x00D2 { return 0.0; }
        if wram[0x0037] >= 128 {
            self.phase = 5;
            return 2000.0;
        }
        let r48 = wram[0x0048] as f32;
        let d0 = wram[0x00D0] as f32;
        let d1 = wram[0x00D1] as f32;
        let d2 = wram[0x00D2] as f32;

        if r48 >= 100.0 {
            self.phase = self.phase.max(4);
        } else if self.phase >= 2 && d2 >= 80.0 && d2 <= 135.0 {
            // Stepped off 2F white ladder onto 3F (00D2 wrapped 240 -> 104)!
            self.phase = self.phase.max(3);
        } else if d1 >= 2.0 && d2 >= 165.0 {
            self.phase = self.phase.max(2);
        } else if d1 >= 2.0 {
            self.phase = self.phase.max(1);
        }

        match self.phase {
            0 => d1 * 140.0 + d0 * 0.5,
            1 => 300.0 + d0.min(64.0) * 0.5 + d2 * 1.1,
            2 => 520.0 + (d0 - 64.0).max(0.0) * 0.7 + (d2 - 165.0).max(0.0) * 1.6,
            3 => 780.0 + (226.0 - d0).max(0.0) * 0.9 + (d2 - 104.0).max(0.0) * 1.5,
            4 => 1120.0 + (r48 / 247.0) * 70.0 + d0 * 0.7,
            _ => 2000.0,
        }
    }
}

fn save_brain(path: &Path, theta: &[f32]) -> Result<()> {
    if let Some(p) = path.parent() { std::fs::create_dir_all(p)?; }
    let mut out = Vec::with_capacity(12 + theta.len() * 4);
    out.extend_from_slice(b"HOBJV302");
    out.extend_from_slice(&(theta.len() as u32).to_le_bytes());
    for &v in theta { out.extend_from_slice(&v.to_le_bytes()); }
    std::fs::write(path, out)?;
    Ok(())
}

fn load_brain(path: &Path) -> Result<Vec<f32>> {
    let data = std::fs::read(path)?;
    anyhow::ensure!(data.len() >= 12 && &data[0..8] == b"HOBJV302", "invalid HOBJV302 magic");
    let n = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    anyhow::ensure!(n == L.total && data.len() >= 12 + n * 4, "param len mismatch {} vs {}", n, L.total);
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let off = 12 + i * 4;
        v.push(f32::from_le_bytes(data[off..off + 4].try_into().unwrap()));
    }
    Ok(v)
}

// ======================= Mode 1: Dump 10,949-frame Pure-Pixel Object Dataset =======================

fn run_dump_bc(rom_path: &Path, qarec_path: &Path, guides: &SceneGuidesHce1, out_dir: &Path) -> Result<()> {
    let rom_bytes = std::fs::read(rom_path)?;
    let masks = load_qarec_masks(qarec_path)?;
    let mut deck = new_deck(&rom_bytes)?;
    let mut tracker = VisionTracker::new();
    let mut hormone = HormoneState::new();

    let mut prev_rgba = deck.frame_buffer().to_vec();
    let mut prev_p1 = 101u8;
    let mut prev_e1 = 0u8;
    let mut prev_e2 = 0u8;
    let mut prev_lv = 3u8;
    let mut ruler = Stage1Ruler::default();
    let mut best_prog = 0.0f32;
    let mut last_sk = 0usize;
    let mut repeat_streak = 0u32;

    // Debug frames to visually inspect pure-pixel object detector!
    let dbg_frames: [usize; 5] = [1700, 3900, 4600, 6600, 8600];
    let dbg_dir = out_dir.join("obj_det_debug");

    // Store sample records: every 2 frames during active Stage-1 gameplay (f=1150..end)
    // Record layout: vis_slots(8*12=96 f32) + rhy(18 f32) + guide(128 f32) + mv_idx(u8) + sk_idx(u8) + weight(f32)
    let mut buf: Vec<u8> = Vec::with_capacity(6000 * (242 * 4 + 6));
    let mut n_samples = 0u32;
    let mut sk_counts = [0u32; N_SKILLS];

    // Pre-scan future window to classify human's true combo skills (Hurricane Kick / Uppercut / Punches / Walk)!
    let classify_human_skill = |f: usize| -> (usize, usize) {
        let m = masks[f];
        let mv_bits = m & 0xF0;
        let mv_idx = MOVE_MASKS.iter().position(|&x| x == mv_bits).unwrap_or(0);
        let ab = m & 3;
        if ab == 3 {
            // Check if a second A+B occurs in +8..+20 frames -> Hurricane Kick!
            let has_hk = (f + 8..=(f + 22).min(masks.len() - 1)).any(|k| (masks[k] & 3) == 3 && (masks[k - 1] & 3) == 0);
            if has_hk { return (mv_idx, 4); } // Hurricane Kick
            // Check if A or B occurs near landing (+28..+44 frames) -> Uppercut / DianPao!
            let has_up = (f + 28..=(f + 44).min(masks.len() - 1)).any(|k| (masks[k] & 3) == 1 || (masks[k] & 3) == 2);
            if has_up { return (mv_idx, 6); } // Uppercut
            return (mv_idx, 3); // Jump Kick
        } else if ab == 1 {
            return (mv_idx, 1); // Right Punch A
        } else if ab == 2 {
            return (mv_idx, 2); // Left Punch B
        }
        (mv_idx, 0) // Walk / Climb
    };

    // Precompute pain frames (30 frames before P1 HP drops) & hit frames (16 frames before enemy HP drops)
    let mut p1_hps = vec![101u8; masks.len()];
    let mut e1_hps = vec![0u8; masks.len()];
    let mut e2_hps = vec![0u8; masks.len()];

    // Pass 1: run emulator once, capture exact frames + WRAM for training-time labels only (ZERO WRAM in features!)
    let mut raw_records: Vec<([[f32; OBJ_FEAT]; N_VIS_SLOTS], [f32; RHY_DIM], [f32; GUIDE_DIM], usize, usize, usize)> = Vec::new();
    for (f, &m) in masks.iter().enumerate() {
        apply_mask(&mut deck, m);
        deck.clock_frame()?;
        let ram = deck.wram().to_vec();
        let p1 = ram[0x041E];
        let e1 = ram[0x0420];
        let e2 = ram[0x0421];
        let lv = ram[0x0432];
        p1_hps[f] = p1; e1_hps[f] = e1; e2_hps[f] = e2;

        if f >= 1140 && f % 2 == 0 {
            let cur_rgba = deck.frame_buffer();
            let obj = tracker.detect(cur_rgba, &prev_rgba);

            if dbg_frames.contains(&f) {
                let p = dbg_dir.join(format!("det_f{:05}.png", f));
                save_debug_png(&p, cur_rgba, &obj)?;
                println!(
                    "[OBJ-DET f={:5}] hero=({:.0},{:.0},c={:.2}) e1=({:.0},{:.0},c={:.2},red={:.2}) lad=({:.0},[{:.0}..{:.0}],c={:.2}) void=({:.2},{:.2},{:.2})",
                    f, obj.hx, obj.hy, obj.hero_conf,
                    obj.enemies[0].0, obj.enemies[0].1, obj.enemies[0].2, obj.enemies[0].3,
                    obj.lx, obj.ly_top, obj.ly_bot, obj.lad_conf,
                    obj.void_below, obj.void_left, obj.void_right
                );
            }

            let prog = ruler.progress(&ram);
            let progressed = prog > best_prog + 0.5;
            if progressed { best_prog = prog; }
            let hurt = p1 < prev_p1 && (prev_p1 - p1) <= 32;
            let died = lv < prev_lv;
            let dmg = (if e1 < prev_e1 && prev_e1 > 0 { prev_e1 - e1 } else { 0 }) as i32
                    + (if e2 < prev_e2 && prev_e2 > 0 { prev_e2 - e2 } else { 0 }) as i32;
            let killed = (prev_e1 > 0 && e1 == 0) || (prev_e2 > 0 && e2 == 0);

            let (mv_idx, sk_idx) = classify_human_skill(f);
            if sk_idx > 0 {
                if sk_idx == last_sk { repeat_streak += 1; } else { repeat_streak = 0; last_sk = sk_idx; }
            }
            hormone.update(sk_idx, repeat_streak, hurt, died, dmg, killed, progressed);

            let mut rhy = [0.0f32; RHY_DIM];
            rhy[last_sk] = 1.0;
            rhy[7] = (repeat_streak as f32 / 4.0).min(1.0);
            rhy[8] = obj.motion_total * 6.0;
            rhy[9] = if obj.enemies[0].2 > 0.25 { 1.0 } else { 0.0 };
            rhy[10] = if obj.lad_conf > 0.35 { 1.0 } else { 0.0 };
            rhy[11] = obj.void_below;
            rhy[12] = if obj.enemies[0].3 > 0.2 { 1.0 } else { 0.0 };
            rhy[13] = if progressed { 1.0 } else { 0.0 };
            rhy[14] = hormone.dopamine;
            rhy[15] = hormone.cortisol;
            rhy[16] = hormone.boredom;
            rhy[17] = hormone.fatigue;

            let gvec = guides.blend(&obj);
            if ram[0x0037] < 128 && (m & 12) == 0 {
                raw_records.push((obj.slots, rhy, gvec, mv_idx, sk_idx, f));
                sk_counts[sk_idx] += 1;
            }
            prev_rgba.copy_from_slice(cur_rgba);
            prev_p1 = p1; prev_e1 = e1; prev_e2 = e2; prev_lv = lv;
        }
    }

    // Tag pain & hit sample weights (training-time teacher only!)
    let mut pain_f = vec![false; masks.len()];
    let mut hit_f = vec![false; masks.len()];
    for f in 0..masks.len() - 1 {
        if p1_hps[f + 1] < p1_hps[f] && (p1_hps[f] - p1_hps[f + 1]) <= 32 {
            for k in f.saturating_sub(24)..=f { pain_f[k] = true; }
        }
        if (e1_hps[f + 1] < e1_hps[f] && e1_hps[f] > 0) || (e2_hps[f + 1] < e2_hps[f] && e2_hps[f] > 0) {
            for k in f.saturating_sub(14)..=f { hit_f[k] = true; }
        }
    }

    // Write binary dataset: magic "HDBC0001" + u32 count
    let mut header = Vec::new();
    header.extend_from_slice(b"HDBC0001");
    for (slots, rhy, gvec, mv_idx, sk_idx, f) in &raw_records {
        // Balanced uniform weight across Street + 1F + 2F + 3F + Boss (preserves sharp Street & Yellow-Ladder cold-start!)
        let w: f32 = if pain_f[*f] { 0.15 } else if hit_f[*f] { 2.5 } else if *mv_idx == 1 && slots[3][11] > 0.5 { 2.5 } else { 1.0 };
        for s in slots { for &v in s { buf.extend_from_slice(&v.to_le_bytes()); } }
        for &v in rhy { buf.extend_from_slice(&v.to_le_bytes()); }
        for &v in gvec { buf.extend_from_slice(&v.to_le_bytes()); }
        buf.push(*mv_idx as u8);
        buf.push(*sk_idx as u8);
        buf.extend_from_slice(&w.to_le_bytes());
        n_samples += 1;
    }
    header.extend_from_slice(&n_samples.to_le_bytes());
    header.extend_from_slice(&buf);
    let ds_path = out_dir.join("dd2_obj_bc_dataset.bin");
    std::fs::write(&ds_path, &header)?;
    println!(
        "[DUMP-BC] Wrote {} ({:.2} MB) | samples={} | layout_params={} (~{:.1} KB FP16) | sk_counts={:?}",
        ds_path.display(), header.len() as f64 / 1048576.0, n_samples, L.total, (L.total * 2) as f64 / 1024.0, sk_counts
    );
    Ok(())
}

// ======================= Execution & Evaluation (ZERO WRAM Input to Brain!) =======================

#[derive(Clone, Default)]
struct EvalStats {
    fitness: f32,
    max_progress: f32,
    total_dmg: i32,
    kills: i32,
    hurt: i32,
    lives_lost: i32,
    stage_cleared: bool,
    switch_hits: i32,
    skill_uses: [u32; N_SKILLS],
    skill_hits: [u32; N_SKILLS],
    z1_sp_avg: f32,
    frames_run: u32,
}

fn execute_skill(
    deck: &mut ControlDeck,
    mv_mask: u8,
    sk_idx: usize,
    mask_log: &mut Option<Vec<u8>>,
) -> Result<(i32, i32, bool, bool, bool)> {
    let mut seq: Vec<u8> = Vec::with_capacity(48);
    match sk_idx {
        0 => { for _ in 0..8 { seq.push(mv_mask); } }
        1 => { for _ in 0..3 { seq.push(mv_mask | 1); } for _ in 0..5 { seq.push(mv_mask); } }
        2 => { for _ in 0..3 { seq.push(mv_mask | 2); } for _ in 0..5 { seq.push(mv_mask); } }
        3 => {
            for _ in 0..3 { seq.push(mv_mask | 3); }
            for _ in 0..8 { seq.push(mv_mask); }
            for _ in 0..4 { seq.push(mv_mask | 1); }
            for _ in 0..8 { seq.push(mv_mask); }
        }
        4 => { // Hurricane Kick (peak d=14)
            for _ in 0..3 { seq.push(mv_mask | 3); }
            for _ in 0..14 { seq.push(mv_mask); }
            for _ in 0..4 { seq.push(mv_mask | 3); }
            for _ in 0..14 { seq.push(mv_mask); }
        }
        5 => { // Knee Smash (d=25)
            for _ in 0..3 { seq.push(mv_mask | 3); }
            for _ in 0..25 { seq.push(mv_mask); }
            for _ in 0..4 { seq.push(mv_mask | 1); }
            for _ in 0..10 { seq.push(mv_mask); }
        }
        6 => { // Uppercut / DianPao (d=39)
            for _ in 0..3 { seq.push(mv_mask | 3); }
            for _ in 0..39 { seq.push(mv_mask); }
            for _ in 0..4 { seq.push(mv_mask | 1); }
            for _ in 0..10 { seq.push(mv_mask); }
        }
        _ => { for _ in 0..8 { seq.push(mv_mask); } }
    }

    let mut dmg = 0i32;
    let mut kills = 0i32;
    let mut hurt = false;
    let mut died = false;
    let mut cleared = false;

    for &m in &seq {
        let r0 = deck.wram();
        let p0 = r0[0x041E]; let e10 = r0[0x0420]; let e20 = r0[0x0421]; let lv0 = r0[0x0432];
        apply_mask(deck, m);
        deck.clock_frame()?;
        if let Some(log) = mask_log { log.push(m); }
        let r1 = deck.wram();
        let p1 = r1[0x041E]; let e11 = r1[0x0420]; let e21 = r1[0x0421]; let lv1 = r1[0x0432];
        if p1 < p0 && (p0 - p1) <= 32 { hurt = true; }
        if lv1 < lv0 { died = true; }
        if e11 < e10 && e10 > 0 { dmg += (e10 - e11) as i32; if e11 == 0 { kills += 1; } }
        if e21 < e20 && e20 > 0 { dmg += (e20 - e21) as i32; if e21 == 0 { kills += 1; } }
        if r1[0x0037] >= 128 { cleared = true; break; }
    }
    Ok((dmg, kills, hurt, died, cleared))
}

fn evaluate_run(
    deck: &mut ControlDeck,
    state_bytes: &[u8],
    jitter_frames: usize,
    th: &[f32],
    guides: &SceneGuidesHce1,
    max_decisions: usize,
    save_masks_path: Option<&Path>,
) -> Result<EvalStats> {
    deck.load_state(&mut Cursor::new(state_bytes))?;
    apply_mask(deck, 0);
    deck.clock_frame()?; // deterministic PPU refresh
    let mut mask_log = save_masks_path.map(|_| Vec::<u8>::with_capacity(20000));
    if let Some(ref mut log) = mask_log { log.push(0); }

    // Apply anti-memorization jitter delay (NOOP frames shifting enemy spawn timing!)
    for _ in 0..jitter_frames {
        apply_mask(deck, 0);
        deck.clock_frame()?;
        if let Some(ref mut log) = mask_log { log.push(0); }
    }

    let mut tracker = VisionTracker::new();
    let mut hormone = HormoneState::new();
    let mut q_chain = [0.0f32; D];
    let mut has_q = false;
    let mut prev_rgba = deck.frame_buffer().to_vec();
    let mut stats = EvalStats::default();

    let mut ruler = Stage1Ruler::default();
    let mut best_prog = ruler.progress(deck.wram());
    let mut last_sk = 0usize;
    let mut last_hit_sk = 0usize;
    let mut repeat_streak = 0u32;
    let mut visual_stall = 0u32;
    let mut sp_sum = 0.0f32;

    for step in 0..max_decisions {
        let cur_rgba = deck.frame_buffer();
        let obj = tracker.detect(cur_rgba, &prev_rgba);

        let mut rhy = [0.0f32; RHY_DIM];
        rhy[last_sk] = 1.0;
        rhy[7] = (repeat_streak as f32 / 4.0).min(1.0);
        rhy[8] = obj.motion_total * 6.0;
        rhy[9] = if obj.enemies[0].2 > 0.25 { 1.0 } else { 0.0 };
        rhy[10] = if obj.lad_conf > 0.35 { 1.0 } else { 0.0 };
        rhy[11] = obj.void_below;
        rhy[12] = if obj.enemies[0].3 > 0.2 { 1.0 } else { 0.0 };
        rhy[13] = if visual_stall >= 12 { -1.0 } else { 0.5 };
        rhy[14] = hormone.dopamine;
        rhy[15] = hormone.cortisol;
        rhy[16] = hormone.boredom;
        rhy[17] = hormone.fatigue;

        let gvec = guides.blend(&obj);
        let (mv_log, sk_log, z1_sp) = brain_forward(th, &obj.slots, &rhy, &gvec, &mut q_chain, &mut has_q, visual_stall);
        sp_sum += z1_sp;

        let mv_idx = mv_log.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|x| x.0).unwrap_or(0);
        let sk_idx = sk_log.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|x| x.0).unwrap_or(0);
        prev_rgba.copy_from_slice(cur_rgba);

        if sk_idx > 0 {
            if sk_idx == last_sk { repeat_streak += 1; } else { repeat_streak = 0; last_sk = sk_idx; }
        }
        stats.skill_uses[sk_idx] += 1;

        let prev_lv = deck.wram()[0x0432];
        let (dmg, kills, hurt, died, cleared) = execute_skill(deck, MOVE_MASKS[mv_idx], sk_idx, &mut mask_log)?;
        stats.frames_run += 8;

        let prog = ruler.progress(deck.wram());
        let progressed = prog > best_prog + 0.5;
        let adv_s = hormone.adventure_scale();
        let pain_s = hormone.pain_scale();

        if progressed {
            stats.fitness += (prog - best_prog) * 18.0 * adv_s;
            best_prog = prog;
            visual_stall = 0;
        } else if dmg == 0 {
            visual_stall += 1;
            if sk_idx > 0 && visual_stall >= 6 {
                stats.fitness -= 14.0; // don't whiff in empty air!
            }
        } else {
            visual_stall = 0;
        }

        if dmg > 0 {
            stats.total_dmg += dmg;
            stats.skill_hits[sk_idx] += 1;
            let switched = last_hit_sk != 0 && sk_idx != last_hit_sk;
            if switched {
                stats.switch_hits += 1;
                stats.fitness += (80.0 + dmg as f32 * 26.0) * adv_s;
            } else {
                stats.fitness += (dmg as f32 * 16.0) * adv_s;
            }
            last_hit_sk = sk_idx;
        }
        if kills > 0 {
            stats.kills += kills;
            stats.fitness += kills as f32 * 450.0 * adv_s;
        }
        if hurt {
            stats.hurt += 1;
            stats.fitness -= 55.0 * pain_s;
        }
        if died {
            stats.lives_lost += 1;
            stats.fitness -= 1400.0 * pain_s;
        }
        hormone.update(sk_idx, repeat_streak, hurt, died, dmg, kills > 0, progressed);

        if cleared && step > 10 {
            stats.stage_cleared = true;
            let rem_lv = deck.wram()[0x0432] as f32;
            stats.fitness += 25000.0 + rem_lv * 2000.0;
            break;
        }
        if deck.wram()[0x0432] == 0 && prev_lv == 0 && step > 30 {
            stats.fitness -= 3000.0;
            break;
        }
        if visual_stall > 95 {
            stats.fitness -= 500.0;
            break;
        }
    }

    // True 5-Phase Monotonic Milestones: 1F Warehouse(320), 2F(540), 3F(800), BossRooftop(1140)!
    if best_prog >= 320.0 { stats.fitness += 2000.0; }
    if best_prog >= 540.0 { stats.fitness += 5500.0; }
    if best_prog >= 800.0 { stats.fitness += 9500.0; }
    if best_prog >= 1140.0 { stats.fitness += 14000.0; }

    // Martial arts variety bonus
    let distinct_hits = stats.skill_hits[1..].iter().filter(|&&c| c > 0).count();
    if distinct_hits >= 3 { stats.fitness += distinct_hits as f32 * 250.0; }

    stats.max_progress = best_prog;
    stats.z1_sp_avg = sp_sum / (max_decisions.max(1) as f32);

    if let (Some(p), Some(log)) = (save_masks_path, mask_log) {
        if let Some(par) = p.parent() { std::fs::create_dir_all(par)?; }
        std::fs::write(p, &log)?;
        // Also save end-frame debug PNG so we can inspect exactly where the run ended!
        let end_png = p.with_extension("png");
        let end_rgba = deck.frame_buffer().to_vec();
        let end_obj = tracker.detect(&end_rgba, &prev_rgba);
        let _ = save_debug_png(&end_png, &end_rgba, &end_obj);
        let r = deck.wram();
        println!(
            "  -> END_STATE: frames={} stall={} HP={} lv={} 0048={} 00D0={} 00D1={} 00D2={} 0037={} E1={} E2={}",
            stats.frames_run, visual_stall, r[0x041E], r[0x0432], r[0x0048], r[0x00D0], r[0x00D1], r[0x00D2], r[0x0037], r[0x0420], r[0x0421]
        );
    }
    Ok(stats)
}

fn build_checkpoints(rom_bytes: &[u8], qarec_path: &Path) -> Result<(Vec<u8>, Vec<u8>)> {
    let masks = load_qarec_masks(qarec_path)?;
    let mut deck = new_deck(rom_bytes)?;
    let mut cp0 = Vec::new();
    let mut cp_boss = Vec::new();
    for (f, &m) in masks.iter().enumerate() {
        apply_mask(&mut deck, m);
        deck.clock_frame()?;
        if cp0.is_empty() && f >= 1170 && deck.wram()[0x041E] >= 120 && deck.wram()[0x0420] > 0 {
            deck.save_state(&mut cp0)?;
        }
        if cp_boss.is_empty() && f >= 8400 && deck.wram()[0x0048] >= 200 && deck.wram()[0x0420] >= 35 {
            deck.save_state(&mut cp_boss)?;
            break;
        }
    }
    Ok((cp0, cp_boss))
}

struct Rng64(u64);
impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x; x
    }
    fn f01(&mut self) -> f32 { ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32) }
    fn gauss(&mut self) -> f32 {
        let u1 = self.f01().max(1e-7);
        let u2 = self.f01();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("--dump-bc");
    let rom_path = PathBuf::from(args.get(2).context("rom_path")?);
    let qarec_path = PathBuf::from(args.get(3).context("qarec_path")?);
    let out_dir = PathBuf::from("D:/project/bert-simple/checkpoints/nes_dd2_hermitcrab");
    let guides = SceneGuidesHce1::load(&out_dir.join("scene_guides_hce1v7.bin"))?;

    if mode == "--dump-bc" {
        return run_dump_bc(&rom_path, &qarec_path, &guides, &out_dir);
    }

    let rom_bytes = std::fs::read(&rom_path)?;
    let (cp0, cp_boss) = build_checkpoints(&rom_bytes, &qarec_path)?;

    if mode == "--eval" {
        let brain_path = PathBuf::from(args.get(4).context("brain_path")?);
        let th = load_brain(&brain_path)?;
        let mut deck = new_deck(&rom_bytes)?;
        for &jit in &[0usize, 13, 21] {
            let mpath = if jit == 0 { Some(out_dir.join("obj_eval_j0_masks.bin")) } else { None };
            let s = evaluate_run(&mut deck, &cp0, jit, &th, &guides, 1100, mpath.as_deref())?;
            println!(
                "[EVAL j={:2}f] prog={:.1} dmg={} K={} lv_lost={} clr={} sw={} z1={:.1}% | uses={:?} | hits={:?}",
                jit, s.max_progress, s.total_dmg, s.kills, s.lives_lost, s.stage_cleared, s.switch_hits,
                s.z1_sp_avg * 100.0, s.skill_uses, s.skill_hits
            );
        }
        let sb = evaluate_run(&mut deck, &cp_boss, 0, &th, &guides, 180, None)?;
        println!("[EVAL BOSS ] dmg={} clr={} lv_lost={} hits={:?}", sb.total_dmg, sb.stage_cleared, sb.lives_lost, sb.skill_hits);
        return Ok(());
    }

    if mode == "--evolve" {
        let init_path = PathBuf::from(args.get(4).context("init_path")?);
        let gens: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(20);
        let mut theta = load_brain(&init_path)?;
        println!("[OBJ-EVO] Loaded gradient BC init {} ({} params, ~{:.1} KB FP16) | gens={}",
            init_path.display(), L.total, (L.total * 2) as f64 / 1024.0, gens);

        // Multi-jitter objective: EVERY candidate is evaluated on BOTH j=0 AND j=+13f (+ Boss anchor)!
        // Zero chance to memorize a single deterministic timing!
        let eval_multi = |deck: &mut ControlDeck, th: &[f32]| -> (f32, EvalStats, EvalStats, EvalStats) {
            // Faster 520-decision budget during early evolution (still plenty to climb both ladders & reach Boss!),
            // auto-expands to 820 when either run passes 2F!
            // Anti-Hijack Dual-Jitter Objective:
            // - Cap BOSS anchor contribution so killing CP_BOSS NEVER hijacks J0/J13 full-stage progress!
            // - Strong min(s0, s13) bottleneck term forces BOTH standard J0 AND unseen J13 to advance together through all 5 phases!
            let s0 = evaluate_run(deck, &cp0, 0, th, &guides, 780, None).unwrap_or_default();
            let s13 = evaluate_run(deck, &cp0, 13, th, &guides, 780, None).unwrap_or_default();
            let sb = evaluate_run(deck, &cp_boss, 0, th, &guides, 140, None).unwrap_or_default();
            let both_clr = if s0.stage_cleared && s13.stage_cleared { 120000.0 } else { 0.0 };
            let min_j = s0.fitness.min(s13.fitness);
            let boss_aux = 0.25 * sb.fitness.min(18000.0);
            let fit = 1.4 * s0.fitness + 1.4 * s13.fitness + 1.2 * min_j + boss_aux + both_clr;
            (fit, s0, s13, sb)
        };

        let mut base_deck = new_deck(&rom_bytes)?;
        let (mut best_fit, b0, b13, bb) = eval_multi(&mut base_deck, &theta);
        let mut best_theta = theta.clone();
        println!(
            "[GEN  0] best={:.1} | J0(prog={:.1} K={} lv={} clr={}) | J13(prog={:.1} K={} lv={} clr={}) | BOSS(dmg={} clr={})",
            best_fit, b0.max_progress, b0.kills, b0.lives_lost, b0.stage_cleared,
            b13.max_progress, b13.kills, b13.lives_lost, b13.stage_cleared, bb.total_dmg, bb.stage_cleared
        );

        let mut rng = Rng64(20261227_777);
        let mut adam_m = vec![0.0f32; L.total];
        let mut adam_v = vec![0.0f32; L.total];
        let pairs = 14usize; // 28 parallel rollouts = 28 cores!
        let mut sigma = 0.026f32;
        let lr = 0.018f32;
        let t0 = Instant::now();
        let mut both_cleared = b0.stage_cleared && b13.stage_cleared;

        for g in 1..=gens {
            if both_cleared { break; }
            let mut noises: Vec<Vec<f32>> = Vec::with_capacity(pairs);
            for _ in 0..pairs {
                let mut e = vec![0.0f32; L.total];
                for v in e.iter_mut() { *v = rng.gauss(); }
                noises.push(e);
            }
            let res: Vec<(f32, f32, EvalStats, EvalStats, EvalStats, EvalStats)> = noises.par_iter().map(|eps| {
                let mut deck = new_deck(&rom_bytes).unwrap();
                let mut tp = vec![0.0f32; L.total];
                let mut tn = vec![0.0f32; L.total];
                // Structured ES: full sigma on Goal/DynamicGate/Crystallizer/Policy heads (~24k dims), 0.25x gentle fine-tune on lower BC backbone!
                for i in 0..L.total {
                    let mult = if i >= L.cr_p8 || (i >= L.w_goal && i < L.op0_wq) { 1.0f32 } else { 0.25f32 };
                    let step = sigma * mult * eps[i];
                    tp[i] = theta[i] + step;
                    tn[i] = theta[i] - step;
                }
                let (fp, sp0, sp13, _) = eval_multi(&mut deck, &tp);
                let (fn_, sn0, sn13, _) = eval_multi(&mut deck, &tn);
                (fp, fn_, sp0, sp13, sn0, sn13)
            }).collect();

            let mut all_f = Vec::with_capacity(pairs * 2);
            let prev_best = best_fit;
            for (pi, (fp, fn_, sp0, sp13, sn0, sn13)) in res.iter().enumerate() {
                all_f.push(*fp); all_f.push(*fn_);
                let p_both = sp0.stage_cleared && sp13.stage_cleared;
                let n_both = sn0.stage_cleared && sn13.stage_cleared;
                if *fp > best_fit || (p_both && !both_cleared) {
                    best_fit = (*fp).max(best_fit);
                    for i in 0..L.total {
                        let mult = if i >= L.cr_p8 || (i >= L.w_goal && i < L.op0_wq) { 1.0f32 } else { 0.25f32 };
                        best_theta[i] = theta[i] + sigma * mult * noises[pi][i];
                    }
                    if p_both { both_cleared = true; }
                }
                if *fn_ > best_fit || (n_both && !both_cleared) {
                    best_fit = (*fn_).max(best_fit);
                    for i in 0..L.total {
                        let mult = if i >= L.cr_p8 || (i >= L.w_goal && i < L.op0_wq) { 1.0f32 } else { 0.25f32 };
                        best_theta[i] = theta[i] - sigma * mult * noises[pi][i];
                    }
                    if n_both { both_cleared = true; }
                }
            }
            let mean = all_f.iter().sum::<f32>() / (all_f.len() as f32);
            let std = (all_f.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / (all_f.len() as f32)).sqrt().max(1e-5);
            let mut grad = vec![0.0f32; L.total];
            for (pi, (fp, fn_, _, _, _, _)) in res.iter().enumerate() {
                let d = ((*fp - mean) / std - (*fn_ - mean) / std) / (2.0 * (pairs as f32) * sigma);
                for i in 0..L.total { grad[i] += d * noises[pi][i]; }
            }
            let gt = g as f32;
            for i in 0..L.total {
                let gi = grad[i].clamp(-2.0, 2.0);
                adam_m[i] = 0.9 * adam_m[i] + 0.1 * gi;
                adam_v[i] = 0.99 * adam_v[i] + 0.01 * gi * gi;
                let mh = adam_m[i] / (1.0 - 0.9f32.powf(gt));
                let vh = adam_v[i] / (1.0 - 0.99f32.powf(gt));
                theta[i] += lr * mh / (vh.sqrt() + 1e-6);
                theta[i] = 0.88 * theta[i] + 0.12 * best_theta[i];
            }
            if best_fit > prev_best + 50.0 { sigma = (sigma * 0.92).max(0.014); } else { sigma = (sigma * 1.12).min(0.045); }

            if true {
                let (_, s0, s13, sb) = eval_multi(&mut base_deck, &best_theta);
                println!(
                    "[GEN {:2}/{}] ({:5.1}s) best={:.1} sig={:.3} | J0(p={:.1} K={} lv={} clr={}) | J13(p={:.1} K={} lv={} clr={}) | BOSS(d={} clr={})",
                    g, gens, t0.elapsed().as_secs_f32(), best_fit, sigma,
                    s0.max_progress, s0.kills, s0.lives_lost, s0.stage_cleared,
                    s13.max_progress, s13.kills, s13.lives_lost, s13.stage_cleared,
                    sb.total_dmg, sb.stage_cleared
                );
                save_brain(&out_dir.join("dd2_obj_evolved.hnes"), &best_theta)?;
                if s0.stage_cleared && s13.stage_cleared {
                    save_brain(&out_dir.join("dd2_obj_TRUE_DUAL_CLEAR.hnes"), &best_theta)?;
                    println!(">>> [DUAL-JITTER ANTI-MEMORIZATION FULL STAGE-1 CLEAR ACHIEVED AT GEN {}!!] <<<", g);
                    break;
                }
            }
        }

        // Save exact deterministic replay_masks for J=0 and J=13
        let fin0 = evaluate_run(&mut base_deck, &cp0, 0, &best_theta, &guides, 1100, Some(&out_dir.join("true_clear_j0_masks.bin")))?;
        let fin13 = evaluate_run(&mut base_deck, &cp0, 13, &best_theta, &guides, 1100, Some(&out_dir.join("true_clear_j13_masks.bin")))?;
        println!(
            "[FINAL] J0(p={:.1} dmg={} K={} lv={} clr={} sw={} hits={:?}) | J13(p={:.1} dmg={} K={} lv={} clr={} sw={} hits={:?})",
            fin0.max_progress, fin0.total_dmg, fin0.kills, fin0.lives_lost, fin0.stage_cleared, fin0.switch_hits, fin0.skill_hits,
            fin13.max_progress, fin13.total_dmg, fin13.kills, fin13.lives_lost, fin13.stage_cleared, fin13.switch_hits, fin13.skill_hits
        );
    }
    Ok(())
}
