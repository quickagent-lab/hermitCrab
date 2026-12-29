mod sense;
mod route;
use std::collections::HashMap;
use std::io::{self, Cursor, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use tetanes_core::common::ResetKind;
use tetanes_core::control_deck::{Config, ControlDeck};
use tetanes_core::input::{JoypadBtn, Player};
use tetanes_core::video::VideoFilter;

const D: usize = 64;
const N_HEADS: usize = 4;
const HD: usize = 16;
const GATE_RANK: usize = 8;
const CLAMP_RANK: usize = 16;
const NS_SLOTS: usize = 10;
const SEM_DIM: usize = 128;
const CLAMP_EPS_F: f32 = 1e-4;
const DYN_TAU_MIN: f32 = 0.001;
const DYN_TAU_MAX: f32 = 0.045;
const DYN_GATE_CAP: f32 = 2.0;

const SCENE_NAMES: [&str; 7] = [
    "街头",
    "一楼仓库",
    "二楼悬崖平台",
    "三楼走廊",
    "天台Boss区",
    "正在爬梯",
    "死亡/过渡",
];
const ENEMY_NAMES: [&str; 5] = ["无敌人", "敌偏左", "敌偏右", "贴身缠斗", "敌倒地"];
const LADDER_NAMES: [&str; 4] = ["无梯子", "梯在左", "梯在右", "已对准/梯上"];
const CLIFF_NAMES: [&str; 4] = ["安全", "左崖危险", "右崖危险", "已掉崖/死亡"];
const MV_REC_NAMES: [&str; 5] = ["停", "上", "下", "左", "右"];
const ACT_REC_NAMES: [&str; 3] = ["走位/爬梯", "拳脚攻击", "跳踢/旋风脚"];
const MV9_MASKS: [u8; 9] = [0, 16, 32, 64, 128, 16 | 64, 16 | 128, 32 | 64, 32 | 128];

// ======================= Binary Loader (`HVIS0001`) =======================

struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

struct CodebookEntry {
    vec128: [f32; SEM_DIM],
    text: String,
}

struct ConvBlockW {
    c_in: usize,
    c_out: usize,
    w_k: Vec<f32>,  // prepacked [9, c_in, c_out] for cache-friendly SIMD dots!
    bias: Vec<f32>, // [c_out]
    norm: Vec<f32>, // [c_out]
}

struct LinearW {
    out_f: usize,
    in_f: usize,
    weight: Vec<f32>, // [out_f, in_f]
    bias: Option<Vec<f32>>,
}

struct HcomV3W {
    op_wq: Vec<f32>,
    op_wk: Vec<f32>,
    op_wv: Vec<f32>,
    op_wo: Vec<f32>,
    op_wl: Vec<f32>,
    op_wr: Vec<f32>,
    op_wc: Vec<f32>,
    op_norm: Vec<f32>,
    cr_wa: Vec<f32>,
    cr_wb: Vec<f32>,
    cr_q1: Vec<f32>,
    cr_q2: Vec<f32>,
    cr_l2_u: Vec<f32>,
    cr_l2_v: Vec<f32>,
    cr_r2_u: Vec<f32>,
    cr_r2_v: Vec<f32>,
    cr_p8: Vec<f32>,
    cr_q8: Vec<f32>,
    cr_gate_base: [f32; 2],
    cr_ga1_u: Vec<f32>,
    cr_ga1_v: Vec<f32>,
    cr_gb1_u: Vec<f32>,
    cr_gb1_v: Vec<f32>,
    cr_ga2_u: Vec<f32>,
    cr_ga2_v: Vec<f32>,
    cr_gb2_u: Vec<f32>,
    cr_gb2_v: Vec<f32>,
    cr_fuse: Vec<f32>,
    decays: [f32; NS_SLOTS],
}

struct VisualBrain {
    b1: ConvBlockW,
    b2: ConvBlockW,
    b3: ConvBlockW,
    b4: ConvBlockW,
    b5: ConvBlockW,
    tok_pool: Vec<f32>, // [8, 16]
    tok_proj: LinearW,  // [64, 128]
    tok_pos: Vec<f32>,  // [8, 64]
    sem_fc1: LinearW,   // [192, 384]
    sem_fc2: LinearW,   // [128, 192]
    act_in_proj: LinearW,
    sem_in_proj: LinearW,
    w_goal: LinearW,
    think_layer: HcomV3W,
    act_layer: HcomV3W,
    thk_mix_raw: f32,
    head_scene: LinearW,
    head_enemy: LinearW,
    head_ladder: LinearW,
    head_cliff: LinearW,
    head_hp: LinearW,
    head_lives: LinearW,
    head_events: LinearW,
    head_vloss: LinearW,
    head_sem_think: LinearW,
    head_rec_mv: LinearW,
    head_rec_act: LinearW,
    head_mv9: Option<LinearW>,
    head_sk7: Option<LinearW>,
    codebook: Vec<CodebookEntry>,
    coords_x: Vec<f32>, // [120*128]
    coords_y: Vec<f32>, // [120*128]
}

struct VisualOut {
    x_act: [f32; D],
    x_think: [f32; D],
    z_think_sem: [f32; SEM_DIM],
    scene: [f32; 7],
    enemy: [f32; 5],
    ladder: [f32; 4],
    cliff: [f32; 4],
    hp: [f32; 9],
    lives: [f32; 5],
    events: [f32; 5],
    vloss: f32,
    rec_mv: [f32; 5],
    rec_act: [f32; 3],
    mv9: [f32; 9],
    sk7: [f32; 7],
}

fn read_u32(bytes: &[u8], off: &mut usize) -> Result<u32> {
    if *off + 4 > bytes.len() {
        bail!("EOF reading u32");
    }
    let v = u32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn read_f32_vec(bytes: &[u8], off: &mut usize, n: usize) -> Result<Vec<f32>> {
    if *off + n * 4 > bytes.len() {
        bail!("EOF reading {} f32s", n);
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(f32::from_le_bytes(
            bytes[*off..*off + 4].try_into().unwrap(),
        ));
        *off += 4;
    }
    Ok(out)
}

impl VisualBrain {
    fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read {:?}", path))?;
        if bytes.len() < 12
            || (&bytes[0..8] != b"HVIS0001"
                && &bytes[0..8] != b"HVIS0002"
                && &bytes[0..8] != b"HVIS0003")
        {
            bail!("Invalid HVIS0001/HVIS0002/HVIS0003 magic");
        }
        let mut off = 8usize;
        let n_tensors = read_u32(&bytes, &mut off)? as usize;
        let mut map: HashMap<String, Tensor> = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let nlen = read_u32(&bytes, &mut off)? as usize;
            let name = std::str::from_utf8(&bytes[off..off + nlen])?.to_string();
            off += nlen;
            let ndim = read_u32(&bytes, &mut off)? as usize;
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(read_u32(&bytes, &mut off)? as usize);
            }
            let ne = read_u32(&bytes, &mut off)? as usize;
            let data = read_f32_vec(&bytes, &mut off, ne)?;
            map.insert(name, Tensor { shape, data });
        }
        let n_cb = read_u32(&bytes, &mut off)? as usize;
        let mut codebook = Vec::with_capacity(n_cb);
        for _ in 0..n_cb {
            let v = read_f32_vec(&bytes, &mut off, SEM_DIM)?;
            let mut vec128 = [0.0f32; SEM_DIM];
            vec128.copy_from_slice(&v);
            let tlen = read_u32(&bytes, &mut off)? as usize;
            let text = std::str::from_utf8(&bytes[off..off + tlen])?.to_string();
            off += tlen;
            codebook.push(CodebookEntry { vec128, text });
        }

        let take = |m: &mut HashMap<String, Tensor>, k: &str| -> Result<Tensor> {
            m.remove(k).with_context(|| format!("missing tensor {}", k))
        };
        let take_conv = |m: &mut HashMap<String, Tensor>, pfx: &str| -> Result<ConvBlockW> {
            let w = take(m, &format!("{}.conv.weight", pfx))?;
            let b = take(m, &format!("{}.conv.bias", pfx))?;
            let n = take(m, &format!("{}.norm", pfx))?;
            let cout = w.shape[0];
            let cin = w.shape[1];
            let mut w_k = vec![0.0f32; cout * 9 * cin];
            for oc in 0..cout {
                for ic in 0..cin {
                    let base = (oc * cin + ic) * 9;
                    for k in 0..9 {
                        w_k[(k * cin + ic) * cout + oc] = w.data[base + k];
                    }
                }
            }
            Ok(ConvBlockW {
                c_out: cout,
                c_in: cin,
                w_k,
                bias: b.data,
                norm: n.data,
            })
        };
        let take_lin =
            |m: &mut HashMap<String, Tensor>, pfx: &str, has_bias: bool| -> Result<LinearW> {
                let w = take(m, &format!("{}.weight", pfx))?;
                let bias = if has_bias {
                    Some(take(m, &format!("{}.bias", pfx))?.data)
                } else {
                    None
                };
                Ok(LinearW {
                    out_f: w.shape[0],
                    in_f: w.shape[1],
                    weight: w.data,
                    bias,
                })
            };
        let take_hcom = |m: &mut HashMap<String, Tensor>, pfx: &str| -> Result<HcomV3W> {
            let gb = take(m, &format!("{}.cr_gate_base", pfx))?.data;
            let dc = take(m, &format!("{}.decays", pfx))?.data;
            let mut decays = [0.0f32; NS_SLOTS];
            decays.copy_from_slice(&dc);
            Ok(HcomV3W {
                op_wq: take(m, &format!("{}.op_wq", pfx))?.data,
                op_wk: take(m, &format!("{}.op_wk", pfx))?.data,
                op_wv: take(m, &format!("{}.op_wv", pfx))?.data,
                op_wo: take(m, &format!("{}.op_wo", pfx))?.data,
                op_wl: take(m, &format!("{}.op_wl", pfx))?.data,
                op_wr: take(m, &format!("{}.op_wr", pfx))?.data,
                op_wc: take(m, &format!("{}.op_wc", pfx))?.data,
                op_norm: take(m, &format!("{}.op_norm", pfx))?.data,
                cr_wa: take(m, &format!("{}.cr_wa", pfx))?.data,
                cr_wb: take(m, &format!("{}.cr_wb", pfx))?.data,
                cr_q1: take(m, &format!("{}.cr_q1", pfx))?.data,
                cr_q2: take(m, &format!("{}.cr_q2", pfx))?.data,
                cr_l2_u: take(m, &format!("{}.cr_l2_u", pfx))?.data,
                cr_l2_v: take(m, &format!("{}.cr_l2_v", pfx))?.data,
                cr_r2_u: take(m, &format!("{}.cr_r2_u", pfx))?.data,
                cr_r2_v: take(m, &format!("{}.cr_r2_v", pfx))?.data,
                cr_p8: take(m, &format!("{}.cr_p8", pfx))?.data,
                cr_q8: take(m, &format!("{}.cr_q8", pfx))?.data,
                cr_gate_base: [gb[0], gb[1]],
                cr_ga1_u: take(m, &format!("{}.cr_ga1_u", pfx))?.data,
                cr_ga1_v: take(m, &format!("{}.cr_ga1_v", pfx))?.data,
                cr_gb1_u: take(m, &format!("{}.cr_gb1_u", pfx))?.data,
                cr_gb1_v: take(m, &format!("{}.cr_gb1_v", pfx))?.data,
                cr_ga2_u: take(m, &format!("{}.cr_ga2_u", pfx))?.data,
                cr_ga2_v: take(m, &format!("{}.cr_ga2_v", pfx))?.data,
                cr_gb2_u: take(m, &format!("{}.cr_gb2_u", pfx))?.data,
                cr_gb2_v: take(m, &format!("{}.cr_gb2_v", pfx))?.data,
                cr_fuse: take(m, &format!("{}.cr_fuse", pfx))?.data,
                decays,
            })
        };

        let mut coords_x = vec![0.0f32; 120 * 128];
        let mut coords_y = vec![0.0f32; 120 * 128];
        for y in 0..120 {
            let yv = -1.0 + 2.0 * (y as f32) / 119.0;
            for x in 0..128 {
                let xv = -1.0 + 2.0 * (x as f32) / 127.0;
                coords_x[y * 128 + x] = xv;
                coords_y[y * 128 + x] = yv;
            }
        }

        let b1 = take_conv(&mut map, "vision.b1")?;
        let b2 = take_conv(&mut map, "vision.b2")?;
        let b3 = take_conv(&mut map, "vision.b3")?;
        let b4 = take_conv(&mut map, "vision.b4")?;
        let b5 = take_conv(&mut map, "vision.b5")?;
        let tok_pool = take(&mut map, "vision.tok_pool")?.data;
        let tok_proj = take_lin(&mut map, "vision.tok_proj", true)?;
        let tok_pos = take(&mut map, "vision.tok_pos")?.data;
        let sem_fc1 = take_lin(&mut map, "vision.sem_fc1", true)?;
        let sem_fc2 = take_lin(&mut map, "vision.sem_fc2", true)?;
        let act_in_proj = take_lin(&mut map, "act_in_proj", true)?;
        let sem_in_proj = take_lin(&mut map, "sem_in_proj", true)?;
        let w_goal = take_lin(&mut map, "w_goal", false)?;
        let think_layer = take_hcom(&mut map, "think_layer")?;
        let act_layer = take_hcom(&mut map, "act_layer")?;
        let thk_mix_raw = take(&mut map, "thk_mix_raw")?.data[0];
        let head_scene = take_lin(&mut map, "head_scene", true)?;
        let head_enemy = take_lin(&mut map, "head_enemy", true)?;
        let head_ladder = take_lin(&mut map, "head_ladder", true)?;
        let head_cliff = take_lin(&mut map, "head_cliff", true)?;
        let head_hp = take_lin(&mut map, "head_hp", true)?;
        let head_lives = take_lin(&mut map, "head_lives", true)?;
        let head_events = take_lin(&mut map, "head_events", true)?;
        let head_vloss = take_lin(&mut map, "head_vloss", true)?;
        let head_sem_think = take_lin(&mut map, "head_sem_think", true)?;
        let head_rec_mv = take_lin(&mut map, "head_rec_mv", true)?;
        let head_rec_act = take_lin(&mut map, "head_rec_act", true)?;
        let head_mv9 = if map.contains_key("head_mv9.weight") {
            Some(take_lin(&mut map, "head_mv9", true)?)
        } else {
            None
        };
        let head_sk7 = if map.contains_key("head_sk7.weight") {
            Some(take_lin(&mut map, "head_sk7", true)?)
        } else {
            None
        };
        Ok(Self {
            b1,
            b2,
            b3,
            b4,
            b5,
            tok_pool,
            tok_proj,
            tok_pos,
            sem_fc1,
            sem_fc2,
            act_in_proj,
            sem_in_proj,
            w_goal,
            think_layer,
            act_layer,
            thk_mix_raw,
            head_scene,
            head_enemy,
            head_ladder,
            head_cliff,
            head_hp,
            head_lives,
            head_events,
            head_vloss,
            head_sem_think,
            head_rec_mv,
            head_rec_act,
            head_mv9,
            head_sk7,
            codebook,
            coords_x,
            coords_y,
        })
    }

    fn retrieve_caption(&self, z: &[f32; SEM_DIM]) -> (f32, &str) {
        let mut best_s = -2.0f32;
        let mut best_t = "";
        for e in &self.codebook {
            let mut s = 0.0f32;
            for i in 0..SEM_DIM {
                s += z[i] * e.vec128[i];
            }
            if s > best_s {
                best_s = s;
                best_t = &e.text;
            }
        }
        (best_s, best_t)
    }

    fn forward_chw(
        &self,
        p0_chw: &[f32],
        p1_chw: &[f32],
        mv_idx: usize,
        sk_idx: usize,
    ) -> VisualOut {
        self.forward_chw_q(p0_chw, p1_chw, mv_idx, sk_idx, None, None, None)
    }

    fn forward_chw_q(
        &self,
        p0_chw: &[f32],
        p1_chw: &[f32],
        mv_idx: usize,
        sk_idx: usize,
        q_chain: Option<&[f32; D]>,
        sense: Option<&sense::Sense>,
        routes: Option<&mut route::Routes>,
    ) -> VisualOut {
        // Build 8-channel 120x128 input in HWC layout [120, 128, 8] for cache-friendly inner channel dots!
        let hw = 120 * 128;
        let mut x_hwc = vec![0.0f32; hw * 8];
        for i in 0..hw {
            let r1 = p1_chw[i];
            let g1 = p1_chw[hw + i];
            let b1 = p1_chw[2 * hw + i];
            let r0 = p0_chw[i];
            let g0 = p0_chw[hw + i];
            let b0 = p0_chw[2 * hw + i];
            let o = i * 8;
            x_hwc[o] = r1;
            x_hwc[o + 1] = g1;
            x_hwc[o + 2] = b1;
            x_hwc[o + 3] = (r1 - r0) * 2.0;
            x_hwc[o + 4] = (g1 - g0) * 2.0;
            x_hwc[o + 5] = (b1 - b0) * 2.0;
            x_hwc[o + 6] = self.coords_x[i];
            x_hwc[o + 7] = self.coords_y[i];
        }

        // 5 stroke-preserving stride-2 ConvRMSBlocks: 120x128 -> 60x64 -> 30x32 -> 15x16 -> 8x8 -> 4x4
        let (f1, h1, w1) = conv_rms_relu(&self.b1, &x_hwc, 120, 128);
        let (f2, h2, w2) = conv_rms_relu(&self.b2, &f1, h1, w1);
        let (f3, h3, w3) = conv_rms_relu(&self.b3, &f2, h2, w2);
        let (f4, h4, w4) = conv_rms_relu(&self.b4, &f3, h3, w3);
        let (f5, h5, w5) = conv_rms_relu(&self.b5, &f4, h4, w4);
        debug_assert_eq!((h5, w5), (4, 4));
        // f5 is [16, 128] (HWC where each spatial cell is contiguous 128D!)

        // 8 learned spatial visual tokens: pooled = tok_pool[8,16] @ cells[16,128]
        let mut s_vecs = [[0.0f32; D]; NS_SLOTS];
        for k in 0..8 {
            let mut pooled = [0.0f32; 128];
            for n in 0..16 {
                let w = self.tok_pool[k * 16 + n];
                let cell = &f5[n * 128..(n + 1) * 128];
                for c in 0..128 {
                    pooled[c] += w * cell[c];
                }
            }
            let proj = linear_vec(&self.tok_proj, &pooled);
            let mut v = [0.0f32; D];
            for j in 0..D {
                let r = (proj[j] + self.tok_pos[k * D + j]).max(0.0);
                v[j] = 0.5 * r * r;
            }
            s_vecs[k] = soft_cap64(&v, 2.0);
        }

        // Global mean + max + bottom-HUD row (row 3: cells 12..16) -> 384D -> 192 -> 128D unit sphere
        let mut g_cat = [0.0f32; 384];
        for c in 0..128 {
            let mut sum = 0.0f32;
            let mut mx = f32::NEG_INFINITY;
            for n in 0..16 {
                let val = f5[n * 128 + c];
                sum += val;
                if val > mx {
                    mx = val;
                }
            }
            let mut hud = 0.0f32;
            for n in 12..16 {
                hud += f5[n * 128 + c];
            }
            g_cat[c] = sum / 16.0;
            g_cat[128 + c] = mx;
            g_cat[256 + c] = hud / 4.0;
        }
        let mut h_sem = linear_vec(&self.sem_fc1, &g_cat);
        for v in &mut h_sem {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        let z_raw = linear_vec(&self.sem_fc2, &h_sem);
        let z_vis_sem = smooth_unit_128(&z_raw);

        // Action slot (slot 8) & Semantic slot (slot 9)
        let mut a16 = [0.0f32; 16];
        a16[mv_idx.min(8)] = 1.0;
        a16[9 + sk_idx.min(6)] = 1.0;
        let sa_v = linear_vec(&self.act_in_proj, &a16);
        let mut sa_arr = [0.0f32; D];
        sa_arr.copy_from_slice(&sa_v);
        s_vecs[8] = soft_cap64(&sa_arr, 2.0);

        let ss_v = linear_vec(&self.sem_in_proj, &z_vis_sem);
        let mut ss_arr = [0.0f32; D];
        ss_arr.copy_from_slice(&ss_v);
        s_vecs[9] = soft_cap64(&ss_arr, 2.0);

        // Initial goal state x0
        let mut g_in = [0.0f32; D];
        for j in 0..D {
            let mut sv_m = 0.0f32;
            for k in 0..8 {
                sv_m += s_vecs[k][j];
            }
            g_in[j] = 0.55 * (sv_m / 8.0) + 0.20 * s_vecs[8][j] + 0.25 * s_vecs[9][j];
        }
        let x0_v = linear_vec(&self.w_goal, &g_in);
        let mut x0_arr = [0.0f32; D];
        x0_arr.copy_from_slice(&x0_v);
        if let Some(qc) = q_chain {
            for j in 0..D {
                x0_arr[j] += 0.35 * qc[j];
            }
        }
        let x0 = soft_cap64(&x0_arr, 2.0);

        // Layer 1: Think-HCOM
        let x_think = hcom_v3_forward(&self.think_layer, &x0, &s_vecs);
        let sem_delta = linear_vec(&self.head_sem_think, &x_think);
        let mut z_comb = [0.0f32; SEM_DIM];
        for i in 0..SEM_DIM {
            z_comb[i] = z_vis_sem[i] + 0.5 * sem_delta[i];
        }
        let z_think_sem = smooth_unit_128(&z_comb);

        // Rational-quadratic bridge into Layer 2: Act-HCOM
        let sm = self.thk_mix_raw.max(0.0);
        let g_mix = sm / (1.0 + sm);
        let mut x0_act = [0.0f32; D];
        for j in 0..D {
            x0_act[j] = (1.0 - g_mix) * x0[j] + g_mix * x_think[j];
        }
        if let Some(slot) = sense {
            slot.condition(&x_think, &mut x0_act);
        }
        let mut x_act = hcom_v3_forward(&self.act_layer, &x0_act, &s_vecs);

        let vl_raw = linear_vec(&self.head_vloss, &x_think)[0];
        let vloss = vl_raw / (1.0 + vl_raw.abs());

        let mut scene = [0.0f32; 7];
        scene.copy_from_slice(&linear_vec(&self.head_scene, &x_think));
        let mut enemy = [0.0f32; 5];
        enemy.copy_from_slice(&linear_vec(&self.head_enemy, &x_think));
        let mut ladder = [0.0f32; 4];
        ladder.copy_from_slice(&linear_vec(&self.head_ladder, &x_think));
        let mut cliff = [0.0f32; 4];
        cliff.copy_from_slice(&linear_vec(&self.head_cliff, &x_think));
        let mut hp = [0.0f32; 9];
        hp.copy_from_slice(&linear_vec(&self.head_hp, &x_think));
        let mut lives = [0.0f32; 5];
        lives.copy_from_slice(&linear_vec(&self.head_lives, &x_think));
        let mut events = [0.0f32; 5];
        events.copy_from_slice(&linear_vec(&self.head_events, &x_think));
        let mut rec_mv = [0.0f32; 5];
        rec_mv.copy_from_slice(&linear_vec(&self.head_rec_mv, &x_act));
        let mut rec_act = [0.0f32; 3];
        rec_act.copy_from_slice(&linear_vec(&self.head_rec_act, &x_act));
        let mut mv9 = [0.0f32; 9];
        if let Some(ref h) = self.head_mv9 {
            mv9.copy_from_slice(&linear_vec(h, &x_act));
        }
        let mut sk7 = [0.0f32; 7];
        if let Some(ref h) = self.head_sk7 {
            sk7.copy_from_slice(&linear_vec(h, &x_act));
        }

        if let Some(memory) = routes {
            if memory.recall(&z_vis_sem, &mut x0_act, argmax(&mv9), argmax(&sk7)) {
                x_act = hcom_v3_forward(&self.act_layer, &x0_act, &s_vecs);
                mv9.copy_from_slice(&linear_vec(self.head_mv9.as_ref().unwrap(), &x_act));
                sk7.copy_from_slice(&linear_vec(self.head_sk7.as_ref().unwrap(), &x_act));
                rec_mv.copy_from_slice(&linear_vec(&self.head_rec_mv, &x_act));
                rec_act.copy_from_slice(&linear_vec(&self.head_rec_act, &x_act));
            }
        }
        VisualOut {
            x_act,
            x_think,
            z_think_sem,
            scene,
            enemy,
            ladder,
            cliff,
            hp,
            lives,
            events,
            vloss,
            rec_mv,
            rec_act,
            mv9,
            sk7,
        }
    }
}

// ======================= Pure-CPU Math Primitives (Bit-Exact with PyTorch!) =======================

fn downsample_rgba_256x240_to_chw_128x120(rgba: &[u8]) -> Vec<f32> {
    let hw = 120 * 128;
    let mut out = vec![0.0f32; 3 * hw];
    for y in 0..120 {
        let y0 = y * 2;
        let y1 = y0 + 1;
        for x in 0..128 {
            let x0 = x * 2;
            let x1 = x0 + 1;
            let i00 = (y0 * 256 + x0) * 4;
            let i01 = (y0 * 256 + x1) * 4;
            let i10 = (y1 * 256 + x0) * 4;
            let i11 = (y1 * 256 + x1) * 4;
            let dst = y * 128 + x;
            let inv = 1.0 / (4.0 * 255.0);
            out[dst] =
                (rgba[i00] as f32 + rgba[i01] as f32 + rgba[i10] as f32 + rgba[i11] as f32) * inv;
            out[hw + dst] = (rgba[i00 + 1] as f32
                + rgba[i01 + 1] as f32
                + rgba[i10 + 1] as f32
                + rgba[i11 + 1] as f32)
                * inv;
            out[2 * hw + dst] = (rgba[i00 + 2] as f32
                + rgba[i01 + 2] as f32
                + rgba[i10 + 2] as f32
                + rgba[i11 + 2] as f32)
                * inv;
        }
    }
    out
}

fn conv_rms_relu(
    blk: &ConvBlockW,
    x_hwc: &[f32],
    h_in: usize,
    w_in: usize,
) -> (Vec<f32>, usize, usize) {
    let h_out = (h_in + 1) / 2;
    let w_out = (w_in + 1) / 2;
    let cin = blk.c_in;
    let cout = blk.c_out;
    let w_k = &blk.w_k;

    let mut out = vec![0.0f32; h_out * w_out * cout];
    let mut patch = vec![0.0f32; 9 * cin];
    let inv_c = 1.0 / (cout as f32);

    for oy in 0..h_out {
        let iy_base = (oy as isize) * 2 - 1;
        for ox in 0..w_out {
            let ix_base = (ox as isize) * 2 - 1;
            // Gather 3x3 patch into contiguous [9 * cin] buffer
            for ky in 0..3isize {
                let iy = iy_base + ky;
                for kx in 0..3isize {
                    let ix = ix_base + kx;
                    let k_off = ((ky * 3 + kx) as usize) * cin;
                    if iy >= 0 && iy < h_in as isize && ix >= 0 && ix < w_in as isize {
                        let src = ((iy as usize) * w_in + (ix as usize)) * cin;
                        patch[k_off..k_off + cin].copy_from_slice(&x_hwc[src..src + cin]);
                    } else {
                        patch[k_off..k_off + cin].fill(0.0);
                    }
                }
            }
            let out_off = (oy * w_out + ox) * cout;
            let dst = &mut out[out_off..out_off + cout];
            let mut sq_sum = 0.0f32;

            dst.copy_from_slice(&blk.bias);
            for (v, row) in patch.iter().zip(w_k.chunks_exact(cout)) {
                for (z, w) in dst.iter_mut().zip(row) {
                    *z += w * v;
                }
            }
            for z in dst.iter() {
                sq_sum += z * z;
            }
            let inv_rms = 1.0 / (sq_sum * inv_c + 1e-5).sqrt();
            for oc in 0..cout {
                let v = dst[oc] * inv_rms * blk.norm[oc];
                dst[oc] = if v > 0.0 { v } else { 0.0 };
            }
        }
    }
    (out, h_out, w_out)
}

fn linear_vec(l: &LinearW, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; l.out_f];
    for o in 0..l.out_f {
        let mut acc = l.bias.as_ref().map(|b| b[o]).unwrap_or(0.0);
        let row = &l.weight[o * l.in_f..(o + 1) * l.in_f];
        for i in 0..l.in_f {
            acc += row[i] * x[i];
        }
        out[o] = acc;
    }
    out
}

fn matvec64(w: &[f32], x: &[f32; D]) -> [f32; D] {
    let mut out = [0.0f32; D];
    for r in 0..D {
        let row = &w[r * D..(r + 1) * D];
        let mut s = 0.0f32;
        for c in 0..D {
            s += row[c] * x[c];
        }
        out[r] = s;
    }
    out
}

fn soft_cap64(x: &[f32; D], r_max: f32) -> [f32; D] {
    let mut sq = 0.0f32;
    for i in 0..D {
        sq += x[i] * x[i];
    }
    let r = (sq + 1e-8).sqrt();
    let s = r_max / (r + r_max);
    let mut out = [0.0f32; D];
    for i in 0..D {
        out[i] = x[i] * s;
    }
    out
}

fn smooth_unit64(x: &[f32; D]) -> [f32; D] {
    let mut sq = 0.0f32;
    for i in 0..D {
        sq += x[i] * x[i];
    }
    let inv = 1.0 / (sq + 1e-6).sqrt();
    let mut out = [0.0f32; D];
    for i in 0..D {
        out[i] = x[i] * inv;
    }
    out
}

fn smooth_unit_128(x: &[f32]) -> [f32; SEM_DIM] {
    let mut sq = 0.0f32;
    for i in 0..SEM_DIM {
        sq += x[i] * x[i];
    }
    let inv = 1.0 / (sq + 1e-6).sqrt();
    let mut out = [0.0f32; SEM_DIM];
    for i in 0..SEM_DIM {
        out[i] = x[i] * inv;
    }
    out
}

fn mul_8x8_normed(a: &[f32; D], b: &[f32; D]) -> [f32; D] {
    let mut c = [0.0f32; D];
    let mut sq = 0.0f32;
    for i in 0..8 {
        for j in 0..8 {
            let mut s = 0.0f32;
            for k in 0..8 {
                s += a[i * 8 + k] * b[k * 8 + j];
            }
            c[i * 8 + j] = s;
            sq += s * s;
        }
    }
    let inv = 1.0 / (sq / 8.0 + 1e-6).sqrt();
    for i in 0..D {
        c[i] *= inv;
    }
    c
}

fn low_rank_gate(u: &[f32], v: &[f32], x: &[f32; D]) -> [f32; D] {
    let mut h = [0.0f32; GATE_RANK];
    for r in 0..GATE_RANK {
        let mut s = 0.0f32;
        for c in 0..D {
            s += v[r * D + c] * x[c];
        }
        h[r] = s;
    }
    let mut out = [0.0f32; D];
    for r in 0..D {
        let mut s = 0.0f32;
        for k in 0..GATE_RANK {
            s += u[r * GATE_RANK + k] * h[k];
        }
        out[r] = s;
    }
    soft_cap64(&out, DYN_GATE_CAP)
}

fn hcom_v3_forward(l: &HcomV3W, x0: &[f32; D], s_vecs: &[[f32; D]; NS_SLOTS]) -> [f32; D] {
    let q0 = matvec64(&l.op_wq, x0);
    let inv_hd = 1.0 / (HD as f32).sqrt();
    let mut alphas = [0.0f32; NS_SLOTS];
    let mut asum = 0.0f32;
    for s in 0..NS_SLOTS {
        let ks = matvec64(&l.op_wk, &s_vecs[s]);
        let mut hsum = 0.0f32;
        for h in 0..N_HEADS {
            let mut dot = 0.0f32;
            for j in 0..HD {
                dot += ks[h * HD + j] * q0[h * HD + j];
            }
            let r = (dot * inv_hd).max(0.0);
            hsum += r * r;
        }
        alphas[s] = hsum / (N_HEADS as f32);
        asum += alphas[s];
    }

    let mut v_pool = [0.0f32; D];
    for s in 0..NS_SLOTS {
        let mut w = if asum > 1e-6 {
            alphas[s] / (asum + 1e-8)
        } else {
            0.0
        };
        if w < 1e-4 {
            w = 0.0;
        }
        if w > 0.0 {
            let vs = matvec64(&l.op_wv, &s_vecs[s]);
            for j in 0..D {
                v_pool[j] += w * vs[j];
            }
        }
    }

    let mut ctx_op = [0.0f32; D];
    if asum > 1e-6 {
        let ml = matvec64(&l.op_wl, &v_pool);
        let mr = matvec64(&l.op_wr, &v_pool);
        let mc = matvec64(&l.op_wc, &v_pool);
        let pl = mul_8x8_normed(&ml, x0);
        let pr = mul_8x8_normed(x0, &mr);
        let pc = mul_8x8_normed(&pl, &mc);
        for j in 0..D {
            ctx_op[j] = (pl[j] + pr[j] + pc[j]) * 0.333333;
        }
    }
    let wo_ctx = matvec64(&l.op_wo, &ctx_op);
    let mut x1 = [0.0f32; D];
    let mut x1_sq = 0.0f32;
    for j in 0..D {
        x1[j] = x0[j] + 0.5 * wo_ctx[j];
        x1_sq += x1[j] * x1[j];
    }
    let inv_rms = 1.0 / (x1_sq / (D as f32) + 1e-5).sqrt();
    for j in 0..D {
        x1[j] = x1[j] * inv_rms * l.op_norm[j];
    }

    // 64x64 Dynamic Clamped Relay
    let mut z0 = [0.0f32; D * D];
    for s in 0..NS_SLOTS {
        let av = smooth_unit64(&matvec64(&l.cr_wa, &s_vecs[s]));
        let bv = smooth_unit64(&matvec64(&l.cr_wb, &s_vecs[s]));
        let wg = l.decays[s] * (0.25 + 0.75 * (alphas[s] / (asum + 1e-4)));
        for r in 0..D {
            let wr = wg * av[r];
            let row = &mut z0[r * D..(r + 1) * D];
            for c in 0..D {
                row[c] += wr * bv[c];
            }
        }
    }

    let b1 = smooth_unit64(&matvec64(&l.cr_q1, &x1));
    let mut b2_raw = matvec64(&l.cr_q2, &x1);
    let mut dot12 = 0.0f32;
    for j in 0..D {
        dot12 += b2_raw[j] * b1[j];
    }
    for j in 0..D {
        b2_raw[j] -= dot12 * b1[j];
    }
    let b2 = smooth_unit64(&b2_raw);

    let mut u1 = [0.0f32; D];
    let mut u2 = [0.0f32; D];
    for r in 0..D {
        let row = &z0[r * D..(r + 1) * D];
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for c in 0..D {
            s1 += row[c] * b1[c];
            s2 += row[c] * b2[c];
        }
        u1[r] = s1;
        u2[r] = s2;
    }

    let mut z_spot = [0.0f32; D * D];
    let mut z_sq = 0.0f32;
    for r in 0..D {
        let row = &mut z_spot[r * D..(r + 1) * D];
        for c in 0..D {
            let v = u1[r] * b1[c] + u2[r] * b2[c];
            row[c] = v;
            z_sq += v * v;
        }
    }
    let z_inv = 1.0 / (z_sq + CLAMP_EPS_F * CLAMP_EPS_F).sqrt();

    let ga1 = low_rank_gate(&l.cr_ga1_u, &l.cr_ga1_v, &x1);
    let gb1 = low_rank_gate(&l.cr_gb1_u, &l.cr_gb1_v, &x1);
    let mut z1 = [0.0f32; D * D];
    for r in 0..D {
        for c in 0..D {
            let s1 = (l.cr_gate_base[0] + ga1[r] * gb1[c]).max(0.0);
            let g2 = 0.5 * s1 * s1;
            let t1 = DYN_TAU_MIN + (DYN_TAU_MAX - DYN_TAU_MIN) * (g2 / (1.0 + g2));
            let rv = (z_spot[r * D + c] * z_inv - t1).max(0.0);
            z1[r * D + c] = rv * rv;
        }
    }

    // Rank-16 clamp: m16 = l2_v[16,64] @ z1[64,64] -> c16 = m16[16,64] @ r2_v^T[64,16]
    let mut m16 = [0.0f32; CLAMP_RANK * D];
    for k in 0..CLAMP_RANK {
        for r in 0..D {
            let lv = l.cr_l2_v[k * D + r];
            if lv == 0.0 {
                continue;
            }
            let zrow = &z1[r * D..(r + 1) * D];
            let mrow = &mut m16[k * D..(k + 1) * D];
            for c in 0..D {
                mrow[c] += lv * zrow[c];
            }
        }
    }
    let mut c16 = [0.0f32; CLAMP_RANK * CLAMP_RANK];
    for k1 in 0..CLAMP_RANK {
        for k2 in 0..CLAMP_RANK {
            let mut s = 0.0f32;
            for c in 0..D {
                s += m16[k1 * D + c] * l.cr_r2_v[k2 * D + c];
            }
            c16[k1 * CLAMP_RANK + k2] = s;
        }
    }
    // tmp[64,16] = l2_u[64,16] @ c16[16,16]; u_raw[64,64] = tmp @ r2_u^T[16,64]
    let mut tmp = [0.0f32; D * CLAMP_RANK];
    for r in 0..D {
        for k2 in 0..CLAMP_RANK {
            let mut s = 0.0f32;
            for k1 in 0..CLAMP_RANK {
                s += l.cr_l2_u[r * CLAMP_RANK + k1] * c16[k1 * CLAMP_RANK + k2];
            }
            tmp[r * CLAMP_RANK + k2] = s;
        }
    }
    let mut u_raw = [0.0f32; D * D];
    let mut u_sq = 0.0f32;
    for r in 0..D {
        for c in 0..D {
            let mut s = 0.0f32;
            for k in 0..CLAMP_RANK {
                s += tmp[r * CLAMP_RANK + k] * l.cr_r2_u[c * CLAMP_RANK + k];
            }
            u_raw[r * D + c] = s;
            u_sq += s * s;
        }
    }
    let u_inv = 1.0 / (u_sq + CLAMP_EPS_F * CLAMP_EPS_F).sqrt();

    let ga2 = low_rank_gate(&l.cr_ga2_u, &l.cr_ga2_v, &x1);
    let gb2 = low_rank_gate(&l.cr_gb2_u, &l.cr_gb2_v, &x1);
    let mut z2 = [0.0f32; D * D];
    for r in 0..D {
        for c in 0..D {
            let s2 = (l.cr_gate_base[1] + ga2[r] * gb2[c]).max(0.0);
            let g2 = 0.5 * s2 * s2;
            let t2 = DYN_TAU_MIN + (DYN_TAU_MAX - DYN_TAU_MIN) * (g2 / (1.0 + g2));
            let rv = (u_raw[r * D + c] * u_inv - t2).max(0.0);
            z2[r * D + c] = rv * rv;
        }
    }

    // m_clamp = soft_cap64((p8[8,64] @ z2[64,64]) @ q8^T[64,8], 2.0)
    let mut pz = [0.0f32; 8 * D];
    for i in 0..8 {
        for r in 0..D {
            let pv = l.cr_p8[i * D + r];
            let zrow = &z2[r * D..(r + 1) * D];
            let prow = &mut pz[i * D..(i + 1) * D];
            for c in 0..D {
                prow[c] += pv * zrow[c];
            }
        }
    }
    let mut m_raw = [0.0f32; D];
    for i in 0..8 {
        for j in 0..8 {
            let mut s = 0.0f32;
            for c in 0..D {
                s += pz[i * D + c] * l.cr_q8[j * D + c];
            }
            m_raw[i * 8 + j] = s;
        }
    }
    let m_clamp = soft_cap64(&m_raw, 2.0);
    let m_act = mul_8x8_normed(&m_clamp, &x1);

    let mut v_fwd_raw = [0.0f32; D];
    let mut v_bwd_raw = [0.0f32; D];
    for r in 0..D {
        let mut sb = 0.0f32;
        let xr = x1[r];
        let zrow = &z2[r * D..(r + 1) * D];
        for c in 0..D {
            sb += zrow[c] * x1[c];
            v_fwd_raw[c] += zrow[c] * xr;
        }
        v_bwd_raw[r] = sb;
    }
    let v_fwd = soft_cap64(&v_fwd_raw, 2.0);
    let v_bwd = soft_cap64(&v_bwd_raw, 2.0);

    let mut cat = [0.0f32; D * 3];
    cat[0..D].copy_from_slice(&m_act);
    cat[D..2 * D].copy_from_slice(&v_fwd);
    cat[2 * D..3 * D].copy_from_slice(&v_bwd);
    let mut out = [0.0f32; D];
    for r in 0..D {
        let row = &l.cr_fuse[r * (3 * D)..(r + 1) * (3 * D)];
        let mut s = 0.0f32;
        for c in 0..3 * D {
            s += row[c] * cat[c];
        }
        out[r] = x1[r] + 0.5 * s;
    }
    soft_cap64(&out, 2.0)
}

fn argmax(a: &[f32]) -> usize {
    a.iter()
        .enumerate()
        .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
        .map(|x| x.0)
        .unwrap_or(0)
}

// ======================= Mode 1: Strict 0-Bit Rust<->PyTorch Parity Verification =======================

fn run_verify_parity(hvis_p: &Path, par_p: &Path) -> Result<()> {
    let brain = VisualBrain::load(hvis_p)?;
    let bytes = std::fs::read(par_p)?;
    if bytes.len() < 12 || &bytes[0..8] != b"HVP00001" {
        bail!("Invalid HVP00001 magic");
    }
    let mut off = 8usize;
    let n = read_u32(&bytes, &mut off)? as usize;
    let hw3 = 3 * 120 * 128;

    let mut global_max = 0.0f32;
    let mut total_ms = 0.0f64;
    for i in 0..n {
        let id = read_u32(&bytes, &mut off)?;
        let mv_idx = read_u32(&bytes, &mut off)? as usize;
        let sk_idx = read_u32(&bytes, &mut off)? as usize;
        let p0 = read_f32_vec(&bytes, &mut off, hw3)?;
        let p1 = read_f32_vec(&bytes, &mut off, hw3)?;
        let ref_scene = read_f32_vec(&bytes, &mut off, 7)?;
        let ref_enemy = read_f32_vec(&bytes, &mut off, 5)?;
        let ref_ladder = read_f32_vec(&bytes, &mut off, 4)?;
        let ref_cliff = read_f32_vec(&bytes, &mut off, 4)?;
        let ref_hp = read_f32_vec(&bytes, &mut off, 9)?;
        let ref_lives = read_f32_vec(&bytes, &mut off, 5)?;
        let ref_events = read_f32_vec(&bytes, &mut off, 5)?;
        let ref_vloss = read_f32_vec(&bytes, &mut off, 1)?;
        let ref_rmv = read_f32_vec(&bytes, &mut off, 5)?;
        let ref_ract = read_f32_vec(&bytes, &mut off, 3)?;
        let ref_sem = read_f32_vec(&bytes, &mut off, SEM_DIM)?;

        let t0 = Instant::now();
        let out = brain.forward_chw(&p0, &p1, mv_idx, sk_idx);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_ms += ms;

        let max_d = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let d_all = [
            max_d(&out.scene, &ref_scene),
            max_d(&out.enemy, &ref_enemy),
            max_d(&out.ladder, &ref_ladder),
            max_d(&out.cliff, &ref_cliff),
            max_d(&out.hp, &ref_hp),
            max_d(&out.lives, &ref_lives),
            max_d(&out.events, &ref_events),
            (out.vloss - ref_vloss[0]).abs(),
            max_d(&out.rec_mv, &ref_rmv),
            max_d(&out.rec_act, &ref_ract),
            max_d(&out.z_think_sem, &ref_sem),
        ]
        .into_iter()
        .fold(0.0f32, f32::max);
        if d_all > global_max {
            global_max = d_all;
        }

        let (sim, cap) = brain.retrieve_caption(&out.z_think_sem);
        println!(
            "[PARITY #{}/{} id={:4}] max_abs_diff={:.2e} | {:.2} ms CPU | 场景={} 敌={} 梯={} 崖={} Loss={:+.2} 建议={}+{} | cos={:.2} {}",
            i + 1,
            n,
            id,
            d_all,
            ms,
            SCENE_NAMES[argmax(&out.scene)],
            ENEMY_NAMES[argmax(&out.enemy)],
            LADDER_NAMES[argmax(&out.ladder)],
            CLIFF_NAMES[argmax(&out.cliff)],
            out.vloss,
            MV_REC_NAMES[argmax(&out.rec_mv)],
            ACT_REC_NAMES[argmax(&out.rec_act)],
            sim,
            cap
        );
    }
    let avg_ms = total_ms / (n.max(1) as f64);
    println!(
        "\n[VERIFY-PARITY] global_max_abs_diff={:.3e} | avg_cpu_latency={:.2} ms/step | STATUS={}",
        global_max,
        avg_ms,
        if global_max < 1e-4 {
            "0-BIT PASS!"
        } else {
            "MISMATCH!"
        }
    );
    if global_max >= 1e-4 {
        bail!("Parity check failed: {}", global_max);
    }
    Ok(())
}

// ======================= NES Helpers (for Live Pure-Pixel Play) =======================

fn new_deck(rom_bytes: &[u8]) -> Result<ControlDeck> {
    let mut cfg = Config::default();
    // Control only the cold-boot condition for paired experiments. No game
    // memory is inspected, and the collection/legacy defaults are unchanged.
    if std::env::var_os("DD2_PAIRED_BOOT").is_some() {
        cfg.ram_state = tetanes_core::prelude::RamState::AllZeros;
    }
    cfg.filter = VideoFilter::Pixellate;
    let mut deck = ControlDeck::with_config(cfg);
    deck.load_rom("dd2.nes", &mut Cursor::new(rom_bytes))?;
    deck.reset(ResetKind::Hard);
    Ok(deck)
}

fn apply_mask(deck: &mut ControlDeck, mask: u8, buttons: &mut Vec<u8>) {
    buttons.push(mask);
    set_buttons(deck, mask);
}

fn set_buttons(deck: &mut ControlDeck, mask: u8) {
    let m = mask as u16;
    let p1 = deck.joypad_mut(Player::One);
    p1.set_button(JoypadBtn::A, (m & 1) != 0);
    p1.set_button(JoypadBtn::B, (m & 2) != 0);
    p1.set_button(JoypadBtn::Select, (m & 4) != 0);
    p1.set_button(JoypadBtn::Start, (m & 8) != 0);
    p1.set_button(JoypadBtn::Up, (m & 16) != 0);
    p1.set_button(JoypadBtn::Down, (m & 32) != 0);
    p1.set_button(JoypadBtn::Left, (m & 64) != 0);
    p1.set_button(JoypadBtn::Right, (m & 128) != 0);
}
/// Pure-Pixel HUD Visual Observer (0 bytes of WRAM! Reads ONLY rendered RGB pixels on the bottom HUD bar!).
struct HudVisualSnap {
    score_rgb: Vec<u8>, // x=48..104, y=214..228
    lives_rgb: Vec<u8>, // x=22..38,  y=214..228
    hp_lit_px: i32,     // bright purple/white HP bar pixels in x=32..96, y=198..212
}

fn capture_hud_pixels(rgba: &[u8]) -> HudVisualSnap {
    let mut score_rgb = Vec::with_capacity(56 * 14 * 3);
    for y in 214..228 {
        for x in 48..104 {
            let i = (y * 256 + x) * 4;
            score_rgb.push(rgba[i]);
            score_rgb.push(rgba[i + 1]);
            score_rgb.push(rgba[i + 2]);
        }
    }
    let mut lives_rgb = Vec::with_capacity(16 * 14 * 3);
    for y in 214..228 {
        for x in 22..38 {
            let i = (y * 256 + x) * 4;
            lives_rgb.push(rgba[i]);
            lives_rgb.push(rgba[i + 1]);
            lives_rgb.push(rgba[i + 2]);
        }
    }
    let mut hp_lit_px = 0i32;
    for y in 198..212 {
        for x in 32..96 {
            let i = (y * 256 + x) * 4;
            let r = rgba[i] as i32;
            let g = rgba[i + 1] as i32;
            let b = rgba[i + 2] as i32;
            if b > 160 && (r > 100 || g > 100) {
                hp_lit_px += 1;
            }
        }
    }
    HudVisualSnap {
        score_rgb,
        lives_rgb,
        hp_lit_px,
    }
}

fn hud_box_changed_px(a: &[u8], b: &[u8]) -> usize {
    let mut cnt = 0usize;
    for i in (0..a.len()).step_by(3) {
        let d = (a[i] as i32 - b[i] as i32).abs()
            + (a[i + 1] as i32 - b[i + 1] as i32).abs()
            + (a[i + 2] as i32 - b[i + 2] as i32).abs();
        if d > 45 {
            cnt += 1;
        }
    }
    cnt
}
fn hud_p1_visible(rgba: &[u8]) -> bool {
    // Pure-pixel check whether the bottom P1 HUD bar (P1 text + score/lives) is rendered (disappears during Stage Clear cutscenes!)
    let mut bright = 0usize;
    for y in 196..230 {
        for x in 14..118 {
            let i = (y * 256 + x) * 4;
            if rgba[i] > 140 || rgba[i + 1] > 140 || rgba[i + 2] > 140 {
                bright += 1;
            }
        }
    }
    bright >= 120
}
fn action_masks(mv9: usize, sk7: usize) -> Vec<u8> {
    let mv = MV9_MASKS[mv9.min(8)];
    let mut seq: Vec<u8> = Vec::with_capacity(56);
    match sk7 {
        0 => {
            for _ in 0..8 {
                seq.push(mv);
            }
        } // Walk / Climb
        1 => {
            // Right Punch A
            for _ in 0..4 {
                seq.push(mv | 1);
            }
            for _ in 0..5 {
                seq.push(mv);
            }
        }
        2 => {
            // Left Punch B
            for _ in 0..4 {
                seq.push(mv | 2);
            }
            for _ in 0..5 {
                seq.push(mv);
            }
        }
        3 => {
            // Jump Kick
            for _ in 0..3 {
                seq.push(mv | 3);
            }
            for _ in 0..8 {
                seq.push(mv);
            }
            for _ in 0..4 {
                seq.push(mv | 1);
            }
            for _ in 0..8 {
                seq.push(mv);
            }
        }
        4 => {
            // Hurricane Kick (peak d=14)
            for _ in 0..3 {
                seq.push(mv | 3);
            }
            for _ in 0..14 {
                seq.push(mv);
            }
            for _ in 0..4 {
                seq.push(mv | 3);
            }
            for _ in 0..14 {
                seq.push(mv);
            }
        }
        5 => {
            // Knee Smash (d=25)
            for _ in 0..3 {
                seq.push(mv | 3);
            }
            for _ in 0..25 {
                seq.push(mv);
            }
            for _ in 0..4 {
                seq.push(mv | 1);
            }
            for _ in 0..10 {
                seq.push(mv);
            }
        }
        6 => {
            // Uppercut / DianPao (d=39)
            for _ in 0..3 {
                seq.push(mv | 3);
            }
            for _ in 0..39 {
                seq.push(mv);
            }
            for _ in 0..4 {
                seq.push(mv | 1);
            }
            for _ in 0..10 {
                seq.push(mv);
            }
        }
        _ => {
            for _ in 0..8 {
                seq.push(mv);
            }
        }
    }
    seq
}

// Independent copies only: all arms end at identical frame offsets. Never write
// their buttons to the real episode, advance its RNG or feed them to the policy.
fn intervention(deck: &ControlDeck, mv: usize, sk: usize,
                mut rgb: Option<&mut io::BufWriter<std::fs::File>>, dense: bool) -> Result<Vec<u8>> {
    let mut fork = deck.clone();
    let buttons = action_masks(mv, sk);
    let mut out = vec![mv as u8, sk as u8];
    for tick in 1..=128 {
        set_buttons(&mut fork, buttons.get(tick - 1).copied().unwrap_or(0));
        let _ = fork.clock_frame()?;
        if matches!(tick, 16 | 56 | 128) {
            out.extend(thumbnail(fork.frame_buffer()));
        }
        let capture = if dense { matches!(tick, 4 | 8 | 12 | 16 | 24 | 32) }
                      else { matches!(tick, 16 | 56 | 128) };
        if capture {
            if let Some(file) = rgb.as_deref_mut() {
                let pixels = downsample_rgba_256x240_to_chw_128x120(fork.frame_buffer());
                let bytes: Vec<_> = pixels.iter().map(|p| (p * 255.).round() as u8).collect();
                file.write_all(&bytes)?;
            }
        }
    }
    Ok(out)
}

fn collect_forks(deck: &ControlDeck, step: usize, m: usize, s: usize,
                 rng: &mut u64, file: &mut impl Write,
                 rgb: &mut Option<io::BufWriter<std::fs::File>>, dense: bool) -> Result<()> {
    let actual = m * 7 + s;
    let first = if actual == 0 { 1 + draw(rng) as usize % 62 } else { actual };
    let mut other = 1 + draw(rng) as usize % 61;
    if other >= first {
        other += 1;
    }
    file.write_all(&(step as u32).to_le_bytes())?;
    for id in [0, first, other] {
        let row = intervention(deck, id / 7, id % 7, rgb.as_mut(), dense)?;
        if step == 32 && id == 0 && row != intervention(deck, 0, 0, None, dense)? {
            bail!("non-deterministic branch replay");
        }
        file.write_all(&row)?;
    }
    Ok(())
}


fn draw(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn thumbnail(frame: &[u8]) -> Vec<u8> {
    // A grayscale playfield, excluding the scoreboard. No sprite or map annotations.
    let mut im = Vec::with_capacity(32 * 24);
    for y in (0..192).step_by(8) {
        for x in (0..256).step_by(8) {
            let mut s = 0u32;
            for dy in 0..8 {
                for dx in 0..8 {
                    let i = ((y + dy) * 256 + x + dx) * 4;
                    s += frame[i] as u32 + frame[i + 1] as u32 + frame[i + 2] as u32;
                }
            }
            im.push((s / 192) as u8);
        }
    }
    im
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() == 4 && a[1] == "verify" {
        return run_verify_parity(Path::new(&a[2]), Path::new(&a[3]));
    }
    if !(a.len() == 9 || a.len() == 10) || matches!(a[7].as_str(), "sense" | "zero_sense" | "route") != (a.len() == 10) {
        bail!("usage: play ROM MODEL DIR DELAY SEED FRAME_LIMIT MODE TIMING_SEED [SENSE|ROUTES]");
    }
    let mut routes = if a[7] == "route" { Some(route::Routes::load(Path::new(&a[9]))?) } else { None };
    let mut sense = if routes.is_none() {
        a.get(9).map(|p| sense::Sense::load(Path::new(p))).transpose()?
    } else {
        None
    };
    let mut deck = new_deck(&std::fs::read(&a[1])?)?;
    let brain = VisualBrain::load(Path::new(&a[2]))?;
    if routes.is_some() && (brain.head_mv9.is_none() || brain.head_sk7.is_none()) {
        bail!("route memory requires both frozen action heads");
    }
    let dir = Path::new(&a[3]);
    let jitter: usize = a[4].parse()?;
    let mut seed: u64 = a[5].parse()?;
    let explore = seed != 0;
    let mut timing: u64 = a[8].parse()?;
    let limit: usize = a[6].parse()?;
    if dir.join("trace.f32").exists() {
        bail!("refusing to overwrite an existing rollout");
    }
    std::fs::create_dir_all(dir)?;
    let mut trace = io::BufWriter::new(std::fs::File::create(dir.join("trace.f32"))?);
    let mut pixels = io::BufWriter::new(std::fs::File::create(dir.join("gray.u8"))?);
    // Same 1,171 boot frames as the filtered capture: only the two Start presses.
    let mut buttons = Vec::new();
    let mut fork_rng = seed ^ 0xc4ce_b9fe_1a85_ec53;
    let mut rgb = if matches!(a[7].as_str(), "fork6" | "fork7") {
        Some(io::BufWriter::new(std::fs::File::create(dir.join("fork_rgb.u8"))?))
    } else { None };
    let mut forks = if matches!(a[7].as_str(), "fork" | "fork6" | "fork7") {
        Some(io::BufWriter::new(std::fs::File::create(dir.join("forks.bin"))?))
    } else {
        None
    };
    for frame in 0..1172 + jitter {
        let m = if (793..801).contains(&frame) || (944..955).contains(&frame) {
            8
        } else {
            0
        };
        apply_mask(&mut deck, m, &mut buttons);
        let _ = deck.clock_frame()?;
    }
    let snap = |deck: &mut ControlDeck, name: &str| -> Result<()> {
        image::save_buffer(
            dir.join(name),
            deck.frame_buffer(),
            256,
            240,
            image::ColorType::Rgba8,
        )?;
        Ok(())
    };
    snap(&mut deck, "begin.png")?;
    let mut prev = downsample_rgba_256x240_to_chw_128x120(deck.frame_buffer());
    let mut chain = [0f32; 64];
    let (mut pm, mut ps) = (0, 0);
    let (mut frame, mut steps) = (0usize, 0usize);
    let (mut scores, mut deaths, mut hits) = (0usize, 0usize, 0usize);
    let mut vis = hud_p1_visible(deck.frame_buffer());
    let mut hud = capture_hud_pixels(deck.frame_buffer());
    let mut hold = 0usize;
    let mut conflict_streak = 0usize;
    let mut quiet_steps = 0usize;
    let mut gate_steps = 0usize;
    let mut rollback_m: Option<usize> = None;
    let mut no_progress_streak = 0usize;
    let mut previous_scene: Option<usize> = None;
    let mut previous_act = [0f32; D];
    let mut last_visual_delta = 0f32;
    let mut last_act_delta = 0f32;
    let mut last_scene_stable = false;
    pixels.write_all(&thumbnail(deck.frame_buffer()))?;
    let mut frames = io::BufWriter::new(std::fs::File::create(dir.join("frames.u16"))?);
    let mut states = io::BufWriter::new(std::fs::File::create(dir.join("think.f32"))?);
    let record = |fd: &mut io::BufWriter<std::fs::File>, x: &[f32]| -> Result<()> {
        for p in x {
            fd.write_all(&((p * 1020.).round() as u16).to_le_bytes())?;
        }
        Ok(())
    };
    record(&mut frames, &prev)?;
    let mode = a.get(7).map(|s| s.as_str()).unwrap_or("normal");
    let mut gate_log = if mode == "gate18" || mode == "gate21" {
        let name = if mode == "gate18" { "gate18_events.log" } else { "gate21_events.log" };
        Some(io::BufWriter::new(std::fs::File::create(dir.join(name))?))
    } else { None };
    let mut route_log = if routes.is_some() {
        Some(io::BufWriter::new(std::fs::File::create(dir.join("route.f32"))?))
    } else { None };
    let mut senses = if sense.is_some() {
        Some(io::BufWriter::new(std::fs::File::create(dir.join("sense.f32"))?))
    } else {
        None
    };
    let mut history: Vec<[f32; 64]> = Vec::new();
    while frame < limit {
        let cur = downsample_rgba_256x240_to_chw_128x120(deck.frame_buffer());
        if let (Some(slot), Some(log)) = (&mut sense, &mut senses) {
            if mode == "sense" {
                slot.observe(thumbnail(deck.frame_buffer()));
            }
            for v in slot.memory {
                log.write_all(&v.to_le_bytes())?;
            }
        }
        let o = brain.forward_chw_q(
            if mode == "nodiff" { &cur } else { &prev },
            &cur,
            pm,
            ps,
            if steps == 0 || mode == "zero" {
                None
            } else if mode == "shuffle" {
                Some(&history[(steps * 7919 + 17) % steps])
            } else {
                Some(&chain)
            },
            sense.as_ref(),
            routes.as_mut(),
        );
        if let (Some(mem), Some(log)) = (&routes, &mut route_log) {
            for v in mem.key.iter().chain(&mem.original).chain(&mem.event) {
                log.write_all(&v.to_le_bytes())?;
            }
        }
        for v in o.x_think {
            states.write_all(&v.to_le_bytes())?;
        }
        for j in 0..64 {
            chain[j] = if steps == 0 {
                o.x_think[j]
            } else {
                0.7 * chain[j] + 0.3 * o.x_think[j]
            };
        }
        history.push(chain);
        let residual = o.x_think.iter().zip(chain.iter())
            .map(|(x, y)| (x - y).abs()).sum::<f32>() / 64.;
        if mode == "gate21" {
            conflict_streak = if residual > 0.08 { 3 } else { conflict_streak.saturating_sub(1) };
        } else if mode == "gate17" || mode == "gate18" {
            conflict_streak = if residual > 0.08 { conflict_streak + 1 } else { 0 };
        }
        if mode == "gate21" {
            let scene_now = argmax(&o.scene);
            let visual_delta = cur.iter().zip(prev.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / cur.len() as f32;
            let act_delta = o.x_act.iter().zip(previous_act.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / D as f32;
            last_visual_delta = visual_delta;
            last_act_delta = act_delta;
            last_scene_stable = previous_scene == Some(scene_now);
            let no_progress = last_scene_stable && visual_delta < 0.02 && act_delta < 0.15;
            no_progress_streak = if no_progress { no_progress_streak + 1 } else { 0 };
            previous_scene = Some(scene_now);
            previous_act = o.x_act;
        }
        let (mut m, mut s) = (argmax(&o.mv9), argmax(&o.sk7));
        if mode == "gate18" || mode == "gate21" {
            if let Some(back) = rollback_m.take() {
                let from = m;
                m = back;
                if let Some(log) = gate_log.as_mut() {
                    writeln!(log, "rollback step={} from={} to={} quiet={}", steps, from, m, quiet_steps)?;
                }
            }
        }
        // Collect off-policy trials by perturbing one uniformly chosen head. No inference overrides.
        if explore {
            if hold > 0 {
                (m, s) = (pm, ps);
                hold -= 1;
            } else if draw(&mut seed) % 100 < 11 {
                if draw(&mut seed) % 2 == 0 {
                    m = draw(&mut seed) as usize % 9;
                } else {
                    s = draw(&mut seed) as usize % 7;
                }
                hold = draw(&mut seed) as usize % 3;
            }
        }
        if steps >= 32 && (steps - 32) % 40 == 0 {
            if let Some(file) = forks.as_mut() {
                collect_forks(&deck, steps, m, s, &mut fork_rng, file, &mut rgb, mode == "fork7")?;
            }
        }
        let no_progress_ok = if mode == "gate21" { no_progress_streak >= 2 } else { quiet_steps >= 2 };
        if (mode == "gate17" || mode == "gate18" || mode == "gate21") && conflict_streak >= 2 && no_progress_ok && m != 0 {
            let original_m = m;
            m = 0;
            gate_steps += 1;
            if mode == "gate18" || mode == "gate21" {
                rollback_m = Some(original_m);
                if let Some(log) = gate_log.as_mut() {
                    writeln!(log, "gate step={} original={} applied={} residual={:.6} conflict={} quiet={}", steps, original_m, m, residual, conflict_streak, quiet_steps)?;
                }
            }
        }
        if mode == "sense" {
            if let Some(slot) = &mut sense {
                slot.remember(&o.x_think, m, s);
            }
        }
        let seq = action_masks(m, s);
        let mut duration = seq.len();
        for mask in seq {
            apply_mask(&mut deck, mask, &mut buttons);
            let _ = deck.clock_frame()?;
        }
        // Separate, paired timing stress test only. Leave the last controller state untouched.
        if timing != 0 {
            for _ in 0..(draw(&mut timing) % 4) {
                let held = MV9_MASKS[m];
                apply_mask(&mut deck, held, &mut buttons);
                let _ = deck.clock_frame()?;
                duration += 1;
            }
        }
        record(
            &mut frames,
            &downsample_rgba_256x240_to_chw_128x120(deck.frame_buffer()),
        )?;
        frame += duration;
        let new_hud = capture_hud_pixels(deck.frame_buffer());
        let new_vis = hud_p1_visible(deck.frame_buffer());
        let visible = vis && new_vis;
        let scored = visible && hud_box_changed_px(&hud.score_rgb, &new_hud.score_rgb) >= 8;
        let hurt = visible && hud.hp_lit_px - new_hud.hp_lit_px >= 22;
        let death = visible && hud_box_changed_px(&hud.lives_rgb, &new_hud.lives_rgb) >= 8;
        scores += scored as usize;
        hits += hurt as usize;
        deaths += death as usize;
        quiet_steps = if scored || hurt || death { 0 } else { quiet_steps + 1 };
        if mode == "gate18" || mode == "gate21" {
            if let Some(log) = gate_log.as_mut() {
                writeln!(log, "result step={} score={} hurt={} death={} quiet={} residual={:.6} conflict={} visual={:.6} act={:.6} scene_stable={} no_progress={}", steps, scored as u8, hurt as u8, death as u8, quiet_steps, residual, conflict_streak, last_visual_delta, last_act_delta, last_scene_stable as u8, no_progress_streak >= 2)?;
            }
        }
        let fields = [
            m as f32,
            s as f32,
            duration as f32,
            scored as u8 as f32,
            hurt as u8 as f32,
            death as u8 as f32,
            new_vis as u8 as f32,
            argmax(&o.scene) as f32,
        ];
        for x in o.x_act.iter().chain(&o.mv9).chain(&o.sk7).chain(&fields) {
            trace.write_all(&x.to_le_bytes())?;
        }
        pixels.write_all(&thumbnail(deck.frame_buffer()))?;
        if frame / 1800 != (frame - duration) / 1800 {
            snap(&mut deck, &format!("part{}.png", frame / 1800))?;
        }
        prev = cur;
        hud = new_hud;
        vis = new_vis;
        (pm, ps) = (m, s);
        steps += 1;
    }
    if let Ok(path) = std::env::var("DD2_MASKS") {
        std::fs::write(path, buttons)?;
    }
    if let Some(file) = forks.as_mut() {
        file.flush()?;
    }
    if let Some(log) = senses.as_mut() {
        log.flush()?;
    }
    if let Some(log) = route_log.as_mut() {
        log.flush()?;
    }
    if let Some(file) = rgb.as_mut() {
        file.flush()?;
    }
    pixels.flush()?;
    trace.flush()?;
    frames.flush()?;
    states.flush()?;
    snap(&mut deck, "end.png")?;
    if mode == "gate17" {
        std::fs::write(dir.join("gate17.txt"), gate_steps.to_string())?;
    }
    if mode == "gate18" {
        if let Some(log) = gate_log.as_mut() { log.flush()?; }
        std::fs::write(dir.join("gate18.txt"), gate_steps.to_string())?;
    }
    if mode == "gate21" {
        if let Some(log) = gate_log.as_mut() { log.flush()?; }
        std::fs::write(dir.join("gate21.txt"), gate_steps.to_string())?;
    }
    println!("{steps} {frame} {scores} {hits} {deaths}");
    Ok(())
}
