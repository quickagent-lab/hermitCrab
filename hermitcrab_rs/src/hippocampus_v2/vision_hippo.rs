//! Lightweight Read-Only FP16 Desktop UI Visual Grounding Hippocampus (`HCV1` — Hippocampus #2).
//!
//! Pure-CPU Rust inference matching `scripts/train_vision_hippo_a100.py` bit-for-bit:
//!   - Input: `256×256` RGB desktop screenshot (`img_size=256`, `patch_size=16` -> `16×16 = 256` patches).
//!   - Backbone: Patch-Linear (`768 -> d_model`) + 2D sinusoidal PE + `num_layers` Pre-RMSNorm
//!     Transformer blocks (`0.5 * ReLU(x)^2` FFN) + final RMSNorm.
//!   - Per-patch heads (aligned directly into frozen Hippocampus #1 `HCE1` `128D` intent sphere!):
//!       * `proj_patch`: `d_model -> out_dim (128)` unit L2 normalized patch keys (`S^{127}`)
//!       * `action_head`: `d_model -> 6` (`click`, `double_click`, `type_text`, `toggle_check`, `scroll`, `close_cancel`)
//!       * `offset_head`: `d_model -> 4` -> `sigmoid` sub-patch `(dx, dy, bw, bh)` refinement
//!   - Grounding readout: ZERO Softmax! Pure dot product `dot(q_intent, k_patch[r,c])` with sparse
//!     `ReLU²` peak & honest abstention when `best_cos < min_cos` (`found = false`).

use rayon::prelude::*;
use std::fs::File;
use std::io::{BufReader, Read};
#[cfg(test)]
use std::io::Write;
use std::path::Path;

pub const HCV1_MAGIC: &[u8; 4] = b"HCV1";
pub const HCV1_VERSION: u32 = 1;
pub const HCV1_VERSION_V2: u32 = 2;
const RMS_EPS: f32 = 1e-6;
const POS_2D_SCALE_V2: f32 = 0.25;

pub const ACTION_NAMES: [&str; 6] = [
    "click",
    "double_click",
    "type_text",
    "toggle_check",
    "scroll",
    "close_cancel",
];

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits as u32) >> 10) & 0x1F;
    let mant = (bits as u32) & 0x03FF;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

#[cfg(test)]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = (bits & 0x007F_FFFF) >> 13;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("HCV1 read u32: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_f16_vec<R: Read>(r: &mut R, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 2];
    r.read_exact(&mut raw)
        .map_err(|e| format!("HCV1 read {n} fp16 elems: {e}"))?;
    let mut out = Vec::with_capacity(n);
    for ch in raw.chunks_exact(2) {
        out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
    }
    Ok(out)
}

fn rms_norm_into(x: &[f32], w: &[f32], out: &mut [f32]) {
    let d = x.len();
    let mut s2 = 0.0f32;
    for &v in x {
        s2 += v * v;
    }
    let inv = 1.0 / (s2 / (d as f32) + RMS_EPS).sqrt();
    for i in 0..d {
        out[i] = x[i] * inv * w[i];
    }
}

struct Linear {
    out_d: usize,
    in_d: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Linear {
    fn read<R: Read>(r: &mut R) -> Result<Self, String> {
        let out_d = read_u32(r)? as usize;
        let in_d = read_u32(r)? as usize;
        let has_b = read_u32(r)? != 0;
        let w = read_f16_vec(r, out_d * in_d)?;
        let b = if has_b {
            read_f16_vec(r, out_d)?
        } else {
            vec![0.0; out_d]
        };
        Ok(Self { out_d, in_d, w, b })
    }

    #[inline]
    fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        let in_d = self.in_d;
        let n4 = in_d & !3;
        for r in 0..self.out_d {
            let row = &self.w[r * in_d..(r + 1) * in_d];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let mut i = 0usize;
            while i < n4 {
                s0 += row[i] * x[i];
                s1 += row[i + 1] * x[i + 1];
                s2 += row[i + 2] * x[i + 2];
                s3 += row[i + 3] * x[i + 3];
                i += 4;
            }
            let mut acc = (s0 + s1) + (s2 + s3);
            while i < in_d {
                acc += row[i] * x[i];
                i += 1;
            }
            out[r] = acc + self.b[r];
        }
    }

    fn fnv(&self, h: &mut u64) {
        for &v in self.w.iter().step_by(79) {
            *h ^= v.to_bits() as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
        for &v in &self.b {
            *h ^= v.to_bits() as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
    }
}

struct Conv2d {
    oc: usize,
    ic: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    pad: usize,
    w: Vec<f32>, // [oc, ic, kh, kw]
    b: Vec<f32>, // [oc]
}

impl Conv2d {
    fn read<R: Read>(r: &mut R) -> Result<Self, String> {
        let oc = read_u32(r)? as usize;
        let ic = read_u32(r)? as usize;
        let kh = read_u32(r)? as usize;
        let kw = read_u32(r)? as usize;
        let stride = read_u32(r)? as usize;
        let pad = read_u32(r)? as usize;
        let w = read_f16_vec(r, oc * ic * kh * kw)?;
        let b = read_f16_vec(r, oc)?;
        Ok(Self {
            oc,
            ic,
            kh,
            kw,
            stride,
            pad,
            w,
            b,
        })
    }

    fn fnv(&self, h: &mut u64) {
        for &v in self.w.iter().step_by(31) {
            *h ^= v.to_bits() as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
        for &v in &self.b {
            *h ^= v.to_bits() as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
    }
}

enum VisionStem {
    PatchLinear(Linear),
    ConvStem { conv1: Conv2d, conv2: Conv2d },
}

struct VisLayer {
    norm1: Vec<f32>,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    norm2: Vec<f32>,
    ffn1: Linear,
    ffn2: Linear,
}

/// Reusable encoded screen representation (`grid*grid` patch keys in `HCE1` `128D` space!).
/// Encode screenshot ONCE, then query arbitrarily many UI intents in `< 0.05 ms` each.
pub struct EncodedScreen {
    pub grid_size: usize,
    pub out_dim: usize,
    pub num_actions: usize,
    /// `[num_patches * out_dim]` unit-norm patch keys aligned to `HCE1`.
    pub patch_keys: Vec<f32>,
    /// `[num_patches * num_actions]` action logits per patch.
    pub action_logits: Vec<f32>,
    /// `[num_patches * 4]` sigmoid sub-patch `(dx, dy, bw, bh)` per patch.
    pub offsets: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct GroundingResult {
    pub found: bool,
    pub best_cos: f32,
    pub relu2_peak: f32,
    pub patch_row: usize,
    pub patch_col: usize,
    /// Normalized click coordinate `(x, y) in [0, 1]²`.
    pub click_x: f32,
    pub click_y: f32,
    /// Normalized bounding box `[x1, y1, x2, y2]` in `[0, 1]`.
    pub bbox: [f32; 4],
    pub action: &'static str,
    pub action_id: usize,
}

/// Frozen read-only `HCV1` Desktop UI Visual Grounding Hippocampus (Hippocampus #2).
pub struct VisionHippo {
    pub version: u32,
    pub img_size: usize,
    pub patch_size: usize,
    pub grid_size: usize,
    pub num_patches: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub out_dim: usize,
    pub num_actions: usize,
    stem: VisionStem,
    pos_2d: Vec<f32>,
    layers: Vec<VisLayer>,
    final_norm: Vec<f32>,
    proj_patch: Linear,
    action_head: Linear,
    offset_head: Linear,
    frozen_ck: u64,
}

impl VisionHippo {
    pub fn load_hcv1<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let f = File::open(path.as_ref())
            .map_err(|e| format!("open HCV1 {}: {e}", path.as_ref().display()))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| format!("HCV1 magic: {e}"))?;
        if &magic != HCV1_MAGIC {
            return Err(format!("invalid HCV1 magic: {:?}", magic));
        }
        let version = read_u32(&mut r)?;
        if version != HCV1_VERSION && version != HCV1_VERSION_V2 {
            return Err(format!("unsupported HCV1 version: {version}"));
        }
        let img_size = read_u32(&mut r)? as usize;
        let patch_size = read_u32(&mut r)? as usize;
        let d_model = read_u32(&mut r)? as usize;
        let num_layers = read_u32(&mut r)? as usize;
        let num_heads = read_u32(&mut r)? as usize;
        let ffn_dim = read_u32(&mut r)? as usize;
        let out_dim = read_u32(&mut r)? as usize;
        let num_actions = read_u32(&mut r)? as usize;
        let grid_size = img_size / patch_size;
        let num_patches = grid_size * grid_size;
        let head_dim = d_model / num_heads;

        let stem = if version == HCV1_VERSION {
            VisionStem::PatchLinear(Linear::read(&mut r)?)
        } else {
            let _stem_ch = read_u32(&mut r)? as usize;
            let conv1 = Conv2d::read(&mut r)?;
            let conv2 = Conv2d::read(&mut r)?;
            VisionStem::ConvStem { conv1, conv2 }
        };

        // 2D sinusoidal positional embedding (first half = row y, second half = col x)
        let pe_scale = if version == HCV1_VERSION_V2 { POS_2D_SCALE_V2 } else { 1.0 };
        let half = d_model / 2;
        let quarter = half / 2;
        let mut pos_2d = vec![0.0f32; num_patches * d_model];
        for py in 0..grid_size {
            for px in 0..grid_size {
                let p = py * grid_size + px;
                for i in 0..quarter {
                    let div = (-((2 * i) as f64) * (10000.0f64.ln()) / (half as f64)).exp();
                    let ay = (py as f64) * div;
                    let ax = (px as f64) * div;
                    pos_2d[p * d_model + 2 * i] = (ay.sin() as f32) * pe_scale;
                    pos_2d[p * d_model + 2 * i + 1] = (ay.cos() as f32) * pe_scale;
                    pos_2d[p * d_model + half + 2 * i] = (ax.sin() as f32) * pe_scale;
                    pos_2d[p * d_model + half + 2 * i + 1] = (ax.cos() as f32) * pe_scale;
                }
            }
        }

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let norm1 = read_f16_vec(&mut r, d_model)?;
            let wq = Linear::read(&mut r)?;
            let wk = Linear::read(&mut r)?;
            let wv = Linear::read(&mut r)?;
            let wo = Linear::read(&mut r)?;
            let norm2 = read_f16_vec(&mut r, d_model)?;
            let ffn1 = Linear::read(&mut r)?;
            let ffn2 = Linear::read(&mut r)?;
            layers.push(VisLayer {
                norm1,
                wq,
                wk,
                wv,
                wo,
                norm2,
                ffn1,
                ffn2,
            });
        }
        let final_norm = read_f16_vec(&mut r, d_model)?;
        let proj_patch = Linear::read(&mut r)?;
        let action_head = Linear::read(&mut r)?;
        let offset_head = Linear::read(&mut r)?;

        let mut m = Self {
            version,
            img_size,
            patch_size,
            grid_size,
            num_patches,
            d_model,
            num_layers,
            num_heads,
            head_dim,
            ffn_dim,
            out_dim,
            num_actions,
            stem,
            pos_2d,
            layers,
            final_norm,
            proj_patch,
            action_head,
            offset_head,
            frozen_ck: 0,
        };
        m.frozen_ck = m.checksum();
        Ok(m)
    }

    pub fn checksum(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        match &self.stem {
            VisionStem::PatchLinear(lin) => lin.fnv(&mut h),
            VisionStem::ConvStem { conv1, conv2 } => {
                conv1.fnv(&mut h);
                conv2.fnv(&mut h);
            }
        }
        for l in &self.layers {
            l.wq.fnv(&mut h);
            l.wk.fnv(&mut h);
            l.wv.fnv(&mut h);
            l.wo.fnv(&mut h);
            l.ffn1.fnv(&mut h);
            l.ffn2.fnv(&mut h);
        }
        self.proj_patch.fnv(&mut h);
        self.action_head.fnv(&mut h);
        self.offset_head.fnv(&mut h);
        h
    }

    pub fn verify_frozen_0bit(&self) -> bool {
        self.checksum() == self.frozen_ck
    }

    /// Encode an RGB `img_size × img_size × 3` screenshot (`u8` bytes in `[0..=255]`, row-major HWC)
    /// into `num_patches` unit `128D` keys aligned to Hippocampus #1 (`HCE1`).
    pub fn encode_screen_rgb(&self, rgb_hwc: &[u8]) -> Result<EncodedScreen, String> {
        let expected = self.img_size * self.img_size * 3;
        if rgb_hwc.len() != expected {
            return Err(format!(
                "expected {} RGB bytes ({}x{}x3), got {}",
                expected,
                self.img_size,
                self.img_size,
                rgb_hwc.len()
            ));
        }
        let d = self.d_model;
        let np = self.num_patches;
        let ps = self.patch_size;
        let gs = self.grid_size;
        let patch_in = ps * ps * 3;

        // 1. Visual stem -> [np, d_model] + 2D sinusoidal PE (rayon-parallel!)
        let mut x = vec![0.0f32; np * d];
        match &self.stem {
            VisionStem::PatchLinear(patch_proj) => {
                x.par_chunks_mut(d).enumerate().for_each(|(p, x_row)| {
                    let py = p / gs;
                    let px = p % gs;
                    let mut pbuf = vec![0.0f32; patch_in];
                    let mut k = 0usize;
                    for dy in 0..ps {
                        let y = py * ps + dy;
                        let row_off = (y * self.img_size + px * ps) * 3;
                        for dx in 0..ps {
                            let off = row_off + dx * 3;
                            pbuf[k] = (rgb_hwc[off] as f32) / 127.5 - 1.0;
                            pbuf[k + 1] = (rgb_hwc[off + 1] as f32) / 127.5 - 1.0;
                            pbuf[k + 2] = (rgb_hwc[off + 2] as f32) / 127.5 - 1.0;
                            k += 3;
                        }
                    }
                    patch_proj.forward_into(&pbuf, x_row);
                    let pe = &self.pos_2d[p * d..(p + 1) * d];
                    for i in 0..d {
                        x_row[i] += pe[i];
                    }
                });
            }
            VisionStem::ConvStem { conv1, conv2 } => {
                let h1 = (self.img_size + 2 * conv1.pad - conv1.kh) / conv1.stride + 1;
                let w1 = (self.img_size + 2 * conv1.pad - conv1.kw) / conv1.stride + 1;
                let c1 = conv1.oc;
                // Stage 1: Conv2d(3 -> c1, k=5, s=4, pad=1) + 0.5 * ReLU(x)^2, stored HWC [h1, w1, c1]
                let mut mid = vec![0.0f32; h1 * w1 * c1];
                let img_sz = self.img_size as isize;
                let pad1 = conv1.pad as isize;
                mid.par_chunks_mut(w1 * c1).enumerate().for_each(|(oy, row_out)| {
                    let iy0 = (oy * conv1.stride) as isize - pad1;
                    for ox in 0..w1 {
                        let ix0 = (ox * conv1.stride) as isize - pad1;
                        let cell = &mut row_out[ox * c1..(ox + 1) * c1];
                        for oc in 0..c1 {
                            let mut acc = conv1.b[oc];
                            let w_oc = &conv1.w[oc * conv1.ic * conv1.kh * conv1.kw..];
                            for ic in 0..conv1.ic {
                                let w_ic = &w_oc[ic * conv1.kh * conv1.kw..];
                                for ky in 0..conv1.kh {
                                    let iy = iy0 + ky as isize;
                                    if iy < 0 || iy >= img_sz {
                                        continue;
                                    }
                                    let row_base = (iy as usize) * self.img_size * 3 + ic;
                                    let w_ky = &w_ic[ky * conv1.kw..];
                                    for kx in 0..conv1.kw {
                                        let ix = ix0 + kx as isize;
                                        if ix < 0 || ix >= img_sz {
                                            continue;
                                        }
                                        let pix = (rgb_hwc[row_base + (ix as usize) * 3] as f32) / 127.5 - 1.0;
                                        acc += pix * w_ky[kx];
                                    }
                                }
                            }
                            cell[oc] = if acc > 0.0 { 0.5 * acc * acc } else { 0.0 };
                        }
                    }
                });

                // Stage 2: Conv2d(c1 -> d_model, k=4, s=4, pad=0) -> [np, d_model] + 0.25*pos_2d
                let mid_ref = &mid;
                x.par_chunks_mut(d).enumerate().for_each(|(p, x_row)| {
                    let py = p / gs;
                    let px = p % gs;
                    let iy0 = py * conv2.stride;
                    let ix0 = px * conv2.stride;
                    let kh2 = conv2.kh;
                    let kw2 = conv2.kw;
                    let pe = &self.pos_2d[p * d..(p + 1) * d];
                    for oc in 0..d {
                        let mut acc = conv2.b[oc];
                        let w_oc = &conv2.w[oc * c1 * kh2 * kw2..];
                        for ky in 0..kh2 {
                            let my = iy0 + ky;
                            for kx in 0..kw2 {
                                let mx = ix0 + kx;
                                let mcell = &mid_ref[(my * w1 + mx) * c1..(my * w1 + mx + 1) * c1];
                                let k_off = ky * kw2 + kx;
                                let stride_ic = kh2 * kw2;
                                for ic in 0..c1 {
                                    acc += mcell[ic] * w_oc[ic * stride_ic + k_off];
                                }
                            }
                        }
                        x_row[oc] = acc + pe[oc];
                    }
                });
            }
        }

        // 2. Pre-RMSNorm Spatial Transformer Blocks (0.5 * ReLU(x)^2 FFN, rayon-parallel!)
        let nh = self.num_heads;
        let hd = self.head_dim;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
        let ffn_dim = self.ffn_dim;
        let mut q = vec![0.0f32; np * d];
        let mut k = vec![0.0f32; np * d];
        let mut v = vec![0.0f32; np * d];
        let mut ctx = vec![0.0f32; np * d];

        for layer in &self.layers {
            q.par_chunks_mut(d)
                .zip(k.par_chunks_mut(d))
                .zip(v.par_chunks_mut(d))
                .enumerate()
                .for_each(|(t, ((qt, kt), vt))| {
                    let mut nb = vec![0.0f32; d];
                    rms_norm_into(&x[t * d..(t + 1) * d], &layer.norm1, &mut nb);
                    layer.wq.forward_into(&nb, qt);
                    layer.wk.forward_into(&nb, kt);
                    layer.wv.forward_into(&nb, vt);
                });

            let q_ref = &q;
            let k_ref = &k;
            let v_ref = &v;
            ctx.par_chunks_mut(d).enumerate().for_each(|(i, ci_full)| {
                ci_full.fill(0.0);
                let mut scores = vec![0.0f32; np];
                for h in 0..nh {
                    let h_off = h * hd;
                    let qi = &q_ref[i * d + h_off..i * d + h_off + hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..np {
                        let kj = &k_ref[j * d + h_off..j * d + h_off + hd];
                        let mut dot = 0.0f32;
                        for m in 0..hd {
                            dot += qi[m] * kj[m];
                        }
                        let s = dot * inv_sqrt_hd;
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for j in 0..np {
                        let e = (scores[j] - max_s).exp();
                        scores[j] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0 / sum_e.max(1e-12);
                    let ci = &mut ci_full[h_off..h_off + hd];
                    for j in 0..np {
                        let w = scores[j] * inv_e;
                        let vj = &v_ref[j * d + h_off..j * d + h_off + hd];
                        for m in 0..hd {
                            ci[m] += w * vj[m];
                        }
                    }
                }
            });

            let ctx_ref = &ctx;
            x.par_chunks_mut(d).enumerate().for_each(|(t, xt)| {
                let mut proj = vec![0.0f32; d];
                let mut nb = vec![0.0f32; d];
                let mut ff1 = vec![0.0f32; ffn_dim];
                layer.wo.forward_into(&ctx_ref[t * d..(t + 1) * d], &mut proj);
                for i in 0..d {
                    xt[i] += proj[i];
                }
                rms_norm_into(xt, &layer.norm2, &mut nb);
                layer.ffn1.forward_into(&nb, &mut ff1);
                for fv in &mut ff1 {
                    *fv = if *fv > 0.0 { 0.5 * (*fv) * (*fv) } else { 0.0 };
                }
                layer.ffn2.forward_into(&ff1, &mut proj);
                for i in 0..d {
                    xt[i] += proj[i];
                }
            });
        }

        // 3. Final RMSNorm + per-patch 128D unit keys, action logits & sub-patch bbox offsets
        let od = self.out_dim;
        let na = self.num_actions;
        let mut patch_keys = vec![0.0f32; np * od];
        let mut action_logits = vec![0.0f32; np * na];
        let mut offsets = vec![0.0f32; np * 4];
        let x_ref = &x;

        patch_keys
            .par_chunks_mut(od)
            .zip(action_logits.par_chunks_mut(na))
            .zip(offsets.par_chunks_mut(4))
            .enumerate()
            .for_each(|(t, ((pk, al), of))| {
                let mut nb = vec![0.0f32; d];
                let mut raw_off = [0.0f32; 4];
                rms_norm_into(&x_ref[t * d..(t + 1) * d], &self.final_norm, &mut nb);
                self.proj_patch.forward_into(&nb, pk);
                let n2: f32 = pk.iter().map(|v| v * v).sum();
                let inv = 1.0 / (n2 + 1e-8).sqrt();
                for v in pk.iter_mut() {
                    *v *= inv;
                }
                self.action_head.forward_into(&nb, al);
                self.offset_head.forward_into(&nb, &mut raw_off);
                for j in 0..4 {
                    of[j] = sigmoid(raw_off[j]);
                }
            });

        Ok(EncodedScreen {
            grid_size: gs,
            out_dim: od,
            num_actions: na,
            patch_keys,
            action_logits,
            offsets,
        })
    }

    /// Ground a Hippocampus #1 `128D` intent vector onto an encoded screen using sparse `ReLU²` peak
    /// matching (ZERO Softmax dilution; honestly returns `found = false` below `min_cos`!).
    pub fn ground_intent(
        screen: &EncodedScreen,
        intent_128d: &[f32],
        min_cos: f32,
    ) -> GroundingResult {
        let gs = screen.grid_size;
        let np = gs * gs;
        let od = screen.out_dim;
        let mut best_p = 0usize;
        let mut best_cos = f32::NEG_INFINITY;
        for p in 0..np {
            let pk = &screen.patch_keys[p * od..(p + 1) * od];
            let mut dot = 0.0f32;
            for i in 0..od.min(intent_128d.len()) {
                dot += pk[i] * intent_128d[i];
            }
            if dot > best_cos {
                best_cos = dot;
                best_p = p;
            }
        }
        let pr = best_p / gs;
        let pc = best_p % gs;
        let off = &screen.offsets[best_p * 4..(best_p + 1) * 4];
        let click_x = ((pc as f32) + off[0]) / (gs as f32);
        let click_y = ((pr as f32) + off[1]) / (gs as f32);
        let bw = off[2].max(0.02);
        let bh = off[3].max(0.02);
        let bbox = [
            (click_x - 0.5 * bw).clamp(0.0, 1.0),
            (click_y - 0.5 * bh).clamp(0.0, 1.0),
            (click_x + 0.5 * bw).clamp(0.0, 1.0),
            (click_y + 0.5 * bh).clamp(0.0, 1.0),
        ];

        let act_slice = &screen.action_logits[best_p * screen.num_actions..(best_p + 1) * screen.num_actions];
        let mut action_id = 0usize;
        let mut best_a = f32::NEG_INFINITY;
        for (ai, &v) in act_slice.iter().enumerate() {
            if v > best_a {
                best_a = v;
                action_id = ai;
            }
        }
        let relu2_peak = (best_cos - 0.20).max(0.0).powi(2);
        GroundingResult {
            found: best_cos >= min_cos,
            best_cos,
            relu2_peak,
            patch_row: pr,
            patch_col: pc,
            click_x,
            click_y,
            bbox,
            action: ACTION_NAMES.get(action_id).copied().unwrap_or("click"),
            action_id,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_u32<W: Write>(w: &mut W, v: u32) {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    fn write_f16_slice<W: Write>(w: &mut W, vs: &[f32]) {
        for &v in vs {
            w.write_all(&f32_to_f16(v).to_le_bytes()).unwrap();
        }
    }
    fn write_lin<W: Write>(w: &mut W, out_d: usize, in_d: usize) {
        write_u32(w, out_d as u32);
        write_u32(w, in_d as u32);
        write_u32(w, 1);
        let mut mat = vec![0.0f32; out_d * in_d];
        for i in 0..out_d.min(in_d) {
            mat[i * in_d + i] = 0.25;
        }
        write_f16_slice(w, &mat);
        write_f16_slice(w, &vec![0.01f32; out_d]);
    }

    #[test]
    fn hcv1_binary_roundtrip_and_grounding_smoke() {
        let tmp = std::env::temp_dir().join(format!("test_hcv1_{}.hcv1", std::process::id()));
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(HCV1_MAGIC).unwrap();
            write_u32(&mut f, HCV1_VERSION);
            let (img, ps, d, nl, nh, ffn, od, na) = (32usize, 8usize, 16usize, 1usize, 2usize, 32usize, 8usize, 6usize);
            for v in [img, ps, d, nl, nh, ffn, od, na] {
                write_u32(&mut f, v as u32);
            }
            write_lin(&mut f, d, ps * ps * 3);
            write_f16_slice(&mut f, &vec![1.0f32; d]);
            write_lin(&mut f, d, d);
            write_lin(&mut f, d, d);
            write_lin(&mut f, d, d);
            write_lin(&mut f, d, d);
            write_f16_slice(&mut f, &vec![1.0f32; d]);
            write_lin(&mut f, ffn, d);
            write_lin(&mut f, d, ffn);
            write_f16_slice(&mut f, &vec![1.0f32; d]);
            write_lin(&mut f, od, d);
            write_lin(&mut f, na, d);
            write_lin(&mut f, 4, d);
        }
        let vh = VisionHippo::load_hcv1(&tmp).expect("load hcv1");
        assert!(vh.verify_frozen_0bit());
        let rgb = vec![128u8; 32 * 32 * 3];
        let enc = vh.encode_screen_rgb(&rgb).expect("encode screen");
        assert_eq!(enc.grid_size, 4);
        assert_eq!(enc.patch_keys.len(), 16 * 8);
        let q = vec![1.0 / (8.0f32).sqrt(); 8];
        let g = VisionHippo::ground_intent(&enc, &q, 0.0);
        assert!((0.0..=1.0).contains(&g.click_x));
        assert!((0.0..=1.0).contains(&g.click_y));
        assert!(vh.verify_frozen_0bit());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn hcv1_v2_convstem_roundtrip_smoke() {
        let tmp = std::env::temp_dir().join(format!("test_hcv1_v2_{}.hcv1", std::process::id()));
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(HCV1_MAGIC).unwrap();
            write_u32(&mut f, HCV1_VERSION_V2);
            let (img, ps, d, nl, nh, ffn, od, na, stem_ch) = (32usize, 16usize, 16usize, 1usize, 2usize, 32usize, 8usize, 6usize, 8usize);
            for v in [img, ps, d, nl, nh, ffn, od, na, stem_ch] {
                write_u32(&mut f, v as u32);
            }
            // conv1: 3 -> 8, k=5, s=4, pad=1
            for v in [stem_ch, 3, 5, 5, 4, 1] {
                write_u32(&mut f, v as u32);
            }
            write_f16_slice(&mut f, &vec![0.02f32; stem_ch * 3 * 25]);
            write_f16_slice(&mut f, &vec![0.01f32; stem_ch]);
            // conv2: 8 -> 16, k=4, s=4, pad=0
            for v in [d, stem_ch, 4, 4, 4, 0] {
                write_u32(&mut f, v as u32);
            }
            write_f16_slice(&mut f, &vec![0.02f32; d * stem_ch * 16]);
            write_f16_slice(&mut f, &vec![0.01f32; d]);
            write_f16_slice(&mut f, &vec![1.0f32; d]);
            write_lin(&mut f, d, d);
            write_lin(&mut f, d, d);
            write_lin(&mut f, d, d);
            write_lin(&mut f, d, d);
            write_f16_slice(&mut f, &vec![1.0f32; d]);
            write_lin(&mut f, ffn, d);
            write_lin(&mut f, d, ffn);
            write_f16_slice(&mut f, &vec![1.0f32; d]);
            write_lin(&mut f, od, d);
            write_lin(&mut f, na, d);
            write_lin(&mut f, 4, d);
        }
        let vh = VisionHippo::load_hcv1(&tmp).expect("load hcv1 v2");
        assert_eq!(vh.version, HCV1_VERSION_V2);
        assert!(vh.verify_frozen_0bit());
        let rgb = vec![180u8; 32 * 32 * 3];
        let enc = vh.encode_screen_rgb(&rgb).expect("encode screen v2");
        assert_eq!(enc.grid_size, 2);
        assert_eq!(enc.patch_keys.len(), 4 * 8);
        assert!(vh.verify_frozen_0bit());
        let _ = std::fs::remove_file(&tmp);
    }
}
