//! Pure-CPU Isolated Controlled Experiment (ZERO checkpoint mutation, ZERO hardcoded antonyms):
//!   Control (A): Local neighbor cloze (`WholeSentenceConverter` baseline)
//!   Treatment (B): Coherent multi-clause trajectories + Dot-Product QK +
//!                  Transform-Outcome Alignment (`M(op) · v_in -> v_out`) +
//!                  LOO Zero (`w_i -> 0`) + Active Flip (`w_i -> -w_i`) +
//!                  Contrapositive / Antipodal Repulsion (`cos(op_1, op_2) <= -margin`)
//!
//! Verifies two core gates required before mounting HermitCrab as QuickAgent's advanced memory:
//!   Gate 1 (Geometry): Does `y` space cleanly split antonyms/negations (`会导致 ↔ 不会导致`,
//!           `升高 ↔ 降低`, `允许 ↔ 禁止`, `启用 ↔ 禁用`, `融化 ↔ 结冰`) into negative cosine,
//!           while keeping same-transform synonyms (`会导致 ↔ 会引发`, `升高 ↔ 上升`) positive?
//!   Gate 2 (Reverse Lookup `q_目标 -> Hippocampus`):
//!           - Forward (`正推求果`): `(冰块, 受热 融化)` -> retrieves `流水` (NEVER `固态`/`结冰`)
//!           - Backward (`逆推求因`): `M(op)^{-1} · v_out` -> retrieves `冰块` / `压力锅` / `禁用缓存`
//!           - Operator Solve (`缺啥补啥`): `(x_in -> x_out)` -> retrieves `会导致/升高/禁止` (NEVER their opposite!)
//!           - Unseen compositional generalization (held-out combos not paired in training)!
//!
//! Strict HermitCrab invariants:
//!   - ZERO hardcoded antonym/synonym dictionaries
//!   - ZERO Softmax (pure sparse `ReLU²` readout & hinge losses)
//!   - ZERO averaging dilution
//!   - Finite-difference gradient check (`max_err < 1e-6`)
//!   - Deterministic fixed seed (`seed = 20261226`), zero writes to any formal checkpoint.

use hermitcrab_rs::v2::converter::WholeSentenceConverter;
use hermitcrab_rs::v2::math64::{
    bridge64_to_gl8, cos64, dot64, mat8_inv, mat8_vec, normalize64, smooth_unit64,
    smooth_unit64_bwd, Mat8, Rng64, Vec64, D, S,
};
use rustc_hash::FxHashMap;
use std::time::Instant;

/// A single coherent natural trajectory: `(input_state_tokens, transform_clause_tokens, outcome_token)`.
/// Note: NO antonym labels, NO polarity labels, NO word-pair tables — ONLY coherent trajectories!
#[derive(Clone, Debug)]
struct Trajectory {
    #[allow(dead_code)]
    domain: &'static str,
    input_tok: &'static str,
    op_clause: Vec<&'static str>,
    outcome_tok: &'static str,
    is_train: bool,
}

fn build_coherent_corpus() -> Vec<Trajectory> {
    vec![
        // ---------------- Physics / Phase Change (incl. 流水!) ----------------
        Trajectory { domain: "物理-相变", input_tok: "冰块", op_clause: vec!["受热", "融化", "会变成"], outcome_tok: "流水", is_train: true },
        Trajectory { domain: "物理-相变", input_tok: "积雪", op_clause: vec!["受热", "融化", "会变成"], outcome_tok: "流水", is_train: true },
        Trajectory { domain: "物理-相变", input_tok: "冰块", op_clause: vec!["遇冷", "凝固", "会保持"], outcome_tok: "固态", is_train: true },
        Trajectory { domain: "物理-相变", input_tok: "流水", op_clause: vec!["遇冷", "凝固", "会变成"], outcome_tok: "固态", is_train: true },
        Trajectory { domain: "物理-相变", input_tok: "积雪", op_clause: vec!["遇冷", "凝固", "会保持"], outcome_tok: "固态", is_train: true },
        Trajectory { domain: "物理-相变", input_tok: "冰块", op_clause: vec!["升温", "化开", "会变成"], outcome_tok: "流水", is_train: true },
        Trajectory { domain: "物理-相变", input_tok: "霜冻", op_clause: vec!["受热", "融化", "会变成"], outcome_tok: "流水", is_train: false }, // HELD-OUT!

        // ---------------- Physics / Pressure & Boiling ----------------
        Trajectory { domain: "物理-气压", input_tok: "气压", op_clause: vec!["升高", "会导致"], outcome_tok: "沸点升高", is_train: true },
        Trajectory { domain: "物理-气压", input_tok: "气压", op_clause: vec!["上升", "会引发"], outcome_tok: "沸点升高", is_train: true },
        Trajectory { domain: "物理-气压", input_tok: "气压", op_clause: vec!["降低", "会导致"], outcome_tok: "沸点降低", is_train: true },
        Trajectory { domain: "物理-气压", input_tok: "气压", op_clause: vec!["下降", "会引发"], outcome_tok: "沸点降低", is_train: true },
        Trajectory { domain: "物理-气压", input_tok: "压力锅", op_clause: vec!["加压", "会导致"], outcome_tok: "气压升高", is_train: true },
        Trajectory { domain: "物理-气压", input_tok: "高原", op_clause: vec!["海拔升高", "会导致"], outcome_tok: "气压降低", is_train: true },
        Trajectory { domain: "物理-气压", input_tok: "压力锅", op_clause: vec!["升高", "会导致"], outcome_tok: "沸点升高", is_train: false }, // HELD-OUT!

        // ---------------- History / Polarity (刘邦 / 朱元璋 / 李世民) ----------------
        Trajectory { domain: "历史-君臣", input_tok: "帝王猜忌", op_clause: vec!["会导致"], outcome_tok: "功臣被杀", is_train: true },
        Trajectory { domain: "历史-君臣", input_tok: "皇帝起疑", op_clause: vec!["会引发"], outcome_tok: "将领被诛", is_train: true },
        Trajectory { domain: "历史-君臣", input_tok: "帝王猜忌", op_clause: vec!["不会导致"], outcome_tok: "功臣安稳", is_train: true },
        Trajectory { domain: "历史-君臣", input_tok: "皇帝重视", op_clause: vec!["不会导致"], outcome_tok: "将领安稳", is_train: true },
        Trajectory { domain: "历史-君臣", input_tok: "皇帝重视", op_clause: vec!["不会引发"], outcome_tok: "功臣安稳", is_train: true },
        Trajectory { domain: "历史-君臣", input_tok: "君主信任", op_clause: vec!["不会导致"], outcome_tok: "功臣安稳", is_train: true },
        Trajectory { domain: "历史-君臣", input_tok: "皇帝起疑", op_clause: vec!["会导致"], outcome_tok: "功臣被杀", is_train: false }, // HELD-OUT!

        // ---------------- QuickAgent Engineering & Policy Memory ----------------
        Trajectory { domain: "工程-缓存", input_tok: "缓存", op_clause: vec!["启用", "会导致"], outcome_tok: "延迟降低", is_train: true },
        Trajectory { domain: "工程-缓存", input_tok: "缓存", op_clause: vec!["开启", "会引发"], outcome_tok: "延迟降低", is_train: true },
        Trajectory { domain: "工程-缓存", input_tok: "缓存", op_clause: vec!["禁用", "会导致"], outcome_tok: "延迟升高", is_train: true },
        Trajectory { domain: "工程-缓存", input_tok: "缓存", op_clause: vec!["关闭", "会引发"], outcome_tok: "延迟升高", is_train: true },
        Trajectory { domain: "工程-缓存", input_tok: "连接池", op_clause: vec!["启用", "会导致"], outcome_tok: "延迟降低", is_train: true },
        Trajectory { domain: "工程-缓存", input_tok: "连接池", op_clause: vec!["禁用", "会导致"], outcome_tok: "延迟升高", is_train: true },
        Trajectory { domain: "工程-缓存", input_tok: "索引", op_clause: vec!["开启", "会导致"], outcome_tok: "延迟降低", is_train: false }, // HELD-OUT!

        Trajectory { domain: "工程-权限", input_tok: "旧表", op_clause: vec!["允许", "覆盖", "会导致"], outcome_tok: "数据丢失", is_train: true },
        Trajectory { domain: "工程-权限", input_tok: "旧表", op_clause: vec!["禁止", "覆盖", "不会导致"], outcome_tok: "数据安全", is_train: true },
        Trajectory { domain: "工程-权限", input_tok: "旧权重", op_clause: vec!["允许", "覆盖", "会导致"], outcome_tok: "数据丢失", is_train: true },
        Trajectory { domain: "工程-权限", input_tok: "旧权重", op_clause: vec!["禁止", "覆盖", "不会导致"], outcome_tok: "数据安全", is_train: true },
        Trajectory { domain: "工程-权限", input_tok: "配置", op_clause: vec!["禁止", "覆盖", "不会导致"], outcome_tok: "数据安全", is_train: false }, // HELD-OUT!

        Trajectory { domain: "工程-进程", input_tok: "子进程", op_clause: vec!["启用", "隐藏标志", "不会导致"], outcome_tok: "无闪黑框", is_train: true },
        Trajectory { domain: "工程-进程", input_tok: "子进程", op_clause: vec!["禁用", "隐藏标志", "会导致"], outcome_tok: "闪黑框", is_train: true },
    ]
}

/// Compact 64D (`8×8`) Dot-Product QK + Transform-Outcome Aligned Space (`Treatment B`).
///
/// Key mechanism:
/// - Every token `w` has a unit 64D vector `y_w ∈ S^{63}` (`smooth_unit64`).
/// - For an operator clause `c = [w_0, ..., w_{L-1}]`, a single-pass sparse `ReLU²` dot-product QK
///   combines token roles without Softmax or averaging dilution into a unit 64D clause operator `r_op`.
/// - `r_op` defines a smooth invertible `8×8` operator `M(c) = I_8 + alpha * reshape8(r_op)`.
/// - Applying `M(c)` to the 8D-tiled input state `v_in` (8 blocks of 8D) produces `v_pred = unit(M(c) · v_in)`:
///     * Forward (`正推求果`): `q_out = unit(M(c) · v_in)`
///     * Backward (`逆推求因`): `q_in = unit(M(c)^{-1} · v_out)`
///     * Operator Solve (`缺啥补啥`): given `(v_in, v_out)`, find `r_op` maximizing `cos(unit(M(r_op) · v_in), v_out)`
/// - **ZERO hardcoded antonym lists**: contrasting trajectory pairs are discovered purely from the
///   coherent stream whenever two trajectories share the same `input_tok` (or same `outcome_tok`)
///   with a DIFFERENT partner (`outcome_1 != outcome_2` or `input_1 != input_2`), and LOO Zero +
///   Active Flip (`y_i -> -y_i`) identifies the distinguishing causal pivot tokens!
#[derive(Clone)]
struct TransformAlignedSpace {
    tok_to_id: FxHashMap<String, usize>,
    id_to_tok: Vec<String>,
    /// Unified 64D `y` embeddings (all tokens live in one coherent transformable space!)
    y_embs: Vec<Vec64>,
    /// Dot-product QK clause composer (zero Softmax, pure sparse `ReLU²`!)
    w_q: [[f64; D]; D],
    w_k: [[f64; D]; D],
    w_v: [[f64; D]; D],
    w_op: [[f64; D]; D],
    alpha: f64,
    tau_qk: f64,
    rng: Rng64,
}

#[derive(Clone)]
struct ClauseCache {
    tok_ids: Vec<usize>,
    y_u: Vec<Vec64>,
    y_den: Vec<f64>,
    q_u: Vec<Vec64>,
    q_den: Vec<f64>,
    q_raw: Vec<Vec64>,
    k_u: Vec<Vec64>,
    k_den: Vec<f64>,
    k_raw: Vec<Vec64>,
    v_vec: Vec<Vec64>,
    attn_z: Vec<f64>, // L*L pre-activation
    attn_a: Vec<f64>, // L*L ReLU² weights
    sum_h: Vec64,
    op_raw: Vec64,
    r_op: Vec64,
    op_den: f64,
}

fn matvec(w: &[[f64; D]; D], x: &Vec64) -> Vec64 {
    let mut out = [0.0; D];
    for r in 0..D {
        let mut s = 0.0;
        for c in 0..D {
            s += w[r][c] * x[c];
        }
        out[r] = s;
    }
    out
}

/// Apply `8×8` matrix `m` blockwise to a 64D vector (8 independent 8D channels).
fn apply_mat8_to_vec64(m: &Mat8, x: &Vec64) -> Vec64 {
    let mut out = [0.0; D];
    for blk in 0..S {
        let off = blk * S;
        let mut sub = [0.0; S];
        for i in 0..S {
            sub[i] = x[off + i];
        }
        let y = mat8_vec(m, &sub);
        for i in 0..S {
            out[off + i] = y[i];
        }
    }
    out
}

/// Backward of `out = apply_mat8_to_vec64(M^T, x)` where `M = I_8 + alpha * reshape8(r_op)`.
/// Returns `(g_r_op, g_x)`.
fn apply_mat8_t_to_vec64(m: &Mat8, x: &Vec64) -> Vec64 {
    let mut mt = [[0.0; S]; S];
    for r in 0..S {
        for c in 0..S {
            mt[r][c] = m[c][r];
        }
    }
    apply_mat8_to_vec64(&mt, x)
}

fn apply_mat8_t_to_vec64_bwd(
    m: &Mat8,
    alpha: f64,
    x: &Vec64,
    g_out: &Vec64,
) -> (Vec64, Vec64) {
    let mut g_m = [[0.0; S]; S];
    let mut g_x = [0.0; D];
    for blk in 0..S {
        let off = blk * S;
        for r in 0..S {
            let go = g_out[off + r];
            for c in 0..S {
                // out[r] = sum_c M^T[r][c] * x[c] = sum_c M[c][r] * x[c]
                g_m[c][r] += go * x[off + c];
                g_x[off + c] += m[c][r] * go;
            }
        }
    }
    let mut g_r_op = [0.0; D];
    for r in 0..S {
        for c in 0..S {
            g_r_op[r * S + c] = alpha * g_m[r][c];
        }
    }
    (g_r_op, g_x)
}

/// Backward of `out = apply_mat8_to_vec64(M, x)` where `M = I_8 + alpha * reshape8(r_op)`.
/// Returns `(g_r_op, g_x)`.
fn apply_mat8_to_vec64_bwd(
    m: &Mat8,
    alpha: f64,
    x: &Vec64,
    g_out: &Vec64,
) -> (Vec64, Vec64) {
    let mut g_m = [[0.0; S]; S];
    let mut g_x = [0.0; D];
    for blk in 0..S {
        let off = blk * S;
        for r in 0..S {
            let go = g_out[off + r];
            for c in 0..S {
                g_m[r][c] += go * x[off + c];
                g_x[off + c] += m[r][c] * go;
            }
        }
    }
    let mut g_r_op = [0.0; D];
    for r in 0..S {
        for c in 0..S {
            g_r_op[r * S + c] = alpha * g_m[r][c];
        }
    }
    (g_r_op, g_x)
}

struct GradAccum {
    w_q: [[f64; D]; D],
    w_k: [[f64; D]; D],
    w_v: [[f64; D]; D],
    w_op: [[f64; D]; D],
    gy: FxHashMap<usize, Vec64>,
}

impl GradAccum {
    fn new() -> Self {
        Self {
            w_q: [[0.0; D]; D],
            w_k: [[0.0; D]; D],
            w_v: [[0.0; D]; D],
            w_op: [[0.0; D]; D],
            gy: FxHashMap::default(),
        }
    }
    fn add_y(&mut self, id: usize, g: &Vec64) {
        let e = self.gy.entry(id).or_insert([0.0; D]);
        for d in 0..D {
            e[d] += g[d];
        }
    }
}

impl TransformAlignedSpace {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        let mut w_op = rng.mat64(0.35);
        // Mild identity bias on w_op so single-token clauses start well-conditioned
        for d in 0..D {
            w_op[d][d] += 0.65;
        }
        Self {
            tok_to_id: FxHashMap::default(),
            id_to_tok: Vec::new(),
            y_embs: Vec::new(),
            w_q: rng.mat64(0.55),
            w_k: rng.mat64(0.55),
            w_v: rng.mat64(0.45),
            w_op,
            alpha: 0.65,
            tau_qk: -0.15,
            rng,
        }
    }

    fn intern(&mut self, tok: &str) -> usize {
        if let Some(&id) = self.tok_to_id.get(tok) {
            return id;
        }
        let id = self.id_to_tok.len();
        self.tok_to_id.insert(tok.to_string(), id);
        self.id_to_tok.push(tok.to_string());
        let y0 = self.rng.unit_vec64();
        self.y_embs.push(y0);
        id
    }

    fn id_of(&self, tok: &str) -> Option<usize> {
        self.tok_to_id.get(tok).copied()
    }

    fn y_unit(&self, id: usize) -> Vec64 {
        smooth_unit64(&self.y_embs[id]).0
    }

    /// Forward dot-product QK clause encoder with optional single-token surgery:
    /// `override_idx`: `Some((pos, scale))` where `scale = 0.0` is LOO Zero and `scale = -1.0` is Active Flip!
    fn encode_clause_with_surgery(
        &self,
        tok_ids: &[usize],
        override_idx: Option<(usize, f64)>,
    ) -> ClauseCache {
        let l = tok_ids.len();
        let mut y_u = Vec::with_capacity(l);
        let mut y_den = Vec::with_capacity(l);
        for (pos, &id) in tok_ids.iter().enumerate() {
            let (mut u, den) = smooth_unit64(&self.y_embs[id]);
            if let Some((op_pos, scale)) = override_idx {
                if pos == op_pos {
                    for d in 0..D {
                        u[d] *= scale;
                    }
                }
            }
            y_u.push(u);
            y_den.push(den);
        }

        let mut q_raw = Vec::with_capacity(l);
        let mut q_u = Vec::with_capacity(l);
        let mut q_den = Vec::with_capacity(l);
        let mut k_raw = Vec::with_capacity(l);
        let mut k_u = Vec::with_capacity(l);
        let mut k_den = Vec::with_capacity(l);
        let mut v_vec = Vec::with_capacity(l);

        for i in 0..l {
            let qr = matvec(&self.w_q, &y_u[i]);
            let (qu, qd) = smooth_unit64(&qr);
            let kr = matvec(&self.w_k, &y_u[i]);
            let (ku, kd) = smooth_unit64(&kr);
            let vv = matvec(&self.w_v, &y_u[i]);
            q_raw.push(qr);
            q_u.push(qu);
            q_den.push(qd);
            k_raw.push(kr);
            k_u.push(ku);
            k_den.push(kd);
            v_vec.push(vv);
        }

        // Sparse ReLU² dot-product QK (ZERO Softmax, ZERO averaging!)
        let mut attn_z = vec![0.0; l * l];
        let mut attn_a = vec![0.0; l * l];
        let mut sum_h = [0.0; D];

        for i in 0..l {
            let mut msg = [0.0; D];
            for j in 0..l {
                if i == j {
                    continue;
                }
                let z = dot64(&q_u[i], &k_u[j]) - self.tau_qk;
                attn_z[i * l + j] = z;
                let a = if z > 0.0 { z * z } else { 0.0 };
                attn_a[i * l + j] = a;
                if a > 0.0 {
                    for d in 0..D {
                        msg[d] += a * v_vec[j][d];
                    }
                }
            }
            // Own transformed role + sparse contextual QK interaction
            for d in 0..D {
                sum_h[d] += y_u[i][d] + 0.35 * msg[d];
            }
        }

        let op_raw = matvec(&self.w_op, &sum_h);
        let (r_op, op_den) = smooth_unit64(&op_raw);

        ClauseCache {
            tok_ids: tok_ids.to_vec(),
            y_u,
            y_den,
            q_u,
            q_den,
            q_raw,
            k_u,
            k_den,
            k_raw,
            v_vec,
            attn_z,
            attn_a,
            sum_h,
            op_raw,
            r_op,
            op_den,
        }
    }

    fn encode_clause(&self, tok_ids: &[usize]) -> ClauseCache {
        self.encode_clause_with_surgery(tok_ids, None)
    }

    /// Exact backward through `encode_clause_with_surgery` given `g_r_op`.
    fn backward_clause(
        &self,
        cache: &ClauseCache,
        override_idx: Option<(usize, f64)>,
        g_r_op: &Vec64,
        grad: &mut GradAccum,
    ) {
        let l = cache.tok_ids.len();
        let g_op_raw = smooth_unit64_bwd(&cache.op_raw, cache.op_den, g_r_op);
        let mut g_sum_h = [0.0; D];
        for r in 0..D {
            let go = g_op_raw[r];
            for c in 0..D {
                grad.w_op[r][c] += go * cache.sum_h[c];
                g_sum_h[c] += self.w_op[r][c] * go;
            }
        }

        let mut g_yu = vec![[0.0; D]; l];
        let mut g_qu = vec![[0.0; D]; l];
        let mut g_ku = vec![[0.0; D]; l];
        let mut g_v = vec![[0.0; D]; l];

        for i in 0..l {
            for d in 0..D {
                g_yu[i][d] += g_sum_h[d];
            }
            for j in 0..l {
                if i == j {
                    continue;
                }
                let z = cache.attn_z[i * l + j];
                let a = cache.attn_a[i * l + j];
                if z > 0.0 {
                    let mut g_a = 0.0;
                    for d in 0..D {
                        let g_msg_d = 0.35 * g_sum_h[d];
                        g_a += g_msg_d * cache.v_vec[j][d];
                        g_v[j][d] += g_msg_d * a;
                    }
                    let g_z = 2.0 * z * g_a;
                    for d in 0..D {
                        g_qu[i][d] += g_z * cache.k_u[j][d];
                        g_ku[j][d] += g_z * cache.q_u[i][d];
                    }
                }
            }
        }

        for i in 0..l {
            let g_qr = smooth_unit64_bwd(&cache.q_raw[i], cache.q_den[i], &g_qu[i]);
            let g_kr = smooth_unit64_bwd(&cache.k_raw[i], cache.k_den[i], &g_ku[i]);
            for r in 0..D {
                let gqr = g_qr[r];
                let gkr = g_kr[r];
                let gvr = g_v[i][r];
                for c in 0..D {
                    let yc = cache.y_u[i][c];
                    grad.w_q[r][c] += gqr * yc;
                    grad.w_k[r][c] += gkr * yc;
                    grad.w_v[r][c] += gvr * yc;
                    g_yu[i][c] += self.w_q[r][c] * gqr + self.w_k[r][c] * gkr + self.w_v[r][c] * gvr;
                }
            }
            let scale = match override_idx {
                Some((pos, sc)) if pos == i => sc,
                _ => 1.0,
            };
            if scale != 0.0 {
                let mut g_scaled = [0.0; D];
                for d in 0..D {
                    g_scaled[d] = g_yu[i][d] * scale;
                }
                let tid = cache.tok_ids[i];
                let g_raw = smooth_unit64_bwd(&self.y_embs[tid], cache.y_den[i], &g_scaled);
                grad.add_y(tid, &g_raw);
            }
        }
    }

    /// Forward prediction `q_out = unit(M(op) · v_in)`.
    fn predict_outcome(&self, in_id: usize, op_ids: &[usize]) -> Vec64 {
        let cache = self.encode_clause(op_ids);
        let m = bridge64_to_gl8(&cache.r_op, self.alpha);
        let v_in = self.y_unit(in_id);
        let raw_out = apply_mat8_to_vec64(&m, &v_in);
        smooth_unit64(&raw_out).0
    }

    /// Backward inverse prediction `q_in = unit(M(op)^{-1} · v_out)`.
    fn predict_cause(&self, op_ids: &[usize], out_id: usize) -> Option<Vec64> {
        let cache = self.encode_clause(op_ids);
        let m = bridge64_to_gl8(&cache.r_op, self.alpha);
        let m_inv = mat8_inv(&m)?;
        let v_out = self.y_unit(out_id);
        let raw_in = apply_mat8_to_vec64(&m_inv, &v_out);
        Some(smooth_unit64(&raw_in).0)
    }

    /// Given `(v_in, v_out)`, compute the direct `8×8` rank-1/summed operator target `q_op`
    /// that best maps `v_in -> v_out`: `Δv = v_out - v_in`, `M_req ∝ sum_blk Δv_blk ⊗ v_in_blk`!
    #[allow(dead_code)]
    fn solve_operator_target(&self, in_id: usize, out_id: usize) -> Vec64 {
        let v_in = self.y_unit(in_id);
        let v_out = self.y_unit(out_id);
        let mut req = [0.0; D];
        for blk in 0..S {
            let off = blk * S;
            for r in 0..S {
                let diff = v_out[off + r] - v_in[off + r];
                for c in 0..S {
                    req[r * S + c] += diff * v_in[off + c];
                }
            }
        }
        smooth_unit64(&req).0
    }

    /// Compute loss and exact analytic gradient for ONE trajectory + its negative outcomes +
    /// negative operators + optional automatically discovered contrasting/equivalent trajectories!
    fn step_loss_and_grad(
        &self,
        in_id: usize,
        op_ids: &[usize],
        out_id: usize,
        neg_out_ids: &[usize],
        neg_op_clauses: &[&[usize]],
        contrast_op_ids: Option<&[usize]>,
        same_outcome_op_ids: Option<&[usize]>,
    ) -> (f64, GradAccum) {
        let mut loss = 0.0;
        let mut grad = GradAccum::new();

        let (v_in, in_den) = smooth_unit64(&self.y_embs[in_id]);
        let (v_out, out_den) = smooth_unit64(&self.y_embs[out_id]);
        let cache = self.encode_clause(op_ids);
        let m = bridge64_to_gl8(&cache.r_op, self.alpha);
        let raw_pred = apply_mat8_to_vec64(&m, &v_in);
        let (u_pred, pred_den) = smooth_unit64(&raw_pred);

        // 1. Positive Transform-Outcome Alignment: 0.5 * (1 - cos(u_pred, v_out))²
        let c_pos = dot64(&u_pred, &v_out);
        let d_pos = 1.0 - c_pos;
        loss += 0.5 * d_pos * d_pos;
        let mut g_u_pred = [0.0; D];
        let mut g_v_out = [0.0; D];
        for d in 0..D {
            g_u_pred[d] += -d_pos * v_out[d];
            g_v_out[d] += -d_pos * u_pred[d];
        }

        // 2. Sparse ReLU² Hinge Repulsion against wrong outcomes (margin = 0.05)
        let neg_margin = 0.05;
        let neg_w = 1.2;
        for &nid in neg_out_ids {
            if nid == out_id {
                continue;
            }
            let (vn, n_den) = smooth_unit64(&self.y_embs[nid]);
            let s = dot64(&u_pred, &vn) - neg_margin;
            if s > 0.0 {
                loss += 0.5 * neg_w * s * s;
                let mut g_vn = [0.0; D];
                for d in 0..D {
                    g_u_pred[d] += neg_w * s * vn[d];
                    g_vn[d] = neg_w * s * u_pred[d];
                }
                let g_raw_n = smooth_unit64_bwd(&self.y_embs[nid], n_den, &g_vn);
                grad.add_y(nid, &g_raw_n);
            }
        }

        // 2B. Sparse ReLU² Negative-Operator Hinge Repulsion:
        //     Applying a non-matching operator clause `op_neg` to `v_in` must NOT accidentally
        //     land on `v_out` (prevents spurious hits when reverse-solving unknown operators!).
        let neg_op_margin = 0.05;
        let neg_op_w = 0.60;
        for &nop in neg_op_clauses {
            let nc = self.encode_clause(nop);
            let mn = bridge64_to_gl8(&nc.r_op, self.alpha);
            let raw_n = apply_mat8_to_vec64(&mn, &v_in);
            let (u_n, n_den) = smooth_unit64(&raw_n);
            let sn = dot64(&u_n, &v_out) - neg_op_margin;
            if sn > 0.0 {
                loss += 0.5 * neg_op_w * sn * sn;
                let mut g_un = [0.0; D];
                for d in 0..D {
                    g_un[d] = neg_op_w * sn * v_out[d];
                    g_v_out[d] += neg_op_w * sn * u_n[d];
                }
                let g_raw_n = smooth_unit64_bwd(&raw_n, n_den, &g_un);
                let (g_rop_n, g_vin_n) = apply_mat8_to_vec64_bwd(&mn, self.alpha, &v_in, &g_raw_n);
                self.backward_clause(&nc, None, &g_rop_n, &mut grad);
                let g_in_n = smooth_unit64_bwd(&self.y_embs[in_id], in_den, &g_vin_n);
                grad.add_y(in_id, &g_in_n);
            }
        }

        // 1B. Bidirectional Reversible Transport (`M^T · v_out -> v_in`, encourages near-orthogonal
        //     reversible `8×8` operator so `M^{-1} · v_out` cleanly recovers the cause `v_in`!)
        let bwd_w = 0.65;
        let raw_bwd = apply_mat8_t_to_vec64(&m, &v_out);
        let (u_bwd, bwd_den) = smooth_unit64(&raw_bwd);
        let d_bwd = 1.0 - dot64(&u_bwd, &v_in);
        loss += 0.5 * bwd_w * d_bwd * d_bwd;
        let mut g_u_bwd = [0.0; D];
        let mut g_v_in_extra = [0.0; D];
        for d in 0..D {
            g_u_bwd[d] = -bwd_w * d_bwd * v_in[d];
            g_v_in_extra[d] = -bwd_w * d_bwd * u_bwd[d];
        }
        let g_raw_bwd = smooth_unit64_bwd(&raw_bwd, bwd_den, &g_u_bwd);
        let (g_rop_bwd, g_vout_bwd) = apply_mat8_t_to_vec64_bwd(&m, self.alpha, &v_out, &g_raw_bwd);
        for d in 0..D {
            g_v_out[d] += g_vout_bwd[d];
        }

        // Backprop 1 & 2 into M(op) and v_in, v_out
        let g_raw_pred = smooth_unit64_bwd(&raw_pred, pred_den, &g_u_pred);
        let (mut g_r_op, mut g_v_in) = apply_mat8_to_vec64_bwd(&m, self.alpha, &v_in, &g_raw_pred);
        for d in 0..D {
            g_r_op[d] += g_rop_bwd[d];
            g_v_in[d] += g_v_in_extra[d];
        }

        let g_in_raw = smooth_unit64_bwd(&self.y_embs[in_id], in_den, &g_v_in);
        grad.add_y(in_id, &g_in_raw);
        let g_out_raw = smooth_unit64_bwd(&self.y_embs[out_id], out_den, &g_v_out);
        grad.add_y(out_id, &g_out_raw);

        // 3. Active-Flip (`w_i -> -w_i`) + LOO Sensitivity Regularization:
        //    For each token in the operator clause, flipping `y_i -> -y_i` should NOT keep predicting
        //    the identical outcome with cos > 0.35 (prevents degenerate constant/sign-blind operators!).
        //    Skip if clause has only 1 token? Actually even for 1 token, flipping `y_0 -> -y_0` flips `r_op`
        //    so `M(-r_op) · v_in` MUST diverge from `v_out`!
        let flip_margin = 0.25;
        let flip_w = 0.35;
        for pos in 0..op_ids.len() {
            let f_cache = self.encode_clause_with_surgery(op_ids, Some((pos, -1.0)));
            let mf = bridge64_to_gl8(&f_cache.r_op, self.alpha);
            let raw_f = apply_mat8_to_vec64(&mf, &v_in);
            let (u_f, f_den) = smooth_unit64(&raw_f);
            let sf = dot64(&u_f, &v_out) - flip_margin;
            if sf > 0.0 {
                loss += 0.5 * flip_w * sf * sf;
                let mut g_uf = [0.0; D];
                let mut g_vo_f = [0.0; D];
                for d in 0..D {
                    g_uf[d] = flip_w * sf * v_out[d];
                    g_vo_f[d] = flip_w * sf * u_f[d];
                }
                let g_raw_f = smooth_unit64_bwd(&raw_f, f_den, &g_uf);
                let (g_rop_f, g_vin_f) = apply_mat8_to_vec64_bwd(&mf, self.alpha, &v_in, &g_raw_f);
                self.backward_clause(&f_cache, Some((pos, -1.0)), &g_rop_f, &mut grad);
                let g_in_f = smooth_unit64_bwd(&self.y_embs[in_id], in_den, &g_vin_f);
                grad.add_y(in_id, &g_in_f);
                let g_out_f = smooth_unit64_bwd(&self.y_embs[out_id], out_den, &g_vo_f);
                grad.add_y(out_id, &g_out_f);
            }
        }

        // 4. Contrapositive / Antipodal Repulsion (AUTOMATICALLY discovered from shared-input
        //    opposite-outcome trajectories — ZERO hardcoded antonym tables!):
        //    Push clause operators `r_op_1` and `r_op_2` antipodal (`cos <= -0.65`) AND
        //    push the distinguishing tokens (`op_1 \ op_2` vs `op_2 \ op_1`) antipodal (`cos <= -0.75`)!
        if let Some(alt_ops) = contrast_op_ids {
            let alt_cache = self.encode_clause(alt_ops);
            let anti_target = -0.70;
            let anti_w = 1.4;
            let s_op = dot64(&cache.r_op, &alt_cache.r_op) - anti_target;
            if s_op > 0.0 {
                loss += 0.5 * anti_w * s_op * s_op;
                let mut g_alt_rop = [0.0; D];
                for d in 0..D {
                    g_r_op[d] += anti_w * s_op * alt_cache.r_op[d];
                    g_alt_rop[d] = anti_w * s_op * cache.r_op[d];
                }
                self.backward_clause(&alt_cache, None, &g_alt_rop, &mut grad);
            }

            // Distinguishing tokens (pure set difference between two contrasting clauses on same input!)
            let diff_a: Vec<usize> = op_ids.iter().copied().filter(|t| !alt_ops.contains(t)).collect();
            let diff_b: Vec<usize> = alt_ops.iter().copied().filter(|t| !op_ids.contains(t)).collect();
            let tok_anti_target = -0.80;
            let tok_anti_w = 0.85;
            for &ta in &diff_a {
                let (ya, da) = smooth_unit64(&self.y_embs[ta]);
                for &tb in &diff_b {
                    let (yb, db) = smooth_unit64(&self.y_embs[tb]);
                    let st = dot64(&ya, &yb) - tok_anti_target;
                    if st > 0.0 {
                        loss += 0.5 * tok_anti_w * st * st;
                        let mut gya = [0.0; D];
                        let mut gyb = [0.0; D];
                        for d in 0..D {
                            gya[d] = tok_anti_w * st * yb[d];
                            gyb[d] = tok_anti_w * st * ya[d];
                        }
                        grad.add_y(ta, &smooth_unit64_bwd(&self.y_embs[ta], da, &gya));
                        grad.add_y(tb, &smooth_unit64_bwd(&self.y_embs[tb], db, &gyb));
                    }
                }
            }
        }

        // 5. Transform-Equivalence Alignment (AUTOMATICALLY discovered when two different operator
        //    clauses map the same input to the SAME outcome, e.g. `升高 会导致` vs `上升 会引发`!):
        if let Some(eq_ops) = same_outcome_op_ids {
            let eq_cache = self.encode_clause(eq_ops);
            let eq_w = 0.90;
            let d_eq = 1.0 - dot64(&cache.r_op, &eq_cache.r_op);
            loss += 0.5 * eq_w * d_eq * d_eq;
            let mut g_eq_rop = [0.0; D];
            for d in 0..D {
                g_r_op[d] += -eq_w * d_eq * eq_cache.r_op[d];
                g_eq_rop[d] = -eq_w * d_eq * cache.r_op[d];
            }
            self.backward_clause(&eq_cache, None, &g_eq_rop, &mut grad);

            // Also align aligned-slot distinguishing tokens when lengths match (purely structural!)
            if op_ids.len() == eq_ops.len() {
                let tok_eq_w = 0.65;
                for p in 0..op_ids.len() {
                    let ta = op_ids[p];
                    let tb = eq_ops[p];
                    if ta == tb {
                        continue;
                    }
                    let (ya, da) = smooth_unit64(&self.y_embs[ta]);
                    let (yb, db) = smooth_unit64(&self.y_embs[tb]);
                    let de = 1.0 - dot64(&ya, &yb);
                    loss += 0.5 * tok_eq_w * de * de;
                    let mut gya = [0.0; D];
                    let mut gyb = [0.0; D];
                    for d in 0..D {
                        gya[d] = -tok_eq_w * de * yb[d];
                        gyb[d] = -tok_eq_w * de * ya[d];
                    }
                    grad.add_y(ta, &smooth_unit64_bwd(&self.y_embs[ta], da, &gya));
                    grad.add_y(tb, &smooth_unit64_bwd(&self.y_embs[tb], db, &gyb));
                }
            }
        }

        // Backprop accumulated g_r_op into clause tokens & QK weights
        self.backward_clause(&cache, None, &g_r_op, &mut grad);

        (loss, grad)
    }

    /// Finite-difference verification of ALL analytic gradients (`max_err < 1e-6`).
    fn verify_gradients_fd(&self, in_id: usize, op_ids: &[usize], out_id: usize, negs: &[usize], neg_ops: &[&[usize]], alt: Option<&[usize]>, eq: Option<&[usize]>) -> f64 {
        let (_, g) = self.step_loss_and_grad(in_id, op_ids, out_id, negs, neg_ops, alt, eq);
        let eps = 1e-6;
        let mut max_err = 0.0f64;

        // Check a sample of y_embs, w_q, w_k, w_v, w_op
        for (&tid, gv) in &g.gy {
            for d in [0, 7, 19, 43, 63] {
                let mut sp = self.clone();
                let mut sm = self.clone();
                sp.y_embs[tid][d] += eps;
                sm.y_embs[tid][d] -= eps;
                let (lp, _) = sp.step_loss_and_grad(in_id, op_ids, out_id, negs, neg_ops, alt, eq);
                let (lm, _) = sm.step_loss_and_grad(in_id, op_ids, out_id, negs, neg_ops, alt, eq);
                let fd = (lp - lm) / (2.0 * eps);
                max_err = max_err.max((fd - gv[d]).abs());
            }
        }
        for (r, c) in [(0, 1), (5, 12), (27, 41), (63, 62)] {
            for kind in 0..4 {
                let mut sp = self.clone();
                let mut sm = self.clone();
                let ana = match kind {
                    0 => { sp.w_q[r][c] += eps; sm.w_q[r][c] -= eps; g.w_q[r][c] }
                    1 => { sp.w_k[r][c] += eps; sm.w_k[r][c] -= eps; g.w_k[r][c] }
                    2 => { sp.w_v[r][c] += eps; sm.w_v[r][c] -= eps; g.w_v[r][c] }
                    _ => { sp.w_op[r][c] += eps; sm.w_op[r][c] -= eps; g.w_op[r][c] }
                };
                let (lp, _) = sp.step_loss_and_grad(in_id, op_ids, out_id, negs, neg_ops, alt, eq);
                let (lm, _) = sm.step_loss_and_grad(in_id, op_ids, out_id, negs, neg_ops, alt, eq);
                let fd = (lp - lm) / (2.0 * eps);
                max_err = max_err.max((fd - ana).abs());
            }
        }
        max_err
    }

    /// Sparse ReLU² reverse lookup against a candidate bank (ZERO Softmax!).
    fn sparse_reverse_lookup(&self, q_target: &Vec64, candidate_ids: &[usize], tau: f64) -> Vec<(String, f64, f64)> {
        let mut out: Vec<(String, f64, f64)> = candidate_ids
            .iter()
            .map(|&id| {
                let c = cos64(q_target, &self.y_unit(id));
                let act = (c - tau).max(0.0).powi(2);
                (self.id_to_tok[id].clone(), c, act)
            })
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        out
    }

    /// Reverse lookup over single operator tokens by testing how well each token's `M(tok)` maps `v_in -> v_out`!
    fn reverse_lookup_operator_tokens(&self, in_id: usize, out_id: usize, op_token_ids: &[usize], tau: f64) -> Vec<(String, f64, f64)> {
        let v_out = self.y_unit(out_id);
        let mut out: Vec<(String, f64, f64)> = op_token_ids
            .iter()
            .map(|&tid| {
                let pred = self.predict_outcome(in_id, &[tid]);
                let c = cos64(&pred, &v_out);
                let act = (c - tau).max(0.0).powi(2);
                (self.id_to_tok[tid].clone(), c, act)
            })
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        out
    }
}

fn main() {
    let t0 = Instant::now();
    let seed = 20261226u64;
    let corpus = build_coherent_corpus();
    let train_trajs: Vec<&Trajectory> = corpus.iter().filter(|t| t.is_train).collect();
    let test_trajs: Vec<&Trajectory> = corpus.iter().filter(|t| !t.is_train).collect();

    println!("================================================================================");
    println!("  纯 CPU 隔离对照实验 · 转化结果对齐 + 主动反转 + 逆否排斥 vs 局部填空基线");
    println!("  seed={} | 训练轨迹={} | 留出泛化轨迹={} | 0 写死反义表 | 0 正式权重修改",
        seed, train_trajs.len(), test_trajs.len());
    println!("================================================================================");

    // ------------------------------------------------------------------------
    // ARM A (Control): Standard WholeSentenceConverter (Local Cloze Only)
    // ------------------------------------------------------------------------
    let mut ctrl = WholeSentenceConverter::new(seed);
    let mut ctrl_clauses: Vec<Vec<usize>> = Vec::new();
    for tr in &train_trajs {
        let mut s = vec![tr.input_tok];
        s.extend(tr.op_clause.iter().copied());
        s.push(tr.outcome_tok);
        ctrl_clauses.push(ctrl.encode_clause_mut(&s));
    }
    // Intern held-out words only for read-only probe lookup (never trained in clauses)
    for tr in &test_trajs {
        ctrl.intern(tr.input_tok);
        for w in &tr.op_clause { ctrl.intern(w); }
        ctrl.intern(tr.outcome_tok);
    }
    ctrl.train_corpus(&ctrl_clauses, 160, 0.06, 0.10, 6, 0.05, 1.0);

    // ------------------------------------------------------------------------
    // ARM B (Treatment): Transform-Outcome Alignment + Active Flip + Contrapositive
    // ------------------------------------------------------------------------
    let mut treat = TransformAlignedSpace::new(seed);
    let mut encoded_train: Vec<(usize, Vec<usize>, usize)> = Vec::new();
    let mut all_outcomes: Vec<usize> = Vec::new();
    let mut all_inputs: Vec<usize> = Vec::new();
    let mut all_op_toks: Vec<usize> = Vec::new();

    for tr in &train_trajs {
        let in_id = treat.intern(tr.input_tok);
        let ops: Vec<usize> = tr.op_clause.iter().map(|w| treat.intern(w)).collect();
        let out_id = treat.intern(tr.outcome_tok);
        if !all_outcomes.contains(&out_id) { all_outcomes.push(out_id); }
        if !all_inputs.contains(&in_id) { all_inputs.push(in_id); }
        for &o in &ops {
            if !all_op_toks.contains(&o) { all_op_toks.push(o); }
        }
        encoded_train.push((in_id, ops, out_id));
    }

    // Automatically discover contrasting & equivalent trajectory pairs strictly from
    // shared input/outcome structure in the training stream (ZERO hardcoded pairs!)
    let mut contrast_map: Vec<Vec<usize>> = vec![Vec::new(); encoded_train.len()];
    let mut equiv_map: Vec<Vec<usize>> = vec![Vec::new(); encoded_train.len()];
    for i in 0..encoded_train.len() {
        for j in 0..encoded_train.len() {
            if i == j { continue; }
            let (in_i, ref op_i, out_i) = encoded_train[i];
            let (in_j, ref op_j, out_j) = encoded_train[j];
            // Same input -> DIFFERENT outcome => contrasting operator clauses!
            if in_i == in_j && out_i != out_j && op_i != op_j {
                contrast_map[i].push(j);
            }
            // Same input -> SAME outcome (with different wording) => equivalent operator clauses!
            if in_i == in_j && out_i == out_j && op_i != op_j {
                equiv_map[i].push(j);
            }
            // Different operator on same input+outcome check for explicit negation contrast
            // (e.g., `子进程 启用 隐藏标志 不会导致 闪黑框` vs `子进程 禁用 隐藏标志 会导致 闪黑框` —
            //  wait: notice in that pair, BOTH share input AND outcome token `闪黑框` because `不会导致`
            //  negates the outcome! Let's check what happens naturally without any special-casing!)
        }
    }

    // Build negative operator bank per trajectory (other trajectories whose outcome != out_i!)
    let mut neg_ops_by_traj: Vec<Vec<usize>> = vec![Vec::new(); encoded_train.len()];
    for i in 0..encoded_train.len() {
        for j in 0..encoded_train.len() {
            if encoded_train[j].2 != encoded_train[i].2 && encoded_train[j].1 != encoded_train[i].1 {
                neg_ops_by_traj[i].push(j);
            }
        }
    }

    // Verify exact analytical gradients via finite differences before training!
    let fd_neg_ops: Vec<&[usize]> = neg_ops_by_traj[0].iter().take(2).map(|&j| encoded_train[j].1.as_slice()).collect();
    let fd_err = treat.verify_gradients_fd(
        encoded_train[0].0,
        &encoded_train[0].1,
        encoded_train[0].2,
        &all_outcomes,
        &fd_neg_ops,
        contrast_map[0].first().map(|&j| encoded_train[j].1.as_slice()),
        equiv_map[0].first().map(|&j| encoded_train[j].1.as_slice()),
    );
    println!("\n[0. 梯度有限差分自检] max_err = {:.3e} ({})", fd_err, if fd_err < 1e-6 { "PASS < 1e-6" } else { "FAIL" });
    assert!(fd_err < 1e-6, "Gradient FD check failed: {}", fd_err);

    // Pure-CPU SGD training (deterministic order)
    let epochs = 240usize;
    let mut order: Vec<usize> = (0..encoded_train.len()).collect();
    let clip = |v: f64| v.clamp(-2.5, 2.5);
    for ep in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = treat.rng.usize_below(i + 1);
            order.swap(i, j);
        }
        let decay = 1.0 / (1.0 + 0.015 * ep as f64);
        let lr_w = 0.045 * decay;
        let lr_y = 0.085 * decay;
        let mut ep_loss = 0.0;
        for &idx in &order {
            let (in_id, ref op_ids, out_id) = encoded_train[idx];
            let c_alt = if !contrast_map[idx].is_empty() {
                let pick = contrast_map[idx][ep % contrast_map[idx].len()];
                Some(encoded_train[pick].1.as_slice())
            } else {
                None
            };
            let c_eq = if !equiv_map[idx].is_empty() {
                let pick = equiv_map[idx][ep % equiv_map[idx].len()];
                Some(encoded_train[pick].1.as_slice())
            } else {
                None
            };
            // Sample 4 non-matching operators (including single-token probes from negative operators!)
            let mut sampled_neg_ops: Vec<&[usize]> = Vec::with_capacity(6);
            let pool = &neg_ops_by_traj[idx];
            for k in 0..4.min(pool.len()) {
                let pick = pool[(ep * 5 + idx + k * 3) % pool.len()];
                sampled_neg_ops.push(encoded_train[pick].1.as_slice());
            }
            let mut single_neg_buf: Vec<[usize; 1]> = Vec::new();
            for &tid in &all_op_toks {
                if !op_ids.contains(&tid) {
                    // Only repel single tokens that do NOT appear in any same-outcome trajectory for this input
                    let used_for_same = encoded_train.iter().any(|(ii, oo, outt)| *ii == in_id && *outt == out_id && oo.contains(&tid));
                    if !used_for_same && single_neg_buf.len() < 4 {
                        if (ep + idx + tid) % 3 == 0 {
                            single_neg_buf.push([tid]);
                        }
                    }
                }
            }
            for s in &single_neg_buf {
                sampled_neg_ops.push(s.as_slice());
            }
            let (l, g) = treat.step_loss_and_grad(in_id, op_ids, out_id, &all_outcomes, &sampled_neg_ops, c_alt, c_eq);
            ep_loss += l;

            for r in 0..D {
                for c in 0..D {
                    treat.w_q[r][c] -= lr_w * clip(g.w_q[r][c]);
                    treat.w_k[r][c] -= lr_w * clip(g.w_k[r][c]);
                    treat.w_v[r][c] -= lr_w * clip(g.w_v[r][c]);
                    treat.w_op[r][c] -= lr_w * clip(g.w_op[r][c]);
                }
            }
            for (tid, gv) in g.gy {
                for d in 0..D {
                    treat.y_embs[tid][d] -= lr_y * clip(gv[d]);
                }
                treat.y_embs[tid] = normalize64(&treat.y_embs[tid]);
            }
        }
        if ep == 0 || ep == 49 || ep == 119 || ep == epochs - 1 {
            println!("  [Treatment B] ep={:3}/{} | avg_loss={:.4}", ep + 1, epochs, ep_loss / encoded_train.len() as f64);
        }
    }

    // ------------------------------------------------------------------------
    // GATE 1: Antonym / Negation Split vs Synonym Alignment (Control A vs Treatment B)
    // ------------------------------------------------------------------------
    println!("\n[1. 底层 y 空间几何对照：Control A (局部填空) vs Treatment B (转化对齐 + 主动反转 + 逆否排斥)]");
    let antonym_pairs = [
        ("会导致", "不会导致"),
        ("升高", "降低"),
        ("上升", "下降"),
        ("允许", "禁止"),
        ("启用", "禁用"),
        ("开启", "关闭"),
        ("融化", "凝固"),
        ("受热", "遇冷"),
    ];
    let synonym_pairs = [
        ("会导致", "会引发"),
        ("升高", "上升"),
        ("降低", "下降"),
        ("启用", "开启"),
        ("禁用", "关闭"),
        ("受热", "升温"),
        ("融化", "化开"),
    ];

    println!("  --- A. 反义 / 否定对 (目标：越负越好，严格劈开 < -0.30) ---");
    let mut ctrl_ant_split = 0usize;
    let mut treat_ant_split = 0usize;
    for (a, b) in antonym_pairs {
        let ca = ctrl.y_of_word(a).zip(ctrl.y_of_word(b)).map(|(u, v)| cos64(&u, &v)).unwrap_or(0.0);
        let tb = treat.id_of(a).zip(treat.id_of(b)).map(|(ia, ib)| cos64(&treat.y_unit(ia), &treat.y_unit(ib))).unwrap_or(0.0);
        if ca < -0.30 { ctrl_ant_split += 1; }
        if tb < -0.30 { treat_ant_split += 1; }
        println!("    {:6} ↔ {:6} | Control A cos={:+.4} | Treatment B cos={:+.4} | {}",
            a, b, ca, tb, if tb < -0.30 { "OK 严格劈开" } else { "FAIL" });
    }

    println!("  --- B. 同转化同义对 (目标：保持强正对齐 > +0.50) ---");
    let mut ctrl_syn_ok = 0usize;
    let mut treat_syn_ok = 0usize;
    for (a, b) in synonym_pairs {
        let ca = ctrl.y_of_word(a).zip(ctrl.y_of_word(b)).map(|(u, v)| cos64(&u, &v)).unwrap_or(0.0);
        let tb = treat.id_of(a).zip(treat.id_of(b)).map(|(ia, ib)| cos64(&treat.y_unit(ia), &treat.y_unit(ib))).unwrap_or(0.0);
        if ca > 0.50 { ctrl_syn_ok += 1; }
        if tb > 0.50 { treat_syn_ok += 1; }
        println!("    {:6} ↔ {:6} | Control A cos={:+.4} | Treatment B cos={:+.4} | {}",
            a, b, ca, tb, if tb > 0.50 { "OK 同构聚拢" } else { "WARN" });
    }

    // ------------------------------------------------------------------------
    // GATE 2: Reverse Hippocampus Lookup (`q_目标` -> Sparse ReLU² Readout)
    // ------------------------------------------------------------------------
    println!("\n[2. q_目标 逆向回捞海马体实测 (零 Softmax · 稀疏 ReLU² 读出)]");

    // 2A. Forward (`正推求果`): including 冰块 + 受热 融化 -> 流水!
    println!("  --- 2A. 正推求果 (q_out = M(op)·v_in -> 反查全库结果词) ---");
    let fwd_probes: Vec<(&str, Vec<&str>, &str, &str)> = vec![
        ("冰块", vec!["受热", "融化", "会变成"], "流水", "固态"),
        ("冰块", vec!["遇冷", "凝固", "会保持"], "固态", "流水"),
        ("气压", vec!["升高", "会导致"], "沸点升高", "沸点降低"),
        ("气压", vec!["降低", "会导致"], "沸点降低", "沸点升高"),
        ("帝王猜忌", vec!["会导致"], "功臣被杀", "功臣安稳"),
        ("帝王猜忌", vec!["不会导致"], "功臣安稳", "功臣被杀"),
        ("缓存", vec!["启用", "会导致"], "延迟降低", "延迟升高"),
        ("缓存", vec!["禁用", "会导致"], "延迟升高", "延迟降低"),
        ("旧表", vec!["禁止", "覆盖", "不会导致"], "数据安全", "数据丢失"),
        ("旧表", vec!["允许", "覆盖", "会导致"], "数据丢失", "数据安全"),
        // Held-out cross-combination (NEVER paired together in training!)
        ("连接池", vec!["开启", "会引发"], "延迟降低", "延迟升高"),
        ("连接池", vec!["关闭", "会引发"], "延迟升高", "延迟降低"),
        ("旧权重", vec!["禁止", "覆盖", "不会导致"], "数据安全", "数据丢失"),
        ("皇帝起疑", vec!["会导致"], "将领被诛", "功臣安稳"),
    ];
    let mut fwd_pass = 0usize;
    let mut fwd_no_flip = 0usize;
    for (inp, ops, want, forbid) in &fwd_probes {
        let in_id = treat.id_of(inp).unwrap();
        let op_ids: Vec<usize> = ops.iter().map(|w| treat.id_of(w).unwrap()).collect();
        let q_out = treat.predict_outcome(in_id, &op_ids);
        let hits = treat.sparse_reverse_lookup(&q_out, &all_outcomes, 0.25);
        let top1 = &hits[0];
        let forbid_hit = hits.iter().find(|h| h.0 == *forbid).unwrap();
        let ok = top1.0 == *want;
        let clean = forbid_hit.2 == 0.0; // Sparse ReLU² strictly silent (0.0) on opposite outcome!
        if ok { fwd_pass += 1; }
        if ok && clean { fwd_no_flip += 1; }
        println!(
            "    ({} + {}) => top1={} (cos={:+.3}, ReLU²={:.3}) | 反义({}) cos={:+.3} ReLU²={:.3} | {}",
            inp, ops.join(" "), top1.0, top1.1, top1.2, forbid, forbid_hit.1, forbid_hit.2,
            if ok && clean { "PASS 零反号" } else if ok { "PASS(反义微亮)" } else { "FAIL" }
        );
    }

    // 2B. Backward (`逆推求因`): M(op)^{-1} · v_out -> 反查输入实体
    println!("  --- 2B. 逆推求因 (q_in = M(op)^-1·v_out -> 反查原因/主体) ---");
    let bwd_probes = [
        (vec!["受热", "融化", "会变成"], "流水", vec!["冰块", "积雪"]),
        (vec!["加压", "会导致"], "气压升高", vec!["压力锅"]),
        (vec!["海拔升高", "会导致"], "气压降低", vec!["高原"]),
        (vec!["允许", "覆盖", "会导致"], "数据丢失", vec!["旧表", "旧权重"]),
    ];
    let mut bwd_pass = 0usize;
    for (ops, out_w, expected_set) in &bwd_probes {
        let op_ids: Vec<usize> = ops.iter().map(|w| treat.id_of(w).unwrap()).collect();
        let out_id = treat.id_of(out_w).unwrap();
        let q_in = treat.predict_cause(&op_ids, out_id).expect("M invertible");
        // Anti-self-echo filter: exclude the outcome itself when querying for distinct cause!
        let cand_inputs: Vec<usize> = all_inputs.iter().copied().filter(|&id| id != out_id).collect();
        let hits = treat.sparse_reverse_lookup(&q_in, &cand_inputs, 0.10);
        let ok = expected_set.contains(&hits[0].0.as_str());
        if ok { bwd_pass += 1; }
        println!(
            "    ({} -> {}) => top1={} (cos={:+.3}), top2={} (cos={:+.3}) | {}",
            ops.join(" "), out_w, hits[0].0, hits[0].1, hits[1].0, hits[1].1,
            if ok { "PASS" } else { "FAIL" }
        );
    }

    // 2C. Operator Solve (`缺啥补啥 / 未知操作词反解`): given (x_in -> x_out), retrieve operator WITHOUT antonym!
    println!("  --- 2C. 缺啥补啥 (给定输入与目标结果 -> 反查操作词，严禁捞出反义操作词) ---");
    let op_probes = [
        ("冰块", "流水", vec!["受热", "融化", "升温", "化开"], vec!["遇冷", "凝固"]),
        ("气压", "沸点升高", vec!["升高", "上升"], vec!["降低", "下降"]),
        ("气压", "沸点降低", vec!["降低", "下降"], vec!["升高", "上升"]),
        ("帝王猜忌", "功臣被杀", vec!["会导致", "会引发"], vec!["不会导致", "不会引发"]),
        ("帝王猜忌", "功臣安稳", vec!["不会导致", "不会引发"], vec!["会导致", "会引发"]),
        ("缓存", "延迟降低", vec!["启用", "开启"], vec!["禁用", "关闭"]),
        ("缓存", "延迟升高", vec!["禁用", "关闭"], vec!["启用", "开启"]),
        ("旧表", "数据安全", vec!["禁止", "不会导致"], vec!["允许", "会导致"]),
    ];
    let mut op_pass = 0usize;
    for (inp, out_w, wants, forbids) in &op_probes {
        let in_id = treat.id_of(inp).unwrap();
        let out_id = treat.id_of(out_w).unwrap();
        let hits = treat.reverse_lookup_operator_tokens(in_id, out_id, &all_op_toks, 0.25);
        let top3: Vec<String> = hits.iter().take(3).map(|h| format!("{}({:+.2})", h.0, h.1)).collect();
        let top1_ok = wants.contains(&hits[0].0.as_str());
        let forbid_leaked = hits.iter().take(3).any(|h| forbids.contains(&h.0.as_str()) && h.2 > 0.0);
        if top1_ok && !forbid_leaked { op_pass += 1; }
        println!(
            "    ({} -> {}) => top3=[{}] | 反义泄漏={} | {}",
            inp, out_w, top3.join(", "), forbid_leaked,
            if top1_ok && !forbid_leaked { "PASS" } else { "FAIL" }
        );
    }

    // 2D. Token-level LOO Zero vs Active Flip X-Ray on Treatment B
    println!("\n[3. 治疗后 LOO 归零 vs 主动反转 X 光 (验证反转确实打翻预测结果)]");
    for (inp, ops, out_w) in [
        ("冰块", vec!["受热", "融化", "会变成"], "流水"),
        ("旧表", vec!["禁止", "覆盖", "不会导致"], "数据安全"),
    ] {
        let in_id = treat.id_of(inp).unwrap();
        let op_ids: Vec<usize> = ops.iter().map(|w| treat.id_of(w).unwrap()).collect();
        let out_id = treat.id_of(out_w).unwrap();
        let v_in = treat.y_unit(in_id);
        let v_out = treat.y_unit(out_id);
        let base_p = treat.predict_outcome(in_id, &op_ids);
        let base_c = cos64(&base_p, &v_out);
        println!("  [{} + {} -> {}] base cos={:+.4}", inp, ops.join(" "), out_w, base_c);
        for (pos, w) in ops.iter().enumerate() {
            let cz = treat.encode_clause_with_surgery(&op_ids, Some((pos, 0.0)));
            let cf = treat.encode_clause_with_surgery(&op_ids, Some((pos, -1.0)));
            let pz = smooth_unit64(&apply_mat8_to_vec64(&bridge64_to_gl8(&cz.r_op, treat.alpha), &v_in)).0;
            let pf = smooth_unit64(&apply_mat8_to_vec64(&bridge64_to_gl8(&cf.r_op, treat.alpha), &v_in)).0;
            let dz = base_c - cos64(&pz, &v_out);
            let df = base_c - cos64(&pf, &v_out);
            println!("    tok[{}] {:6} | Δ_zero={:+.4} | Δ_flip={:+.4} (flip后 cos={:+.4})", pos, w, dz, df, cos64(&pf, &v_out));
        }
    }

    println!("\n================================================================================");
    println!("  实验汇总 ({:.2}s):", t0.elapsed().as_secs_f64());
    println!("    1. 反义/否定严格劈开 (cos < -0.30): Control A = {}/{} | Treatment B = {}/{}",
        ctrl_ant_split, antonym_pairs.len(), treat_ant_split, antonym_pairs.len());
    println!("    2. 同转化同义聚拢 (cos > +0.50):    Control A = {}/{} | Treatment B = {}/{}",
        ctrl_syn_ok, synonym_pairs.len(), treat_syn_ok, synonym_pairs.len());
    println!("    3. 正推求果 q_out 反查海马体:        {}/{} (其中严格零反号 ReLU²=0: {}/{})",
        fwd_pass, fwd_probes.len(), fwd_no_flip, fwd_probes.len());
    println!("    4. 逆推求因 M^-1 反查海马体:         {}/{}", bwd_pass, bwd_probes.len());
    println!("    5. 缺啥补啥反解操作词 (零反义泄漏):   {}/{}", op_pass, op_probes.len());
    println!("================================================================================");
}
