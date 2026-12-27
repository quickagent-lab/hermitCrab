//! Decoupled Pure-Rust Incremental Advanced Memory Engine (`hermitcrab_rs::memory_engine`).
//!
//! Designed specifically for mounting HermitCrab into QuickAgent (`codex-workspace-mcp`) as a
//! zero-Python, zero-external-DB, pure-CPU advanced memory & retrieval engine:
//!
//! - **Decoupled Lifecycle**:
//!   * Read-only frozen neural chassis (optional) is strictly separated from per-workspace /
//!     per-scope (`project` vs `personal`) incremental memory persisted in SQLite (WAL mode).
//!   * Supports millisecond incremental `ingest`, exact content-hash deduplication (`1x == 10,000x`),
//!     `invalidate` (tombstone / stale marking by `record_id`, `source_ref`, or `file_path` anchor),
//!     and chronological superseding (`superseded_by`) without rewriting monolithic `.hcv2` snapshots.
//! - **Mixed CN-EN + Code-Identifier Dynamic Open Vocabulary**:
//!   * Zero `<UNK>`, zero hardcoded CN-EN dictionaries or domain keyword lists.
//!   * Splits `camelCase`, `snake_case`, `path#symbol`, hex/constants, and Chinese open-vocab spans
//!     (with CJK bigrams for OOV robustness), dynamically growing the lexicon online.
//! - **Step-1 Verified Polarity-Split & Transform-Outcome Geometry**:
//!   * Uses the FD-verified 64D (`8×8` GL(8)) Dot-Product QK + Transform-Outcome Alignment +
//!     Active Flip (`w -> -w`) + Contrapositive Repulsion (`cos(op1, op2) <= -margin`) mechanism.
//!   * Zero Softmax, zero averaging dilution: sparse `ReLU²` reverse lookup (`q_目标 -> Hippocampus`),
//!     multi-hop causal chain expansion (`A -> B -> C`), and active polarity conflict detection!

use crate::hcom1_operator::Hcom1OperatorReasoner;
use crate::hippocampus_v2::bert512::Hippocampus512;
use crate::hippocampus_v2::clause_hippo_256::ClauseHippo256;
use crate::hippocampus_v2::nli_cross::{NliCrossEncoder512, NliVerdict};
use crate::reasoning_layer::{EvidenceSlot, ROLE_HISTORY_DONE, ROLE_TEXT_RULE};
use crate::v2::math64::{
    bridge64_to_gl8, cos64, dot64, mat8_inv, mat8_vec, normalize64, smooth_unit64,
    smooth_unit64_bwd, Mat8, Rng64, Vec64, D, S,
};
use rayon::prelude::*;
use rusqlite::{params, Connection, OptionalExtension};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

const SCHEMA_VERSION: i64 = 1;

// ============================================================================
// Public Request / Response Contracts (JSON-ready for QuickAgent integration)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryRecordInput {
    /// Stable external identity, e.g. `turn:<task_id>:<turn>` or `bp:<ns>.<Class>`.
    /// If empty, derived deterministically from `(source_kind, title, content_hash)`.
    #[serde(default)]
    pub record_id: String,
    #[serde(default = "default_scope")]
    pub scope: String, // "project" | "personal"
    #[serde(default = "default_source_kind")]
    pub source_kind: String, // "turn_evidence" | "blueprint_node" | "blueprint_relation" | "work_memory" | "decision" | "incident"
    #[serde(default)]
    pub source_ref: String, // e.g. "task_abc#turn:3", "src/tools/workspace.rs#search", "code.blueprint.Store"
    #[serde(default)]
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub anchors: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub code_hash: Option<String>,
    #[serde(default)]
    pub timestamp_unix: Option<u64>,
    /// Optional structured coherent trajectories `(input, op_clause, outcome)` attached to this record
    /// (e.g. from Blueprint edges or extracted causal sentences).
    #[serde(default)]
    pub trajectories: Vec<TrajectoryInput>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrajectoryInput {
    pub input: String,
    pub op_clause: Vec<String>,
    pub outcome: String,
}

fn default_scope() -> String {
    "project".to_string()
}

fn default_source_kind() -> String {
    "decision".to_string()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredMemoryRecord {
    pub record_id: String,
    pub scope: String,
    pub source_kind: String,
    pub source_ref: String,
    pub title: String,
    pub content: String,
    pub anchors: Vec<String>,
    pub tags: Vec<String>,
    pub code_hash: Option<String>,
    pub timestamp_unix: u64,
    pub stale: bool,
    pub superseded_by: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IngestReport {
    pub record_id: String,
    pub deduplicated: bool,
    pub trajectories_added: usize,
    pub online_steps: usize,
    pub vocab_size: usize,
    pub detected_conflicts: Vec<ConflictHit>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecallRequest {
    pub query: String,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub source_kind: Option<String>,
    #[serde(default)]
    pub include_stale: bool,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
}

fn default_top_k() -> usize {
    6
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecallHit {
    pub record_id: String,
    pub scope: String,
    pub source_kind: String,
    pub source_ref: String,
    pub title: String,
    pub content: String,
    pub anchors: Vec<String>,
    pub tags: Vec<String>,
    pub timestamp_unix: u64,
    pub stale: bool,
    /// Total sparse non-diluted relevance score.
    pub score: f64,
    pub lexical_score: f64,
    pub semantic_score: f64,
    #[serde(default)]
    pub fuzzy_surface_score: f64,
    pub transform_score: f64,
    /// `"aligned"` | `"neutral"` | `"opposite_polarity"`
    pub polarity_relation: String,
    pub polarity_cos: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_clause: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nli_verdict: Option<String>,
    /// Sparse `ReLU²` slot importance score from attached `HCOM1` 64D/8x8 operator brain (`0.0` if detached).
    #[serde(default)]
    pub operator_slot_score: f64,
    pub matched_tokens: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiHopChainHit {
    pub path_nodes: Vec<String>,
    pub hops: Vec<ChainHop>,
    pub support_score: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChainHop {
    pub from: String,
    pub op_clause: Vec<String>,
    pub to: String,
    pub record_id: String,
    pub source_ref: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TargetInferenceHit {
    pub direction: String, // "forward_outcome" | "backward_cause"
    pub given_entity: String,
    pub op_clause: Vec<String>,
    pub inferred_target: String,
    pub cos: f64,
    pub relu2: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConflictHit {
    pub record_a_id: String,
    pub record_a_ref: String,
    pub record_a_summary: String,
    pub record_a_timestamp: u64,
    pub record_b_id: String,
    pub record_b_ref: String,
    pub record_b_summary: String,
    pub record_b_timestamp: u64,
    pub shared_anchors: Vec<String>,
    pub polarity_cos: f64,
    pub reason: String,
}

/// Structured judgment produced by the optional attached `HCOM1` 64D/8x8 operator reasoning brain.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hcom1RecallSummary {
    /// One of `ACT_DIRECT` | `ACT_PREREQ` | `BLOCK_CONFLICT` | `ANSWER_TEXT` | `ASK_TEACHER`.
    pub decision: String,
    pub decision_logits: [f32; 5],
    pub nested_q_expr: String,
    pub evaluated_slots: usize,
    pub top_slot_score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_recalled_ref: Option<String>,
    #[serde(default)]
    pub gap_recalled_cos: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecallResponse {
    pub query: String,
    pub query_tokens: Vec<String>,
    pub hits: Vec<RecallHit>,
    pub opposite_polarity_hits: Vec<RecallHit>,
    pub multi_hop_chains: Vec<MultiHopChainHit>,
    pub inferred_targets: Vec<TargetInferenceHit>,
    pub conflicts: Vec<ConflictHit>,
    /// Self-aware confidence judgment: `true` means HermitCrab is confident and needs ZERO teacher help.
    pub confident: bool,
    /// When `!confident`, explains WHY HermitCrab wants to ask a teacher
    /// (`"oov_gap"` | `"low_confidence"` | `"ambiguous_top2"` | `"unresolved_conflict"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_reason: Option<String>,
    /// Exact unseen/ungrounded tokens in the query that triggered OOV uncertainty.
    #[serde(default)]
    pub oov_tokens: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operator_judgment: Option<Hcom1RecallSummary>,
    pub latency_ms: f64,
}

/// One deduplicated question HermitCrab autonomously queues when it detects it does not know enough.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherQuestion {
    pub question_id: String,
    pub kind: String,
    pub query: String,
    pub oov_tokens: Vec<String>,
    pub candidate_refs: Vec<String>,
    pub status: String, // "pending" | "learned" | "rejected"
    pub teacher_answer: String,
    pub created_at_unix: u64,
    pub resolved_at_unix: Option<u64>,
}

/// Result of locally verifying a teacher's lesson (target Blueprint lift + 0-forgetting check)
/// before committing it into long-term memory.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherCommitReport {
    pub question_id: String,
    pub accepted: bool,
    pub target_lifted: bool,
    pub regressions: usize,
    pub before_top1: Option<String>,
    pub after_top1: Option<String>,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InvalidateRequest {
    #[serde(default)]
    pub record_id: Option<String>,
    #[serde(default)]
    pub source_ref: Option<String>,
    #[serde(default)]
    pub anchor_path: Option<String>,
    #[serde(default)]
    pub superseded_by: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InvalidateReport {
    pub invalidated_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodeSymbolCardInput {
    pub symbol: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub signature: String,
    #[serde(default)]
    pub doc_comment: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub start_line: Option<usize>,
    #[serde(default)]
    pub end_line: Option<usize>,
    #[serde(default = "default_scope")]
    pub scope: String,
    #[serde(default)]
    pub timestamp_unix: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FileSymbolsSyncReport {
    pub file_path: String,
    pub added: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub invalidated: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompactStaleReport {
    pub purged_records: usize,
    pub remaining_stale: usize,
    pub active_records: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EngineStatus {
    pub schema_version: i64,
    pub active_records: usize,
    pub stale_records: usize,
    pub clauses: usize,
    pub trajectories: usize,
    pub vocab_size: usize,
    pub online_train_steps: usize,
    pub hippo256_attached: bool,
    pub hippo512_attached: bool,
    pub nli_cross_attached: bool,
    #[serde(default)]
    pub hcom1_attached: bool,
    pub scopes: Vec<String>,
}

// ============================================================================
// Mixed CN-EN + Code-Identifier Dynamic Open-Vocab Tokenizer (ZERO hardcoded dict)
// ============================================================================

#[inline]
fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF
    )
}

/// Tokenize mixed Chinese, English, file paths, and code identifiers (`camelCase`, `snake_case`,
/// `path#symbol`, `0x08000000`) using an open growing vocabulary (ZERO `<UNK>`, ZERO hardcoded bridges).
pub fn tokenize_mixed_open(raw: &str, known_vocab: &FxHashSet<String>, max_cjk_len: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let chars: Vec<char> = raw.chars().collect();
    let n = chars.len();
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];
        if is_cjk(ch) {
            // Collect contiguous CJK span
            let start = i;
            while i < n && is_cjk(chars[i]) {
                i += 1;
            }
            let span = &chars[start..i];
            let slen = span.len();
            // 1. Greedy longest-match against open vocab
            let mut p = 0usize;
            while p < slen {
                let mut matched = 0usize;
                let max_l = max_cjk_len.clamp(2, 8).min(slen - p);
                for l in (2..=max_l).rev() {
                    let cand: String = span[p..p + l].iter().collect();
                    if known_vocab.contains(&cand) {
                        out.push(cand);
                        matched = l;
                        break;
                    }
                }
                if matched > 0 {
                    p += matched;
                } else {
                    // Emit overlapping bigram for OOV Chinese robustness + single char if isolated
                    if p + 1 < slen {
                        let bg: String = span[p..p + 2].iter().collect();
                        out.push(bg);
                        p += 1;
                    } else {
                        if slen == 1 {
                            out.push(span[p].to_string());
                        }
                        p += 1;
                    }
                }
            }
            // Also keep compact short CJK phrase (2..=4 chars) intact so exact phrases like
            // `不会导致`/`隐藏标志`/`闪黑框` stay retrievable as atomic units
            if (2..=4).contains(&slen) {
                let whole: String = span.iter().collect();
                if !out.contains(&whole) {
                    out.push(whole);
                }
            }
        } else if ch.is_ascii_alphanumeric() || ch == '_' {
            let start = i;
            while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let raw_ident: String = chars[start..i].iter().collect();
            let lower_full = raw_ident.to_ascii_lowercase();
            if lower_full.len() >= 2 {
                out.push(lower_full.clone());
            }
            // Split snake_case & camelCase sub-tokens for natural matching (e.g. CREATE_NO_WINDOW -> create, no, window)
            let mut sub = String::new();
            let mut prev_lower = false;
            let mut prev_upper = false;
            for (idx, &c) in chars[start..i].iter().enumerate() {
                if c == '_' {
                    if sub.len() >= 2 {
                        let ls = sub.to_ascii_lowercase();
                        if ls != lower_full {
                            out.push(ls);
                        }
                    }
                    sub.clear();
                    prev_lower = false;
                    prev_upper = false;
                    continue;
                }
                let next_lower = start + idx + 1 < i && chars[start + idx + 1].is_ascii_lowercase();
                if c.is_ascii_uppercase() && (prev_lower || (prev_upper && next_lower)) && sub.len() >= 2 {
                    let ls = sub.to_ascii_lowercase();
                    if ls != lower_full {
                        out.push(ls);
                    }
                    sub.clear();
                }
                sub.push(c);
                prev_lower = c.is_ascii_lowercase();
                prev_upper = c.is_ascii_uppercase();
            }
            if sub.len() >= 2 {
                let ls = sub.to_ascii_lowercase();
                if ls != lower_full {
                    out.push(ls);
                }
            }
        } else {
            i += 1;
        }
    }

    // Preserve order while removing consecutive exact duplicates
    let mut deduped = Vec::with_capacity(out.len());
    let mut seen_run = FxHashSet::default();
    for t in out {
        if seen_run.insert(t.clone()) {
            deduped.push(t);
        }
    }
    deduped
}

fn fnv1a_hex(s: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{:016x}", h)
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn encode_vec64_blob(v: &Vec64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(D * 8);
    for &x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    buf
}

fn decode_vec64_blob(bytes: &[u8]) -> Option<Vec64> {
    if bytes.len() != D * 8 {
        return None;
    }
    let mut v = [0.0; D];
    for i in 0..D {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&bytes[i * 8..(i + 1) * 8]);
        v[i] = f64::from_le_bytes(arr);
    }
    Some(v)
}

fn encode_f32_blob(v: &[f32]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(v.len() * 4);
    for &x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    buf
}

fn decode_f32_blob(bytes: &[u8]) -> Vec<f32> {
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Vec::new();
    }
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn dot_f32(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut acc = 0.0f64;
    for i in 0..a.len() {
        acc += (a[i] as f64) * (b[i] as f64);
    }
    acc
}

/// Split a short paragraph (`title` + `content`) into independent natural clauses (`q_1, q_2, ...`)
/// so each rule/fact gets its own independent relation vector slot (NEVER averaged into one dense blob!).
fn split_into_independent_clauses(title: &str, content: &str) -> Vec<String> {
    let mut clauses: Vec<String> = Vec::new();
    let mut push_clean = |raw: &str| {
        let s = raw.trim();
        if s.chars().count() < 4 {
            return;
        }
        let clipped: String = s.chars().take(180).collect();
        if !clauses.iter().any(|c| c == &clipped) && clauses.len() < 16 {
            clauses.push(clipped);
        }
    };
    for part in title.split(|c| matches!(c, '。' | '！' | '？' | '；' | '\n')) {
        push_clean(part);
    }
    for part in content.split(|c| matches!(c, '。' | '！' | '？' | '；' | '\n')) {
        push_clean(part);
    }
    if clauses.is_empty() {
        let fallback = format!("{} {}", title.trim(), content.trim());
        let trimmed = fallback.trim();
        if !trimmed.is_empty() {
            clauses.push(trimmed.chars().take(180).collect());
        }
    }
    clauses
}

// ============================================================================
// Step-1 Verified 64D Transform-Outcome & Polarity-Split Geometric Core
// ============================================================================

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
    attn_z: Vec<f64>,
    attn_a: Vec<f64>,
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

fn apply_mat8_t_to_vec64(m: &Mat8, x: &Vec64) -> Vec64 {
    let mut mt = [[0.0; S]; S];
    for r in 0..S {
        for c in 0..S {
            mt[r][c] = m[c][r];
        }
    }
    apply_mat8_to_vec64(&mt, x)
}

fn apply_mat8_to_vec64_bwd(m: &Mat8, alpha: f64, x: &Vec64, g_out: &Vec64) -> (Vec64, Vec64) {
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

fn apply_mat8_t_to_vec64_bwd(m: &Mat8, alpha: f64, x: &Vec64, g_out: &Vec64) -> (Vec64, Vec64) {
    let mut g_m = [[0.0; S]; S];
    let mut g_x = [0.0; D];
    for blk in 0..S {
        let off = blk * S;
        for r in 0..S {
            let go = g_out[off + r];
            for c in 0..S {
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

/// Pure geometric **4-Party V-Conflict `(a, b, c, d)`** witness (ZERO string/stem heuristics!):
///
/// The true geometric meaning of V-conflict:
/// - Existing middle trajectory `b` sits between two anchor sides `a` and `c` (`a — b — c`, producing `out_b`).
/// - New trajectory `d` MUST also be close to BOTH `a` and `c`, YET demands an incompatible outcome
///   `out_d != out_b` (must stay far from `b`'s state) via a distinct switch token (`op_b \ op_d ≠ ∅`,
///   `op_d \ op_b ≠ ∅`).
/// - Coexisting graph fan-out edges (`is_fanout == true`, e.g. Blueprint `A calls B` and `A calls C`
///   or `A reads D`) NEVER assert "`d` must be far from `b`" — their optimization residual naturally
///   drops to `0` in the same space, yielding **0 false conflicts**!
#[derive(Clone, Debug)]
struct FourPartyWitness {
    side_a: usize,
    side_c: usize,
}

fn detect_four_party_v_conflict(
    in_b: usize,
    op_b: &[usize],
    out_b: usize,
    is_fanout_b: bool,
    in_d: usize,
    op_d: &[usize],
    out_d: usize,
    is_fanout_d: bool,
) -> Option<FourPartyWitness> {
    if is_fanout_b || is_fanout_d {
        return None;
    }
    if in_b != in_d || out_b == out_d || op_b == op_d {
        return None;
    }
    // Side `a` = shared input `in_b == in_d`; Side `c` = shared context/action token in `op_b ∩ op_d`.
    let side_c = op_b.iter().copied().find(|t| op_d.contains(t))?;
    // Both `b` and `d` must carry a non-empty distinguishing switch token (`禁止` vs `允许`, etc.)
    let has_diff_b = op_b.iter().any(|t| !op_d.contains(t));
    let has_diff_d = op_d.iter().any(|t| !op_b.contains(t));
    if has_diff_b && has_diff_d {
        Some(FourPartyWitness {
            side_a: in_b,
            side_c,
        })
    } else {
        None
    }
}

/// Online 64D Transform-Outcome & Polarity-Split Geometry (pure CPU, incremental updates).
#[derive(Clone)]
struct OnlineTransformGeometry {
    tok_to_id: FxHashMap<String, usize>,
    id_to_tok: Vec<String>,
    y_embs: Vec<Vec64>,
    w_q: [[f64; D]; D],
    w_k: [[f64; D]; D],
    w_v: [[f64; D]; D],
    w_op: [[f64; D]; D],
    alpha: f64,
    tau_qk: f64,
    dirty_tokens: FxHashSet<usize>,
}

impl OnlineTransformGeometry {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        let mut w_op = rng.mat64(0.35);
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
            dirty_tokens: FxHashSet::default(),
        }
    }

    fn intern(&mut self, tok: &str) -> usize {
        if let Some(&id) = self.tok_to_id.get(tok) {
            return id;
        }
        let id = self.id_to_tok.len();
        self.tok_to_id.insert(tok.to_string(), id);
        self.id_to_tok.push(tok.to_string());
        // Deterministic per-token initialization from token hash so cold-start order never drifts!
        let mut trng = Rng64::new(0x517c_c1b7_2722_0a95 ^ u64::from_str_radix(&fnv1a_hex(tok), 16).unwrap_or(1));
        self.y_embs.push(trng.unit_vec64());
        self.dirty_tokens.insert(id);
        id
    }

    fn load_token(&mut self, tok: String, y: Vec64) -> usize {
        if let Some(&id) = self.tok_to_id.get(&tok) {
            self.y_embs[id] = y;
            return id;
        }
        let id = self.id_to_tok.len();
        self.tok_to_id.insert(tok.clone(), id);
        self.id_to_tok.push(tok);
        self.y_embs.push(y);
        id
    }

    fn id_of(&self, tok: &str) -> Option<usize> {
        self.tok_to_id.get(tok).copied()
    }

    fn y_unit(&self, id: usize) -> Vec64 {
        smooth_unit64(&self.y_embs[id]).0
    }

    fn encode_clause_with_surgery(&self, tok_ids: &[usize], override_idx: Option<(usize, f64)>) -> ClauseCache {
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

    fn predict_outcome(&self, in_id: usize, op_ids: &[usize]) -> Vec64 {
        let cache = self.encode_clause(op_ids);
        let m = bridge64_to_gl8(&cache.r_op, self.alpha);
        let v_in = self.y_unit(in_id);
        smooth_unit64(&apply_mat8_to_vec64(&m, &v_in)).0
    }

    fn predict_cause(&self, op_ids: &[usize], out_id: usize) -> Option<Vec64> {
        let cache = self.encode_clause(op_ids);
        let m = bridge64_to_gl8(&cache.r_op, self.alpha);
        let m_inv = mat8_inv(&m)?;
        let v_out = self.y_unit(out_id);
        Some(smooth_unit64(&apply_mat8_to_vec64(&m_inv, &v_out)).0)
    }

    fn clause_operator_vec(&self, tok_ids: &[usize]) -> Option<Vec64> {
        if tok_ids.is_empty() {
            return None;
        }
        Some(self.encode_clause(tok_ids).r_op)
    }

    /// Online local step on a set of coherent trajectories (touches ONLY participating tokens + QK weights!).
    /// Each tuple is `(in_id, op_ids, out_id, is_fanout)`.
    fn train_trajectories_online(&mut self, trajs: &[(usize, Vec<usize>, usize, bool)], epochs: usize) -> usize {
        if trajs.is_empty() {
            return 0;
        }
        let mut all_outcomes: Vec<usize> = Vec::new();
        for &(_, _, out_id, _) in trajs {
            if !all_outcomes.contains(&out_id) {
                all_outcomes.push(out_id);
            }
        }

        // Pure 4-party geometric V-conflict `(a, b, c, d)` discovery (ZERO string heuristics,
        // ZERO artificial repulsion on parallel fan-out edges `⊕`!)
        let mut contrast_map: Vec<Vec<usize>> = vec![Vec::new(); trajs.len()];
        let mut equiv_map: Vec<Vec<usize>> = vec![Vec::new(); trajs.len()];
        for i in 0..trajs.len() {
            for j in 0..trajs.len() {
                if i == j {
                    continue;
                }
                if trajs[i].0 == trajs[j].0 && trajs[i].1 != trajs[j].1 {
                    if trajs[i].2 != trajs[j].2 {
                        if detect_four_party_v_conflict(
                            trajs[i].0,
                            &trajs[i].1,
                            trajs[i].2,
                            trajs[i].3,
                            trajs[j].0,
                            &trajs[j].1,
                            trajs[j].2,
                            trajs[j].3,
                        )
                        .is_some()
                        {
                            contrast_map[i].push(j);
                        }
                    } else if !trajs[i].3 && !trajs[j].3 {
                        equiv_map[i].push(j);
                    }
                }
            }
        }

        let clip = |v: f64| v.clamp(-2.5, 2.5);
        let mut steps = 0usize;
        for ep in 0..epochs {
            let decay = 1.0 / (1.0 + 0.02 * ep as f64);
            let lr_w = 0.040 * decay;
            let lr_y = 0.080 * decay;
            for idx in 0..trajs.len() {
                let (in_id, ref op_ids, out_id, _) = trajs[idx];
                if op_ids.is_empty() {
                    continue;
                }
                let alt_ops = if !contrast_map[idx].is_empty() {
                    let pick = contrast_map[idx][ep % contrast_map[idx].len()];
                    Some(trajs[pick].1.as_slice())
                } else {
                    None
                };
                let eq_ops = if !equiv_map[idx].is_empty() {
                    let pick = equiv_map[idx][ep % equiv_map[idx].len()];
                    Some(trajs[pick].1.as_slice())
                } else {
                    None
                };

                let mut grad = GradAccum::new();
                let (v_in, in_den) = smooth_unit64(&self.y_embs[in_id]);
                let (v_out, out_den) = smooth_unit64(&self.y_embs[out_id]);
                let cache = self.encode_clause(op_ids);
                let m = bridge64_to_gl8(&cache.r_op, self.alpha);
                let raw_pred = apply_mat8_to_vec64(&m, &v_in);
                let (u_pred, pred_den) = smooth_unit64(&raw_pred);

                // 1. Forward Transform-Outcome Alignment
                let d_pos = 1.0 - dot64(&u_pred, &v_out);
                let mut g_u_pred = [0.0; D];
                let mut g_v_out = [0.0; D];
                for d in 0..D {
                    g_u_pred[d] += -d_pos * v_out[d];
                    g_v_out[d] += -d_pos * u_pred[d];
                }

                // 2. Sparse ReLU² negative outcome hinge
                for &nid in &all_outcomes {
                    if nid == out_id {
                        continue;
                    }
                    let (vn, n_den) = smooth_unit64(&self.y_embs[nid]);
                    let s = dot64(&u_pred, &vn) - 0.05;
                    if s > 0.0 {
                        let mut g_vn = [0.0; D];
                        for d in 0..D {
                            g_u_pred[d] += 1.2 * s * vn[d];
                            g_vn[d] = 1.2 * s * u_pred[d];
                        }
                        grad.add_y(nid, &smooth_unit64_bwd(&self.y_embs[nid], n_den, &g_vn));
                    }
                }

                // 3. Bidirectional M^T · v_out -> v_in
                let raw_bwd = apply_mat8_t_to_vec64(&m, &v_out);
                let (u_bwd, bwd_den) = smooth_unit64(&raw_bwd);
                let d_bwd = 1.0 - dot64(&u_bwd, &v_in);
                let mut g_u_bwd = [0.0; D];
                let mut g_v_in_extra = [0.0; D];
                for d in 0..D {
                    g_u_bwd[d] = -0.65 * d_bwd * v_in[d];
                    g_v_in_extra[d] = -0.65 * d_bwd * u_bwd[d];
                }
                let g_raw_bwd = smooth_unit64_bwd(&raw_bwd, bwd_den, &g_u_bwd);
                let (g_rop_bwd, g_vout_bwd) = apply_mat8_t_to_vec64_bwd(&m, self.alpha, &v_out, &g_raw_bwd);
                for d in 0..D {
                    g_v_out[d] += g_vout_bwd[d];
                }

                let g_raw_pred = smooth_unit64_bwd(&raw_pred, pred_den, &g_u_pred);
                let (mut g_r_op, mut g_v_in) = apply_mat8_to_vec64_bwd(&m, self.alpha, &v_in, &g_raw_pred);
                for d in 0..D {
                    g_r_op[d] += g_rop_bwd[d];
                    g_v_in[d] += g_v_in_extra[d];
                }
                grad.add_y(in_id, &smooth_unit64_bwd(&self.y_embs[in_id], in_den, &g_v_in));
                grad.add_y(out_id, &smooth_unit64_bwd(&self.y_embs[out_id], out_den, &g_v_out));

                // 4. Active Flip (`w_i -> -w_i`) on operator pivots
                for pos in 0..op_ids.len() {
                    let fc = self.encode_clause_with_surgery(op_ids, Some((pos, -1.0)));
                    let mf = bridge64_to_gl8(&fc.r_op, self.alpha);
                    let raw_f = apply_mat8_to_vec64(&mf, &v_in);
                    let (u_f, f_den) = smooth_unit64(&raw_f);
                    let sf = dot64(&u_f, &v_out) - 0.25;
                    if sf > 0.0 {
                        let mut g_uf = [0.0; D];
                        let mut g_vof = [0.0; D];
                        for d in 0..D {
                            g_uf[d] = 0.35 * sf * v_out[d];
                            g_vof[d] = 0.35 * sf * u_f[d];
                        }
                        let g_rf = smooth_unit64_bwd(&raw_f, f_den, &g_uf);
                        let (g_ropf, g_vinf) = apply_mat8_to_vec64_bwd(&mf, self.alpha, &v_in, &g_rf);
                        self.backward_clause(&fc, Some((pos, -1.0)), &g_ropf, &mut grad);
                        grad.add_y(in_id, &smooth_unit64_bwd(&self.y_embs[in_id], in_den, &g_vinf));
                        grad.add_y(out_id, &smooth_unit64_bwd(&self.y_embs[out_id], out_den, &g_vof));
                    }
                }

                // 5. Contrapositive / Antipodal Repulsion (automatically discovered!)
                if let Some(alt) = alt_ops {
                    let ac = self.encode_clause(alt);
                    let s_op = dot64(&cache.r_op, &ac.r_op) - (-0.70);
                    if s_op > 0.0 {
                        let mut g_alt = [0.0; D];
                        for d in 0..D {
                            g_r_op[d] += 1.4 * s_op * ac.r_op[d];
                            g_alt[d] = 1.4 * s_op * cache.r_op[d];
                        }
                        self.backward_clause(&ac, None, &g_alt, &mut grad);
                    }
                    let diff_a: Vec<usize> = op_ids.iter().copied().filter(|t| !alt.contains(t)).collect();
                    let diff_b: Vec<usize> = alt.iter().copied().filter(|t| !op_ids.contains(t)).collect();
                    for &ta in &diff_a {
                        let (ya, da) = smooth_unit64(&self.y_embs[ta]);
                        for &tb in &diff_b {
                            let (yb, db) = smooth_unit64(&self.y_embs[tb]);
                            let st = dot64(&ya, &yb) - (-0.80);
                            if st > 0.0 {
                                let mut gya = [0.0; D];
                                let mut gyb = [0.0; D];
                                for d in 0..D {
                                    gya[d] = 0.85 * st * yb[d];
                                    gyb[d] = 0.85 * st * ya[d];
                                }
                                grad.add_y(ta, &smooth_unit64_bwd(&self.y_embs[ta], da, &gya));
                                grad.add_y(tb, &smooth_unit64_bwd(&self.y_embs[tb], db, &gyb));
                            }
                        }
                    }
                }

                // 6. Transform-Equivalence Alignment (same input + same outcome, different wording)
                if let Some(eq) = eq_ops {
                    let ec = self.encode_clause(eq);
                    let d_eq = 1.0 - dot64(&cache.r_op, &ec.r_op);
                    let mut g_eq = [0.0; D];
                    for d in 0..D {
                        g_r_op[d] += -0.90 * d_eq * ec.r_op[d];
                        g_eq[d] = -0.90 * d_eq * cache.r_op[d];
                    }
                    self.backward_clause(&ec, None, &g_eq, &mut grad);
                }

                self.backward_clause(&cache, None, &g_r_op, &mut grad);

                // Apply clipped updates (ONLY touched tokens are marked dirty for SQLite flush!)
                for r in 0..D {
                    for c in 0..D {
                        self.w_q[r][c] -= lr_w * clip(grad.w_q[r][c]);
                        self.w_k[r][c] -= lr_w * clip(grad.w_k[r][c]);
                        self.w_v[r][c] -= lr_w * clip(grad.w_v[r][c]);
                        self.w_op[r][c] -= lr_w * clip(grad.w_op[r][c]);
                    }
                }
                for (tid, gv) in grad.gy {
                    for d in 0..D {
                        self.y_embs[tid][d] -= lr_y * clip(gv[d]);
                    }
                    self.y_embs[tid] = normalize64(&self.y_embs[tid]);
                    self.dirty_tokens.insert(tid);
                }
                steps += 1;
            }
        }
        steps
    }

    /// Lightweight online contextual alignment inside a single newly ingested record:
    /// gently pulls co-occurring key tokens (e.g. human fuzzy `user_intent` phrasing + Blueprint
    /// node/symbol anchors in the same `TurnEvidenceCard` or ad-hoc commonsense note) closer
    /// without touching unrelated tokens (ZERO hardcoded CN-EN or synonym dictionaries!).
    /// Returns the set of touched token IDs so existing clause `q_64d` slots referencing those
    /// tokens can be refreshed incrementally.
    fn assimilate_record_cooccurrence(&mut self, token_ids: &[usize], lr: f64) -> FxHashSet<usize> {
        let mut touched = FxHashSet::default();
        if token_ids.len() < 2 {
            return touched;
        }
        let k = token_ids.len().min(24);
        let slice = &token_ids[..k];
        let mut sum = [0.0; D];
        for &tid in slice {
            let u = self.y_unit(tid);
            for d in 0..D {
                sum[d] += u[d];
            }
        }
        let target = smooth_unit64(&sum).0;
        for &tid in slice {
            let cur = self.y_unit(tid);
            let mut next = [0.0; D];
            for d in 0..D {
                next[d] = cur[d] + lr * (target[d] - cur[d]);
            }
            self.y_embs[tid] = normalize64(&next);
            self.dirty_tokens.insert(tid);
            touched.insert(tid);
        }
        touched
    }
}

// ============================================================================
// Incremental SQLite-Backed HermitCrab Memory Engine
// ============================================================================

#[derive(Clone)]
struct MemTrajectory {
    record_id: String,
    source_ref: String,
    input: String,
    op_clause: Vec<String>,
    outcome: String,
    in_id: usize,
    op_ids: Vec<usize>,
    out_id: usize,
    /// `true` for coexisting graph adjacency edges (e.g. `blueprint_relation`), which form
    /// parallel fan-out `⊕` and do NOT assert mutual exclusion against sibling edges.
    is_fanout: bool,
}

/// One independent short clause extracted from a memory record (`q_1, q_2, ...` slots — NEVER
/// averaged across unrelated clauses in the same Blueprint module or turn card!).
#[derive(Clone)]
struct CachedClause {
    text: String,
    tokens: Vec<String>,
    q_64d: Vec64,
    /// Optional 128D surface key from read-only `Hippocampus512` (`hippo_512d.hcb`).
    surf_128d: Vec<f32>,
}

#[derive(Clone)]
struct CachedRecord {
    rec: StoredMemoryRecord,
    content_hash: String,
    tokens: Vec<String>,
    token_ids: Vec<usize>,
    /// Independent per-clause `q_k` relation slots
    clauses: Vec<CachedClause>,
    /// Optional operator vector if this record carries a trajectory
    op_vec: Option<Vec64>,
}

pub struct HermitCrabMemoryEngine {
    conn: Connection,
    geom: OnlineTransformGeometry,
    open_vocab: FxHashSet<String>,
    max_cjk_len: usize,
    doc_freq: FxHashMap<String, usize>,
    records: Vec<CachedRecord>,
    record_index: FxHashMap<String, usize>,
    trajectories: Vec<MemTrajectory>,
    online_train_steps: usize,
    /// Optional read-only frozen 256D FP16 Polarity-Split Clause Hippocampus (`HCE1`, `< 5 ms` CPU).
    clause_hippo_256: Option<Arc<ClauseHippo256>>,
    /// Optional read-only frozen 512D Hippocampus (`hippo_512d.hcb`, 0-bit untouched) for
    /// zero-lexical-overlap Chinese fuzzy clause recall.
    hippo_512: Option<Arc<Hippocampus512>>,
    /// Optional read-only frozen 36 MB FP16 HNLI semantic eye (`nli_cross_512d.hnli`) for
    /// Top-K entailment reranking & natural-language contradiction detection.
    nli_cross: Option<Arc<NliCrossEncoder512>>,
    /// Optional read-only frozen 64D/8x8 Operator-Matrix Reasoning Brain (`HCOM1`, ~649 KB, ~0.6 ms CPU).
    hcom1_reasoner: Option<Arc<Hcom1OperatorReasoner>>,
}

impl HermitCrabMemoryEngine {
    /// Open or create a persistent incremental SQLite memory store at `db_path`.
    pub fn open<P: AsRef<Path>>(db_path: P) -> Result<Self, String> {
        let db_path = db_path.as_ref();
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
        }
        let conn = Connection::open(db_path).map_err(|e| format!("sqlite open failed: {e}"))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;
             CREATE TABLE IF NOT EXISTS memory_meta (
                 key TEXT PRIMARY KEY,
                 value TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS memory_records (
                 record_id TEXT PRIMARY KEY,
                 scope TEXT NOT NULL,
                 source_kind TEXT NOT NULL,
                 source_ref TEXT NOT NULL,
                 title TEXT NOT NULL,
                 content TEXT NOT NULL,
                 content_hash TEXT NOT NULL,
                 anchors_json TEXT NOT NULL,
                 tags_json TEXT NOT NULL,
                 code_hash TEXT,
                 timestamp_unix INTEGER NOT NULL,
                 stale INTEGER NOT NULL DEFAULT 0,
                 superseded_by TEXT
             );
             CREATE INDEX IF NOT EXISTS idx_mem_rec_ref ON memory_records(source_ref);
             CREATE INDEX IF NOT EXISTS idx_mem_rec_stale ON memory_records(stale, scope);
             CREATE TABLE IF NOT EXISTS memory_trajectories (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 record_id TEXT NOT NULL,
                 source_ref TEXT NOT NULL,
                 input_tok TEXT NOT NULL,
                 op_clause_json TEXT NOT NULL,
                 outcome_tok TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_mem_traj_rec ON memory_trajectories(record_id);
             CREATE TABLE IF NOT EXISTS memory_clauses (
                 record_id TEXT NOT NULL,
                 clause_idx INTEGER NOT NULL,
                 clause_text TEXT NOT NULL,
                 surf_vec BLOB NOT NULL,
                 PRIMARY KEY(record_id, clause_idx)
             );
             CREATE TABLE IF NOT EXISTS teacher_questions (
                 question_id TEXT PRIMARY KEY,
                 kind TEXT NOT NULL,
                 query TEXT NOT NULL,
                 oov_tokens_json TEXT NOT NULL,
                 candidate_refs_json TEXT NOT NULL,
                 status TEXT NOT NULL DEFAULT 'pending',
                 teacher_answer TEXT NOT NULL DEFAULT '',
                 created_at_unix INTEGER NOT NULL,
                 resolved_at_unix INTEGER
             );
             CREATE TABLE IF NOT EXISTS memory_vocab (
                 token TEXT PRIMARY KEY,
                 doc_freq INTEGER NOT NULL DEFAULT 0,
                 y_vec BLOB NOT NULL
             );
             CREATE TABLE IF NOT EXISTS memory_weights (
                 name TEXT PRIMARY KEY,
                 blob BLOB NOT NULL
             );",
        )
        .map_err(|e| format!("init schema failed: {e}"))?;

        let mut engine = Self {
            conn,
            geom: OnlineTransformGeometry::new(20261226),
            open_vocab: FxHashSet::default(),
            max_cjk_len: 4,
            doc_freq: FxHashMap::default(),
            records: Vec::new(),
            record_index: FxHashMap::default(),
            trajectories: Vec::new(),
            online_train_steps: 0,
            clause_hippo_256: None,
            hippo_512: None,
            nli_cross: None,
            hcom1_reasoner: None,
        };
        engine.load_from_sqlite()?;
        Ok(engine)
    }

    /// Attach a shared read-only frozen `ClauseHippo256` (`HCE1` FP16, 0-bit untouched)
    /// and backfill / refresh clause 128D surface keys if encoder signature changed.
    pub fn attach_clause_hippo_256(&mut self, hippo: Arc<ClauseHippo256>) -> Result<usize, String> {
        self.clause_hippo_256 = Some(hippo);
        self.backfill_clause_surface_keys()
    }

    /// Attach a shared read-only frozen `Hippocampus512` (`hippo_512d.hcb`, 0-bit untouched)
    /// and backfill any cached clauses that lack a 128D surface key.
    pub fn attach_hippo_512(&mut self, hippo: Arc<Hippocampus512>) -> Result<usize, String> {
        self.hippo_512 = Some(hippo);
        self.backfill_clause_surface_keys()
    }

    /// Attach a shared read-only frozen `NliCrossEncoder512` (`nli_cross_512d.hnli`, 0-bit untouched).
    pub fn attach_nli_cross(&mut self, nli: Arc<NliCrossEncoder512>) {
        self.nli_cross = Some(nli);
    }

    /// Attach a shared read-only frozen `Hcom1OperatorReasoner` (`HCOM1` FP16, 0-bit untouched).
    pub fn attach_hcom1_reasoner(&mut self, reasoner: Arc<Hcom1OperatorReasoner>) {
        self.hcom1_reasoner = Some(reasoner);
    }

    fn active_surface_encoder_sig(&self) -> Option<String> {
        if let Some(ref h256) = self.clause_hippo_256 {
            Some(format!("hce1:{:016x}:{}", h256.checksum(), h256.out_dim))
        } else if self.hippo_512.is_some() {
            Some("hcb5:128".to_string())
        } else {
            None
        }
    }

    /// Encode any clauses missing `surf_128d` (or encoded by a different surface hippocampus)
    /// in parallel via `rayon` (strictly read-only on frozen weights) and persist into SQLite
    /// `memory_clauses` so future cold loads take 0 ms!
    pub fn backfill_clause_surface_keys(&mut self) -> Result<usize, String> {
        let Some(cur_sig) = self.active_surface_encoder_sig() else {
            return Ok(0);
        };
        let stored_sig: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM memory_meta WHERE key = 'surf_encoder_sig'",
                [],
                |r| r.get(0),
            )
            .optional()
            .unwrap_or(None);
        let force_refresh = stored_sig.as_deref() != Some(cur_sig.as_str());

        let mut missing: Vec<(usize, usize, String)> = Vec::new();
        for (ri, cr) in self.records.iter().enumerate() {
            for (ci, cl) in cr.clauses.iter().enumerate() {
                if force_refresh || cl.surf_128d.is_empty() {
                    missing.push((ri, ci, cl.text.clone()));
                }
            }
        }
        if missing.is_empty() {
            if force_refresh {
                let _ = self.conn.execute(
                    "INSERT INTO memory_meta(key, value) VALUES('surf_encoder_sig', ?1)
                     ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    [&cur_sig],
                );
            }
            return Ok(0);
        }
        let encoded: Vec<(usize, usize, Vec<f32>)> = if let Some(ref h256) = self.clause_hippo_256 {
            missing
                .into_par_iter()
                .map(|(ri, ci, text)| (ri, ci, h256.encode_key(&text)))
                .collect()
        } else if let Some(ref h512) = self.hippo_512 {
            missing
                .into_par_iter()
                .map(|(ri, ci, text)| (ri, ci, h512.encode_clause_surface_key(&text)))
                .collect()
        } else {
            return Ok(0);
        };

        let count = encoded.len();
        let tx = self.conn.unchecked_transaction().map_err(|e| e.to_string())?;
        {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO memory_clauses(record_id, clause_idx, clause_text, surf_vec)
                     VALUES (?1, ?2, ?3, ?4)
                     ON CONFLICT(record_id, clause_idx) DO UPDATE SET
                        clause_text = excluded.clause_text, surf_vec = excluded.surf_vec",
                )
                .map_err(|e| e.to_string())?;
            for (ri, ci, kvec) in encoded {
                let rec_id = self.records[ri].rec.record_id.clone();
                let ctext = self.records[ri].clauses[ci].text.clone();
                let blob = encode_f32_blob(&kvec);
                stmt.execute(params![rec_id, ci as i64, ctext, blob])
                    .map_err(|e| e.to_string())?;
                self.records[ri].clauses[ci].surf_128d = kvec;
            }
            tx.execute(
                "INSERT INTO memory_meta(key, value) VALUES('surf_encoder_sig', ?1)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [&cur_sig],
            )
            .map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(count)
    }

    fn load_from_sqlite(&mut self) -> Result<(), String> {
        // Load meta
        if let Ok(Some(s)) = self
            .conn
            .query_row(
                "SELECT value FROM memory_meta WHERE key = 'online_train_steps'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()
        {
            self.online_train_steps = s.parse().unwrap_or(0);
        }

        // Load QK weights if previously persisted
        let load_mat = |conn: &Connection, name: &str| -> Option<[[f64; D]; D]> {
            let blob: Vec<u8> = conn
                .query_row("SELECT blob FROM memory_weights WHERE name = ?1", [name], |r| r.get(0))
                .optional()
                .ok()??;
            if blob.len() != D * D * 8 {
                return None;
            }
            let mut m = [[0.0; D]; D];
            let mut off = 0;
            for r in 0..D {
                for c in 0..D {
                    let mut arr = [0u8; 8];
                    arr.copy_from_slice(&blob[off..off + 8]);
                    m[r][c] = f64::from_le_bytes(arr);
                    off += 8;
                }
            }
            Some(m)
        };
        if let Some(m) = load_mat(&self.conn, "w_q") { self.geom.w_q = m; }
        if let Some(m) = load_mat(&self.conn, "w_k") { self.geom.w_k = m; }
        if let Some(m) = load_mat(&self.conn, "w_v") { self.geom.w_v = m; }
        if let Some(m) = load_mat(&self.conn, "w_op") { self.geom.w_op = m; }

        // Load vocabulary & learned 64D vectors
        {
            let mut stmt = self
                .conn
                .prepare("SELECT token, doc_freq, y_vec FROM memory_vocab")
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)? as usize,
                        r.get::<_, Vec<u8>>(2)?,
                    ))
                })
                .map_err(|e| e.to_string())?;
            for row in rows {
                let (tok, df, blob) = row.map_err(|e| e.to_string())?;
                if let Some(y) = decode_vec64_blob(&blob) {
                    let clen = tok.chars().count();
                    if clen > self.max_cjk_len && tok.chars().all(is_cjk) {
                        self.max_cjk_len = clen.min(8);
                    }
                    self.open_vocab.insert(tok.clone());
                    self.doc_freq.insert(tok.clone(), df);
                    self.geom.load_token(tok, y);
                }
            }
        }

        // Load trajectories (with source_kind fan-out tag from records)
        let mut rec_kind_map: FxHashMap<String, String> = FxHashMap::default();
        if let Ok(mut stmt) = self.conn.prepare("SELECT record_id, source_kind FROM memory_records") {
            if let Ok(rows) = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))) {
                for row in rows.flatten() {
                    rec_kind_map.insert(row.0, row.1);
                }
            }
        }
        let mut traj_by_rec: FxHashMap<String, Vec<Vec<usize>>> = FxHashMap::default();
        {
            let mut stmt = self
                .conn
                .prepare("SELECT record_id, source_ref, input_tok, op_clause_json, outcome_tok FROM memory_trajectories")
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                    ))
                })
                .map_err(|e| e.to_string())?;
            for row in rows {
                let (rec_id, sref, inp, op_json, outp) = row.map_err(|e| e.to_string())?;
                let op_clause: Vec<String> = serde_json::from_str(&op_json).unwrap_or_default();
                let in_id = self.geom.intern(&inp);
                let op_ids: Vec<usize> = op_clause.iter().map(|w| self.geom.intern(w)).collect();
                let out_id = self.geom.intern(&outp);
                let is_fanout = rec_kind_map
                    .get(&rec_id)
                    .is_some_and(|k| k == "blueprint_relation");
                traj_by_rec.entry(rec_id.clone()).or_default().push(op_ids.clone());
                self.trajectories.push(MemTrajectory {
                    record_id: rec_id,
                    source_ref: sref,
                    input: inp,
                    op_clause,
                    outcome: outp,
                    in_id,
                    op_ids,
                    out_id,
                    is_fanout,
                });
            }
        }

        // Load cached clause surface vectors
        let mut cached_clauses_by_rec: FxHashMap<String, Vec<(String, Vec<f32>)>> = FxHashMap::default();
        if let Ok(mut stmt) = self
            .conn
            .prepare("SELECT record_id, clause_text, surf_vec FROM memory_clauses ORDER BY record_id, clause_idx ASC")
        {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Vec<u8>>(2)?,
                ))
            }) {
                for (rec_id, ctext, blob) in rows.flatten() {
                    cached_clauses_by_rec
                        .entry(rec_id)
                        .or_default()
                        .push((ctext, decode_f32_blob(&blob)));
                }
            }
        }

        // Load records
        {
            let mut stmt = self
                .conn
                .prepare(
                    "SELECT record_id, scope, source_kind, source_ref, title, content, content_hash,
                            anchors_json, tags_json, code_hash, timestamp_unix, stale, superseded_by
                     FROM memory_records ORDER BY timestamp_unix ASC",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        StoredMemoryRecord {
                            record_id: r.get(0)?,
                            scope: r.get(1)?,
                            source_kind: r.get(2)?,
                            source_ref: r.get(3)?,
                            title: r.get(4)?,
                            content: r.get(5)?,
                            anchors: serde_json::from_str(&r.get::<_, String>(7)?).unwrap_or_default(),
                            tags: serde_json::from_str(&r.get::<_, String>(8)?).unwrap_or_default(),
                            code_hash: r.get(9)?,
                            timestamp_unix: r.get::<_, i64>(10)? as u64,
                            stale: r.get::<_, i64>(11)? != 0,
                            superseded_by: r.get(12)?,
                        },
                        r.get::<_, String>(6)?,
                    ))
                })
                .map_err(|e| e.to_string())?;
            for row in rows {
                let (rec, chash) = row.map_err(|e| e.to_string())?;
                let combined = format!(
                    "{} {} {} {}",
                    rec.title,
                    rec.content,
                    rec.anchors.join(" "),
                    rec.tags.join(" ")
                );
                let tokens = tokenize_mixed_open(&combined, &self.open_vocab, self.max_cjk_len);
                let token_ids: Vec<usize> = tokens.iter().filter_map(|t| self.geom.id_of(t)).collect();
                let raw_clauses = match cached_clauses_by_rec.remove(&rec.record_id) {
                    Some(v) if !v.is_empty() => v,
                    _ => split_into_independent_clauses(&rec.title, &rec.content)
                        .into_iter()
                        .map(|t| (t, Vec::new()))
                        .collect(),
                };
                let clauses: Vec<CachedClause> = raw_clauses
                    .into_iter()
                    .map(|(text, surf_128d)| {
                        let ctoks = tokenize_mixed_open(&text, &self.open_vocab, self.max_cjk_len);
                        let q_64d = self.compute_record_sem_vec(&ctoks);
                        CachedClause {
                            text,
                            tokens: ctoks,
                            q_64d,
                            surf_128d,
                        }
                    })
                    .collect();
                let op_vec = traj_by_rec
                    .get(&rec.record_id)
                    .and_then(|ops| ops.first())
                    .and_then(|ids| self.geom.clause_operator_vec(ids));
                let idx = self.records.len();
                self.record_index.insert(rec.record_id.clone(), idx);
                self.records.push(CachedRecord {
                    rec,
                    content_hash: chash,
                    tokens,
                    token_ids,
                    clauses,
                    op_vec,
                });
            }
        }
        self.geom.dirty_tokens.clear();
        Ok(())
    }

    fn flush_dirty_geometry(&mut self, flush_weights: bool) -> Result<(), String> {
        let tx = self.conn.unchecked_transaction().map_err(|e| e.to_string())?;
        {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO memory_vocab(token, doc_freq, y_vec) VALUES (?1, ?2, ?3)
                     ON CONFLICT(token) DO UPDATE SET doc_freq = excluded.doc_freq, y_vec = excluded.y_vec",
                )
                .map_err(|e| e.to_string())?;
            for &tid in &self.geom.dirty_tokens {
                let tok = &self.geom.id_to_tok[tid];
                let df = *self.doc_freq.get(tok).unwrap_or(&1) as i64;
                let blob = encode_vec64_blob(&self.geom.y_embs[tid]);
                stmt.execute(params![tok, df, blob]).map_err(|e| e.to_string())?;
            }
        }
        if flush_weights {
            let save_mat = |name: &str, m: &[[f64; D]; D]| -> Result<(), String> {
                let mut buf = Vec::with_capacity(D * D * 8);
                for r in 0..D {
                    for c in 0..D {
                        buf.extend_from_slice(&m[r][c].to_le_bytes());
                    }
                }
                tx.execute(
                    "INSERT INTO memory_weights(name, blob) VALUES (?1, ?2)
                     ON CONFLICT(name) DO UPDATE SET blob = excluded.blob",
                    params![name, buf],
                )
                .map_err(|e| e.to_string())?;
                Ok(())
            };
            save_mat("w_q", &self.geom.w_q)?;
            save_mat("w_k", &self.geom.w_k)?;
            save_mat("w_v", &self.geom.w_v)?;
            save_mat("w_op", &self.geom.w_op)?;
            tx.execute(
                "INSERT INTO memory_meta(key, value) VALUES ('online_train_steps', ?1)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![self.online_train_steps.to_string()],
            )
            .map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())?;
        self.geom.dirty_tokens.clear();
        Ok(())
    }

    fn idf(&self, tok: &str) -> f64 {
        let n = self.records.len().max(1) as f64;
        let df = (*self.doc_freq.get(tok).unwrap_or(&1)).max(1) as f64;
        ((n + 1.0) / (df + 0.5)).ln() + 1.0
    }

    fn compute_record_sem_vec(&self, tokens: &[String]) -> Vec64 {
        let mut acc = [0.0; D];
        for tok in tokens {
            if let Some(tid) = self.geom.id_of(tok) {
                let w = self.idf(tok);
                let y = self.geom.y_unit(tid);
                for d in 0..D {
                    acc[d] += w * y[d];
                }
            }
        }
        smooth_unit64(&acc).0
    }

    /// Incrementally ingest a memory record (with exact `1x == 10,000x` dedup, online geometry
    /// assimilation, automatic conflict check, and millisecond SQLite WAL flush).
    pub fn ingest(&mut self, mut input: MemoryRecordInput) -> Result<IngestReport, String> {
        let ts = input.timestamp_unix.unwrap_or_else(unix_now);
        let content_sig = format!(
            "{}|{}|{}|{}|{}|{}",
            input.scope,
            input.source_kind,
            input.source_ref,
            input.title,
            input.content,
            serde_json::to_string(&input.trajectories).unwrap_or_default()
        );
        let content_hash = fnv1a_hex(&content_sig);
        if input.record_id.trim().is_empty() {
            let key = if !input.source_ref.trim().is_empty() {
                format!("{}:{}", input.source_kind, input.source_ref)
            } else {
                format!("{}:{}", input.source_kind, &content_hash[..12])
            };
            input.record_id = key;
        }

        // Exact 1x == 10,000x deduplication
        if let Some(&idx) = self.record_index.get(&input.record_id) {
            if self.records[idx].content_hash == content_hash && !self.records[idx].rec.stale {
                return Ok(IngestReport {
                    record_id: input.record_id,
                    deduplicated: true,
                    trajectories_added: 0,
                    online_steps: 0,
                    vocab_size: self.geom.id_to_tok.len(),
                    detected_conflicts: Vec::new(),
                });
            }
        }

        // Admit explicit tags, trajectory terms, and short anchor names into open vocab
        for tag in &input.tags {
            let t = tag.trim();
            if t.chars().count() >= 2 {
                self.open_vocab.insert(t.to_string());
                self.geom.intern(t);
                if t.chars().all(is_cjk) {
                    self.max_cjk_len = self.max_cjk_len.max(t.chars().count().min(8));
                }
            }
        }
        for tr in &input.trajectories {
            for s in std::iter::once(&tr.input)
                .chain(tr.op_clause.iter())
                .chain(std::iter::once(&tr.outcome))
            {
                let st = s.trim();
                if !st.is_empty() {
                    self.open_vocab.insert(st.to_string());
                    self.geom.intern(st);
                    if st.chars().all(is_cjk) {
                        self.max_cjk_len = self.max_cjk_len.max(st.chars().count().min(8));
                    }
                }
            }
        }

        let combined = format!(
            "{} {} {} {}",
            input.title,
            input.content,
            input.anchors.join(" "),
            input.tags.join(" ")
        );
        let tokens = tokenize_mixed_open(&combined, &self.open_vocab, self.max_cjk_len);
        let mut token_ids = Vec::with_capacity(tokens.len());
        for tok in &tokens {
            self.open_vocab.insert(tok.clone());
            let tid = self.geom.intern(tok);
            token_ids.push(tid);
            *self.doc_freq.entry(tok.clone()).or_insert(0) += 1;
        }

        // Prioritize tags + anchors + title tokens first so long body text never truncates key
        // bridge terms out of the online co-occurrence assimilation window!
        let priority_text = format!(
            "{} {} {}",
            input.tags.join(" "),
            input.anchors.join(" "),
            input.title
        );
        let priority_tokens = tokenize_mixed_open(&priority_text, &self.open_vocab, self.max_cjk_len);
        let mut assim_ids: Vec<usize> = Vec::new();
        for pt in &priority_tokens {
            if let Some(tid) = self.geom.id_of(pt) {
                if !assim_ids.contains(&tid) {
                    assim_ids.push(tid);
                }
            }
        }
        // When a `commonsense` or `turn_evidence` record explicitly anchors to an existing
        // Blueprint record, include that target Blueprint record's highest-IDF tokens in the
        // episode so colloquial terms genuinely bridge into the target record's 64D `q_64d`!
        let mut anchored_rec_indices: Vec<usize> = Vec::new();
        if matches!(input.source_kind.as_str(), "commonsense" | "turn_evidence") && !input.anchors.is_empty() {
            for (ri, cr) in self.records.iter().enumerate() {
                if cr.rec.stale || cr.rec.source_kind == "commonsense" {
                    continue;
                }
                let hay = format!("{} {} {}", cr.rec.record_id, cr.rec.source_ref, cr.rec.title).to_ascii_lowercase();
                let hit = input.anchors.iter().any(|a| {
                    let al = a.trim().trim_start_matches("js:").to_ascii_lowercase();
                    let leaf = al.rsplit('.').next().unwrap_or(&al);
                    !al.is_empty() && (hay.contains(&al) || (leaf.len() >= 4 && hay.contains(leaf)))
                });
                if hit {
                    anchored_rec_indices.push(ri);
                    let mut scored_t: Vec<(f64, usize)> = cr
                        .tokens
                        .iter()
                        .filter_map(|t| self.geom.id_of(t).map(|id| (self.idf(t), id)))
                        .collect();
                    scored_t.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                    for (_, tid) in scored_t.into_iter().take(8) {
                        if !assim_ids.contains(&tid) {
                            assim_ids.push(tid);
                        }
                    }
                }
            }
        }
        for &tid in &token_ids {
            if assim_ids.len() >= 24 {
                break;
            }
            if !assim_ids.contains(&tid) {
                assim_ids.push(tid);
            }
        }

        let assim_lr = match input.source_kind.as_str() {
            "commonsense" => 0.55,
            "turn_evidence" | "decision" => 0.30,
            _ => 0.16,
        };
        let touched_tids = self.geom.assimilate_record_cooccurrence(&assim_ids, assim_lr);

        // Persist record & trajectories into SQLite
        let anchors_json = serde_json::to_string(&input.anchors).unwrap_or_else(|_| "[]".into());
        let tags_json = serde_json::to_string(&input.tags).unwrap_or_else(|_| "[]".into());
        self.conn
            .execute(
                "INSERT INTO memory_records(
                    record_id, scope, source_kind, source_ref, title, content, content_hash,
                    anchors_json, tags_json, code_hash, timestamp_unix, stale, superseded_by
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, 0, NULL)
                 ON CONFLICT(record_id) DO UPDATE SET
                    scope = excluded.scope, source_kind = excluded.source_kind, source_ref = excluded.source_ref,
                    title = excluded.title, content = excluded.content, content_hash = excluded.content_hash,
                    anchors_json = excluded.anchors_json, tags_json = excluded.tags_json,
                    code_hash = excluded.code_hash, timestamp_unix = excluded.timestamp_unix,
                    stale = 0, superseded_by = NULL",
                params![
                    input.record_id,
                    input.scope,
                    input.source_kind,
                    input.source_ref,
                    input.title,
                    input.content,
                    content_hash,
                    anchors_json,
                    tags_json,
                    input.code_hash,
                    ts as i64
                ],
            )
            .map_err(|e| format!("insert record failed: {e}"))?;

        // Replace trajectories for this record_id
        self.conn
            .execute("DELETE FROM memory_trajectories WHERE record_id = ?1", [&input.record_id])
            .map_err(|e| e.to_string())?;
        self.trajectories.retain(|t| t.record_id != input.record_id);

        let is_fanout_rec = input.source_kind == "blueprint_relation";
        let mut traj_added = 0usize;
        for tr in &input.trajectories {
            if tr.input.trim().is_empty() || tr.op_clause.is_empty() || tr.outcome.trim().is_empty() {
                continue;
            }
            let in_id = self.geom.intern(tr.input.trim());
            let op_ids: Vec<usize> = tr.op_clause.iter().map(|w| self.geom.intern(w.trim())).collect();
            let out_id = self.geom.intern(tr.outcome.trim());
            let op_json = serde_json::to_string(&tr.op_clause).unwrap_or_else(|_| "[]".into());
            self.conn
                .execute(
                    "INSERT INTO memory_trajectories(record_id, source_ref, input_tok, op_clause_json, outcome_tok)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![input.record_id, input.source_ref, tr.input.trim(), op_json, tr.outcome.trim()],
                )
                .map_err(|e| e.to_string())?;
            self.trajectories.push(MemTrajectory {
                record_id: input.record_id.clone(),
                source_ref: input.source_ref.clone(),
                input: tr.input.trim().to_string(),
                op_clause: tr.op_clause.clone(),
                outcome: tr.outcome.trim().to_string(),
                in_id,
                op_ids,
                out_id,
                is_fanout: is_fanout_rec,
            });
            traj_added += 1;
        }

        // Split record into independent short clauses (`q_1, q_2, ...` slots — ZERO averaging!)
        let clause_texts = split_into_independent_clauses(&input.title, &input.content);
        let surf_vecs: Vec<Vec<f32>> = if let Some(ref h256) = self.clause_hippo_256 {
            clause_texts
                .par_iter()
                .map(|ct| h256.encode_key(ct))
                .collect()
        } else if let Some(ref hippo) = self.hippo_512 {
            clause_texts
                .par_iter()
                .map(|ct| hippo.encode_clause_surface_key(ct))
                .collect()
        } else {
            vec![Vec::new(); clause_texts.len()]
        };
        self.conn
            .execute("DELETE FROM memory_clauses WHERE record_id = ?1", [&input.record_id])
            .map_err(|e| e.to_string())?;
        for (ci, (ct, sv)) in clause_texts.iter().zip(surf_vecs.iter()).enumerate() {
            let blob = encode_f32_blob(sv);
            self.conn
                .execute(
                    "INSERT INTO memory_clauses(record_id, clause_idx, clause_text, surf_vec)
                     VALUES (?1, ?2, ?3, ?4)",
                    params![input.record_id, ci as i64, ct, blob],
                )
                .map_err(|e| e.to_string())?;
        }

        // If trajectories were added, run local incremental Step-1 alignment on active trajectories
        // sharing inputs or outcomes with the new trajectories (keeps cost tiny & local!).
        let mut online_steps = 0usize;
        if traj_added > 0 {
            let new_inputs: FxHashSet<usize> = self
                .trajectories
                .iter()
                .filter(|t| t.record_id == input.record_id)
                .map(|t| t.in_id)
                .collect();
            let mut local_batch: Vec<(usize, Vec<usize>, usize, bool)> = self
                .trajectories
                .iter()
                .filter(|t| new_inputs.contains(&t.in_id) || t.record_id == input.record_id)
                .map(|t| (t.in_id, t.op_ids.clone(), t.out_id, t.is_fanout))
                .collect();
            for t in self.trajectories.iter().rev() {
                if local_batch.len() >= 24 {
                    break;
                }
                if !new_inputs.contains(&t.in_id) && t.record_id != input.record_id {
                    local_batch.push((t.in_id, t.op_ids.clone(), t.out_id, t.is_fanout));
                }
            }
            // Coexisting graph fan-out edges only need fast positive alignment (20 epochs);
            // rule/causal trajectories run 60 epochs for crisp 4-party V-conflict separation!
            let ep = if is_fanout_rec { 18 } else { 60 };
            online_steps = self.geom.train_trajectories_online(&local_batch, ep);
            self.online_train_steps += online_steps;
        }

        self.flush_dirty_geometry(online_steps > 0)?;

        // Build per-clause independent `q_64d` + `surf_128d` slots
        let clauses: Vec<CachedClause> = clause_texts
            .into_iter()
            .zip(surf_vecs.into_iter())
            .map(|(text, surf_128d)| {
                let ctoks = tokenize_mixed_open(&text, &self.open_vocab, self.max_cjk_len);
                let q_64d = self.compute_record_sem_vec(&ctoks);
                CachedClause {
                    text,
                    tokens: ctoks,
                    q_64d,
                    surf_128d,
                }
            })
            .collect();

        // Refresh cached operator vector
        let op_vec = self
            .trajectories
            .iter()
            .find(|t| t.record_id == input.record_id)
            .and_then(|t| self.geom.clause_operator_vec(&t.op_ids));

        let stored = StoredMemoryRecord {
            record_id: input.record_id.clone(),
            scope: input.scope,
            source_kind: input.source_kind,
            source_ref: input.source_ref,
            title: input.title,
            content: input.content,
            anchors: input.anchors,
            tags: input.tags,
            code_hash: input.code_hash,
            timestamp_unix: ts,
            stale: false,
            superseded_by: None,
        };
        let cached = CachedRecord {
            rec: stored,
            content_hash,
            tokens,
            token_ids,
            clauses,
            op_vec,
        };
        if let Some(&idx) = self.record_index.get(&input.record_id) {
            self.records[idx] = cached;
        } else {
            let idx = self.records.len();
            self.record_index.insert(input.record_id.clone(), idx);
            self.records.push(cached);
        }

        // Refresh `q_64d` clause vectors ONLY on existing records sharing any touched tokens
        // or explicitly anchored by this lesson (0-bit untouched for all unrelated records!)
        if !touched_tids.is_empty() || !anchored_rec_indices.is_empty() {
            let mut to_refresh: Vec<usize> = anchored_rec_indices;
            for (ri, cr) in self.records.iter().enumerate() {
                if cr.rec.record_id != input.record_id
                    && !to_refresh.contains(&ri)
                    && cr.token_ids.iter().any(|t| touched_tids.contains(t))
                {
                    to_refresh.push(ri);
                }
            }
            for ri in to_refresh {
                let clause_texts: Vec<String> = self.records[ri].clauses.iter().map(|c| c.text.clone()).collect();
                for (ci, ctext) in clause_texts.iter().enumerate() {
                    let ctoks = tokenize_mixed_open(ctext, &self.open_vocab, self.max_cjk_len);
                    self.records[ri].clauses[ci].q_64d = self.compute_record_sem_vec(&ctoks);
                    self.records[ri].clauses[ci].tokens = ctoks;
                }
            }
        }

        // Refresh op_vecs on records sharing any updated trajectory inputs
        if online_steps > 0 {
            for cr in &mut self.records {
                if let Some(tr) = self.trajectories.iter().find(|t| t.record_id == cr.rec.record_id) {
                    cr.op_vec = self.geom.clause_operator_vec(&tr.op_ids);
                }
            }
        }

        let conflicts = self.detect_conflicts_for_record(&input.record_id);

        Ok(IngestReport {
            record_id: input.record_id,
            deduplicated: false,
            trajectories_added: traj_added,
            online_steps,
            vocab_size: self.geom.id_to_tok.len(),
            detected_conflicts: conflicts,
        })
    }

    /// Mark stale / supersede records by `record_id`, `source_ref`, or `anchor_path` without
    /// touching any other memory (0-bit isolation for intact memories!).
    pub fn invalidate(&mut self, req: &InvalidateRequest) -> Result<InvalidateReport, String> {
        let mut count = 0usize;
        for cr in &mut self.records {
            if cr.rec.stale {
                continue;
            }
            let hit_id = req.record_id.as_deref().is_some_and(|id| cr.rec.record_id == id);
            let hit_ref = req.source_ref.as_deref().is_some_and(|sr| cr.rec.source_ref == sr);
            let hit_anchor = req.anchor_path.as_deref().is_some_and(|ap| {
                let norm = ap.replace('\\', "/").to_ascii_lowercase();
                cr.rec
                    .anchors
                    .iter()
                    .any(|a| a.replace('\\', "/").to_ascii_lowercase().contains(&norm))
            });
            if hit_id || hit_ref || hit_anchor {
                cr.rec.stale = true;
                cr.rec.superseded_by = req.superseded_by.clone();
                self.conn
                    .execute(
                        "UPDATE memory_records SET stale = 1, superseded_by = ?2 WHERE record_id = ?1",
                        params![cr.rec.record_id, req.superseded_by],
                    )
                    .map_err(|e| e.to_string())?;
                count += 1;
            }
        }
        Ok(InvalidateReport { invalidated_count: count })
    }

    /// Incrementally synchronize code-symbol cards (symbol name + signature + docstring + tags,
    /// NEVER full function bodies) for a single source file.
    ///
    /// - Unchanged symbol cards (identical `card_hash`, independent of line shifts or body edits)
    ///   are skipped in O(1) with ZERO re-encoding.
    /// - Added or modified symbol cards are incrementally ingested via `ingest()`.
    /// - Previously active `code_symbol` records belonging to `file_path` that disappeared from
    ///   `cards` (deleted or renamed functions) are marked `stale = true` without touching any
    ///   other file, blueprint, or session memory.
    pub fn sync_file_symbols(
        &mut self,
        file_path: &str,
        cards: &[CodeSymbolCardInput],
    ) -> Result<FileSymbolsSyncReport, String> {
        let norm_file = file_path
            .trim()
            .replace('\\', "/")
            .trim_start_matches("./")
            .to_string();
        if norm_file.is_empty() {
            return Err("file_path must not be empty".to_string());
        }
        let prefix = format!("{norm_file}#");
        let mut incoming_ids: FxHashSet<String> = FxHashSet::default();
        let mut added = 0usize;
        let mut updated = 0usize;
        let mut unchanged = 0usize;

        for card in cards {
            let sym = card.symbol.trim();
            if sym.is_empty() {
                continue;
            }
            let record_id = format!("sym:{norm_file}#{sym}");
            incoming_ids.insert(record_id.clone());

            let kind = card.kind.trim();
            let sig = card.signature.trim();
            let doc = card.doc_comment.trim();
            let tags_joined = card.tags.join(",");
            let card_sig = format!("{norm_file}|{sym}|{kind}|{sig}|{doc}|{tags_joined}");
            let card_hash = fnv1a_hex(&card_sig);

            let prev_state = self.record_index.get(&record_id).map(|&idx| {
                let rec = &self.records[idx].rec;
                (rec.stale, rec.code_hash.clone())
            });
            if let Some((false, Some(prev_hash))) = prev_state.as_ref() {
                if prev_hash == &card_hash {
                    unchanged += 1;
                    continue;
                }
            }

            let mut parts: Vec<String> = Vec::with_capacity(4);
            if !kind.is_empty() {
                parts.push(format!("[{kind}] {sym}"));
            } else {
                parts.push(sym.to_string());
            }
            if !sig.is_empty() {
                parts.push(sig.to_string());
            }
            if !doc.is_empty() {
                parts.push(doc.to_string());
            }
            let content = parts.join(" | ");

            let mut anchors = vec![format!("{norm_file}#{sym}"), norm_file.clone()];
            if let Some(sl) = card.start_line {
                let el = card.end_line.unwrap_or(sl).max(sl);
                anchors.push(format!("{norm_file}:L{sl}-L{el}"));
            }

            let scope = if card.scope.trim().is_empty() {
                "project".to_string()
            } else {
                card.scope.trim().to_string()
            };

            let had_active = matches!(prev_state, Some((false, _)));
            self.ingest(MemoryRecordInput {
                record_id,
                scope,
                source_kind: "code_symbol".to_string(),
                source_ref: format!("{norm_file}#{sym}"),
                title: format!("{sym} ({norm_file})"),
                content,
                anchors,
                tags: card.tags.clone(),
                code_hash: Some(card_hash),
                timestamp_unix: card.timestamp_unix,
                trajectories: Vec::new(),
            })?;
            if had_active {
                updated += 1;
            } else {
                added += 1;
            }
        }

        // Invalidate removed/renamed symbols that previously belonged to this file
        let mut invalidated = 0usize;
        for cr in &mut self.records {
            if cr.rec.stale || cr.rec.source_kind != "code_symbol" {
                continue;
            }
            if cr.rec.source_ref.starts_with(&prefix) && !incoming_ids.contains(&cr.rec.record_id) {
                cr.rec.stale = true;
                self.conn
                    .execute(
                        "UPDATE memory_records SET stale = 1 WHERE record_id = ?1",
                        [&cr.rec.record_id],
                    )
                    .map_err(|e| e.to_string())?;
                invalidated += 1;
            }
        }

        Ok(FileSymbolsSyncReport {
            file_path: norm_file,
            added,
            updated,
            unchanged,
            invalidated,
        })
    }

    /// Physically purge stale tombstone records older than `min_age_secs` (pass `0` to purge all
    /// stale records immediately) from both SQLite and in-memory tables, while leaving all active
    /// memories completely untouched.
    pub fn compact_stale(&mut self, min_age_secs: u64) -> Result<CompactStaleReport, String> {
        let now = unix_now();
        let purge_ids: FxHashSet<String> = self
            .records
            .iter()
            .filter(|cr| {
                cr.rec.stale && now.saturating_sub(cr.rec.timestamp_unix) >= min_age_secs
            })
            .map(|cr| cr.rec.record_id.clone())
            .collect();

        if purge_ids.is_empty() {
            let remaining_stale = self.records.iter().filter(|cr| cr.rec.stale).count();
            return Ok(CompactStaleReport {
                purged_records: 0,
                remaining_stale,
                active_records: self.records.len() - remaining_stale,
            });
        }

        let tx = self.conn.unchecked_transaction().map_err(|e| e.to_string())?;
        for rid in &purge_ids {
            tx.execute("DELETE FROM memory_clauses WHERE record_id = ?1", [rid])
                .map_err(|e| e.to_string())?;
            tx.execute("DELETE FROM memory_trajectories WHERE record_id = ?1", [rid])
                .map_err(|e| e.to_string())?;
            tx.execute("DELETE FROM memory_records WHERE record_id = ?1", [rid])
                .map_err(|e| e.to_string())?;
        }
        tx.commit().map_err(|e| e.to_string())?;

        self.trajectories
            .retain(|t| !purge_ids.contains(&t.record_id));
        self.records
            .retain(|cr| !purge_ids.contains(&cr.rec.record_id));
        self.record_index.clear();
        for (idx, cr) in self.records.iter().enumerate() {
            self.record_index.insert(cr.rec.record_id.clone(), idx);
        }

        let remaining_stale = self.records.iter().filter(|cr| cr.rec.stale).count();
        Ok(CompactStaleReport {
            purged_records: purge_ids.len(),
            remaining_stale,
            active_records: self.records.len() - remaining_stale,
        })
    }

    /// Check polarity / outcome conflicts between a target record and all other active records.
    fn detect_conflicts_for_record(&self, target_id: &str) -> Vec<ConflictHit> {
        let Some(&idx) = self.record_index.get(target_id) else {
            return Vec::new();
        };
        let target = &self.records[idx];
        if target.rec.stale {
            return Vec::new();
        }
        let target_trajs: Vec<&MemTrajectory> = self
            .trajectories
            .iter()
            .filter(|t| t.record_id == target_id)
            .collect();
        let mut conflicts = Vec::new();

        for other in &self.records {
            if other.rec.record_id == target_id || other.rec.stale {
                continue;
            }
            // Check trajectory-level contradiction: same input entity, opposite polarity OR different outcome!
            let other_trajs: Vec<&MemTrajectory> = self
                .trajectories
                .iter()
                .filter(|t| t.record_id == other.rec.record_id)
                .collect();

            let mut best_conflict: Option<(f64, Vec<String>, String)> = None;
            for ta in &target_trajs {
                for tb in &other_trajs {
                    if let Some(w) = detect_four_party_v_conflict(
                        tb.in_id,
                        &tb.op_ids,
                        tb.out_id,
                        tb.is_fanout,
                        ta.in_id,
                        &ta.op_ids,
                        ta.out_id,
                        ta.is_fanout,
                    ) {
                        let va = self.geom.clause_operator_vec(&ta.op_ids);
                        let vb = self.geom.clause_operator_vec(&tb.op_ids);
                        if let (Some(oa), Some(ob)) = (va, vb) {
                            let pcos = cos64(&oa, &ob);
                            if pcos < -0.25 {
                                let side_a = self.geom.id_to_tok[w.side_a].clone();
                                let side_c = self.geom.id_to_tok[w.side_c].clone();
                                best_conflict = Some((
                                    pcos,
                                    vec![side_a.clone(), side_c.clone()],
                                    format!(
                                        "四方几何 V-冲突 (a={}, c={}): [{} -> {}] vs [{} -> {}]",
                                        side_a,
                                        side_c,
                                        ta.op_clause.join(" "),
                                        ta.outcome,
                                        tb.op_clause.join(" "),
                                        tb.outcome
                                    ),
                                ));
                            }
                        }
                    }
                }
            }

            // Note: `nli_cross` is strictly reserved for explicit `check_conflict(proposal)`
            // so `recall` and `ingest` stay in low-millisecond pure-geometry speed!

            if let Some((pcos, shared, reason)) = best_conflict {
                conflicts.push(ConflictHit {
                    record_a_id: target.rec.record_id.clone(),
                    record_a_ref: target.rec.source_ref.clone(),
                    record_a_summary: if !target.rec.title.is_empty() {
                        target.rec.title.clone()
                    } else {
                        target.rec.content.chars().take(80).collect()
                    },
                    record_a_timestamp: target.rec.timestamp_unix,
                    record_b_id: other.rec.record_id.clone(),
                    record_b_ref: other.rec.source_ref.clone(),
                    record_b_summary: if !other.rec.title.is_empty() {
                        other.rec.title.clone()
                    } else {
                        other.rec.content.chars().take(80).collect()
                    },
                    record_b_timestamp: other.rec.timestamp_unix,
                    shared_anchors: shared,
                    polarity_cos: pcos,
                    reason,
                });
            }
        }
        conflicts
    }

    /// Check whether a candidate proposal (text + optional structured trajectories) conflicts with
    /// any active memory in the store.
    pub fn check_conflict(&self, proposal: &MemoryRecordInput) -> Vec<ConflictHit> {
        let mut out = Vec::new();
        let prop_tokens = tokenize_mixed_open(
            &format!("{} {} {}", proposal.title, proposal.content, proposal.anchors.join(" ")),
            &self.open_vocab,
            self.max_cjk_len,
        );
        let prop_clauses = split_into_independent_clauses(&proposal.title, &proposal.content);
        let prop_op_vec = proposal
            .trajectories
            .first()
            .and_then(|tr| {
                let ids: Vec<usize> = tr.op_clause.iter().filter_map(|w| self.geom.id_of(w)).collect();
                self.geom.clause_operator_vec(&ids)
            })
            .or_else(|| {
                let ids: Vec<usize> = prop_tokens.iter().filter_map(|w| self.geom.id_of(w)).collect();
                self.geom.clause_operator_vec(&ids)
            });

        for other in &self.records {
            if other.rec.stale {
                continue;
            }
            let mut shared: Vec<String> = proposal
                .anchors
                .iter()
                .filter(|a| other.rec.anchors.contains(a))
                .cloned()
                .collect();
            for tr in &proposal.trajectories {
                if self
                    .trajectories
                    .iter()
                    .any(|ot| ot.record_id == other.rec.record_id && ot.input == tr.input)
                    && !shared.contains(&tr.input)
                {
                    shared.push(tr.input.clone());
                }
            }
            if shared.is_empty() {
                for t in &prop_tokens {
                    if other.tokens.contains(t) && self.idf(t) >= 1.5 {
                        shared.push(t.clone());
                        break;
                    }
                }
            }
            if shared.is_empty() {
                continue;
            }
            let mut flagged: Option<(f64, String)> = None;
            if let (Some(po), Some(oo)) = (prop_op_vec, other.op_vec) {
                let pcos = cos64(&po, &oo);
                if pcos < -0.25 {
                    flagged = Some((
                        pcos,
                        format!("与现有生效记忆极性相反 (polarity_cos={:+.3})", pcos),
                    ));
                }
            }
            // Explicit declarative-vs-declarative HNLI contradiction check when mounted!
            if flagged.is_none() && other.rec.source_kind != "blueprint_relation" {
                if let (Some(ref nli), Some(pc), Some(oc)) =
                    (&self.nli_cross, prop_clauses.first(), other.clauses.first())
                {
                    let (verdict, logits) = nli.score_pair(&oc.text, pc);
                    if verdict == NliVerdict::Contradict
                        && logits[2] > logits[1] + 0.65
                        && logits[2] > logits[0] + 0.35
                    {
                        flagged = Some((
                            -(logits[2] as f64).min(1.0),
                            format!(
                                "HNLI 语义矛盾拦截 (contradict={:.2}, entail={:.2})",
                                logits[2], logits[1]
                            ),
                        ));
                    }
                }
            }
            if let Some((pcos, reason)) = flagged {
                out.push(ConflictHit {
                    record_a_id: "proposal".to_string(),
                    record_a_ref: proposal.source_ref.clone(),
                    record_a_summary: if !proposal.title.is_empty() {
                        proposal.title.clone()
                    } else {
                        proposal.content.chars().take(80).collect()
                    },
                    record_a_timestamp: proposal.timestamp_unix.unwrap_or_else(unix_now),
                    record_b_id: other.rec.record_id.clone(),
                    record_b_ref: other.rec.source_ref.clone(),
                    record_b_summary: if !other.rec.title.is_empty() {
                        other.rec.title.clone()
                    } else {
                        other.rec.content.chars().take(80).collect()
                    },
                    record_b_timestamp: other.rec.timestamp_unix,
                    shared_anchors: shared,
                    polarity_cos: pcos,
                    reason,
                });
            }
        }
        out
    }

    /// Advanced multi-mechanism recall:
    ///   1. Sparse Hippocampus exact/IDF retrieval (zero averaging dilution)
    ///   2. 64D Transform-Aligned semantic retrieval (cross-phrasing & CN-EN recall)
    ///   3. Polarity separation (`aligned` vs `opposite_polarity` hits never silently mixed!)
    ///   4. Multi-hop causal chain expansion (`A -> B -> C`) + `q_目标` reverse inference!
    pub fn recall(&self, req: &RecallRequest) -> RecallResponse {
        let t0 = std::time::Instant::now();
        let q_tokens = tokenize_mixed_open(&req.query, &self.open_vocab, self.max_cjk_len);
        let q_sem = self.compute_record_sem_vec(&q_tokens);
        let q_surf_128: Option<Vec<f32>> = if let Some(ref h256) = self.clause_hippo_256 {
            Some(h256.encode_query(&req.query))
        } else {
            self.hippo_512
                .as_ref()
                .map(|h| h.encode_clause_surface_query(&req.query))
        };

        // Identify known operator tokens present in the query for polarity & `q_目标` inference
        let known_op_vocab: FxHashSet<usize> = self
            .trajectories
            .iter()
            .flat_map(|t| t.op_ids.iter().copied())
            .collect();
        let known_in_vocab: FxHashSet<usize> = self.trajectories.iter().map(|t| t.in_id).collect();
        let known_out_vocab: FxHashSet<usize> = self.trajectories.iter().map(|t| t.out_id).collect();

        let q_op_ids: Vec<usize> = q_tokens
            .iter()
            .filter_map(|t| self.geom.id_of(t))
            .filter(|id| known_op_vocab.contains(id))
            .collect();
        let q_in_ids: Vec<usize> = q_tokens
            .iter()
            .filter_map(|t| self.geom.id_of(t))
            .filter(|id| known_in_vocab.contains(id))
            .collect();
        let q_out_ids: Vec<usize> = q_tokens
            .iter()
            .filter_map(|t| self.geom.id_of(t))
            .filter(|id| known_out_vocab.contains(id))
            .collect();
        let q_op_vec = self.geom.clause_operator_vec(&q_op_ids);

        // Forward (`q_out = M(op) · v_in`) & Backward (`q_in = M(op)^{-1} · v_out`) algebraic inference!
        let mut inferred_targets: Vec<TargetInferenceHit> = Vec::new();
        let mut inferred_boost_ids: FxHashMap<usize, f64> = FxHashMap::default();

        if !q_op_ids.is_empty() {
            let out_bank: Vec<usize> = known_out_vocab.iter().copied().collect();
            let in_bank: Vec<usize> = known_in_vocab.iter().copied().collect();

            for &in_id in &q_in_ids {
                let q_out = self.geom.predict_outcome(in_id, &q_op_ids);
                let mut best: Vec<(usize, f64, f64)> = out_bank
                    .iter()
                    .map(|&oid| {
                        let c = cos64(&q_out, &self.geom.y_unit(oid));
                        let r2 = (c - 0.25).max(0.0).powi(2);
                        (oid, c, r2)
                    })
                    .filter(|x| x.2 > 0.0)
                    .collect();
                best.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                for (oid, c, r2) in best.into_iter().take(2) {
                    let e = inferred_boost_ids.entry(oid).or_insert(0.0);
                    *e = e.max(r2 * 4.0);
                    inferred_targets.push(TargetInferenceHit {
                        direction: "forward_outcome".to_string(),
                        given_entity: self.geom.id_to_tok[in_id].clone(),
                        op_clause: q_op_ids.iter().map(|&id| self.geom.id_to_tok[id].clone()).collect(),
                        inferred_target: self.geom.id_to_tok[oid].clone(),
                        cos: c,
                        relu2: r2,
                    });
                }
            }

            for &out_id in &q_out_ids {
                if let Some(q_in) = self.geom.predict_cause(&q_op_ids, out_id) {
                    let mut best: Vec<(usize, f64, f64)> = in_bank
                        .iter()
                        .copied()
                        .filter(|&iid| iid != out_id) // anti-self-echo
                        .map(|iid| {
                            let c = cos64(&q_in, &self.geom.y_unit(iid));
                            let r2 = (c - 0.12).max(0.0).powi(2);
                            (iid, c, r2)
                        })
                        .filter(|x| x.2 > 0.0)
                        .collect();
                    best.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                    for (iid, c, r2) in best.into_iter().take(2) {
                        let e = inferred_boost_ids.entry(iid).or_insert(0.0);
                        *e = e.max(r2 * 3.0);
                        inferred_targets.push(TargetInferenceHit {
                            direction: "backward_cause".to_string(),
                            given_entity: self.geom.id_to_tok[out_id].clone(),
                            op_clause: q_op_ids.iter().map(|&id| self.geom.id_to_tok[id].clone()).collect(),
                            inferred_target: self.geom.id_to_tok[iid].clone(),
                            cos: c,
                            relu2: r2,
                        });
                    }
                }
            }
        }

        // Score every eligible record (sparse ReLU² — zero Softmax, zero averaging dilution!)
        let mut aligned_hits: Vec<RecallHit> = Vec::new();
        let mut opposite_hits: Vec<RecallHit> = Vec::new();
        let mut hit_best_clause_vec: FxHashMap<String, Vec<f32>> = FxHashMap::default();

        for cr in &self.records {
            if !req.include_stale && cr.rec.stale {
                continue;
            }
            if let Some(ref sc) = req.scope {
                if !sc.is_empty() && cr.rec.scope != *sc {
                    continue;
                }
            }
            if let Some(ref sk) = req.source_kind {
                if !sk.is_empty() && cr.rec.source_kind != *sk {
                    continue;
                }
            }

            // 1 & 2. Per-clause independent MAX scoring (both lexical IDF AND 64D `q_k` AND
            //        HCB5 128D surface — so giant 20-rule Blueprint files CANNOT dominate by
            //        stitching scattered generic words from unrelated rules together!)
            let mut best_clause_lex = 0.0f64;
            let mut best_sem_cos = 0.0f64;
            let mut best_surf_sim = 0.0f64;
            let mut best_clause_text: Option<String> = None;
            let mut best_clause_surf: Option<&[f32]> = None;
            let mut best_clause_combined = -1.0f64;
            let mut matched_tokens: Vec<String> = Vec::new();

            for cl in &cr.clauses {
                let mut c_lex = 0.0f64;
                let mut c_matched = Vec::new();
                for qt in &q_tokens {
                    if cl.tokens.contains(qt) {
                        c_lex += self.idf(qt);
                        c_matched.push(qt.clone());
                    }
                }
                let sc = cos64(&q_sem, &cl.q_64d);
                let sf = match (&q_surf_128, cl.surf_128d.is_empty()) {
                    (Some(qs), false) => dot_f32(qs, &cl.surf_128d),
                    _ => 0.0,
                };
                if c_lex > best_clause_lex {
                    best_clause_lex = c_lex;
                    matched_tokens = c_matched;
                }
                if sc > best_sem_cos {
                    best_sem_cos = sc;
                }
                if sf > best_surf_sim {
                    best_surf_sim = sf;
                }
                let comb = c_lex * 0.25 + sc.max(0.0) * 2.5 + sf.max(0.0) * 3.0;
                if comb > best_clause_combined {
                    best_clause_combined = comb;
                    best_clause_text = Some(cl.text.clone());
                    if !cl.surf_128d.is_empty() {
                        best_clause_surf = Some(cl.surf_128d.as_slice());
                    }
                }
            }
            // Mild bonus (0.20x) for exact anchor/tag/title token hits outside the best single clause
            let mut meta_lex = 0.0f64;
            for qt in &q_tokens {
                if !matched_tokens.contains(qt) && cr.tokens.contains(qt) {
                    meta_lex += 0.20 * self.idf(qt);
                }
            }
            let lex_score = best_clause_lex + meta_lex;
            // Calibrated 64D semantic score aligned on the same scale as clause-level `lex_score`:
            // noise (<0.22) stays strictly 0.0; learned teacher/flywheel bridges (cos 0.70~0.95)
            // score 4.6~10.6 and cleanly lift the original Blueprint node!
            let sem_score = (best_sem_cos - 0.22).max(0.0).powi(2) * 20.0;
            let surf_weight = if self.clause_hippo_256.is_some() { 14.0 } else { 10.0 };
            let fuzzy_surface_score = (best_surf_sim - 0.25).max(0.0).powi(2) * surf_weight;

            // 3. Transform / `q_目标` reverse-lookup boost
            let mut tr_score = 0.0;
            for (&boost_tid, &val) in &inferred_boost_ids {
                if cr.token_ids.contains(&boost_tid) {
                    tr_score += val;
                }
            }

            // 4. Polarity check (Step-1 geometry: separates opposite-polarity records cleanly!)
            let (polarity_relation, polarity_cos) = match (q_op_vec, cr.op_vec) {
                (Some(qo), Some(ro)) => {
                    let pc = cos64(&qo, &ro);
                    if pc < -0.25 {
                        ("opposite_polarity".to_string(), pc)
                    } else if pc > 0.25 {
                        ("aligned".to_string(), pc)
                    } else {
                        ("neutral".to_string(), pc)
                    }
                }
                _ => ("neutral".to_string(), 0.0),
            };

            let pol_bonus = if polarity_relation == "aligned" {
                (polarity_cos - 0.25).max(0.0).powi(2) * 3.5
            } else {
                0.0
            };

            let total = lex_score + sem_score + fuzzy_surface_score + tr_score + pol_bonus;
            if total <= 0.05 {
                continue;
            }

            let hit = RecallHit {
                record_id: cr.rec.record_id.clone(),
                scope: cr.rec.scope.clone(),
                source_kind: cr.rec.source_kind.clone(),
                source_ref: cr.rec.source_ref.clone(),
                title: cr.rec.title.clone(),
                content: cr.rec.content.clone(),
                anchors: cr.rec.anchors.clone(),
                tags: cr.rec.tags.clone(),
                timestamp_unix: cr.rec.timestamp_unix,
                stale: cr.rec.stale,
                score: total,
                lexical_score: lex_score,
                semantic_score: sem_score,
                fuzzy_surface_score,
                transform_score: tr_score + pol_bonus,
                polarity_relation: polarity_relation.clone(),
                polarity_cos,
                matched_clause: best_clause_text,
                nli_verdict: None,
                operator_slot_score: 0.0,
                matched_tokens,
            };

            if self.hcom1_reasoner.is_some() {
                if let Some(sv) = best_clause_surf {
                    hit_best_clause_vec.insert(cr.rec.record_id.clone(), sv.to_vec());
                }
            }

            if polarity_relation == "opposite_polarity" {
                opposite_hits.push(hit);
            } else {
                aligned_hits.push(hit);
            }
        }

        aligned_hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap()
                .then_with(|| b.timestamp_unix.cmp(&a.timestamp_unix))
        });

        // Note: `nli_cross` (`nli_cross_512d.hnli`) is strictly reserved for declarative-vs-declarative
        // `check_conflict` / `detect_conflicts_for_record` (matching its premise-hypothesis training
        // distribution and keeping `recall` fast at ~20 ms instead of ~3,200 ms!).
        opposite_hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());

        let limit = req.top_k.clamp(1, 30);

        // 4b. Optional 64D/8x8 Operator-Matrix Reasoning Brain (`HCOM1`, ~649 KB, ~0.6 ms CPU):
        //     Jointly scores top retrieved clauses via sparse ReLU² QK + non-commutative 8x8 operators,
        //     elevates true supporting premises without diluting exact lexical hits, recovers hidden
        //     second-hop bridge clauses via `q_gap`, and surfaces structured decision judgment.
        let mut operator_judgment: Option<Hcom1RecallSummary> = None;
        if let (Some(ref hcom1), Some(ref q_vec)) = (&self.hcom1_reasoner, &q_surf_128) {
            if !aligned_hits.is_empty() || !opposite_hits.is_empty() {
                let mut slots: Vec<EvidenceSlot> = Vec::with_capacity(14);
                let mut slot_refs: Vec<(bool, usize)> = Vec::with_capacity(14);

                for (idx, h) in aligned_hits.iter().take(12).enumerate() {
                    if let Some(vec_128d) = hit_best_clause_vec.get(&h.record_id) {
                        let role = if matches!(
                            h.source_kind.as_str(),
                            "history" | "episode_done" | "action_done"
                        ) {
                            ROLE_HISTORY_DONE
                        } else {
                            ROLE_TEXT_RULE
                        };
                        slots.push(EvidenceSlot {
                            label: h.source_ref.clone(),
                            role,
                            vec_128d: vec_128d.clone(),
                            meta: [0.0; 4],
                        });
                        slot_refs.push((false, idx));
                    }
                }
                for (idx, h) in opposite_hits.iter().take(2).enumerate() {
                    if let Some(vec_128d) = hit_best_clause_vec.get(&h.record_id) {
                        slots.push(EvidenceSlot {
                            label: h.source_ref.clone(),
                            role: ROLE_TEXT_RULE,
                            vec_128d: vec_128d.clone(),
                            meta: [0.0; 4],
                        });
                        slot_refs.push((true, idx));
                    }
                }

                if !slots.is_empty() {
                    let hcom_out = hcom1.reason(q_vec, &slots);
                    let mut top_slot_score = 0.0f32;
                    for (si, &(is_opp, hidx)) in slot_refs.iter().enumerate() {
                        let sc = hcom_out.slot_scores.get(si).copied().unwrap_or(0.0);
                        if sc > top_slot_score {
                            top_slot_score = sc;
                        }
                        if is_opp {
                            if let Some(h) = opposite_hits.get_mut(hidx) {
                                h.operator_slot_score = sc as f64;
                            }
                        } else if let Some(h) = aligned_hits.get_mut(hidx) {
                            h.operator_slot_score = sc as f64;
                            // Sparse ReLU² gate: weak/irrelevant slots (<= 0.25) add strictly 0.0;
                            // high-confidence premises break fuzzy ties without overriding exact lexical anchors.
                            let op_boost = ((sc as f64) - 0.25).max(0.0).powi(2) * 2.0;
                            h.score += op_boost;
                        }
                    }

                    aligned_hits.sort_by(|a, b| {
                        b.score
                            .partial_cmp(&a.score)
                            .unwrap()
                            .then_with(|| b.timestamp_unix.cmp(&a.timestamp_unix))
                    });

                    // Second-hop `q_gap` reverse lookup when HCOM1 detects a missing prerequisite or gap!
                    let mut gap_recalled_ref: Option<String> = None;
                    let mut gap_recalled_cos: f32 = 0.0;
                    if matches!(hcom_out.decision, "ACT_PREREQ" | "ASK_TEACHER")
                        && hcom_out.q_gap.len() == q_vec.len()
                    {
                        let top_ids: FxHashSet<&str> = aligned_hits
                            .iter()
                            .take(limit)
                            .map(|h| h.record_id.as_str())
                            .collect();
                        let mut best_gap = 0.52f64;
                        let mut best_ref: Option<String> = None;
                        for cr in &self.records {
                            if (!req.include_stale && cr.rec.stale)
                                || top_ids.contains(cr.rec.record_id.as_str())
                            {
                                continue;
                            }
                            if let Some(ref sc) = req.scope {
                                if !sc.is_empty() && cr.rec.scope != *sc {
                                    continue;
                                }
                            }
                            if let Some(ref sk) = req.source_kind {
                                if !sk.is_empty() && cr.rec.source_kind != *sk {
                                    continue;
                                }
                            }
                            for cl in &cr.clauses {
                                if cl.surf_128d.len() == hcom_out.q_gap.len() {
                                    let c = dot_f32(&hcom_out.q_gap, &cl.surf_128d);
                                    if c > best_gap {
                                        best_gap = c;
                                        best_ref = Some(cr.rec.source_ref.clone());
                                    }
                                }
                            }
                        }
                        if let Some(r) = best_ref {
                            gap_recalled_ref = Some(r);
                            gap_recalled_cos = best_gap as f32;
                        }
                    }

                    operator_judgment = Some(Hcom1RecallSummary {
                        decision: hcom_out.decision.to_string(),
                        decision_logits: hcom_out.decision_logits,
                        nested_q_expr: hcom_out.nested_q_expr,
                        evaluated_slots: slots.len(),
                        top_slot_score,
                        gap_recalled_ref,
                        gap_recalled_cos,
                    });
                }
            }
        }

        aligned_hits.truncate(limit);
        opposite_hits.truncate(limit.min(4));

        // 5. Multi-hop causal chain expansion (up to 3 hops) starting from query entities or top hits!
        let mut seed_entities: BTreeSet<String> = BTreeSet::new();
        for &iid in &q_in_ids {
            seed_entities.insert(self.geom.id_to_tok[iid].clone());
        }
        for &oid in &q_out_ids {
            seed_entities.insert(self.geom.id_to_tok[oid].clone());
        }
        for h in aligned_hits.iter().take(2) {
            for tr in self.trajectories.iter().filter(|t| t.record_id == h.record_id) {
                seed_entities.insert(tr.input.clone());
            }
        }
        let active_rec_ids: FxHashSet<&str> = self
            .records
            .iter()
            .filter(|r| req.include_stale || !r.rec.stale)
            .map(|r| r.rec.record_id.as_str())
            .collect();

        let mut multi_hop_chains = Vec::new();
        let mut seen_chain_keys = FxHashSet::default();
        for seed in &seed_entities {
            // Forward 2-hop chains: seed -> mid -> end
            for h1 in self
                .trajectories
                .iter()
                .filter(|t| t.input == *seed && active_rec_ids.contains(t.record_id.as_str()))
            {
                for h2 in self
                    .trajectories
                    .iter()
                    .filter(|t| t.input == h1.outcome && t.outcome != *seed && active_rec_ids.contains(t.record_id.as_str()))
                {
                    let ckey = format!("{}->{}->{}", h1.input, h1.outcome, h2.outcome);
                    if seen_chain_keys.insert(ckey) {
                        multi_hop_chains.push(MultiHopChainHit {
                            path_nodes: vec![h1.input.clone(), h1.outcome.clone(), h2.outcome.clone()],
                            hops: vec![
                                ChainHop {
                                    from: h1.input.clone(),
                                    op_clause: h1.op_clause.clone(),
                                    to: h1.outcome.clone(),
                                    record_id: h1.record_id.clone(),
                                    source_ref: h1.source_ref.clone(),
                                },
                                ChainHop {
                                    from: h2.input.clone(),
                                    op_clause: h2.op_clause.clone(),
                                    to: h2.outcome.clone(),
                                    record_id: h2.record_id.clone(),
                                    source_ref: h2.source_ref.clone(),
                                },
                            ],
                            support_score: 1.0,
                        });
                    }
                }
            }
            // Backward 2-hop chains: start -> mid -> seed
            for h2 in self
                .trajectories
                .iter()
                .filter(|t| t.outcome == *seed && active_rec_ids.contains(t.record_id.as_str()))
            {
                for h1 in self
                    .trajectories
                    .iter()
                    .filter(|t| t.outcome == h2.input && t.input != *seed && active_rec_ids.contains(t.record_id.as_str()))
                {
                    let ckey = format!("{}->{}->{}", h1.input, h1.outcome, h2.outcome);
                    if seen_chain_keys.insert(ckey) {
                        multi_hop_chains.push(MultiHopChainHit {
                            path_nodes: vec![h1.input.clone(), h1.outcome.clone(), h2.outcome.clone()],
                            hops: vec![
                                ChainHop {
                                    from: h1.input.clone(),
                                    op_clause: h1.op_clause.clone(),
                                    to: h1.outcome.clone(),
                                    record_id: h1.record_id.clone(),
                                    source_ref: h1.source_ref.clone(),
                                },
                                ChainHop {
                                    from: h2.input.clone(),
                                    op_clause: h2.op_clause.clone(),
                                    to: h2.outcome.clone(),
                                    record_id: h2.record_id.clone(),
                                    source_ref: h2.source_ref.clone(),
                                },
                            ],
                            support_score: 1.0,
                        });
                    }
                }
            }
        }
        multi_hop_chains.truncate(6);

        // 6. Surface any conflicts touching top recalled records
        let mut conflicts = Vec::new();
        let mut seen_pair = FxHashSet::default();
        for h in aligned_hits.iter().take(3) {
            for c in self.detect_conflicts_for_record(&h.record_id) {
                let mut pair = [c.record_a_id.clone(), c.record_b_id.clone()];
                pair.sort();
                if seen_pair.insert((pair[0].clone(), pair[1].clone())) {
                    conflicts.push(c);
                }
            }
        }

        // 7. Self-aware uncertainty gate: HermitCrab decides for itself whether it understands
        //    the query or needs to raise its hand and ask the teacher!
        let oov_tokens: Vec<String> = q_tokens
            .iter()
            .filter(|t| t.chars().count() >= 2 && self.doc_freq.get(*t).copied().unwrap_or(0) == 0)
            .cloned()
            .collect();
        let total_query_idf: f64 = q_tokens
            .iter()
            .map(|t| self.idf(t))
            .sum::<f64>()
            .max(1e-6);
        let oov_ratio = oov_tokens.len() as f64 / q_tokens.len().max(1) as f64;
        let top1_score = aligned_hits.first().map(|h| h.score).unwrap_or(0.0);
        let top2_score = aligned_hits.get(1).map(|h| h.score).unwrap_or(0.0);
        let top1_idf_cov = aligned_hits
            .first()
            .map(|h| h.lexical_score / total_query_idf)
            .unwrap_or(0.0);
        let top1_sem = aligned_hits.first().map(|h| h.semantic_score + h.fuzzy_surface_score).unwrap_or(0.0);
        let rel_margin = if top1_score > 1e-6 {
            (top1_score - top2_score) / top1_score
        } else {
            0.0
        };

        let uncertainty_reason = if !conflicts.is_empty() {
            Some("unresolved_conflict".to_string())
        } else if aligned_hits.is_empty() || top1_score < 3.2 {
            Some("low_confidence".to_string())
        } else if oov_ratio >= 0.28 && top1_score < 12.5 && top1_idf_cov < 0.42 && top1_sem < 3.5 {
            Some("oov_gap".to_string())
        } else if aligned_hits.len() >= 2 && top1_score < 13.0 && rel_margin < 0.16 && top1_idf_cov < 0.55 {
            Some("ambiguous_top2".to_string())
        } else if operator_judgment.as_ref().is_some_and(|oj| {
            oj.decision == "ASK_TEACHER" && top1_score < 9.5 && oj.top_slot_score < 0.25
        }) {
            Some("operator_ask_teacher".to_string())
        } else {
            None
        };
        let confident = uncertainty_reason.is_none();

        RecallResponse {
            query: req.query.clone(),
            query_tokens: q_tokens,
            hits: aligned_hits,
            opposite_polarity_hits: opposite_hits,
            multi_hop_chains,
            inferred_targets,
            conflicts,
            confident,
            uncertainty_reason,
            oov_tokens,
            operator_judgment,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }

    /// Record a deduplicated question in SQLite `teacher_questions` ONLY when `!resp.confident`.
    /// Returns `Some(question_id)` if a new pending question was queued, `None` if already known/confident.
    pub fn queue_teacher_question_if_uncertain(
        &mut self,
        resp: &RecallResponse,
    ) -> Result<Option<String>, String> {
        if resp.confident {
            return Ok(None);
        }
        let kind = resp
            .uncertainty_reason
            .as_deref()
            .unwrap_or("low_confidence")
            .to_string();
        let qid = format!("tq:{}", &fnv1a_hex(&format!("{}|{}", kind, resp.query.trim()))[..12]);
        let existing: Option<String> = self
            .conn
            .query_row(
                "SELECT status FROM teacher_questions WHERE question_id = ?1",
                [&qid],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        if matches!(existing.as_deref(), Some("pending" | "learned")) {
            return Ok(None);
        }
        let cand_refs: Vec<String> = resp
            .hits
            .iter()
            .take(3)
            .map(|h| format!("{} ({})", h.source_ref, h.title.chars().take(48).collect::<String>()))
            .collect();
        let oov_json = serde_json::to_string(&resp.oov_tokens).unwrap_or_else(|_| "[]".into());
        let cand_json = serde_json::to_string(&cand_refs).unwrap_or_else(|_| "[]".into());
        let now = unix_now() as i64;
        self.conn
            .execute(
                "INSERT INTO teacher_questions(
                    question_id, kind, query, oov_tokens_json, candidate_refs_json,
                    status, teacher_answer, created_at_unix, resolved_at_unix
                 ) VALUES (?1, ?2, ?3, ?4, ?5, 'pending', '', ?6, NULL)
                 ON CONFLICT(question_id) DO UPDATE SET
                    status = 'pending', oov_tokens_json = excluded.oov_tokens_json,
                    candidate_refs_json = excluded.candidate_refs_json, created_at_unix = excluded.created_at_unix",
                params![qid, kind, resp.query.trim(), oov_json, cand_json, now],
            )
            .map_err(|e| e.to_string())?;
        Ok(Some(qid))
    }

    /// List pending (or all) queued questions that HermitCrab wants to ask a teacher.
    pub fn list_teacher_questions(&self, only_pending: bool) -> Result<Vec<TeacherQuestion>, String> {
        let sql = if only_pending {
            "SELECT question_id, kind, query, oov_tokens_json, candidate_refs_json, status, teacher_answer, created_at_unix, resolved_at_unix
             FROM teacher_questions WHERE status = 'pending' ORDER BY created_at_unix ASC"
        } else {
            "SELECT question_id, kind, query, oov_tokens_json, candidate_refs_json, status, teacher_answer, created_at_unix, resolved_at_unix
             FROM teacher_questions ORDER BY created_at_unix ASC"
        };
        let mut stmt = self.conn.prepare(sql).map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                Ok(TeacherQuestion {
                    question_id: r.get(0)?,
                    kind: r.get(1)?,
                    query: r.get(2)?,
                    oov_tokens: serde_json::from_str(&r.get::<_, String>(3)?).unwrap_or_default(),
                    candidate_refs: serde_json::from_str(&r.get::<_, String>(4)?).unwrap_or_default(),
                    status: r.get(5)?,
                    teacher_answer: r.get(6)?,
                    created_at_unix: r.get::<_, i64>(7)? as u64,
                    resolved_at_unix: r.get::<_, Option<i64>>(8)?.map(|v| v as u64),
                })
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    /// Compact read-only catalog of active Blueprint nodes & relations (1 line each) so the teacher
    /// grounds its answer strictly to real workspace entities without hallucinating fake IDs.
    pub fn blueprint_catalog_lines(&self, limit: usize) -> Vec<String> {
        let mut out = Vec::new();
        for cr in &self.records {
            if cr.rec.stale {
                continue;
            }
            if cr.rec.source_kind == "blueprint_node" || cr.rec.source_kind == "blueprint_relation" {
                let snippet: String = cr
                    .rec
                    .content
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(100)
                    .collect();
                out.push(format!("{} | {}", cr.rec.source_ref, snippet));
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    /// Local anti-hallucination self-retest gate before permanently accepting a teacher's lesson:
    /// 1. Records `before` hits on `verify_query` (strictly over non-commonsense Blueprint records!)
    ///    and on `regression_probes` (existing known queries).
    /// 2. Ingests `lesson` (`source_kind = "commonsense"`).
    /// 3. Re-tests `verify_query` over **original Blueprint records ONLY** (excluding the teacher's
    ///    own card so HermitCrab must genuinely bridge into the underlying Blueprint!) AND checks
    ///    that all `regression_probes` suffer **0 forgetting**.
    /// 4. Commits & marks `'learned'` if passed; invalidates & marks `'rejected'` otherwise!
    pub fn verify_and_commit_teacher_lesson(
        &mut self,
        question_id: &str,
        lesson: MemoryRecordInput,
        verify_query: &str,
        expected_target_ref: &str,
        regression_probes: &[(String, String)],
    ) -> Result<TeacherCommitReport, String> {
        let matches_ref = |h: &RecallHit, target: &str| -> bool {
            let t = target.trim().trim_start_matches("js:").to_ascii_lowercase();
            if t.is_empty() {
                return false;
            }
            let hay = format!("{} {} {}", h.record_id, h.source_ref, h.title).to_ascii_lowercase();
            let leaf = t.rsplit('.').next().unwrap_or(&t);
            hay.contains(&t) || (leaf.len() >= 4 && hay.contains(leaf))
        };

        let recall_blueprint_only = |eng: &Self, q: &str| -> Vec<RecallHit> {
            let r = eng.recall(&RecallRequest {
                query: q.to_string(),
                scope: None,
                source_kind: None,
                include_stale: false,
                top_k: 8,
            });
            r.hits
                .into_iter()
                .filter(|h| h.source_kind != "commonsense")
                .collect()
        };

        let before_hits = recall_blueprint_only(self, verify_query);
        let before_top1 = before_hits.first().map(|h| h.source_ref.clone());
        let before_rank = before_hits
            .iter()
            .position(|h| matches_ref(h, expected_target_ref));

        // 0-bit rollback snapshot before trial ingestion: if verification fails, we restore
        // geometry, vocab, and clause vectors bit-for-bit so rejected lessons cause 0.0000% drift!
        let snap_geom = self.geom.clone();
        let snap_doc_freq = self.doc_freq.clone();
        let snap_open_vocab = self.open_vocab.clone();
        let snap_records = self.records.clone();
        let snap_record_index = self.record_index.clone();
        let snap_trajs = self.trajectories.clone();
        let snap_steps = self.online_train_steps;

        let lesson_summary = format!("{} | {}", lesson.title, lesson.content);
        let rep = self.ingest(lesson)?;

        let after_hits = recall_blueprint_only(self, verify_query);
        let after_top1 = after_hits.first().map(|h| h.source_ref.clone());
        let after_rank = after_hits
            .iter()
            .position(|h| matches_ref(h, expected_target_ref));

        let target_lifted = match (before_rank, after_rank) {
            (_, Some(ar)) if ar < 3 => true,
            (None, Some(_)) => true,
            (Some(br), Some(ar)) => ar <= br,
            _ => false,
        };

        // Regression check: ensure no previously passing regression probe lost its Top-1/Top-3 target
        let mut regressions = 0usize;
        for (rq, expected_r) in regression_probes {
            let rh = recall_blueprint_only(self, rq);
            if !rh.iter().take(3).any(|h| matches_ref(h, expected_r)) {
                regressions += 1;
            }
        }

        let accepted = target_lifted && regressions == 0;
        let now = unix_now() as i64;
        if accepted {
            let _ = self.conn.execute(
                "UPDATE teacher_questions SET status = 'learned', teacher_answer = ?2, resolved_at_unix = ?3 WHERE question_id = ?1",
                params![question_id, lesson_summary, now],
            );
            Ok(TeacherCommitReport {
                question_id: question_id.to_string(),
                accepted: true,
                target_lifted,
                regressions,
                before_top1,
                after_top1,
                reason: "本地自验通过：原蓝图节点已成功抬升且旧题零回退".to_string(),
            })
        } else {
            // Strict 0-bit rollback in memory + clean removal from SQLite!
            self.geom = snap_geom;
            self.doc_freq = snap_doc_freq;
            self.open_vocab = snap_open_vocab;
            self.records = snap_records;
            self.record_index = snap_record_index;
            self.trajectories = snap_trajs;
            self.online_train_steps = snap_steps;
            let _ = self.conn.execute("DELETE FROM memory_records WHERE record_id = ?1", [&rep.record_id]);
            let _ = self.conn.execute("DELETE FROM memory_clauses WHERE record_id = ?1", [&rep.record_id]);
            let _ = self.conn.execute("DELETE FROM memory_trajectories WHERE record_id = ?1", [&rep.record_id]);
            let _ = self.conn.execute(
                "UPDATE teacher_questions SET status = 'rejected', teacher_answer = ?2, resolved_at_unix = ?3 WHERE question_id = ?1",
                params![question_id, lesson_summary, now],
            );
            Ok(TeacherCommitReport {
                question_id: question_id.to_string(),
                accepted: false,
                target_lifted,
                regressions,
                before_top1,
                after_top1,
                reason: format!(
                    "本地自验拒收并0-bit回滚：target_lifted={}, regressions={}",
                    target_lifted, regressions
                ),
            })
        }
    }

    pub fn status(&self) -> EngineStatus {
        let mut active = 0usize;
        let mut stale = 0usize;
        let mut scopes = BTreeSet::new();
        for cr in &self.records {
            if cr.rec.stale {
                stale += 1;
            } else {
                active += 1;
            }
            scopes.insert(cr.rec.scope.clone());
        }
        let clauses: usize = self.records.iter().map(|r| r.clauses.len()).sum();
        EngineStatus {
            schema_version: SCHEMA_VERSION,
            active_records: active,
            stale_records: stale,
            clauses,
            trajectories: self.trajectories.len(),
            vocab_size: self.geom.id_to_tok.len(),
            online_train_steps: self.online_train_steps,
            hippo256_attached: self.clause_hippo_256.is_some(),
            hippo512_attached: self.hippo_512.is_some(),
            nli_cross_attached: self.nli_cross.is_some(),
            hcom1_attached: self.hcom1_reasoner.is_some(),
            scopes: scopes.into_iter().collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_db_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hermitcrab_mem_test_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir.join("memory.sqlite")
    }

    #[test]
    fn mixed_cn_en_code_tokenizer_handles_identifiers_and_chinese() {
        let vocab = FxHashSet::default();
        let toks = tokenize_mixed_open(
            "Windows 子进程必须设置 creation_flags(0x08000000) CREATE_NO_WINDOW 防止闪黑框 src/tools/shellProcess.rs#spawnChild",
            &vocab,
            4,
        );
        assert!(toks.contains(&"windows".to_string()));
        assert!(toks.contains(&"creation_flags".to_string()));
        assert!(toks.contains(&"0x08000000".to_string()));
        assert!(toks.contains(&"create_no_window".to_string()));
        assert!(toks.contains(&"shellprocess".to_string()));
        assert!(toks.contains(&"spawnchild".to_string()));
        assert!(toks.contains(&"spawn".to_string()));
        assert!(toks.contains(&"child".to_string()));
        assert!(toks.contains(&"闪黑框".to_string()) || toks.contains(&"黑框".to_string()));
    }

    #[test]
    fn incremental_persistence_dedup_polarity_multihop_and_invalidation_e2e() {
        let db = temp_db_path("e2e");
        {
            let mut eng = HermitCrabMemoryEngine::open(&db).expect("open db");

            // 1. Ingest CN+EN engineering memory (zero hardcoded CN-EN dictionary!)
            let r1 = eng
                .ingest(MemoryRecordInput {
                    record_id: "turn:win_popup:1".into(),
                    scope: "project".into(),
                    source_kind: "turn_evidence".into(),
                    source_ref: "task_win#turn:1".into(),
                    title: "Windows 后台子进程隐藏控制台黑框".into(),
                    content: "Rust 后台启动子进程在 Windows 下必须设置 creation_flags(0x08000000) CREATE_NO_WINDOW，防止闪黑框。".into(),
                    anchors: vec!["src/server/builtin_plugins/smart_search/mod.rs".into()],
                    tags: vec!["windows".into(), "subprocess".into(), "闪黑框".into()],
                    code_hash: Some("hash_v1".into()),
                    timestamp_unix: Some(1000),
                    trajectories: vec![TrajectoryInput {
                        input: "子进程".into(),
                        op_clause: vec!["启用".into(), "create_no_window".into()],
                        outcome: "无闪黑框".into(),
                    }],
                })
                .expect("ingest r1");
            assert!(!r1.deduplicated);

            // Exact 1x == 10,000x deduplication
            let r1_dup = eng
                .ingest(MemoryRecordInput {
                    record_id: "turn:win_popup:1".into(),
                    scope: "project".into(),
                    source_kind: "turn_evidence".into(),
                    source_ref: "task_win#turn:1".into(),
                    title: "Windows 后台子进程隐藏控制台黑框".into(),
                    content: "Rust 后台启动子进程在 Windows 下必须设置 creation_flags(0x08000000) CREATE_NO_WINDOW，防止闪黑框。".into(),
                    anchors: vec!["src/server/builtin_plugins/smart_search/mod.rs".into()],
                    tags: vec!["windows".into(), "subprocess".into(), "闪黑框".into()],
                    code_hash: Some("hash_v1".into()),
                    timestamp_unix: Some(1000),
                    trajectories: vec![TrajectoryInput {
                        input: "子进程".into(),
                        op_clause: vec!["启用".into(), "create_no_window".into()],
                        outcome: "无闪黑框".into(),
                    }],
                })
                .expect("ingest dup");
            assert!(r1_dup.deduplicated);

            // 2. Ingest contrasting polarity decision rules + 2-hop causal chain
            eng.ingest(MemoryRecordInput {
                record_id: "rule:old_table_forbid".into(),
                scope: "project".into(),
                source_kind: "decision".into(),
                source_ref: "bp:policy.OldTable".into(),
                title: "旧表禁止直接覆盖".into(),
                content: "规则明确：旧表禁止覆盖写入，防止旧数据丢失，保持数据安全。".into(),
                anchors: vec!["src/context/database.rs".into()],
                tags: vec!["旧表".into(), "禁止".into(), "数据安全".into()],
                code_hash: None,
                timestamp_unix: Some(2000),
                trajectories: vec![TrajectoryInput {
                    input: "旧表".into(),
                    op_clause: vec!["禁止".into(), "覆盖".into()],
                    outcome: "数据安全".into(),
                }],
            })
            .expect("ingest forbid");

            eng.ingest(MemoryRecordInput {
                record_id: "incident:old_table_allow".into(),
                scope: "project".into(),
                source_kind: "incident".into(),
                source_ref: "task_inc#turn:2".into(),
                title: "允许覆盖旧表导致数据丢失事故".into(),
                content: "历史事故复盘：旧表允许覆盖写入会直接引发数据丢失。".into(),
                anchors: vec!["src/context/database.rs".into()],
                tags: vec!["旧表".into(), "允许".into(), "数据丢失".into()],
                code_hash: None,
                timestamp_unix: Some(1500),
                trajectories: vec![TrajectoryInput {
                    input: "旧表".into(),
                    op_clause: vec!["允许".into(), "覆盖".into()],
                    outcome: "数据丢失".into(),
                }],
            })
            .expect("ingest allow");

            // 2-hop causal chain: 压力锅 -> 气压升高 -> 沸点升高
            eng.ingest(MemoryRecordInput {
                record_id: "phys:hop1".into(),
                scope: "personal".into(),
                source_kind: "blueprint_relation".into(),
                source_ref: "bp:phys.Pressure".into(),
                title: "压力锅加压使气压升高".into(),
                content: "压力锅密封加压会导致气压升高。".into(),
                anchors: vec![],
                tags: vec!["压力锅".into(), "气压升高".into()],
                code_hash: None,
                timestamp_unix: Some(2100),
                trajectories: vec![TrajectoryInput {
                    input: "压力锅".into(),
                    op_clause: vec!["加压".into(), "会导致".into()],
                    outcome: "气压升高".into(),
                }],
            })
            .expect("ingest hop1");

            eng.ingest(MemoryRecordInput {
                record_id: "phys:hop2".into(),
                scope: "personal".into(),
                source_kind: "blueprint_relation".into(),
                source_ref: "bp:phys.Boiling".into(),
                title: "气压升高使沸点升高".into(),
                content: "气压升高会导致沸点升高。".into(),
                anchors: vec![],
                tags: vec!["气压升高".into(), "沸点升高".into()],
                code_hash: None,
                timestamp_unix: Some(2200),
                trajectories: vec![TrajectoryInput {
                    input: "气压升高".into(),
                    op_clause: vec!["升高".into(), "会导致".into()],
                    outcome: "沸点升高".into(),
                }],
            })
            .expect("ingest hop2");
        }

        // Cold reload from SQLite WAL to verify persistence!
        let mut eng = HermitCrabMemoryEngine::open(&db).expect("cold reload");
        assert_eq!(eng.status().active_records, 5);

        // Test A: Polarity-sensitive recall separates `禁止` vs `允许`!
        let res_forbid = eng.recall(&RecallRequest {
            query: "旧表 禁止 覆盖".into(),
            scope: Some("project".into()),
            source_kind: None,
            include_stale: false,
            top_k: 5,
        });
        assert_eq!(res_forbid.hits[0].record_id, "rule:old_table_forbid");
        assert!(
            res_forbid
                .opposite_polarity_hits
                .iter()
                .any(|h| h.record_id == "incident:old_table_allow"),
            "opposite-polarity record must be cleanly separated, got aligned={:?}, opp={:?}",
            res_forbid.hits.iter().map(|h| (&h.record_id, &h.polarity_relation, h.polarity_cos)).collect::<Vec<_>>(),
            res_forbid.opposite_polarity_hits.iter().map(|h| (&h.record_id, h.polarity_cos)).collect::<Vec<_>>(),
        );
        // Forward `q_目标` inference must recover `数据安全`!
        assert!(
            res_forbid
                .inferred_targets
                .iter()
                .any(|t| t.inferred_target == "数据安全"),
            "expected q_target forward inference to recover 数据安全, got {:?}",
            res_forbid.inferred_targets
        );

        // Test B: Conflict checker catches proposing `旧表 允许 覆盖` against active `禁止` rule!
        let conflicts = eng.check_conflict(&MemoryRecordInput {
            record_id: String::new(),
            scope: "project".into(),
            source_kind: "decision".into(),
            source_ref: "proposal".into(),
            title: "新提案：允许直接覆盖旧表".into(),
            content: "为了省事，直接允许覆盖旧表".into(),
            anchors: vec!["src/context/database.rs".into()],
            tags: vec![],
            code_hash: None,
            timestamp_unix: None,
            trajectories: vec![TrajectoryInput {
                input: "旧表".into(),
                op_clause: vec!["允许".into(), "覆盖".into()],
                outcome: "数据丢失".into(),
            }],
        });
        assert!(
            conflicts.iter().any(|c| c.record_b_id == "rule:old_table_forbid"),
            "conflict checker must flag contradiction with rule:old_table_forbid, got {:?}",
            conflicts
        );

        // Test C: Multi-hop causal chain expansion (压力锅 -> 气压升高 -> 沸点升高)
        let res_chain = eng.recall(&RecallRequest {
            query: "压力锅".into(),
            scope: Some("personal".into()),
            source_kind: None,
            include_stale: false,
            top_k: 5,
        });
        assert!(
            res_chain
                .multi_hop_chains
                .iter()
                .any(|c| c.path_nodes == vec!["压力锅", "气压升高", "沸点升高"]),
            "expected 2-hop chain 压力锅->气压升高->沸点升高, got {:?}",
            res_chain.multi_hop_chains
        );

        // Test D: Invalidation cleanly hides stale record while preserving others
        let inv = eng
            .invalidate(&InvalidateRequest {
                record_id: Some("incident:old_table_allow".into()),
                source_ref: None,
                anchor_path: None,
                superseded_by: Some("rule:old_table_forbid".into()),
            })
            .expect("invalidate");
        assert_eq!(inv.invalidated_count, 1);
        assert_eq!(eng.status().active_records, 4);
        assert_eq!(eng.status().stale_records, 1);

        // Test E: Disjoint code-graph fan-out edges (`Store calls Db` vs `Store reads Config`)
        // must NOT trigger false-positive conflicts!
        let f1 = eng
            .ingest(MemoryRecordInput {
                record_id: "bp:rel:store_calls_db".into(),
                scope: "project".into(),
                source_kind: "blueprint_relation".into(),
                source_ref: "Store --calls--> Db".into(),
                title: "Store calls Db".into(),
                content: "Store calls Db".into(),
                anchors: vec!["Store".into(), "Db".into()],
                tags: vec!["calls".into()],
                code_hash: None,
                timestamp_unix: Some(3000),
                trajectories: vec![TrajectoryInput {
                    input: "Store".into(),
                    op_clause: vec!["calls".into()],
                    outcome: "Db".into(),
                }],
            })
            .expect("fanout 1");
        let f2 = eng
            .ingest(MemoryRecordInput {
                record_id: "bp:rel:store_reads_config".into(),
                scope: "project".into(),
                source_kind: "blueprint_relation".into(),
                source_ref: "Store --reads--> Config".into(),
                title: "Store reads Config".into(),
                content: "Store reads Config".into(),
                anchors: vec!["Store".into(), "Config".into()],
                tags: vec!["reads".into()],
                code_hash: None,
                timestamp_unix: Some(3001),
                trajectories: vec![TrajectoryInput {
                    input: "Store".into(),
                    op_clause: vec!["reads".into()],
                    outcome: "Config".into(),
                }],
            })
            .expect("fanout 2");
        assert!(f1.detected_conflicts.is_empty());
        assert!(
            f2.detected_conflicts.is_empty(),
            "parallel code fan-out must NOT trigger false conflicts: {:?}",
            f2.detected_conflicts
        );

        let _ = std::fs::remove_dir_all(db.parent().unwrap());
    }

    #[test]
    fn online_turn_flywheel_learns_missing_commonsense_on_the_fly_without_forgetting() {
        let db = temp_db_path("flywheel_commonsense");
        let mut eng = HermitCrabMemoryEngine::open(&db).expect("open db");

        // 1. Existing Blueprint node uses technical terms (`GPU`, `动态降雨`, `静态雨丝`)
        eng.ingest(MemoryRecordInput {
            record_id: "bp:module:code.desktop_iced.weather.WindowsGpuGuard".into(),
            scope: "project".into(),
            source_kind: "blueprint_node".into(),
            source_ref: "code.desktop_iced.weather.WindowsGpuGuard".into(),
            title: "code.desktop_iced.weather.WindowsGpuGuard".into(),
            content: "GPU 模式动态降雨，CPU 兼容模式显示静态雨丝。".into(),
            anchors: vec!["desktop-iced/src/weather.rs".into()],
            tags: vec!["WindowsGpuGuard".into(), "gpu".into()],
            code_hash: None,
            timestamp_unix: Some(1000),
            trajectories: vec![],
        })
        .expect("ingest bp");

        // Unrelated intact Blueprint memory (must not be forgotten/corrupted)
        eng.ingest(MemoryRecordInput {
            record_id: "bp:module:code.db.SqlExecutionGuard".into(),
            scope: "project".into(),
            source_kind: "blueprint_node".into(),
            source_ref: "code.db.SqlExecutionGuard".into(),
            title: "code.db.SqlExecutionGuard".into(),
            content: "SQL 编辑器只作为最后兜底手段，写操作需经统一权限校验。".into(),
            anchors: vec!["src/db/guard.rs".into()],
            tags: vec!["sql".into()],
            code_hash: None,
            timestamp_unix: Some(1001),
            trajectories: vec![],
        })
        .expect("ingest unrelated bp");

        // Cold start: querying with zero-overlap colloquial words (`独显`, `下雨动效`) misses or scores near 0
        let cold = eng.recall(&RecallRequest {
            query: "独显 下雨动效".into(),
            scope: Some("project".into()),
            source_kind: None,
            include_stale: false,
            top_k: 3,
        });
        assert!(
            !cold.hits.iter().any(|h| h.record_id.contains("WindowsGpuGuard")),
            "before commonsense assimilation, zero-overlap query should not match yet: {:?}",
            cold.hits
        );

        // 2. User / QuickAgent casually supplements ONE missing commonsense / turn note online!
        eng.ingest(MemoryRecordInput {
            record_id: "commonsense:gpu_alias".into(),
            scope: "project".into(),
            source_kind: "commonsense".into(),
            source_ref: "user:note".into(),
            title: "独显与GPU同义，下雨动效即动态降雨".into(),
            content: "独显就是GPU，没有独显时下雨动效会按兼容模式显示静态雨丝。".into(),
            anchors: vec!["desktop-iced/src/weather.rs".into()],
            tags: vec!["独显".into(), "gpu".into(), "下雨动效".into(), "动态降雨".into()],
            code_hash: None,
            timestamp_unix: Some(2000),
            trajectories: vec![],
        })
        .expect("ingest commonsense");

        // 3. Immediately (0 retraining!), searching ONLY `blueprint_node` with zero-overlap query
        //    `"独显 下雨动效"` now recalls the original `WindowsGpuGuard` Blueprint node via
        //    the refreshed 64D semantic geometry!
        let warm = eng.recall(&RecallRequest {
            query: "独显 下雨动效".into(),
            scope: Some("project".into()),
            source_kind: Some("blueprint_node".into()),
            include_stale: false,
            top_k: 3,
        });
        assert_eq!(
            warm.hits.first().map(|h| h.record_id.as_str()),
            Some("bp:module:code.desktop_iced.weather.WindowsGpuGuard"),
            "after 1-shot online commonsense note, original Blueprint node must be recalled at Top-1: {:?}",
            warm.hits.iter().map(|h| (&h.record_id, h.score, h.semantic_score)).collect::<Vec<_>>()
        );

        // 4. Unrelated Blueprint memory remains 100% intact!
        let check_old = eng.recall(&RecallRequest {
            query: "SQL 兜底 权限校验".into(),
            scope: Some("project".into()),
            source_kind: Some("blueprint_node".into()),
            include_stale: false,
            top_k: 3,
        });
        assert_eq!(
            check_old.hits.first().map(|h| h.record_id.as_str()),
            Some("bp:module:code.db.SqlExecutionGuard")
        );

        let _ = std::fs::remove_dir_all(db.parent().unwrap());
    }

    #[test]
    fn hcom1_attached_recall_populates_operator_judgment_when_weights_present() {
        let hce1_v7 = PathBuf::from("../checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1");
        let hcom1_r5c = PathBuf::from("../checkpoints/hcom1_text_r5c/hcom1_text_r5c.hcom1");
        let (hce1_path, hcom1_path) = if hce1_v7.is_file() && hcom1_r5c.is_file() {
            (hce1_v7, hcom1_r5c)
        } else {
            (
                PathBuf::from("../checkpoints/hippo1_clause_256d_v6/hippo1_clause_256d_v6.hce1"),
                PathBuf::from("../checkpoints/hcom1_text_r5/hcom1_text_r5.hcom1"),
            )
        };
        if !hce1_path.is_file() || !hcom1_path.is_file() {
            return;
        }
        let db = temp_db_path("hcom1_recall");
        let _ = std::fs::remove_dir_all(db.parent().unwrap());
        let mut eng = HermitCrabMemoryEngine::open(&db).expect("open");
        let h256 = ClauseHippo256::load_hce1(&hce1_path).expect("load hce1");
        let hm = Hcom1OperatorReasoner::load_hcom1(&hcom1_path).expect("load hcom1");
        eng.attach_clause_hippo_256(Arc::new(h256)).expect("attach hce1");
        eng.attach_hcom1_reasoner(Arc::new(hm));
        assert!(eng.status().hcom1_attached);

        eng.ingest(MemoryRecordInput {
            record_id: "bp:sql_guard".into(),
            scope: "project".into(),
            source_kind: "blueprint_node".into(),
            source_ref: "code.db.SqlGuard".into(),
            title: "SQL 执行安全门控".into(),
            content: "生产数据库写操作必须走结构化审批草案，严禁直接执行裸 SQL 删表。".into(),
            anchors: vec!["src/db/guard.rs".into()],
            tags: vec!["sql".into(), "safety".into()],
            code_hash: None,
            timestamp_unix: Some(1000),
            trajectories: vec![],
        })
        .expect("ingest sql");
        eng.ingest(MemoryRecordInput {
            record_id: "bp:theme_icon".into(),
            scope: "project".into(),
            source_kind: "blueprint_node".into(),
            source_ref: "code.ui.IconTheme".into(),
            title: "托盘图标深浅色切换".into(),
            content: "系统主题切换时自动更新窗口托盘图标配色。".into(),
            anchors: vec!["src/ui/icon.rs".into()],
            tags: vec!["ui".into(), "icon".into()],
            code_hash: None,
            timestamp_unix: Some(1001),
            trajectories: vec![],
        })
        .expect("ingest ui");

        let resp = eng.recall(&RecallRequest {
            query: "生产库能不能跳过审批直接手写 SQL 删表".into(),
            scope: Some("project".into()),
            source_kind: None,
            include_stale: false,
            top_k: 3,
        });
        assert_eq!(resp.hits.first().map(|h| h.record_id.as_str()), Some("bp:sql_guard"));
        let oj = resp.operator_judgment.expect("operator_judgment must be populated");
        assert!(oj.evaluated_slots >= 1);
        assert!(!oj.decision.is_empty());
        assert!(!oj.nested_q_expr.is_empty());

        let _ = std::fs::remove_dir_all(db.parent().unwrap());
    }

    #[test]
    fn sync_file_symbols_skips_unchanged_and_invalidates_removed() {
        let db = temp_db_path("sync_file_symbols");
        let _ = std::fs::remove_dir_all(db.parent().unwrap());
        let mut eng = HermitCrabMemoryEngine::open(&db).expect("open");

        let r1 = eng
            .sync_file_symbols(
                "src\\gpu\\guard.rs",
                &[
                    CodeSymbolCardInput {
                        symbol: "WindowsGpuGuard::enable_software_fallback".into(),
                        kind: "method".into(),
                        signature: "pub fn enable_software_fallback(&mut self) -> bool".into(),
                        doc_comment: "无独显或老旧驱动下自动切换软件渲染模式并降级下雨动效".into(),
                        tags: vec!["gpu".into(), "fallback".into()],
                        start_line: Some(12),
                        end_line: Some(40),
                        scope: "project".into(),
                        timestamp_unix: Some(1000),
                    },
                    CodeSymbolCardInput {
                        symbol: "WindowsGpuGuard::legacy_probe".into(),
                        kind: "method".into(),
                        signature: "pub fn legacy_probe(&self) -> bool".into(),
                        doc_comment: "旧版探测函数".into(),
                        tags: vec![],
                        start_line: Some(42),
                        end_line: Some(55),
                        scope: "project".into(),
                        timestamp_unix: Some(1000),
                    },
                ],
            )
            .expect("sync 1");
        assert_eq!((r1.added, r1.updated, r1.unchanged, r1.invalidated), (2, 0, 0, 0));

        // Body edit shifts line numbers only -> card hash identical -> 0 re-encoding!
        let r2 = eng
            .sync_file_symbols(
                "src/gpu/guard.rs",
                &[
                    CodeSymbolCardInput {
                        symbol: "WindowsGpuGuard::enable_software_fallback".into(),
                        kind: "method".into(),
                        signature: "pub fn enable_software_fallback(&mut self) -> bool".into(),
                        doc_comment: "无独显或老旧驱动下自动切换软件渲染模式并降级下雨动效".into(),
                        tags: vec!["gpu".into(), "fallback".into()],
                        start_line: Some(88),
                        end_line: Some(135),
                        scope: "project".into(),
                        timestamp_unix: Some(1001),
                    },
                ],
            )
            .expect("sync 2");
        assert_eq!((r2.added, r2.updated, r2.unchanged, r2.invalidated), (0, 0, 1, 1));
        assert_eq!(eng.status().active_records, 1);
        assert_eq!(eng.status().stale_records, 1);

        // Compact stale tombstones while preserving active symbol
        let comp = eng.compact_stale(0).expect("compact");
        assert_eq!(comp.purged_records, 1);
        assert_eq!(comp.remaining_stale, 0);
        assert_eq!(comp.active_records, 1);

        // Reopen from SQLite confirms physical purge persisted
        drop(eng);
        let eng2 = HermitCrabMemoryEngine::open(&db).expect("reopen");
        assert_eq!(eng2.status().active_records, 1);
        assert_eq!(eng2.status().stale_records, 0);

        let _ = std::fs::remove_dir_all(db.parent().unwrap());
    }
}
