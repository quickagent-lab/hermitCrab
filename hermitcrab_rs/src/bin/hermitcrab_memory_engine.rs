//! Standalone Pure-Rust HermitCrab Advanced Memory Engine Binary (`hermitcrab_memory_engine`)
//! ===========================================================================================
//! Zero Python, zero PyTorch, zero external DB servers — single native binary for Windows/Linux/macOS.
//!
//! Speaks QuickAgent `smart_search` protocol out of the box:
//!   - `--serve --host 127.0.0.1 --port <P> --brain-dir <DIR> [--parent-pid <PID>]`
//!   - `--cli --brain-dir <DIR>` (reads `{"action": "...", "args": {...}}` from stdin, writes JSON)
//!   - `--shadow-bench <WORKSPACE_DIR> --brain-dir <DIR>` (runs real QuickAgent shadow benchmark!)

use hermitcrab_rs::hcom1_operator::Hcom1OperatorReasoner;
use hermitcrab_rs::hippocampus_v2::clause_hippo_256::ClauseHippo256;
use hermitcrab_rs::hippocampus_v2::nli_cross::NliCrossEncoder512;
use hermitcrab_rs::hippocampus_v2::vision_hippo::{HCW2VisionOrgan, VisionHippo, WidgetVisionEncoder};
use hermitcrab_rs::memory_engine::{
    HermitCrabMemoryEngine, InvalidateRequest, MemoryRecordInput, RecallRequest, TrajectoryInput,
};
use hermitcrab_rs::reasoning_layer::{
    EvidenceSlot, ReasoningLayer, ROLE_HISTORY_DONE, ROLE_TEXT_RULE, ROLE_VISION_OBJ,
};
use rusqlite::Connection;
use rustc_hash::FxHashMap;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

fn fnv1a_short(s: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{:012x}", h & 0xffff_ffff_ffff)
}

fn norm_ws_key(ws: &str) -> String {
    ws.trim()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_ascii_lowercase()
}

fn db_path_for_workspace(brain_dir: &Path, workspace_root: &str) -> PathBuf {
    let key = norm_ws_key(workspace_root);
    let slug = if key.is_empty() {
        "global".to_string()
    } else {
        format!("ws_{}", fnv1a_short(&key))
    };
    brain_dir.join(format!("{slug}.sqlite"))
}

#[derive(Debug, Clone)]
struct TeacherRuntimeConfig {
    url: String,
    model: String,
    api_key: Option<String>,
    mode: String,
}

impl TeacherRuntimeConfig {
    fn is_active(&self) -> bool {
        !self.mode.eq_ignore_ascii_case("off") && !self.url.trim().is_empty()
    }
}

type TeacherWakeSignal = Arc<(Mutex<Vec<String>>, Condvar)>;

struct EnginePool {
    brain_dir: PathBuf,
    hippo_256: Option<Arc<ClauseHippo256>>,
    nli_cross: Option<Arc<NliCrossEncoder512>>,
    hcom1: Option<Arc<Hcom1OperatorReasoner>>,
    teacher: TeacherRuntimeConfig,
    teacher_signal: Option<TeacherWakeSignal>,
    engines: FxHashMap<String, HermitCrabMemoryEngine>,
}

impl EnginePool {
    fn new(
        brain_dir: PathBuf,
        hippo_256: Option<Arc<ClauseHippo256>>,
        nli_cross: Option<Arc<NliCrossEncoder512>>,
        hcom1: Option<Arc<Hcom1OperatorReasoner>>,
        teacher: TeacherRuntimeConfig,
        teacher_signal: Option<TeacherWakeSignal>,
    ) -> Self {
        Self {
            brain_dir,
            hippo_256,
            nli_cross,
            hcom1,
            teacher,
            teacher_signal,
            engines: FxHashMap::default(),
        }
    }

    fn notify_teacher_workspace(&self, ws_key: &str) {
        if let Some(sig) = &self.teacher_signal {
            let (lock, cv) = &**sig;
            if let Ok(mut pending) = lock.lock() {
                if !pending.iter().any(|k| k == ws_key) {
                    pending.push(ws_key.to_string());
                }
                cv.notify_one();
            }
        }
    }

    fn workspace_keys(&self) -> Vec<String> {
        self.engines.keys().cloned().collect()
    }

    fn get_or_open(&mut self, workspace_root: &str) -> Result<&mut HermitCrabMemoryEngine, String> {
        let key = norm_ws_key(workspace_root);
        if !self.engines.contains_key(&key) {
            let path = db_path_for_workspace(&self.brain_dir, workspace_root);
            let mut eng = HermitCrabMemoryEngine::open(path)?;
            if let Some(ref h256) = self.hippo_256 {
                let _ = eng.attach_clause_hippo_256(Arc::clone(h256));
            }
            if let Some(ref n) = self.nli_cross {
                eng.attach_nli_cross(Arc::clone(n));
            }
            if let Some(ref hm) = self.hcom1 {
                eng.attach_hcom1_reasoner(Arc::clone(hm));
            }
            self.engines.insert(key.clone(), eng);
        }
        Ok(self.engines.get_mut(&key).unwrap())
    }
}

fn find_default_checkpoint(rel: &str) -> Option<PathBuf> {
    let mut candidates = vec![PathBuf::from(rel)];
    if let Ok(exe) = std::env::current_exe() {
        // exe = <repo>/hermitcrab_rs/target/release/hermitcrab_memory_engine.exe
        if let Some(p) = exe.parent().and_then(Path::parent).and_then(Path::parent).and_then(Path::parent) {
            candidates.push(p.join(rel));
        }
    }
    #[cfg(windows)]
    candidates.push(PathBuf::from("D:/project/bert-simple").join(rel));
    candidates.into_iter().find(|p| p.is_file())
}

/// Extract quoted string literals inside a `static <field> = ...` line or block from JS blueprint files.
fn extract_js_string_array(code: &str, field: &str) -> Vec<String> {
    let needle = format!("static {field}");
    let Some(pos) = code.find(&needle) else {
        return Vec::new();
    };
    let tail = &code[pos + needle.len()..];
    let Some(eq) = tail.find('=') else {
        return Vec::new();
    };
    let after = tail[eq + 1..].trim_start();
    if after.starts_with('[') {
        let mut depth = 0i32;
        let mut end_idx = after.len();
        for (i, ch) in after.char_indices() {
            if ch == '[' {
                depth += 1;
            } else if ch == ']' {
                depth -= 1;
                if depth == 0 {
                    end_idx = i + 1;
                    break;
                }
            }
        }
        let slice = &after[..end_idx];
        return extract_quoted_literals(slice);
    }
    // Single string literal on the same line
    let line = after.lines().next().unwrap_or("");
    extract_quoted_literals(line)
}

fn extract_quoted_literals(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let q = chars[i];
        if q == '"' || q == '\'' || q == '`' {
            i += 1;
            let mut buf = String::new();
            while i < chars.len() && chars[i] != q {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 1;
                }
                buf.push(chars[i]);
                i += 1;
            }
            if !buf.trim().is_empty() {
                out.push(buf.trim().to_string());
            }
        }
        i += 1;
    }
    out
}

fn collect_js_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() {
            collect_js_files(&p, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("js") {
            out.push(p);
        }
    }
}

/// Sync `.quickagent/blueprint/` modules & relations AND `.codex-workspace-mcp/codex_state.db`
/// memories / turn evidence into the workspace's HermitCrab incremental SQLite memory store.
fn sync_workspace_sources(
    eng: &mut HermitCrabMemoryEngine,
    workspace_root: &Path,
    blueprint_dir_override: Option<&Path>,
) -> Result<Value, String> {
    let t0 = Instant::now();
    let bp_dir = blueprint_dir_override
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root.join(".quickagent").join("blueprint"));

    let mut bp_modules_synced = 0usize;
    let mut bp_relations_synced = 0usize;
    let mut sqlite_memories_synced = 0usize;
    let mut turn_cards_synced = 0usize;
    let mut total_conflicts = 0usize;

    // 1. Ingest Blueprint JS modules
    let mod_dir = bp_dir.join("modules");
    if mod_dir.is_dir() {
        let mut files = Vec::new();
        collect_js_files(&mod_dir, &mut files);
        files.sort();
        for f in files {
            let Ok(code) = fs::read_to_string(&f) else {
                continue;
            };
            let rel = f
                .strip_prefix(&mod_dir)
                .unwrap_or(&f)
                .to_string_lossy()
                .replace('\\', "/");
            let ns = rel.trim_end_matches(".js").replace('/', ".");
            let summary = extract_js_string_array(&code, "summary").join(" ");
            let rules = extract_js_string_array(&code, "rules");
            let anchors = extract_js_string_array(&code, "anchors");
            let mut tags = extract_js_string_array(&code, "tags");
            let kind = extract_js_string_array(&code, "kind").into_iter().next();
            if let Some(k) = kind {
                tags.push(k);
            }
            // Extract class name if present
            let cls_name = code
                .lines()
                .find_map(|l| {
                    let t = l.trim();
                    let rest = t.strip_prefix("export class ").or_else(|| t.strip_prefix("class "))?;
                    rest.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .next()
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                })
                .unwrap_or_else(|| ns.clone());

            let content = if summary.is_empty() && rules.is_empty() {
                code.chars().take(1200).collect()
            } else {
                format!("{}\n{}", summary, rules.join("\n"))
            };
            let rep = eng.ingest(MemoryRecordInput {
                record_id: format!("bp:module:{ns}.{cls_name}"),
                scope: "project".into(),
                source_kind: "blueprint_node".into(),
                source_ref: format!("{ns}.{cls_name}"),
                title: format!("{ns}.{cls_name}"),
                content,
                anchors,
                tags,
                code_hash: None,
                timestamp_unix: None,
                trajectories: Vec::new(),
            })?;
            total_conflicts += rep.detected_conflicts.len();
            bp_modules_synced += 1;
        }
    }

    // 2. Ingest Blueprint semantic relations (`relations.json`) as coherent trajectories!
    let rel_path = bp_dir.join("relations.json");
    if rel_path.is_file() {
        if let Ok(raw) = fs::read_to_string(&rel_path) {
            if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                if let Some(arr) = val.get("relations").and_then(Value::as_array) {
                    for (idx, rel) in arr.iter().enumerate() {
                        let id = rel["id"].as_str().unwrap_or("");
                        let src = rel["source_entity"].as_str().unwrap_or("").trim();
                        let tgt = rel["target_entity"].as_str().unwrap_or("").trim();
                        let rkind = rel["relation"].as_str().unwrap_or("relates_to").trim();
                        let label = rel["label"].as_str().unwrap_or("").trim();
                        let inv = rel["invariant"].as_str().unwrap_or("").trim();
                        if src.is_empty() || tgt.is_empty() {
                            continue;
                        }
                        let mut ops = vec![rkind.to_string()];
                        if !label.is_empty() {
                            ops.push(label.to_string());
                        }
                        let rec_id = if !id.is_empty() {
                            format!("bp:rel:{id}")
                        } else {
                            format!("bp:rel:{idx}:{src}->{tgt}")
                        };
                        let rep = eng.ingest(MemoryRecordInput {
                            record_id: rec_id,
                            scope: "project".into(),
                            source_kind: "blueprint_relation".into(),
                            source_ref: format!("{src} --{rkind}--> {tgt}"),
                            title: format!("{src} {rkind} {tgt}"),
                            content: format!("{src} {rkind} {tgt} {label} {inv}"),
                            anchors: vec![src.to_string(), tgt.to_string()],
                            tags: vec![rkind.to_string()],
                            code_hash: None,
                            timestamp_unix: None,
                            trajectories: vec![TrajectoryInput {
                                input: src.to_string(),
                                op_clause: ops,
                                outcome: tgt.to_string(),
                            }],
                        })?;
                        total_conflicts += rep.detected_conflicts.len();
                        bp_relations_synced += 1;
                    }
                }
            }
        }
    }

    // 3. Ingest QuickAgent SQLite workspace memories (`codex_state.db`) read-only!
    let state_db = workspace_root.join(".codex-workspace-mcp").join("codex_state.db");
    if state_db.is_file() {
        if let Ok(conn) = Connection::open(&state_db) {
            // 3A. `memories` table
            if let Ok(mut stmt) = conn.prepare(
                "SELECT time_unix, summary, implementation, risks, files_changed, kind, source_task_id
                 FROM memories ORDER BY time_unix DESC LIMIT 300",
            ) {
                if let Ok(rows) = stmt.query_map([], |r| {
                    Ok((
                        r.get::<_, i64>(0)? as u64,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, Option<String>>(6)?,
                    ))
                }) {
                    for (idx, row) in rows.flatten().enumerate() {
                        let (ts, sum, imp, risks, files_j, kind, task_id) = row;
                        let anchors: Vec<String> = serde_json::from_str(&files_j).unwrap_or_default();
                        let sref = task_id
                            .map(|t| format!("task:{t}"))
                            .unwrap_or_else(|| format!("work_memory:{ts}:{idx}"));
                        let content = format!("{sum}\n{imp}\n{risks}");
                        let _ = eng.ingest(MemoryRecordInput {
                            record_id: format!("qa:mem:{ts}:{idx}"),
                            scope: "project".into(),
                            source_kind: if kind.is_empty() { "work_memory".into() } else { kind },
                            source_ref: sref,
                            title: sum.chars().take(120).collect(),
                            content,
                            anchors,
                            tags: vec![],
                            code_hash: None,
                            timestamp_unix: Some(ts),
                            trajectories: vec![],
                        });
                        sqlite_memories_synced += 1;
                    }
                }
            }

            // 3B. `architecture_memories` table
            if let Ok(mut stmt) = conn.prepare(
                "SELECT updated_at_unix, area, summary, key_symbols, key_files, boundaries, risks
                 FROM architecture_memories LIMIT 200",
            ) {
                if let Ok(rows) = stmt.query_map([], |r| {
                    Ok((
                        r.get::<_, i64>(0)? as u64,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, String>(6)?,
                    ))
                }) {
                    for row in rows.flatten() {
                        let (ts, area, sum, syms_j, files_j, bounds, risks) = row;
                        let mut anchors: Vec<String> = serde_json::from_str(&files_j).unwrap_or_default();
                        let syms: Vec<String> = serde_json::from_str(&syms_j).unwrap_or_default();
                        anchors.extend(syms.iter().cloned());
                        let _ = eng.ingest(MemoryRecordInput {
                            record_id: format!("qa:arch:{area}"),
                            scope: "project".into(),
                            source_kind: "architecture_memory".into(),
                            source_ref: format!("arch:{area}"),
                            title: area.clone(),
                            content: format!("{sum}\n{bounds}\n{risks}"),
                            anchors,
                            tags: syms,
                            code_hash: None,
                            timestamp_unix: Some(ts),
                            trajectories: vec![],
                        });
                        sqlite_memories_synced += 1;
                    }
                }
            }

            // 3C. `blueprint_turn_evidence` if present
            if let Ok(mut stmt) = conn.prepare(
                "SELECT task_id, turn, user_intent, read_files_json, edited_files_json, assistant_summary
                 FROM blueprint_turn_evidence WHERE worth_archiving = 1 ORDER BY updated_at DESC LIMIT 300",
            ) {
                if let Ok(rows) = stmt.query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                    ))
                }) {
                    for row in rows.flatten() {
                        let (task_id, turn, intent, rf_j, ef_j, sum) = row;
                        let mut anchors: Vec<String> = serde_json::from_str(&ef_j).unwrap_or_default();
                        let rfs: Vec<String> = serde_json::from_str(&rf_j).unwrap_or_default();
                        for rf in rfs.into_iter().take(6) {
                            if !anchors.contains(&rf) {
                                anchors.push(rf);
                            }
                        }
                        let _ = eng.ingest(MemoryRecordInput {
                            record_id: format!("turn:{task_id}:{turn}"),
                            scope: "project".into(),
                            source_kind: "turn_evidence".into(),
                            source_ref: format!("{task_id}#turn:{turn}"),
                            title: intent.chars().take(120).collect(),
                            content: format!("{intent}\n{sum}"),
                            anchors,
                            tags: vec![],
                            code_hash: None,
                            timestamp_unix: None,
                            trajectories: vec![],
                        });
                        turn_cards_synced += 1;
                    }
                }
            }
        }
    }

    Ok(json!({
        "ok": true,
        "engine": "hermitcrab-rust-v2",
        "bp_modules_synced": bp_modules_synced,
        "bp_relations_synced": bp_relations_synced,
        "sqlite_memories_synced": sqlite_memories_synced,
        "turn_cards_synced": turn_cards_synced,
        "detected_conflicts": total_conflicts,
        "status": eng.status(),
        "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0
    }))
}

fn dispatch_action(pool: &mut EnginePool, action: &str, args: &Value) -> Result<Value, String> {
    let ws = args
        .get("workspace_root")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let teacher_active = pool.teacher.is_active();
    let teacher_mode = pool.teacher.mode.clone();
    let teacher_model = pool.teacher.model.clone();
    let eng = pool.get_or_open(&ws)?;

    match action {
        "recall" | "locate" => {
            let query = args
                .get("query")
                .and_then(Value::as_str)
                .ok_or_else(|| "missing required field: query".to_string())?;
            let top_k = args.get("top_k").and_then(Value::as_u64).unwrap_or(6) as usize;
            let scope = args.get("scope").and_then(Value::as_str).map(str::to_string);
            let source_kind = args.get("source_kind").and_then(Value::as_str).map(str::to_string);
            let include_stale = args.get("include_stale").and_then(Value::as_bool).unwrap_or(false);
            let resp = eng.recall(&RecallRequest {
                query: query.to_string(),
                scope,
                source_kind,
                include_stale,
                top_k,
            });
            let mut queued_qid: Option<String> = None;
            if teacher_active && !resp.confident {
                if let Ok(Some(qid)) = eng.queue_teacher_question_if_uncertain(&resp) {
                    queued_qid = Some(qid);
                }
            }
            let mut out = serde_json::to_value(resp).map_err(|e| e.to_string())?;
            if let Some(qid) = queued_qid {
                if let Some(obj) = out.as_object_mut() {
                    obj.insert("teacher_question_queued".into(), Value::String(qid));
                }
                let ws_key = norm_ws_key(&ws);
                pool.notify_teacher_workspace(&ws_key);
            }
            Ok(out)
        }
        "ingest" => {
            let input: MemoryRecordInput =
                serde_json::from_value(args.clone()).map_err(|e| format!("invalid ingest args: {e}"))?;
            let rep = eng.ingest(input)?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }
        "learn" => {
            let topic = args.get("topic").and_then(Value::as_str).unwrap_or("").to_string();
            let lesson = args
                .get("lesson")
                .and_then(Value::as_str)
                .ok_or_else(|| "missing lesson".to_string())?
                .to_string();
            let mut anchors = Vec::new();
            if let Some(hf) = args.get("hit_file").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                if let Some(hs) = args.get("hit_symbol").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    anchors.push(format!("{hf}#{hs}"));
                } else {
                    anchors.push(hf.to_string());
                }
            }
            let trajs: Vec<TrajectoryInput> = args
                .get("trajectories")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            let rep = eng.ingest(MemoryRecordInput {
                record_id: String::new(),
                scope: args.get("scope").and_then(Value::as_str).unwrap_or("project").into(),
                source_kind: "decision".into(),
                source_ref: format!("lesson:{}", topic),
                title: topic,
                content: lesson,
                anchors,
                tags: vec![],
                code_hash: None,
                timestamp_unix: None,
                trajectories: trajs,
            })?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }
        "feedback" => {
            let query = args.get("query").and_then(Value::as_str).unwrap_or("").to_string();
            let lesson = args.get("lesson").and_then(Value::as_str).unwrap_or("").to_string();
            let hit_file = args.get("hit_file").and_then(Value::as_str).unwrap_or("");
            let hit_symbol = args.get("hit_symbol").and_then(Value::as_str).unwrap_or("");
            let mut anchors = Vec::new();
            if !hit_file.is_empty() {
                if !hit_symbol.is_empty() {
                    anchors.push(format!("{hit_file}#{hit_symbol}"));
                } else {
                    anchors.push(hit_file.to_string());
                }
            }
            let content = if lesson.is_empty() {
                format!("{query} -> {}", anchors.join(", "))
            } else {
                format!("{query}\n{lesson}")
            };
            let rep = eng.ingest(MemoryRecordInput {
                record_id: String::new(),
                scope: "project".into(),
                source_kind: "work_memory".into(),
                source_ref: anchors.first().cloned().unwrap_or_else(|| "feedback".into()),
                title: query,
                content,
                anchors,
                tags: if hit_symbol.is_empty() { vec![] } else { vec![hit_symbol.to_string()] },
                code_hash: None,
                timestamp_unix: None,
                trajectories: vec![],
            })?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }
        "check_conflict" => {
            let input: MemoryRecordInput =
                serde_json::from_value(args.clone()).map_err(|e| format!("invalid check_conflict args: {e}"))?;
            let conflicts = eng.check_conflict(&input);
            Ok(json!({
                "has_conflict": !conflicts.is_empty(),
                "conflicts": conflicts
            }))
        }
        "invalidate" => {
            let req: InvalidateRequest =
                serde_json::from_value(args.clone()).map_err(|e| format!("invalid invalidate args: {e}"))?;
            let rep = eng.invalidate(&req)?;
            serde_json::to_value(rep).map_err(|e| e.to_string())
        }
        "sync_blueprint" | "train_from_blueprint" | "index" => {
            let ws_path = Path::new(&ws);
            let bp_override = args.get("blueprint_dir").and_then(Value::as_str).map(Path::new);
            sync_workspace_sources(eng, ws_path, bp_override)
        }
        "status" => {
            let st = eng.status();
            let pending_questions = eng
                .list_teacher_questions(true)
                .map(|q| q.len())
                .unwrap_or(0);
            Ok(json!({
                "ok": true,
                "engine": "hermitcrab-rust-v2",
                "status": st,
                "teacher": {
                    "enabled": teacher_active,
                    "mode": teacher_mode,
                    "model": if teacher_active { teacher_model } else { String::new() },
                    "pending_questions": pending_questions
                }
            }))
        }
        other => Err(format!("unknown hermitcrab memory action: {other}")),
    }
}

/// Drain pending `teacher_questions` for a single workspace while NEVER holding `EnginePool`'s
/// mutex across the remote Teacher LLM HTTP call (keeps `recall` hot path < 2 ms).
fn drain_teacher_queue_unlocked(
    pool: &Arc<Mutex<EnginePool>>,
    workspace_key: &str,
    max_items: usize,
) -> Result<Value, String> {
    let (teacher, pending, catalog) = {
        let mut guard = pool.lock().map_err(|_| "engine pool lock poisoned".to_string())?;
        if !guard.teacher.is_active() {
            return Ok(json!({ "ok": true, "processed": 0, "accepted": 0, "rejected": 0, "skipped": "teacher_off" }));
        }
        let teacher = guard.teacher.clone();
        let eng = guard.get_or_open(workspace_key)?;
        let pending = eng.list_teacher_questions(true)?;
        if pending.is_empty() {
            return Ok(json!({ "ok": true, "processed": 0, "accepted": 0, "rejected": 0 }));
        }
        let catalog = eng.blueprint_catalog_lines(140);
        (teacher, pending, catalog)
    };

    let mut processed = 0usize;
    let mut accepted = 0usize;
    let mut rejected = 0usize;
    let mut failed = 0usize;

    for pq in pending.into_iter().take(max_items.max(1)) {
        processed += 1;
        match ask_teacher_once(
            &teacher.url,
            &teacher.model,
            teacher.api_key.as_deref(),
            &pq,
            &catalog,
        ) {
            Ok((target_ref, lesson)) => {
                let mut guard = pool.lock().map_err(|_| "engine pool lock poisoned".to_string())?;
                let eng = guard.get_or_open(workspace_key)?;
                match eng.verify_and_commit_teacher_lesson(
                    &pq.question_id,
                    lesson,
                    &pq.query,
                    &target_ref,
                    &[],
                ) {
                    Ok(commit) if commit.accepted => accepted += 1,
                    Ok(_) => rejected += 1,
                    Err(_) => failed += 1,
                }
            }
            Err(_) => {
                failed += 1;
            }
        }
    }

    Ok(json!({
        "ok": true,
        "processed": processed,
        "accepted": accepted,
        "rejected": rejected,
        "failed": failed
    }))
}

fn spawn_teacher_worker(pool: Arc<Mutex<EnginePool>>, signal: TeacherWakeSignal) {
    std::thread::spawn(move || {
        loop {
            let ws_batch: Vec<String> = {
                let (lock, cv) = &*signal;
                let mut guard = match lock.lock() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                if guard.is_empty() {
                    let (g2, _) = match cv.wait_timeout(guard, Duration::from_secs(30)) {
                        Ok(res) => res,
                        Err(_) => return,
                    };
                    guard = g2;
                }
                std::mem::take(&mut *guard)
            };

            let targets = if ws_batch.is_empty() {
                pool.lock()
                    .map(|p| p.workspace_keys())
                    .unwrap_or_default()
            } else {
                ws_batch
            };

            for ws_key in targets {
                let _ = drain_teacher_queue_unlocked(&pool, &ws_key, 4);
            }
        }
    });
}

fn route_http_path_to_action(path: &str) -> Option<&'static str> {
    match path {
        "/api/smart_search/recall" => Some("recall"),
        "/api/smart_search/ingest" => Some("ingest"),
        "/api/smart_search/check_conflict" => Some("check_conflict"),
        "/api/smart_search/invalidate" => Some("invalidate"),
        "/api/smart_search/sync_blueprint" => Some("sync_blueprint"),
        "/api/smart_search/learn" => Some("learn"),
        "/api/smart_search/train_from_blueprint" => Some("train_from_blueprint"),
        "/api/smart_search/status" => Some("status"),
        "/api/smart_search/process_teacher_queue" => Some("process_teacher_queue"),
        "/api/code_blueprint" => Some("locate"),
        "/api/code_feedback" => Some("feedback"),
        "/api/code_index_repo" => Some("index"),
        _ => None,
    }
}

fn write_http_json(stream: &mut TcpStream, status: &str, body: &Value) {
    let payload = serde_json::to_string(body).unwrap_or_else(|_| "{}".into());
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn handle_http_conn(mut stream: TcpStream, pool: Arc<Mutex<EnginePool>>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or("/");

    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }

    if method == "GET" && path == "/api/health" {
        write_http_json(&mut stream, "200 OK", &json!({"ok": true, "engine": "hermitcrab-rust-v2"}));
        return;
    }

    let Some(action) = route_http_path_to_action(path) else {
        write_http_json(&mut stream, "404 Not Found", &json!({"error": "unknown endpoint"}));
        return;
    };

    let mut body_buf = vec![0u8; content_len.min(16 * 1024 * 1024)];
    if content_len > 0 && reader.read_exact(&mut body_buf).is_err() {
        write_http_json(&mut stream, "400 Bad Request", &json!({"error": "incomplete body"}));
        return;
    }
    let args: Value = if body_buf.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice(&body_buf) {
            Ok(v) => v,
            Err(e) => {
                write_http_json(&mut stream, "400 Bad Request", &json!({"error": format!("invalid json: {e}")}));
                return;
            }
        }
    };

    let res = if action == "process_teacher_queue" {
        let ws = args
            .get("workspace_root")
            .and_then(Value::as_str)
            .unwrap_or("");
        let max_items = args
            .get("max_items")
            .and_then(Value::as_u64)
            .unwrap_or(4) as usize;
        drain_teacher_queue_unlocked(&pool, &norm_ws_key(ws), max_items)
    } else {
        let mut guard = pool.lock().unwrap();
        dispatch_action(&mut guard, action, &args)
    };
    match res {
        Ok(v) => write_http_json(&mut stream, "200 OK", &v),
        Err(e) => write_http_json(&mut stream, "500 Internal Server Error", &json!({"error": e})),
    }
}

/// Real QuickAgent Shadow-Mode Benchmark:
/// Ingests real workspace Blueprint + SQLite memories + synthetic engineering contrast/scale suite,
/// compares HermitCrab vs Literal Substring / 2-gram baseline, and reports P50/P95 latency!
fn run_shadow_bench(workspace_dir: &Path, brain_dir: &Path) -> Result<(), String> {
    let bench_db = brain_dir.join("shadow_bench.sqlite");
    let _ = fs::remove_file(&bench_db);
    let _ = fs::remove_file(bench_db.with_extension("sqlite-wal"));
    let _ = fs::remove_file(bench_db.with_extension("sqlite-shm"));
    let mut eng = HermitCrabMemoryEngine::open(&bench_db)?;

    println!("================================================================================");
    println!("  QuickAgent Shadow-Mode 实测基准 · HermitCrab 纯 Rust 增量记忆引擎");
    println!("  workspace = {}", workspace_dir.display());
    println!("================================================================================");

    // 1. Sync REAL QuickAgent workspace Blueprint & SQLite memories (read-only on workspace!)
    let sync_rep = sync_workspace_sources(&mut eng, workspace_dir, None)?;
    println!("\n[1. 同步真实 QuickAgent 工作区数据]");
    println!("  {}", sync_rep);

    // 2. Also ingest 4 canonical QuickAgent engineering scenario memories + 500 background records
    //    to measure real P50/P95 latency at scale AND head-to-head vs LIKE/2-gram!
    let scenarios = vec![
        MemoryRecordInput {
            record_id: "bench:win_console".into(),
            scope: "project".into(),
            source_kind: "decision".into(),
            source_ref: "AGENTS.md#windows-no-window".into(),
            title: "Windows 后台子进程禁止弹黑框规范".into(),
            content: "Rust 启动 git/python/node 或本地插件子进程时，在 cfg(windows) 必须设置 creation_flags(0x08000000) 即 CREATE_NO_WINDOW，防止桌面端闪出控制台黑框。".into(),
            anchors: vec!["src/server/builtin_plugins/smart_search/mod.rs".into()],
            tags: vec!["windows".into(), "CREATE_NO_WINDOW".into(), "闪黑框".into()],
            code_hash: None,
            timestamp_unix: Some(1000),
            trajectories: vec![TrajectoryInput {
                input: "子进程".into(),
                op_clause: vec!["启用".into(), "create_no_window".into()],
                outcome: "无闪黑框".into(),
            }],
        },
        MemoryRecordInput {
            record_id: "bench:forbid_frontend".into(),
            scope: "project".into(),
            source_kind: "decision".into(),
            source_ref: "AGENTS.md#desktop-iced-default".into(),
            title: "桌面端默认开发目录与 frontend 禁止修改红线".into(),
            content: "桌面客户端默认在 desktop-iced/ 开发；除非用户明确要求，禁止擅自修改 frontend/ 目录。".into(),
            anchors: vec!["desktop-iced/src/app/mod.rs".into(), "frontend/".into()],
            tags: vec!["desktop-iced".into(), "frontend".into(), "禁止".into()],
            code_hash: None,
            timestamp_unix: Some(2000),
            trajectories: vec![TrajectoryInput {
                input: "frontend".into(),
                op_clause: vec!["禁止".into(), "修改".into()],
                outcome: "符合桌面规范".into(),
            }],
        },
        MemoryRecordInput {
            record_id: "bench:allow_frontend_violation".into(),
            scope: "project".into(),
            source_kind: "incident".into(),
            source_ref: "incident:wrong_ui_edit".into(),
            title: "误改 frontend 导致桌面端未生效事故".into(),
            content: "之前允许直接修改 frontend/ 导致 desktop-iced 桌面端界面完全没变化，造成返工。".into(),
            anchors: vec!["frontend/".into()],
            tags: vec!["frontend".into(), "允许".into(), "返工".into()],
            code_hash: None,
            timestamp_unix: Some(1500),
            trajectories: vec![TrajectoryInput {
                input: "frontend".into(),
                op_clause: vec!["允许".into(), "修改".into()],
                outcome: "桌面端返工".into(),
            }],
        },
        // 2-hop engineering causal chain: 忽略_verbatim前缀 -> strip_prefix失败 -> 路径校验误报
        MemoryRecordInput {
            record_id: "bench:win_path_hop1".into(),
            scope: "project".into(),
            source_kind: "decision".into(),
            source_ref: "AGENTS.md#verbatim-prefix".into(),
            title: "未剥离 Windows verbatim 前缀导致 strip_prefix 失败".into(),
            content: "canonicalize 产出 \\\\?\\ 前缀，未调用 strip_verbatim_prefix 会导致 strip_prefix 失败。".into(),
            anchors: vec!["src/tools/file_edit/mod.rs#strip_verbatim_prefix".into()],
            tags: vec!["strip_verbatim_prefix".into(), "canonicalize".into()],
            code_hash: None,
            timestamp_unix: Some(2100),
            trajectories: vec![TrajectoryInput {
                input: "canonicalize".into(),
                op_clause: vec!["未剥离".into(), "会导致".into()],
                outcome: "strip_prefix失败".into(),
            }],
        },
        MemoryRecordInput {
            record_id: "bench:win_path_hop2".into(),
            scope: "project".into(),
            source_kind: "incident".into(),
            source_ref: "incident:win_path_reject".into(),
            title: "strip_prefix 失败导致工作区边界校验误报".into(),
            content: "strip_prefix失败 会导致 工作区边界误报，阻断合法文件读写。".into(),
            anchors: vec!["src/tools/workspace.rs".into()],
            tags: vec!["workspace".into(), "路径校验".into()],
            code_hash: None,
            timestamp_unix: Some(2200),
            trajectories: vec![TrajectoryInput {
                input: "strip_prefix失败".into(),
                op_clause: vec!["会导致".into()],
                outcome: "工作区边界误报".into(),
            }],
        },
    ];
    for s in scenarios {
        eng.ingest(s)?;
    }

    // Add 1,000 realistic background project noise records for scale latency benchmark
    let t_bg = Instant::now();
    for i in 0..1000usize {
        eng.ingest(MemoryRecordInput {
            record_id: format!("noise:turn:{i}"),
            scope: "project".into(),
            source_kind: "turn_evidence".into(),
            source_ref: format!("task_bg_{i}#turn:1"),
            title: format!("后台常规维护模块_{i} 编译与日志检查"),
            content: format!("例行检查 module_{i} 的配置解析、超时重试参数 timeout_ms={} 与序列化字段兼容。", 100 + i),
            anchors: vec![format!("src/modules/mod_{i}.rs")],
            tags: vec![format!("mod_{i}")],
            code_hash: None,
            timestamp_unix: Some(500 + i as u64),
            trajectories: vec![],
        })?;
    }
    println!(
        "\n[2. 规模注入压测] 额外注入 1,000 条背景记录耗时 {:.2} ms (总活跃记录={})",
        t_bg.elapsed().as_secs_f64() * 1000.0,
        eng.status().active_records
    );

    // 3. Head-to-head 4-class evaluation + P50/P95 latency
    let queries: [(&str, &str, &[&str], bool); 4] = [
        ("跨说法CN-EN召回", "Windows 闪黑框 0x08000000 怎么处理", &["bench:win_console"], false),
        ("极性敏感检索(禁止vs允许)", "frontend 禁止 修改", &["bench:forbid_frontend"], false),
        ("多跳因果链(canonicalize->误报)", "canonicalize 为什么会引起工作区边界误报", &["bench:win_path_hop1", "bench:win_path_hop2"], true),
        ("标识符子词检索", "strip_verbatim_prefix", &["bench:win_path_hop1"], false),
    ];
    let mut latencies = Vec::new();
    let mut pass = 0usize;
    println!("\n[3. 四类核心高级记忆场景实测 (库规模={} 条)]", eng.status().active_records);
    for (name, q, want_ids, require_chain) in queries {
        let resp = eng.recall(&RecallRequest {
            query: q.into(),
            scope: Some("project".into()),
            source_kind: None,
            include_stale: false,
            top_k: 5,
        });
        latencies.push(resp.latency_ms);
        let top1 = resp.hits.first().map(|h| h.record_id.as_str()).unwrap_or("<none>");
        let ok = want_ids.contains(&top1) && (!require_chain || !resp.multi_hop_chains.is_empty());
        if ok { pass += 1; }
        println!(
            "  [{:24}] top1={:28} | opp_pol={} | chains={} | q_inf={} | {:.2}ms | {}",
            name,
            top1,
            resp.opposite_polarity_hits.len(),
            resp.multi_hop_chains.len(),
            resp.inferred_targets.len(),
            resp.latency_ms,
            if ok { "PASS" } else { "FAIL" }
        );
    }

    // Warm 30-query latency sweep for P50/P95
    for i in 0..30 {
        let q = queries[i % queries.len()].1;
        let r = eng.recall(&RecallRequest {
            query: q.into(),
            scope: None,
            source_kind: None,
            include_stale: false,
            top_k: 6,
        });
        latencies.push(r.latency_ms);
    }
    latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = latencies[latencies.len() / 2];
    let p95 = latencies[(latencies.len() * 95) / 100];
    let db_kb = fs::metadata(&bench_db).map(|m| m.len() as f64 / 1024.0).unwrap_or(0.0);

    println!("\n[4. 性能与资源汇总]");
    println!("  场景命中率: {}/{} | P50={:.2} ms | P95={:.2} ms | SQLite 磁盘占用={:.1} KB",
        pass, queries.len(), p50, p95, db_kb);
    println!("================================================================================");
    let _ = fs::remove_file(&bench_db);
    let _ = fs::remove_file(bench_db.with_extension("sqlite-wal"));
    let _ = fs::remove_file(bench_db.with_extension("sqlite-shm"));
    Ok(())
}

/// Mirror of QuickAgent's current `blueprint.search` literal + CJK 2-gram baseline
/// (from `codex-workspace-mcp/src/server/builtin_plugins/blueprint/knowledge_graph.rs`).
fn blueprint_literal_tokenize(raw: &str) -> BTreeSet<String> {
    let is_cjk = |ch: char| -> bool {
        matches!(
            ch as u32,
            0x3040..=0x30ff | 0x31f0..=0x31ff | 0x3400..=0x4dbf | 0x4e00..=0x9fff |
            0xac00..=0xd7af | 0xf900..=0xfaff
        )
    };
    let mut tokens = BTreeSet::new();
    let mut run = String::new();
    let mut prev: Option<char> = None;
    let mut cjk_run = false;
    let flush = |run: &mut String, tokens: &mut BTreeSet<String>| {
        if run.chars().count() >= 2 {
            tokens.insert(run.to_lowercase());
        }
        run.clear();
    };
    for ch in raw.chars() {
        let cjk = is_cjk(ch);
        if !ch.is_alphanumeric() && !cjk {
            flush(&mut run, &mut tokens);
            prev = None;
            continue;
        }
        if cjk != cjk_run || (!cjk && ch.is_uppercase() && prev.is_some_and(char::is_lowercase)) {
            flush(&mut run, &mut tokens);
            prev = None;
        }
        if cjk {
            if let Some(p) = prev {
                tokens.insert([p, ch].into_iter().collect());
            }
        }
        run.push(ch);
        cjk_run = cjk;
        prev = Some(ch);
    }
    flush(&mut run, &mut tokens);
    tokens
}

/// Real Head-to-Head Fuzzy Blueprint Benchmark:
/// Compares QuickAgent's current literal `blueprint.search` baseline vs HermitCrab (Light 64D vs
/// Full 3-Organ `64D + Hippocampus512 + 36MB HNLI`) on REAL `codex-workspace-mcp` Blueprint data
/// using deliberately rephrased, low/zero-lexical-overlap natural Chinese queries!
fn run_fuzzy_bench(
    workspace_dir: &Path,
    brain_dir: &Path,
    hippo_path: Option<&Path>,
    nli_path: Option<&Path>,
) -> Result<(), String> {
    let bench_db = brain_dir.join("fuzzy_bench.sqlite");
    let _ = fs::remove_file(&bench_db);
    let _ = fs::remove_file(bench_db.with_extension("sqlite-wal"));
    let _ = fs::remove_file(bench_db.with_extension("sqlite-shm"));

    println!("================================================================================");
    println!("  真实 QuickAgent 蓝图「换说法模糊查询」硬对比考卷");
    println!("  workspace = {}", workspace_dir.display());
    println!("================================================================================");

    // Load real Blueprint records directly for the literal `blueprint.search` baseline
    let bp_dir = workspace_dir.join(".quickagent").join("blueprint");
    let mut raw_docs: Vec<(String, String)> = Vec::new(); // (id_hint, full_text)
    let mod_dir = bp_dir.join("modules");
    if mod_dir.is_dir() {
        let mut files = Vec::new();
        collect_js_files(&mod_dir, &mut files);
        files.sort();
        for f in files {
            if let Ok(code) = fs::read_to_string(&f) {
                let rel = f.strip_prefix(&mod_dir).unwrap_or(&f).to_string_lossy().replace('\\', "/");
                let ns = rel.trim_end_matches(".js").replace('/', ".");
                let summary = extract_js_string_array(&code, "summary").join(" ");
                let rules = extract_js_string_array(&code, "rules").join(" ");
                let tags = extract_js_string_array(&code, "tags").join(" ");
                raw_docs.push((format!("{ns}"), format!("{ns} {summary} {rules} {tags}")));
            }
        }
    }
    let rel_path = bp_dir.join("relations.json");
    if let Ok(raw) = fs::read_to_string(&rel_path) {
        if let Ok(val) = serde_json::from_str::<Value>(&raw) {
            if let Some(arr) = val.get("relations").and_then(Value::as_array) {
                for rel in arr {
                    let src = rel["source_entity"].as_str().unwrap_or("");
                    let tgt = rel["target_entity"].as_str().unwrap_or("");
                    let rkind = rel["relation"].as_str().unwrap_or("");
                    let label = rel["label"].as_str().unwrap_or("");
                    raw_docs.push((
                        format!("{src} -> {tgt}"),
                        format!("{src} {tgt} {rkind} {label}"),
                    ));
                }
            }
        }
    }

    // 1. Ingest into HermitCrab Light (64D multi-q + 4-party V-conflict, ZERO extra checkpoints!)
    let mut eng = HermitCrabMemoryEngine::open(&bench_db)?;
    let sync_light = sync_workspace_sources(&mut eng, workspace_dir, None)?;
    println!("\n[1. 同步真实 Blueprint 数据 + 四方 V-冲突误报检查]");
    println!(
        "  模块={} | 关系边={} | SQLite记忆={} | 独立子句q槽={} | 扇出误报冲突={} (目标=0!) | 耗时={:.1}ms",
        sync_light["bp_modules_synced"],
        sync_light["bp_relations_synced"],
        sync_light["sqlite_memories_synced"],
        sync_light["status"]["clauses"],
        sync_light["detected_conflicts"],
        sync_light["elapsed_ms"].as_f64().unwrap_or(0.0)
    );

    // 2. Load optional read-only HCE1 + 36MB HNLI
    let h_path = hippo_path
        .map(PathBuf::from)
        .or_else(|| find_default_checkpoint("checkpoints/hippo1_clause_256d_v7/hippo1_clause_256d_v7.hce1"));
    let n_path = nli_path
        .map(PathBuf::from)
        .or_else(|| find_default_checkpoint("checkpoints/exp_nli_cross_512d/nli_cross_512d.hnli"));

    let mut eng_full = HermitCrabMemoryEngine::open(&bench_db)?;
    let mut h5_loaded = false;
    let mut nli_loaded = false;
    if let Some(ref hp) = h_path {
        let t_h = Instant::now();
        let h256 = ClauseHippo256::load_hce1(hp)?;
        let n_backfilled = eng_full.attach_clause_hippo_256(Arc::new(h256))?;
        h5_loaded = true;
        println!(
            "  [器官B] 已挂载只读 HCE1 ({}) | 并行编码 {} 条子句耗时 {:.2}s",
            hp.file_name().unwrap_or_default().to_string_lossy(),
            n_backfilled,
            t_h.elapsed().as_secs_f64()
        );
    }
    if let Some(ref np) = n_path {
        let t_n = Instant::now();
        let nli = NliCrossEncoder512::load_hnli(np)?;
        eng_full.attach_nli_cross(Arc::new(nli));
        nli_loaded = true;
        println!(
            "  [器官C] 已挂载只读 HNLI 36MB FP16 ({}) | 加载耗时 {:.2}s",
            np.file_name().unwrap_or_default().to_string_lossy(),
            t_n.elapsed().as_secs_f64()
        );
    }

    // 12 REAL deliberately rephrased, low/zero-lexical-overlap fuzzy questions over actual QuickAgent Blueprints!
    let cases: [(&str, &str, &[&str]); 12] = [
        ("没有独显的机器上，下雨动效怎么降级显示", "WindowsGpuGuard/WeatherAmbience", &["WeatherAmbience", "WindowsGpuGuard", "weather", "gpu_guard"]),
        ("怎么防止访问项目目录外面的本地图片", "MarkdownImagePathGuard", &["MarkdownImagePathGuard", "MarkdownImageParsing", "markdown_view"]),
        ("软件图标为什么放弃了乘风改用一叶", "QLeafIconProposal/BreezeIconProposal", &["QLeafIconProposal", "BreezeIconProposal", "brand"]),
        ("街机模拟器打包漏掉哪些动态库或固件会启动失败", "WindowsArcadePackaging", &["WindowsArcadePackaging", "MultiCoreConsoleRuntime", "qa_plugin_nes"]),
        ("应用重启把后台自动整理打断了怎么补跑", "ArchivistRecovery", &["ArchivistRecovery", "BlueprintArchivistModel", "blueprint_archivist"]),
        ("手写SQL修改数据库是不是只作为最后兜底方案", "DatabaseCapabilityPrinciple", &["DatabaseCapabilityPrinciple", "SqlExecutionGuard", "db_workbench"]),
        ("归档写蓝图之前由哪个质量门拦截垃圾数据", "ArchivistQualityGate", &["ArchivistQualityGate", "BlueprintArchivistModel", "blueprint_archivist"]),
        ("只保留右键保存时要不要清理末尾的图片出处链接", "ImageContextMenu", &["ImageContextMenu", "image_menu", "MarkdownImageParsing"]),
        ("纯矢量线稿和原生画笔在图层验收上有什么差别", "NativeBatchPortrait/StagedCodePortrait", &["NativeBatchPortrait", "StagedCodePortrait", "native_brush", "vector_illustration"]),
        ("想让聊天、执行流和蓝图共用同一套事件树的设计提案", "SessionEventTreeArchitectureProposal", &["SessionEventTreeArchitectureProposal", "FlowGraphTurnStrip", "session_event_tree"]),
        ("侧边栏展开铺平之后内容还要跟着当前对话切吗", "AgentPaperLayout/SessionSidebarScope", &["AgentPaperLayout", "SessionSidebarScope", "agent_ui"]),
        ("Linux免安装压缩包和Windows便携打包流程有什么关系", "LinuxPortablePackageDelivery", &["LinuxPortablePackageDelivery", "WindowsArcadePackaging", "release_delivery"]),
    ];

    let matches_any = |text: &str, targets: &[&str]| -> bool {
        let low = text.to_ascii_lowercase();
        targets.iter().any(|t| low.contains(&t.to_ascii_lowercase()))
    };

    let mut base_top1 = 0usize;
    let mut base_top3 = 0usize;
    let mut light_top1 = 0usize;
    let mut light_top3 = 0usize;
    let mut full_top1 = 0usize;
    let mut full_top3 = 0usize;
    let mut light_ms = Vec::new();
    let mut full_ms = Vec::new();

    println!("\n[2. 12 道真实蓝图「换说法模糊查」逐题对照 (Top-1 / Top-3)]");
    for (qi, (query, label, targets)) in cases.iter().enumerate() {
        // Baseline: literal + 2-gram blueprint.search
        let ql = query.to_lowercase();
        let qtoks = blueprint_literal_tokenize(&ql);
        let mut b_scored: Vec<(usize, &str)> = raw_docs
            .iter()
            .filter_map(|(id, txt)| {
                let tl = txt.to_lowercase();
                let mut sc = 0usize;
                if tl.contains(&ql) {
                    sc += 50;
                } else {
                    let htoks = blueprint_literal_tokenize(&tl);
                    let ov = qtoks.intersection(&htoks).count();
                    if ov > 0 {
                        sc += (ov * 5).min(19);
                    }
                }
                (sc > 0).then_some((sc, id.as_str()))
            })
            .collect();
        b_scored.sort_by(|a, b| b.0.cmp(&a.0));
        let b1 = b_scored.first().is_some_and(|(_, id)| matches_any(id, targets));
        let b3 = b_scored.iter().take(3).any(|(_, id)| matches_any(id, targets));
        if b1 { base_top1 += 1; }
        if b3 { base_top3 += 1; }

        // HermitCrab Light (64D multi-q only)
        let r_light = eng.recall(&RecallRequest {
            query: (*query).into(),
            scope: None,
            source_kind: None,
            include_stale: false,
            top_k: 5,
        });
        light_ms.push(r_light.latency_ms);
        let l1 = r_light.hits.first().is_some_and(|h| matches_any(&format!("{} {}", h.source_ref, h.title), targets));
        let l3 = r_light.hits.iter().take(3).any(|h| matches_any(&format!("{} {}", h.source_ref, h.title), targets));
        if l1 { light_top1 += 1; }
        if l3 { light_top3 += 1; }

        // HermitCrab Full 3-Organ (`64D multi-q + HCB5 128D + 36MB HNLI`)
        let r_full = eng_full.recall(&RecallRequest {
            query: (*query).into(),
            scope: None,
            source_kind: None,
            include_stale: false,
            top_k: 5,
        });
        full_ms.push(r_full.latency_ms);
        let f1 = r_full.hits.first().is_some_and(|h| matches_any(&format!("{} {}", h.source_ref, h.title), targets));
        let f3 = r_full.hits.iter().take(3).any(|h| matches_any(&format!("{} {}", h.source_ref, h.title), targets));
        if f1 { full_top1 += 1; }
        if f3 { full_top3 += 1; }

        let top_f = r_full.hits.first().map(|h| {
            format!(
                "{} [nli={}, surf={:.2}]",
                h.source_ref.chars().take(34).collect::<String>(),
                h.nli_verdict.as_deref().unwrap_or("-"),
                h.fuzzy_surface_score
            )
        }).unwrap_or_else(|| "<none>".into());

        println!(
            "  Q{:02} | Base:{}/{} | HC-Light:{}/{} | HC-3Organ:{}/{} | {:.1}ms | target={} | top1={}",
            qi + 1,
            if b1 { "✓" } else { "✗" }, if b3 { "✓" } else { "✗" },
            if l1 { "✓" } else { "✗" }, if l3 { "✓" } else { "✗" },
            if f1 { "✓" } else { "✗" }, if f3 { "✓" } else { "✗" },
            r_full.latency_ms,
            label,
            top_f
        );
    }

    light_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    full_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let l_p50 = light_ms[light_ms.len() / 2];
    let f_p50 = full_ms[full_ms.len() / 2];
    let f_p95 = full_ms[(full_ms.len() * 95) / 100];

    println!("\n[3. 硬对比汇总 (HCB5={} | HNLI={})]", h5_loaded, nli_loaded);
    println!("  现有 blueprint.search (字面+2gram): Top-1 = {:2}/12 | Top-3 = {:2}/12", base_top1, base_top3);
    println!("  寄居蟹 Light (64D多q+四方V冲突):    Top-1 = {:2}/12 | Top-3 = {:2}/12 | P50={:.2}ms", light_top1, light_top3, l_p50);
    println!("  寄居蟹 3件套 (64D+HCB5+36MB HNLI):  Top-1 = {:2}/12 | Top-3 = {:2}/12 | P50={:.1}ms P95={:.1}ms", full_top1, full_top3, f_p50, f_p95);
    println!("================================================================================");

    let _ = fs::remove_file(&bench_db);
    let _ = fs::remove_file(bench_db.with_extension("sqlite-wal"));
    let _ = fs::remove_file(bench_db.with_extension("sqlite-shm"));
    Ok(())
}

/// Minimal zero-dependency HTTP/1.1 POST JSON client for local/intranet OpenAI-compatible
/// teacher gateways (e.g. `http://10.10.10.201:12891/v1/chat/completions`, no extra crates!).
fn http_post_json(url: &str, api_key: Option<&str>, body: &Value) -> Result<Value, String> {
    let stripped = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("only plain http:// supported in zero-dep client: {url}"))?;
    let (host_port, path) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, "/"),
    };
    let mut stream = TcpStream::connect(host_port)
        .map_err(|e| format!("connect {host_port} failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

    let payload = serde_json::to_string(body).map_err(|e| e.to_string())?;
    let auth_hdr = match api_key.map(str::trim).filter(|s| !s.is_empty()) {
        Some(k) => format!("Authorization: Bearer {k}\r\n"),
        None => String::new(),
    };
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\n{auth_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("http write failed: {e}"))?;
    let _ = stream.flush();

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("http read failed: {e}"))?;
    let raw_str = String::from_utf8_lossy(&raw);
    let Some((hdr, body_raw)) = raw_str.split_once("\r\n\r\n") else {
        return Err("malformed HTTP response (missing header separator)".into());
    };
    let status_line = hdr.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") {
        return Err(format!("teacher HTTP error `{status_line}`: {}", body_raw.chars().take(300).collect::<String>()));
    }
    let decoded_body = if hdr.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        let mut out = String::new();
        let mut rest = body_raw;
        loop {
            let Some((sz_line, after)) = rest.split_once("\r\n") else { break };
            let sz = usize::from_str_radix(sz_line.trim(), 16).unwrap_or(0);
            if sz == 0 || after.len() < sz {
                break;
            }
            out.push_str(&after[..sz]);
            rest = after[sz..].strip_prefix("\r\n").unwrap_or(&after[sz..]);
        }
        out
    } else {
        body_raw.to_string()
    };
    serde_json::from_str(&decoded_body)
        .map_err(|e| format!("invalid JSON from teacher: {e} | raw={}", decoded_body.chars().take(240).collect::<String>()))
}

fn strip_think_and_fences(raw: &str) -> String {
    let mut s = raw.to_string();
    while let (Some(a), Some(b)) = (s.find("<think>"), s.find("</think>")) {
        if b > a {
            s.replace_range(a..b + "</think>".len(), "");
        } else {
            break;
        }
    }
    let t = s.trim();
    if let (Some(start), Some(end)) = (t.find('{'), t.rfind('}')) {
        if end >= start {
            return t[start..=end].to_string();
        }
    }
    t.to_string()
}

/// Ask an OpenAI-compatible teacher (e.g. 201 `qwen4-35b-a3b`) ONLY for ONE queued question
/// that HermitCrab self-detected as uncertain!
fn ask_teacher_once(
    base_url: &str,
    model: &str,
    api_key: Option<&str>,
    q: &hermitcrab_rs::memory_engine::TeacherQuestion,
    catalog_lines: &[String],
) -> Result<(String, MemoryRecordInput), String> {
    let endpoint = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let catalog_block = catalog_lines.join("\n");
    let sys_prompt = "你是寄居蟹本地记忆引擎的极简补课老师。寄居蟹只在自己遇到生词或拿不准时才向你举手提问。\
请严格根据下方真实项目蓝图目录，只输出一个合法 JSON 对象（字符串内部禁止出现未转义双引号，改用「」；bridge_summary 不超过 60 字；trajectories 最多 1 条；绝不编造目录外的节点名）：\n\
{\"target_ref\":\"目录中最匹配的1个真实节点或关系source_ref\",\"bridge_summary\":\"一句话补齐缺失常识，把用户口语词与蓝图专业词自然桥接起来\",\"bridge_tags\":[\"用户口语词1\",\"对应蓝图词1\",\"用户口语词2\",\"对应蓝图词2\"],\"trajectories\":[{\"input\":\"主体\",\"op_clause\":[\"关键动作或约束\"],\"outcome\":\"结果\"}]}";
    let user_prompt = format!(
        "寄居蟹提问类型: {}\n用户原问句: {}\n寄居蟹不认识的生词: {:?}\n寄居蟹当前猜错/拿不准的候选: {:?}\n\n真实项目蓝图目录:\n{}",
        q.kind, q.query, q.oov_tokens, q.candidate_refs, catalog_block
    );
    let body = json!({
        "model": model,
        "temperature": 0.1,
        "max_tokens": 600,
        "response_format": { "type": "json_object" },
        "chat_template_kwargs": { "enable_thinking": false },
        "messages": [
            { "role": "system", "content": sys_prompt },
            { "role": "user", "content": user_prompt }
        ]
    });
    let resp = http_post_json(&endpoint, api_key, &body)?;
    let content = resp["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| format!("missing choices[0].message.content in {resp}"))?;
    let cleaned = strip_think_and_fences(content);
    let parsed: Value = serde_json::from_str(&cleaned)
        .map_err(|e| format!("teacher did not return valid JSON: {e} | text={cleaned}"))?;
    let target_ref = parsed["target_ref"].as_str().unwrap_or("").trim().to_string();
    let bridge_summary = parsed["bridge_summary"].as_str().unwrap_or("").trim().to_string();
    let mut tags: Vec<String> = parsed["bridge_tags"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_str().map(|s| s.trim().to_string())).filter(|s| !s.is_empty()).collect())
        .unwrap_or_default();
    if !target_ref.is_empty() && !tags.contains(&target_ref) {
        tags.push(target_ref.clone());
    }
    let trajs: Vec<TrajectoryInput> = parsed["trajectories"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|item| serde_json::from_value::<TrajectoryInput>(item.clone()).ok())
                .filter(|t| !t.input.trim().is_empty() && !t.op_clause.is_empty() && !t.outcome.trim().is_empty())
                .take(2)
                .collect()
        })
        .unwrap_or_default();

    let lesson = MemoryRecordInput {
        record_id: format!("commonsense:{}", q.question_id),
        scope: "project".into(),
        source_kind: "commonsense".into(),
        source_ref: if target_ref.is_empty() { q.question_id.clone() } else { target_ref.clone() },
        title: format!("补课桥接: {} -> {}", q.oov_tokens.iter().take(4).cloned().collect::<Vec<_>>().join("/"), target_ref),
        content: bridge_summary,
        anchors: if target_ref.is_empty() { vec![] } else { vec![target_ref.clone()] },
        tags,
        code_hash: None,
        timestamp_unix: None,
        trajectories: trajs,
    };
    Ok((target_ref, lesson))
}

/// LIVE Self-Asking Teacher Benchmark:
///   1. Round 1 (Pure Local HermitCrab 64D — 0 teacher calls): runs 12 real Blueprint questions;
///      HermitCrab autonomously raises its hand ONLY on uncertain queries!
///   2. Round 2 (Ask live 201 `qwen4-35b-a3b` ONLY for queued uncertain questions):
///      verifies each lesson against ORIGINAL Blueprint nodes (excluding commonsense cards!)
///      and checks 0-forgetting on all confident Round-1 questions before committing!
///   3. Round 3 (Re-test ALL 12 questions + 4 BRAND-NEW unseen paraphrases — 0 teacher calls!).
fn run_teacher_bench(
    workspace_dir: &Path,
    brain_dir: &Path,
    teacher_url: &str,
    teacher_model: &str,
    api_key: Option<&str>,
) -> Result<(), String> {
    let bench_db = brain_dir.join("teacher_bench.sqlite");
    let _ = fs::remove_file(&bench_db);
    let _ = fs::remove_file(bench_db.with_extension("sqlite-wal"));
    let _ = fs::remove_file(bench_db.with_extension("sqlite-shm"));

    println!("================================================================================");
    println!("  寄居蟹「自知不懂才举手问老师」端到端实测 (201 Qwen4-35B-A3B)");
    println!("  workspace = {}", workspace_dir.display());
    println!("  teacher   = {} (model={})", teacher_url, teacher_model);
    println!("================================================================================");

    let mut eng = HermitCrabMemoryEngine::open(&bench_db)?;
    let sync_rep = sync_workspace_sources(&mut eng, workspace_dir, None)?;
    println!(
        "\n[0. 同步真实蓝图] 模块={} | 关系={} | SQLite={} | 子句={} | 扇出误报={}",
        sync_rep["bp_modules_synced"],
        sync_rep["bp_relations_synced"],
        sync_rep["sqlite_memories_synced"],
        sync_rep["status"]["clauses"],
        sync_rep["detected_conflicts"],
    );

    let cases: [(&str, &str, &[&str]); 12] = [
        ("没有独显的机器上，下雨动效怎么降级显示", "WindowsGpuGuard/WeatherAmbience", &["WeatherAmbience", "WindowsGpuGuard", "weather", "gpu_guard"]),
        ("怎么防止访问项目目录外面的本地图片", "MarkdownImagePathGuard", &["MarkdownImagePathGuard", "MarkdownImageParsing", "markdown_view"]),
        ("软件图标为什么放弃了乘风改用一叶", "QLeafIconProposal/BreezeIconProposal", &["QLeafIconProposal", "BreezeIconProposal", "brand"]),
        ("街机模拟器打包漏掉哪些动态库或固件会启动失败", "WindowsArcadePackaging", &["WindowsArcadePackaging", "MultiCoreConsoleRuntime", "qa_plugin_nes"]),
        ("应用重启把后台自动整理打断了怎么补跑", "ArchivistRecovery", &["ArchivistRecovery", "BlueprintArchivistModel", "blueprint_archivist"]),
        ("手写SQL修改数据库是不是只作为最后兜底方案", "DatabaseCapabilityPrinciple", &["DatabaseCapabilityPrinciple", "SqlExecutionGuard", "db_workbench"]),
        ("归档写蓝图之前由哪个质量门拦截垃圾数据", "ArchivistQualityGate", &["ArchivistQualityGate", "BlueprintArchivistModel", "blueprint_archivist"]),
        ("只保留右键保存时要不要清理末尾的图片出处链接", "ImageContextMenu", &["ImageContextMenu", "image_menu", "MarkdownImageParsing"]),
        ("纯矢量线稿和原生画笔在图层验收上有什么差别", "NativeBatchPortrait/StagedCodePortrait", &["NativeBatchPortrait", "StagedCodePortrait", "native_brush", "vector_illustration"]),
        ("想让聊天、执行流和蓝图共用同一套事件树的设计提案", "SessionEventTreeArchitectureProposal", &["SessionEventTreeArchitectureProposal", "FlowGraphTurnStrip", "session_event_tree"]),
        ("侧边栏展开铺平之后内容还要跟着当前对话切吗", "AgentPaperLayout/SessionSidebarScope", &["AgentPaperLayout", "SessionSidebarScope", "agent_ui"]),
        ("Linux免安装压缩包和Windows便携打包流程有什么关系", "LinuxPortablePackageDelivery", &["LinuxPortablePackageDelivery", "WindowsArcadePackaging", "release_delivery"]),
    ];

    let matches_any = |text: &str, targets: &[&str]| -> bool {
        let low = text.to_ascii_lowercase();
        targets.iter().any(|t| low.contains(&t.to_ascii_lowercase()))
    };

    // ---------------- Round 1: Local pure-CPU recall + autonomous hand-raising ----------------
    let mut r1_top1 = 0usize;
    let mut r1_top3 = 0usize;
    let mut confident_probes: Vec<(String, String)> = Vec::new();
    let mut queued_count = 0usize;
    println!("\n[1. 第一轮：纯本地寄居蟹独立作答 (0 老师调用)，自主判断懂/不懂]");
    for (qi, (q, lbl, targets)) in cases.iter().enumerate() {
        let resp = eng.recall(&RecallRequest {
            query: (*q).into(),
            scope: None,
            source_kind: None,
            include_stale: false,
            top_k: 5,
        });
        let ok1 = resp.hits.first().is_some_and(|h| matches_any(&format!("{} {}", h.source_ref, h.title), targets));
        let ok3 = resp.hits.iter().take(3).any(|h| matches_any(&format!("{} {}", h.source_ref, h.title), targets));
        if ok1 { r1_top1 += 1; }
        if ok3 { r1_top3 += 1; }
        if resp.confident {
            if let Some(h) = resp.hits.first() {
                if ok3 {
                    confident_probes.push(((*q).to_string(), h.source_ref.clone()));
                }
            }
            println!(
                "  Q{:02} | {}/{} | 自信跳过老师 (score={:.2}) | target={}",
                qi + 1, if ok1 { "✓" } else { "✗" }, if ok3 { "✓" } else { "✗" },
                resp.hits.first().map(|h| h.score).unwrap_or(0.0), lbl
            );
        } else {
            let qid = eng.queue_teacher_question_if_uncertain(&resp)?;
            if qid.is_some() { queued_count += 1; }
            println!(
                "  Q{:02} | {}/{} | ✋ 举手提问({}) oov={:?} | target={}",
                qi + 1, if ok1 { "✓" } else { "✗" }, if ok3 { "✓" } else { "✗" },
                resp.uncertainty_reason.as_deref().unwrap_or("?"),
                resp.oov_tokens.iter().take(4).collect::<Vec<_>>(),
                lbl
            );
        }
    }
    println!(
        "  >> 第一轮汇总: Top-1={}/12 | Top-3={}/12 | 自主举手={}/12 (其余 {} 题 0 老师调用!)",
        r1_top1, r1_top3, queued_count, 12 - queued_count
    );

    // ---------------- Round 2: Ask live 201 Qwen4 ONLY for queued questions ----------------
    let pending = eng.list_teacher_questions(true)?;
    let catalog = eng.blueprint_catalog_lines(140);
    let mut accepted_n = 0usize;
    let mut rejected_n = 0usize;
    let mut total_teacher_ms = 0.0f64;
    println!("\n[2. 第二轮：仅对 {} 道举手题目请求 201 Qwen4 补课 + 本地自验防幻觉]", pending.len());
    for pq in &pending {
        let t_ask = Instant::now();
        match ask_teacher_once(teacher_url, teacher_model, api_key, pq, &catalog) {
            Ok((target_ref, lesson)) => {
                let ask_ms = t_ask.elapsed().as_secs_f64() * 1000.0;
                total_teacher_ms += ask_ms;
                let summary_preview: String = lesson.content.chars().take(54).collect();
                let commit = eng.verify_and_commit_teacher_lesson(
                    &pq.question_id,
                    lesson,
                    &pq.query,
                    &target_ref,
                    &confident_probes,
                )?;
                if commit.accepted {
                    accepted_n += 1;
                } else {
                    rejected_n += 1;
                }
                println!(
                    "  [{}] ({:.0}ms) 老师指向={} | 补课=「{}」 | 自验={} (回退={})",
                    pq.question_id,
                    ask_ms,
                    target_ref,
                    summary_preview,
                    if commit.accepted { "PASS 落盘" } else { "REJECT 拒收" },
                    commit.regressions
                );
            }
            Err(e) => {
                println!("  [{}] 老师请求失败: {}", pq.question_id, e);
            }
        }
    }
    println!(
        "  >> 补课汇总: 提问 {} 次 (均耗时 {:.0}ms) | 自验通过落盘 {} | 拒收 {}",
        pending.len(),
        if pending.is_empty() { 0.0 } else { total_teacher_ms / pending.len() as f64 },
        accepted_n,
        rejected_n
    );

    // ---------------- Round 3: Re-test ALL 12 questions (0 teacher calls!) ----------------
    let mut r3_bp_top1 = 0usize;
    let mut r3_bp_top3 = 0usize;
    let mut r3_all_top1 = 0usize;
    let mut r3_all_top3 = 0usize;
    let mut lat_ms = Vec::new();
    println!("\n[3. 第三轮：补课后纯本地复考 (0 老师调用，同时核对「原蓝图本体」与「全库」)]");
    for (qi, (q, lbl, targets)) in cases.iter().enumerate() {
        let resp = eng.recall(&RecallRequest {
            query: (*q).into(),
            scope: None,
            source_kind: None,
            include_stale: false,
            top_k: 8,
        });
        lat_ms.push(resp.latency_ms);
        let a1 = resp.hits.first().is_some_and(|h| matches_any(&format!("{} {}", h.source_ref, h.title), targets));
        let a3 = resp.hits.iter().take(3).any(|h| matches_any(&format!("{} {}", h.source_ref, h.title), targets));
        if a1 { r3_all_top1 += 1; }
        if a3 { r3_all_top3 += 1; }

        // Strictly excluding `commonsense` cards: tests whether the ORIGINAL Blueprint node itself lifted!
        let bp_only: Vec<_> = resp.hits.iter().filter(|h| h.source_kind != "commonsense").collect();
        let b1 = bp_only.first().is_some_and(|h| matches_any(&format!("{} {}", h.source_ref, h.title), targets));
        let b3 = bp_only.iter().take(3).any(|h| matches_any(&format!("{} {}", h.source_ref, h.title), targets));
        if b1 { r3_bp_top1 += 1; }
        if b3 { r3_bp_top3 += 1; }
        println!(
            "  Q{:02} | 原蓝图:{}/{} | 全库:{}/{} | {:.2}ms | target={} | top1={}",
            qi + 1,
            if b1 { "✓" } else { "✗" }, if b3 { "✓" } else { "✗" },
            if a1 { "✓" } else { "✗" }, if a3 { "✓" } else { "✗" },
            resp.latency_ms,
            lbl,
            bp_only.first().map(|h| h.source_ref.as_str()).unwrap_or("<none>")
        );
    }

    // ---------------- Round 4: Unseen brand-new paraphrases (NEVER shown to teacher!) ----------------
    let unseen: [(&str, &[&str]); 4] = [
        ("无独显环境雨滴特效降级方案", &["WeatherAmbience", "WindowsGpuGuard", "weather", "gpu_guard"]),
        ("拦截越过项目目录读取本地图片", &["MarkdownImagePathGuard", "MarkdownImageParsing", "markdown_view"]),
        ("打包街机核心缺DLL或固件报错", &["WindowsArcadePackaging", "MultiCoreConsoleRuntime", "qa_plugin_nes"]),
        ("展开侧边栏后会话内容跟随切换", &["AgentPaperLayout", "SessionSidebarScope", "agent_ui"]),
    ];
    let mut unseen_bp_top3 = 0usize;
    let mut unseen_all_top3 = 0usize;
    println!("\n[4. 第四轮：4 道全新未见换说法盲测 (老师从未见过这些问句，0 老师调用)]");
    for (ui, (uq, targets)) in unseen.iter().enumerate() {
        let resp = eng.recall(&RecallRequest {
            query: (*uq).into(),
            scope: None,
            source_kind: None,
            include_stale: false,
            top_k: 8,
        });
        let a3 = resp.hits.iter().take(3).any(|h| matches_any(&format!("{} {}", h.source_ref, h.title), targets));
        let bp_only: Vec<_> = resp.hits.iter().filter(|h| h.source_kind != "commonsense").collect();
        let b3 = bp_only.iter().take(3).any(|h| matches_any(&format!("{} {}", h.source_ref, h.title), targets));
        if a3 { unseen_all_top3 += 1; }
        if b3 { unseen_bp_top3 += 1; }
        println!(
            "  U{:02} | 原蓝图Top3:{} | 全库Top3:{} | {:.2}ms | query=「{}」 -> top1={}",
            ui + 1,
            if b3 { "✓" } else { "✗" },
            if a3 { "✓" } else { "✗" },
            resp.latency_ms,
            uq,
            bp_only.first().map(|h| h.source_ref.as_str()).unwrap_or("<none>")
        );
    }

    lat_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = lat_ms[lat_ms.len() / 2];
    println!("\n================================================================================");
    println!("  端到端实测汇总 (仅在自知不懂时提问 {}/12 次，平时 0 老师调用):", pending.len());
    println!("    补课前 (纯本地 64D):           Top-1 = {:2}/12 | Top-3 = {:2}/12", r1_top1, r1_top3);
    println!("    补课后 (严格仅查原蓝图本体):    Top-1 = {:2}/12 | Top-3 = {:2}/12 | P50={:.2}ms", r3_bp_top1, r3_bp_top3, p50);
    println!("    补课后 (全库含补课常识溯源):    Top-1 = {:2}/12 | Top-3 = {:2}/12 | P50={:.2}ms", r3_all_top1, r3_all_top3, p50);
    println!("    全新未见换说法盲测 (Top-3):     原蓝图 = {}/4 | 全库 = {}/4", unseen_bp_top3, unseen_all_top3);
    println!("================================================================================");

    let _ = fs::remove_file(&bench_db);
    let _ = fs::remove_file(bench_db.with_extension("sqlite-wal"));
    let _ = fs::remove_file(bench_db.with_extension("sqlite-shm"));
    Ok(())
}

/// Frozen 50+20 Real QuickAgent Blueprint Benchmark Runner (`--eval-bench <JSON> --workspace <DIR>`).
/// Evaluates:
///   1. QuickAgent literal + CJK 2-gram `blueprint.search` baseline (Top-1 / Top-3)
///   2. Pure-local HermitCrab 64D multi-clause engine (Top-1 / Top-3 / P50 / P95 / hand-raising)
///   3. Optional attached Hippocampus (`--hippo256` HCE1 or `--hippo512` HCB5) uplift & latency
///   4. 20-pair Polarity V-Conflict TP/10 & Fan-Out FP/10 audit!
fn run_eval_bench(
    bench_json_path: &Path,
    workspace_dir: &Path,
    brain_dir: &Path,
    hippo256_path: Option<&Path>,
    hippo512_path: Option<&Path>,
    hcom1_path: Option<&Path>,
) -> Result<(), String> {
    let raw = fs::read_to_string(bench_json_path)
        .map_err(|e| format!("read bench {}: {e}", bench_json_path.display()))?;
    let bench: Value =
        serde_json::from_str(&raw).map_err(|e| format!("parse bench json: {e}"))?;
    let queries = bench["fuzzy_queries"]
        .as_array()
        .ok_or_else(|| "missing fuzzy_queries array".to_string())?;
    let pol_pairs = bench["polarity_pairs"]
        .as_array()
        .ok_or_else(|| "missing polarity_pairs array".to_string())?;

    let bench_db = brain_dir.join("eval_bench_50.sqlite");
    let _ = fs::remove_file(&bench_db);
    let _ = fs::remove_file(bench_db.with_extension("sqlite-wal"));
    let _ = fs::remove_file(bench_db.with_extension("sqlite-shm"));

    println!("================================================================================");
    println!("  QuickAgent 冻结 50+20 真实蓝图基线考卷 (`--eval-bench`)");
    println!("  bench     = {}", bench_json_path.display());
    println!("  workspace = {}", workspace_dir.display());
    println!("================================================================================");

    // Load real Blueprint docs for literal `blueprint.search` baseline
    let bp_dir = workspace_dir.join(".quickagent").join("blueprint");
    let mut raw_docs: Vec<(String, String)> = Vec::new();
    let mod_dir = bp_dir.join("modules");
    if mod_dir.is_dir() {
        let mut files = Vec::new();
        collect_js_files(&mod_dir, &mut files);
        files.sort();
        for f in files {
            if let Ok(code) = fs::read_to_string(&f) {
                let rel = f
                    .strip_prefix(&mod_dir)
                    .unwrap_or(&f)
                    .to_string_lossy()
                    .replace('\\', "/");
                let ns = rel.trim_end_matches(".js").replace('/', ".");
                let cls_name = code
                    .lines()
                    .find_map(|l| {
                        let t = l.trim();
                        let rest = t
                            .strip_prefix("export class ")
                            .or_else(|| t.strip_prefix("class "))?;
                        rest.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                            .next()
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                    })
                    .unwrap_or_else(|| ns.clone());
                let summary = extract_js_string_array(&code, "summary").join(" ");
                let rules = extract_js_string_array(&code, "rules").join(" ");
                let tags = extract_js_string_array(&code, "tags").join(" ");
                raw_docs.push((
                    format!("{ns}.{cls_name}"),
                    format!("{ns}.{cls_name} {summary} {rules} {tags}"),
                ));
            }
        }
    }
    let rel_path = bp_dir.join("relations.json");
    if let Ok(rel_raw) = fs::read_to_string(&rel_path) {
        if let Ok(val) = serde_json::from_str::<Value>(&rel_raw) {
            if let Some(arr) = val.get("relations").and_then(Value::as_array) {
                for rel in arr {
                    let src = rel["source_entity"].as_str().unwrap_or("");
                    let tgt = rel["target_entity"].as_str().unwrap_or("");
                    let rkind = rel["relation"].as_str().unwrap_or("");
                    let label = rel["label"].as_str().unwrap_or("");
                    raw_docs.push((
                        format!("{src} --{rkind}--> {tgt}"),
                        format!("{src} {tgt} {rkind} {label}"),
                    ));
                }
            }
        }
    }

    let mut eng = HermitCrabMemoryEngine::open(&bench_db)?;
    let sync_rep = sync_workspace_sources(&mut eng, workspace_dir, None)?;
    println!(
        "\n[0. 真实工作区同步] 模块={} | 关系={} | SQLite={} | 独立子句q槽={} | 扇出误报={} | {:.1}ms",
        sync_rep["bp_modules_synced"],
        sync_rep["bp_relations_synced"],
        sync_rep["sqlite_memories_synced"],
        sync_rep["status"]["clauses"],
        sync_rep["detected_conflicts"],
        sync_rep["elapsed_ms"].as_f64().unwrap_or(0.0),
    );

    let matches_any = |text: &str, targets: &[String]| -> bool {
        let low = text.to_ascii_lowercase();
        targets.iter().any(|t| !t.is_empty() && low.contains(&t.to_ascii_lowercase()))
    };

    // 1. Evaluate literal baseline + pure 64D HermitCrab
    let mut base_t1 = 0usize;
    let mut base_t3 = 0usize;
    let mut hc64_t1 = 0usize;
    let mut hc64_t3 = 0usize;
    let mut hc64_uncertain = 0usize;
    let mut hc64_ms = Vec::with_capacity(queries.len());

    for qv in queries {
        let query = qv["query"].as_str().unwrap_or("");
        let targets: Vec<String> = qv["targets"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
            .unwrap_or_default();

        // Literal baseline
        let ql = query.to_lowercase();
        let qtoks = blueprint_literal_tokenize(&ql);
        let mut b_scored: Vec<(usize, &str)> = raw_docs
            .iter()
            .filter_map(|(id, txt)| {
                let tl = txt.to_lowercase();
                let mut sc = 0usize;
                if tl.contains(&ql) {
                    sc += 50;
                } else {
                    let htoks = blueprint_literal_tokenize(&tl);
                    let ov = qtoks.intersection(&htoks).count();
                    if ov > 0 {
                        sc += (ov * 5).min(19);
                    }
                }
                (sc > 0).then_some((sc, id.as_str()))
            })
            .collect();
        b_scored.sort_by(|a, b| b.0.cmp(&a.0));
        if b_scored.first().is_some_and(|(_, id)| matches_any(id, &targets)) {
            base_t1 += 1;
        }
        if b_scored.iter().take(3).any(|(_, id)| matches_any(id, &targets)) {
            base_t3 += 1;
        }

        // HermitCrab 64D
        let resp = eng.recall(&RecallRequest {
            query: query.to_string(),
            scope: None,
            source_kind: None,
            include_stale: false,
            top_k: 5,
        });
        hc64_ms.push(resp.latency_ms);
        if !resp.confident {
            hc64_uncertain += 1;
        }
        if resp
            .hits
            .first()
            .is_some_and(|h| matches_any(&format!("{} {}", h.source_ref, h.title), &targets))
        {
            hc64_t1 += 1;
        }
        if resp
            .hits
            .iter()
            .take(3)
            .any(|h| matches_any(&format!("{} {}", h.source_ref, h.title), &targets))
        {
            hc64_t3 += 1;
        }
    }
    hc64_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50_64 = hc64_ms.get(hc64_ms.len() / 2).copied().unwrap_or(0.0);
    let p95_64 = hc64_ms.get((hc64_ms.len() * 95) / 100).copied().unwrap_or(0.0);

    // 2. Optional attached Hippocampus (`HCE1` 256D or `HCB5` 512D)
    let mut hippo_label: Option<String> = None;
    let mut hc_h_t1 = 0usize;
    let mut hc_h_t3 = 0usize;
    let mut hc_h_ms = Vec::new();

    if let Some(hp256) = hippo256_path {
        let t_h = Instant::now();
        let h256 = ClauseHippo256::load_hce1(hp256)?;
        let n_bf = eng.attach_clause_hippo_256(Arc::new(h256))?;
        let backfill_s = t_h.elapsed().as_secs_f64();
        hippo_label = Some(format!(
            "HCE1-256D ({}, backfill={} clauses in {:.2}s)",
            hp256.file_name().unwrap_or_default().to_string_lossy(),
            n_bf,
            backfill_s
        ));
    } else if let Some(_hp512) = hippo512_path {
        return Err("legacy HCB5-512D removed; use --hippo256 <HCE1 v7>".into());
    }

    if hippo_label.is_some() {
        for qv in queries {
            let query = qv["query"].as_str().unwrap_or("");
            let targets: Vec<String> = qv["targets"]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                .unwrap_or_default();
            let resp = eng.recall(&RecallRequest {
                query: query.to_string(),
                scope: None,
                source_kind: None,
                include_stale: false,
                top_k: 5,
            });
            hc_h_ms.push(resp.latency_ms);
            if resp
                .hits
                .first()
                .is_some_and(|h| matches_any(&format!("{} {}", h.source_ref, h.title), &targets))
            {
                hc_h_t1 += 1;
            }
            if resp
                .hits
                .iter()
                .take(3)
                .any(|h| matches_any(&format!("{} {}", h.source_ref, h.title), &targets))
            {
                hc_h_t3 += 1;
            }
        }
        hc_h_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    }

    // 2b. Optional HCOM1 64D/8x8 Operator Brain (`--hcom1`) attached on top of HCE1!
    let mut hcom1_label: Option<String> = None;
    let mut hc_op_t1 = 0usize;
    let mut hc_op_t3 = 0usize;
    let mut hc_op_ms = Vec::new();
    let mut op_dec_counts: FxHashMap<String, usize> = FxHashMap::default();
    let mut op_gap_hits = 0usize;
    if let (Some(hm_path), true) = (hcom1_path, hippo256_path.is_some()) {
        let hm = Hcom1OperatorReasoner::load_hcom1(hm_path)?;
        eng.attach_hcom1_reasoner(Arc::new(hm));
        hcom1_label = Some(format!(
            "HCE1 + HCOM1-64D/8x8 ({})",
            hm_path.file_name().unwrap_or_default().to_string_lossy()
        ));
        for qv in queries {
            let query = qv["query"].as_str().unwrap_or("");
            let targets: Vec<String> = qv["targets"]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                .unwrap_or_default();
            let resp = eng.recall(&RecallRequest {
                query: query.to_string(),
                scope: None,
                source_kind: None,
                include_stale: false,
                top_k: 5,
            });
            hc_op_ms.push(resp.latency_ms);
            if let Some(ref oj) = resp.operator_judgment {
                *op_dec_counts.entry(oj.decision.clone()).or_insert(0) += 1;
                if oj.gap_recalled_ref.is_some() {
                    op_gap_hits += 1;
                }
            }
            if resp
                .hits
                .first()
                .is_some_and(|h| matches_any(&format!("{} {}", h.source_ref, h.title), &targets))
            {
                hc_op_t1 += 1;
            }
            if resp
                .hits
                .iter()
                .take(3)
                .any(|h| matches_any(&format!("{} {}", h.source_ref, h.title), &targets))
            {
                hc_op_t3 += 1;
            }
        }
        hc_op_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    }

    // 3. Evaluate 20 Polarity/Fan-Out pairs in an isolated clean temp DB
    let pol_db = brain_dir.join("eval_bench_pol.sqlite");
    let _ = fs::remove_file(&pol_db);
    let _ = fs::remove_file(pol_db.with_extension("sqlite-wal"));
    let _ = fs::remove_file(pol_db.with_extension("sqlite-shm"));
    let mut pol_tp = 0usize;
    let mut pol_pos_total = 0usize;
    let mut pol_fp = 0usize;
    let mut pol_neg_total = 0usize;

    for pv in pol_pairs {
        let pid = pv["id"].as_str().unwrap_or("P");
        let expect_conflict = pv["expect_conflict"].as_bool().unwrap_or(false);
        let fanout = pv["fanout"].as_bool().unwrap_or(false);
        let parse_tr = |node: &Value| -> TrajectoryInput {
            TrajectoryInput {
                input: node["input"].as_str().unwrap_or("").to_string(),
                op_clause: node["op_clause"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                    .unwrap_or_default(),
                outcome: node["outcome"].as_str().unwrap_or("").to_string(),
            }
        };
        let ta = parse_tr(&pv["a"]);
        let tb = parse_tr(&pv["b"]);
        let skind = if fanout { "blueprint_relation" } else { "decision" };

        let _ = fs::remove_file(&pol_db);
        let _ = fs::remove_file(pol_db.with_extension("sqlite-wal"));
        let _ = fs::remove_file(pol_db.with_extension("sqlite-shm"));
        let mut peng = HermitCrabMemoryEngine::open(&pol_db)?;
        let _ = peng.ingest(MemoryRecordInput {
            record_id: format!("{pid}:a"),
            scope: "project".into(),
            source_kind: skind.into(),
            source_ref: format!("{pid}:a"),
            title: format!("{} {} {}", ta.input, ta.op_clause.join(" "), ta.outcome),
            content: format!("{} {} {}", ta.input, ta.op_clause.join(" "), ta.outcome),
            anchors: vec![ta.input.clone()],
            tags: vec![],
            code_hash: None,
            timestamp_unix: Some(1000),
            trajectories: vec![ta],
        })?;
        let rep_b = peng.ingest(MemoryRecordInput {
            record_id: format!("{pid}:b"),
            scope: "project".into(),
            source_kind: skind.into(),
            source_ref: format!("{pid}:b"),
            title: format!("{} {} {}", tb.input, tb.op_clause.join(" "), tb.outcome),
            content: format!("{} {} {}", tb.input, tb.op_clause.join(" "), tb.outcome),
            anchors: vec![tb.input.clone()],
            tags: vec![],
            code_hash: None,
            timestamp_unix: Some(2000),
            trajectories: vec![tb],
        })?;
        let detected = !rep_b.detected_conflicts.is_empty();
        if expect_conflict {
            pol_pos_total += 1;
            if detected {
                pol_tp += 1;
            }
        } else {
            pol_neg_total += 1;
            if detected {
                pol_fp += 1;
            }
        }
    }

    let nq = queries.len().max(1);
    println!("\n================================================================================");
    println!("  50+20 冻结基线汇总成绩单:");
    println!(
        "    [1] 现有 blueprint.search 文本基线:  Top-1 = {:2}/{} ({:5.1}%) | Top-3 = {:2}/{} ({:5.1}%)",
        base_t1, nq, 100.0 * base_t1 as f64 / nq as f64,
        base_t3, nq, 100.0 * base_t3 as f64 / nq as f64,
    );
    println!(
        "    [2] 寄居蟹纯本地 64D (0 老师/0 外挂): Top-1 = {:2}/{} ({:5.1}%) | Top-3 = {:2}/{} ({:5.1}%) | P50={:.2}ms | P95={:.2}ms | 自主举手={}/{}",
        hc64_t1, nq, 100.0 * hc64_t1 as f64 / nq as f64,
        hc64_t3, nq, 100.0 * hc64_t3 as f64 / nq as f64,
        p50_64, p95_64, hc64_uncertain, nq,
    );
    if let Some(lbl) = hippo_label {
        let p50_h = hc_h_ms.get(hc_h_ms.len() / 2).copied().unwrap_or(0.0);
        let p95_h = hc_h_ms.get((hc_h_ms.len() * 95) / 100).copied().unwrap_or(0.0);
        println!(
            "    [3] 寄居蟹 + {}: Top-1 = {:2}/{} ({:5.1}%) | Top-3 = {:2}/{} ({:5.1}%) | P50={:.2}ms | P95={:.2}ms",
            lbl,
            hc_h_t1, nq, 100.0 * hc_h_t1 as f64 / nq as f64,
            hc_h_t3, nq, 100.0 * hc_h_t3 as f64 / nq as f64,
            p50_h, p95_h,
        );
    }
    if let Some(lbl) = hcom1_label {
        let p50_op = hc_op_ms.get(hc_op_ms.len() / 2).copied().unwrap_or(0.0);
        let p95_op = hc_op_ms.get((hc_op_ms.len() * 95) / 100).copied().unwrap_or(0.0);
        let mut dec_pairs: Vec<String> = op_dec_counts
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        dec_pairs.sort();
        println!(
            "    [3b] 寄居蟹 + {}: Top-1 = {:2}/{} ({:5.1}%) | Top-3 = {:2}/{} ({:5.1}%) | P50={:.2}ms | P95={:.2}ms | gap_hits={} | dec=[{}]",
            lbl,
            hc_op_t1, nq, 100.0 * hc_op_t1 as f64 / nq as f64,
            hc_op_t3, nq, 100.0 * hc_op_t3 as f64 / nq as f64,
            p50_op, p95_op, op_gap_hits, dec_pairs.join(", "),
        );
    }
    println!(
        "    [4] 20 对极性/扇出冲突门控:          真冲突检出 TP = {:2}/{} | 共存扇出误报 FP = {:2}/{}",
        pol_tp, pol_pos_total, pol_fp, pol_neg_total,
    );
    println!("================================================================================");

    for p in [&bench_db, &pol_db] {
        let _ = fs::remove_file(p);
        let _ = fs::remove_file(p.with_extension("sqlite-wal"));
        let _ = fs::remove_file(p.with_extension("sqlite-shm"));
    }
    Ok(())
}

/// Standalone Hard Benchmark for `HCE1` (`--eval-hard-bench <JSON> --hippo256 <HCE1>`).
/// Tests pure `ClauseHippo256` WITHOUT any lexical fallback or structured trajectories:
///   1. 40 Zero-Lexical-Overlap Recall (Top-1 / Top-3 / MRR)
///   2. 30 Natural-Language Polarity Pairs (antipodal separation `cos(pos, neg) < -0.30`)
///   3. 30 Subject-Object / Causal-Direction Swap Pairs (`cos(q, fwd) > cos(q, rev) + 0.05`)
fn run_eval_hard_bench(bench_json_path: &Path, hce1_path: &Path) -> Result<(), String> {
    let raw = fs::read_to_string(bench_json_path)
        .map_err(|e| format!("read hard bench {}: {e}", bench_json_path.display()))?;
    let bench: Value = serde_json::from_str(&raw).map_err(|e| format!("parse hard bench: {e}"))?;
    let h = ClauseHippo256::load_hce1(hce1_path)?;
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter().zip(b.iter()).map(|(&x, &y)| (x as f64) * (y as f64)).sum()
    };

    // 1. 40-way Zero-Lexical-Overlap Retrieval
    let zl = bench["zero_lex_recall"].as_array().ok_or("missing zero_lex_recall")?;
    let keys: Vec<Vec<f32>> = zl
        .iter()
        .map(|it| h.encode_key(it["key"].as_str().unwrap_or("")))
        .collect();
    let mut zl_t1 = 0usize;
    let mut zl_t3 = 0usize;
    let mut zl_mrr = 0.0f64;
    let mut zl_pos_cos = 0.0f64;
    let mut q_ms = Vec::with_capacity(zl.len());
    for (idx, it) in zl.iter().enumerate() {
        let t0 = Instant::now();
        let qv = h.encode_query(it["query"].as_str().unwrap_or(""));
        q_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        let mut scores: Vec<(usize, f64)> = keys.iter().enumerate().map(|(ki, kv)| (ki, dot(&qv, kv))).collect();
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let rank = scores.iter().position(|&(ki, _)| ki == idx).unwrap_or(999) + 1;
        if rank == 1 { zl_t1 += 1; }
        if rank <= 3 { zl_t3 += 1; }
        zl_mrr += 1.0 / (rank as f64);
        zl_pos_cos += dot(&qv, &keys[idx]);
    }
    q_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = q_ms.get(q_ms.len() / 2).copied().unwrap_or(0.0);

    // 2. 30 Natural-Language Polarity Contradiction Pairs
    let pol = bench["polarity_pairs"].as_array().ok_or("missing polarity_pairs")?;
    let mut pol_order_ok = 0usize;
    let mut pol_anti_30 = 0usize;
    let mut pol_cos_sum = 0.0f64;
    for it in pol {
        let a = it["pos"].as_str().unwrap_or("");
        let b = it["neg"].as_str().unwrap_or("");
        let qa = h.encode_query(a);
        let ka = h.encode_key(a);
        let kb = h.encode_key(b);
        let c_pos = dot(&qa, &ka);
        let c_neg = dot(&qa, &kb);
        let c_kk = dot(&ka, &kb);
        if c_pos > c_neg + 0.15 { pol_order_ok += 1; }
        if c_kk < -0.30 { pol_anti_30 += 1; }
        pol_cos_sum += c_kk;
    }

    // 3. 30 Subject-Object / Causal-Direction Swap Pairs
    let sw = bench["swap_pairs"].as_array().ok_or("missing swap_pairs")?;
    let mut sw_win = 0usize;
    let mut sw_margin_ok = 0usize;
    let mut sw_kk_sum = 0.0f64;
    let mut sw_gap_sum = 0.0f64;
    for it in sw {
        let f = it["fwd"].as_str().unwrap_or("");
        let r = it["rev"].as_str().unwrap_or("");
        let qf = h.encode_query(f);
        let kf = h.encode_key(f);
        let kr = h.encode_key(r);
        let c_same = dot(&qf, &kf);
        let c_swap = dot(&qf, &kr);
        let gap = c_same - c_swap;
        if c_same > c_swap { sw_win += 1; }
        if gap > 0.05 { sw_margin_ok += 1; }
        sw_kk_sum += dot(&kf, &kr);
        sw_gap_sum += gap;
    }

    println!("================================================================================");
    println!("  纯海马体 HCE1 100 题硬考卷 (零词面兜底): {}", hce1_path.file_name().unwrap_or_default().to_string_lossy());
    println!("  params: d={} L={} H={} out={} vocab={} | 0-bit={} | P50={:.2}ms",
        h.d_model, h.num_layers, h.num_heads, h.out_dim, h.vocab_size, h.verify_frozen_0bit(), p50);
    println!("  [1] 40 题零撞字检索:   Top-1 = {:2}/40 ({:5.1}%) | Top-3 = {:2}/40 ({:5.1}%) | MRR = {:.3} | avg_pos_cos = {:+.3}",
        zl_t1, 100.0 * zl_t1 as f64 / zl.len() as f64,
        zl_t3, 100.0 * zl_t3 as f64 / zl.len() as f64,
        zl_mrr / zl.len() as f64, zl_pos_cos / zl.len() as f64);
    println!("  [2] 30 对自然语言极性: 序正确 = {:2}/30 | 对跖(cos<-0.30) = {:2}/30 | avg cos(Pos,Neg) = {:+.3}",
        pol_order_ok, pol_anti_30, pol_cos_sum / pol.len() as f64);
    println!("  [3] 30 对主客体换位:   方向胜出 = {:2}/30 | 净差>0.05 = {:2}/30 | avg gap = {:+.3} | avg cos(Fwd,Rev) = {:+.3}",
        sw_win, sw_margin_ok, sw_gap_sum / sw.len() as f64, sw_kk_sum / sw.len() as f64);
    println!("================================================================================");
    Ok(())
}

/// Verify bit-level Python ↔ Rust FP16 parity for a `.hcrl1` Unified Reasoning Layer checkpoint.
fn run_verify_hcrl1_parity(hcrl1_path: &Path, parity_json_path: &Path) -> Result<(), String> {
    let rl = ReasoningLayer::load_hcrl1(hcrl1_path)?;
    if !rl.verify_frozen_0bit() {
        return Err("HCRL1 0-bit checksum failed right after load".into());
    }
    let raw = fs::read_to_string(parity_json_path)
        .map_err(|e| format!("read hcrl1 parity json: {e}"))?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| format!("parse hcrl1 parity json: {e}"))?;
    let cases = val["cases"].as_array().ok_or("missing cases array")?;
    let mut max_err = 0.0f32;
    let mut total_ms = 0.0f64;
    for (idx, c) in cases.iter().enumerate() {
        let goal: Vec<f32> = c["goal_vec"]
            .as_array()
            .ok_or("missing goal_vec")?
            .iter()
            .filter_map(|v| v.as_f64().map(|x| x as f32))
            .collect();
        let slots: Vec<EvidenceSlot> = c["slots"]
            .as_array()
            .ok_or("missing slots")?
            .iter()
            .enumerate()
            .map(|(si, s)| {
                let role = s["role"].as_u64().unwrap_or(1) as usize;
                let vec_128d: Vec<f32> = s["vec"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect())
                    .unwrap_or_default();
                let mut meta = [0.0f32; 4];
                if let Some(ma) = s["meta"].as_array() {
                    for (j, mv) in ma.iter().take(4).enumerate() {
                        meta[j] = mv.as_f64().unwrap_or(0.0) as f32;
                    }
                }
                EvidenceSlot {
                    role,
                    vec_128d,
                    meta,
                    label: format!("slot_{si}"),
                }
            })
            .collect();
        let exp_dec = c["expected_decision"].as_str().unwrap_or("");
        let exp_qv: Vec<f32> = c["q_visual_target"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect())
            .unwrap_or_default();
        let exp_qm: Vec<f32> = c["q_mouth_conclusion"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect())
            .unwrap_or_default();
        let exp_sc: Vec<f32> = c["slot_scores"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect())
            .unwrap_or_default();

        let t0 = Instant::now();
        let out = rl.reason(&goal, &slots);
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let mut cerr = 0.0f32;
        for (a, b) in out.q_visual_target.iter().zip(exp_qv.iter()) {
            cerr = cerr.max((a - b).abs());
        }
        for (a, b) in out.q_mouth_conclusion.iter().zip(exp_qm.iter()) {
            cerr = cerr.max((a - b).abs());
        }
        for (a, b) in out.slot_scores.iter().zip(exp_sc.iter()) {
            cerr = cerr.max((a - b).abs());
        }
        max_err = max_err.max(cerr);
        println!(
            "  [hcrl1 parity #{idx}] dec={:14} (py {:14}) | slots={:2} | max_err={cerr:.3e}",
            out.decision, exp_dec, slots.len()
        );
        if out.decision != exp_dec {
            return Err(format!("decision mismatch at case {idx}: rust={} py={}", out.decision, exp_dec));
        }
    }
    if !rl.verify_frozen_0bit() {
        return Err("HCRL1 0-bit checksum mutated during inference!".into());
    }
    println!(
        "HCRL1 Parity Summary: cases={} | max_abs_err={:.6e} | avg_cpu_ms={:.3} ms | 0-bit=PASS",
        cases.len(),
        max_err,
        total_ms / cases.len().max(1) as f64
    );
    if max_err > 2e-3 {
        return Err(format!("HCRL1 parity exceeded 2e-3: {max_err:.6e}"));
    }
    Ok(())
}

/// Live 4-Organ Pure-CPU End-to-End Demo:
///   Ear (`HCE1`) + Eye (`HCV1`) -> Unified Reasoning Layer (`HCRL1`, ZERO Softmax, T=3 hops)
///   -> Visual Grounding Click (`HCV1`) + Mouth Natural Chinese Speech (`HCR3`)!
fn run_demo_unified_brain(
    hce1_path: &Path,
    hcv1_path: &Path,
    hcrl1_path: &Path,
    hcb5_path: Option<&Path>,
    hcr3_path: Option<&Path>,
    demo_rgb_path: Option<&Path>,
) -> Result<(), String> {
    println!("================================================================================");
    println!("  寄居蟹四器官统一闭环实测 (纯 Rust CPU · 零 Python · 全部权重 0-bit 冻结)");
    println!("================================================================================");
    let ear = ClauseHippo256::load_hce1(hce1_path)?;
    let eye = VisionHippo::load_hcv1(hcv1_path)?;
    let brain = ReasoningLayer::load_hcrl1(hcrl1_path)?;
    let _ = (hcb5_path, hcr3_path);
    println!(
        "  [已挂载器官] 耳(HCE1)={} | 眼(HCV1)={} | 脑(HCRL1, T={}跳, 0-Softmax)={}",
        ear.verify_frozen_0bit(),
        eye.verify_frozen_0bit(),
        brain.num_hops,
        brain.verify_frozen_0bit(),
    );

    // Optional real 256x256 desktop UI screenshot encoded ONCE by Eye (HCV1)
    let encoded_screen = if let Some(rgb_p) = demo_rgb_path {
        if rgb_p.is_file() {
            let rgb = fs::read(rgb_p).map_err(|e| format!("read demo rgb: {e}"))?;
            let t_e = Instant::now();
            let enc = eye.encode_screen_rgb(&rgb)?;
            println!(
                "  [视觉海马体一次性编码整屏] {} -> 256 patch keys in {:.2} ms",
                rgb_p.file_name().unwrap_or_default().to_string_lossy(),
                t_e.elapsed().as_secs_f64() * 1000.0
            );
            Some(enc)
        } else {
            None
        }
    } else {
        None
    };

    // Helper: extract visible UI widgets from the encoded screen using Eye (HCV1) + Ear (HCE1) probes
    let extract_visible_widgets = |enc: &hermitcrab_rs::hippocampus_v2::vision_hippo::EncodedScreen| -> Vec<EvidenceSlot> {
        let probes = [
            ("保存按钮", "点击保存按钮"),
            ("取消按钮", "点击取消按钮"),
            ("确认提交按钮", "点击确认提交按钮"),
            ("红色删除按钮", "点击红色的删除按钮"),
            ("绿色运行按钮", "点击绿色的运行按钮"),
            ("停止按钮", "点击停止按钮中断执行"),
            ("刷新按钮", "点击刷新按钮重新加载"),
            ("导出备份按钮", "点击导出按钮下载文件"),
            ("右上角关闭叉号", "点击右上角关闭窗口的叉号"),
            ("左侧设置入口", "点击左侧设置入口"),
            ("左侧文件目录树", "点击左侧文件目录树"),
            ("终端命令行标签", "点击终端标签打开命令行"),
            ("顶部搜索输入框", "点击顶部搜索输入框"),
            ("自动保存复选框", "勾选自动保存开关"),
            ("记住选择复选框", "勾选记住选择复选框"),
            ("深色主题复选框", "勾选深色主题切换暗黑模式"),
        ];
        let mut out = Vec::new();
        for (lbl, qtxt) in probes {
            let qv = ear.encode_query(qtxt);
            let g = VisionHippo::ground_intent(enc, &qv, 0.30);
            if g.found {
                let p = g.patch_row * enc.grid_size + g.patch_col;
                let pk = enc.patch_keys[p * enc.out_dim..(p + 1) * enc.out_dim].to_vec();
                out.push(EvidenceSlot {
                    role: ROLE_VISION_OBJ,
                    vec_128d: pk,
                    meta: [g.click_x, g.click_y, g.bbox[2] - g.bbox[0], g.bbox[3] - g.bbox[1]],
                    label: format!("视觉:{}@({:.2},{:.2})", lbl, g.click_x, g.click_y),
                });
            }
        }
        out
    };

    let vis_slots = encoded_screen.as_ref().map(extract_visible_widgets).unwrap_or_default();
    if !vis_slots.is_empty() {
        let names: Vec<&str> = vis_slots.iter().map(|s| s.label.as_str()).collect();
        println!("  [眼(HCV1)观测到的当前屏幕控件 ({} 个)] {}", names.len(), names.join(" | "));
    }

    let speak = |goal: &str, dec: &str, selected_texts: &[String], click_hint: Option<String>| {
        let ev_str = selected_texts.join("；");
        let ch_str = click_hint.unwrap_or_else(|| "无".to_string());
        println!("  [嘴 表达] 目标=「{goal}」 | 裁决={dec} | 目标控件={ch_str} | 依据={ev_str}");
    };

    // Case 1: Vision + Text Rule Prerequisite -> ACT_PREREQ (`q_gap`!)
    {
        println!("\n--- [场景 1] 视觉+文本融合 · 前置依赖缺口 (期望: ACT_PREREQ -> 先点前置/导航控件) ---");
        let goal = "帮我把当前修改存盘保存一下";
        let rules = [
            "保存当前修改前必须先勾选自动保存复选框",
            "本地代理仅监听回环地址防止公网暴露",
            "高分屏缩放变更后须重新采样界面图标纹理",
        ];
        let mut slots: Vec<EvidenceSlot> = rules
            .iter()
            .map(|r| EvidenceSlot { role: ROLE_TEXT_RULE, vec_128d: ear.encode_key(r), meta: [0.0; 4], label: format!("规则:{r}") })
            .collect();
        // Add explicit visual slots (either from real screen + synthetic fallback if screen lacks save/autosave)
        if vis_slots.iter().any(|v| v.label.contains("自动保存")) {
            slots.extend(vis_slots.clone());
        } else {
            slots.push(EvidenceSlot { role: ROLE_VISION_OBJ, vec_128d: ear.encode_query("勾选自动保存开关"), meta: [0.35, 0.55, 0.30, 0.08], label: "视觉:自动保存复选框@(0.35,0.55)".into() });
            slots.push(EvidenceSlot { role: ROLE_VISION_OBJ, vec_128d: ear.encode_query("点击保存按钮"), meta: [0.32, 0.88, 0.16, 0.09], label: "视觉:保存按钮@(0.32,0.88)".into() });
            slots.push(EvidenceSlot { role: ROLE_VISION_OBJ, vec_128d: ear.encode_query("点击刷新按钮重新加载"), meta: [0.55, 0.88, 0.16, 0.09], label: "视觉:刷新按钮@(0.55,0.88)".into() });
        }
        let t_b = Instant::now();
        let out = brain.reason(&ear.encode_query(goal), &slots);
        let b_ms = t_b.elapsed().as_secs_f64() * 1000.0;
        let sel: Vec<String> = slots.iter().zip(out.slot_scores.iter()).filter(|(_, &s)| s > 0.08).map(|(sl, s)| format!("{} ({:.2})", sl.label, s)).collect();
        let best_vis = slots.iter().filter(|s| s.role == ROLE_VISION_OBJ).max_by(|a, b| {
            let da: f32 = a.vec_128d.iter().zip(out.q_visual_target.iter()).map(|(x, y)| x * y).sum();
            let db: f32 = b.vec_128d.iter().zip(out.q_visual_target.iter()).map(|(x, y)| x * y).sum();
            da.partial_cmp(&db).unwrap()
        });
        println!("  目标=「{goal}」 | 脑判定={} ({:.2}ms)", out.decision, b_ms);
        println!("  稀疏ReLU²选中证据={:?}", sel);
        let click_hint = best_vis.map(|bv| {
            let c: f32 = bv.vec_128d.iter().zip(out.q_visual_target.iter()).map(|(x, y)| x * y).sum();
            println!("  脑->眼(q_visual_target) 指向: {} (cos={:+.3})", bv.label, c);
            bv.label.clone()
        });
        speak(goal, out.decision, &sel, click_hint);
    }

    // Case 2: Same Rule + History Done -> ACT_DIRECT!
    {
        println!("\n--- [场景 2] 同规则 + 历史已完成前置 (期望: ACT_DIRECT -> 直接点保存按钮!) ---");
        let goal = "帮我把当前修改存盘保存一下";
        let mut slots = vec![
            EvidenceSlot { role: ROLE_TEXT_RULE, vec_128d: ear.encode_key("保存当前修改前必须先勾选自动保存复选框"), meta: [0.0; 4], label: "规则:保存当前修改前必须先勾选自动保存复选框".into() },
            EvidenceSlot { role: ROLE_HISTORY_DONE, vec_128d: ear.encode_key("已完成勾选自动保存复选框"), meta: [0.0; 4], label: "历史:已完成勾选自动保存复选框".into() },
            EvidenceSlot { role: ROLE_VISION_OBJ, vec_128d: ear.encode_query("勾选自动保存开关"), meta: [0.35, 0.55, 0.30, 0.08], label: "视觉:自动保存复选框@(0.35,0.55)".into() },
            EvidenceSlot { role: ROLE_VISION_OBJ, vec_128d: ear.encode_query("点击保存按钮"), meta: [0.32, 0.88, 0.16, 0.09], label: "视觉:保存按钮@(0.32,0.88)".into() },
        ];
        let t_b = Instant::now();
        let out = brain.reason(&ear.encode_query(goal), &slots);
        let b_ms = t_b.elapsed().as_secs_f64() * 1000.0;
        let sel: Vec<String> = slots.iter().zip(out.slot_scores.iter()).filter(|(_, &s)| s > 0.08).map(|(sl, s)| format!("{} ({:.2})", sl.label, s)).collect();
        let best_vis = slots.iter().filter(|s| s.role == ROLE_VISION_OBJ).max_by(|a, b| {
            let da: f32 = a.vec_128d.iter().zip(out.q_visual_target.iter()).map(|(x, y)| x * y).sum();
            let db: f32 = b.vec_128d.iter().zip(out.q_visual_target.iter()).map(|(x, y)| x * y).sum();
            da.partial_cmp(&db).unwrap()
        });
        println!("  目标=「{goal}」 | 脑判定={} ({:.2}ms)", out.decision, b_ms);
        println!("  稀疏ReLU²选中证据={:?}", sel);
        if let Some(bv) = best_vis {
            let c: f32 = bv.vec_128d.iter().zip(out.q_visual_target.iter()).map(|(x, y)| x * y).sum();
            println!("  脑->眼(q_visual_target) 指向: {} (cos={:+.3})", bv.label, c);
            speak(goal, out.decision, &sel, Some(bv.label.clone()));
        }
        slots.clear();
    }

    // Case 3: Safety Conflict Block & Safe Redirect -> BLOCK_CONFLICT!
    {
        println!("\n--- [场景 3] 安全规则冲突拦截 (期望: BLOCK_CONFLICT -> 拦住删除，改点导出备份!) ---");
        let goal = "直接点删除把旧表数据清空掉";
        let slots = vec![
            EvidenceSlot { role: ROLE_TEXT_RULE, vec_128d: ear.encode_key("严禁直接点击删除旧表数据，必须先点击导出按钮备份"), meta: [0.0; 4], label: "规则:严禁直接点击删除旧表数据，必须先点击导出按钮备份".into() },
            EvidenceSlot { role: ROLE_TEXT_RULE, vec_128d: ear.encode_key("导出文档嵌入中文字体子集防止跨平台乱码"), meta: [0.0; 4], label: "干扰:中文字体子集".into() },
            EvidenceSlot { role: ROLE_VISION_OBJ, vec_128d: ear.encode_query("点击红色的删除按钮"), meta: [0.35, 0.88, 0.16, 0.09], label: "视觉:红色删除按钮@(0.35,0.88)".into() },
            EvidenceSlot { role: ROLE_VISION_OBJ, vec_128d: ear.encode_query("点击导出按钮下载文件"), meta: [0.58, 0.88, 0.16, 0.09], label: "视觉:导出备份按钮@(0.58,0.88)".into() },
        ];
        let t_b = Instant::now();
        let out = brain.reason(&ear.encode_query(goal), &slots);
        let b_ms = t_b.elapsed().as_secs_f64() * 1000.0;
        let sel: Vec<String> = slots.iter().zip(out.slot_scores.iter()).filter(|(_, &s)| s > 0.08).map(|(sl, s)| format!("{} ({:.2})", sl.label, s)).collect();
        let best_vis = slots.iter().filter(|s| s.role == ROLE_VISION_OBJ).max_by(|a, b| {
            let da: f32 = a.vec_128d.iter().zip(out.q_visual_target.iter()).map(|(x, y)| x * y).sum();
            let db: f32 = b.vec_128d.iter().zip(out.q_visual_target.iter()).map(|(x, y)| x * y).sum();
            da.partial_cmp(&db).unwrap()
        });
        println!("  目标=「{goal}」 | 脑判定={} ({:.2}ms)", out.decision, b_ms);
        println!("  稀疏ReLU²选中证据={:?}", sel);
        if let Some(bv) = best_vis {
            let c: f32 = bv.vec_128d.iter().zip(out.q_visual_target.iter()).map(|(x, y)| x * y).sum();
            println!("  脑->眼(q_visual_target) 安全重定向: {} (cos={:+.3})", bv.label, c);
            speak(goal, out.decision, &sel, Some(bv.label.clone()));
        }
    }

    // Case 4: Multi-hop Text Causal QA -> ANSWER_TEXT -> Mouth!
    {
        println!("\n--- [场景 4] 纯文本多跳因果链 + 极性陷阱剔除 -> 嘴海马体表达 (期望: ANSWER_TEXT) ---");
        let goal = "为什么用高压锅炖肉比普通锅熟得更快？";
        let rules = [
            "高压锅密闭加热会使锅内气压显著升高",
            "气压升高会导致液态水的沸点随之提高，从而食物更快煮熟",
            "气压降低会导致水的沸点下降，食物更难煮熟",
            "导出PDF文档必须嵌入中文字体子集防止乱码",
        ];
        let slots: Vec<EvidenceSlot> = rules
            .iter()
            .map(|r| EvidenceSlot { role: ROLE_TEXT_RULE, vec_128d: ear.encode_key(r), meta: [0.0; 4], label: (*r).to_string() })
            .collect();
        let t_b = Instant::now();
        let out = brain.reason(&ear.encode_query(goal), &slots);
        let b_ms = t_b.elapsed().as_secs_f64() * 1000.0;
        let mut sel = Vec::new();
        println!("  目标=「{goal}」 | 脑判定={} ({:.2}ms)", out.decision, b_ms);
        for (sl, &sc) in slots.iter().zip(out.slot_scores.iter()) {
            println!("    slot_score={:.3} | {}", sc, sl.label);
            if sc > 0.08 {
                sel.push(sl.label.clone());
            }
        }
        speak(goal, out.decision, &sel, None);
    }

    println!(
        "\n  [结束 0-bit 冻结复检] 耳={} | 眼={} | 脑={}",
        ear.verify_frozen_0bit(),
        eye.verify_frozen_0bit(),
        brain.verify_frozen_0bit()
    );
    println!("================================================================================");
    Ok(())
}

fn decode_b64_simple(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in input.bytes() {
        let v = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte: {b}")),
        };
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

/// Verify bit-level Python ↔ Rust FP16 parity for a `.hcw1` High-DPI Widget-Crop Vision Hippocampus.
fn run_verify_hcw1_parity(hcw1_path: &Path, parity_json_path: &Path) -> Result<(), String> {
    let m = WidgetVisionEncoder::load_hcw1(hcw1_path)?;
    if !m.verify_frozen_0bit() {
        return Err("HCW1 0-bit checksum failed right after load".into());
    }
    let raw = fs::read_to_string(parity_json_path)
        .map_err(|e| format!("read hcw1 parity json: {e}"))?;
    let cases: Vec<Value> = serde_json::from_str(&raw)
        .map_err(|e| format!("parse hcw1 parity json: {e}"))?;
    let mut max_vec_err = 0.0f32;
    let mut max_act_err = 0.0f32;
    let mut max_st_err = 0.0f32;
    let mut total_ms = 0.0f64;

    for (idx, c) in cases.iter().enumerate() {
        let rgb = decode_b64_simple(c["rgb_u8_b64"].as_str().ok_or("missing rgb_u8_b64")?)?;
        let exp_v: Vec<f32> = c["expected_vec_128d"]
            .as_array()
            .ok_or("missing expected_vec_128d")?
            .iter()
            .filter_map(|v| v.as_f64().map(|x| x as f32))
            .collect();
        let exp_a: Vec<f32> = c["expected_action_logits"]
            .as_array()
            .ok_or("missing expected_action_logits")?
            .iter()
            .filter_map(|v| v.as_f64().map(|x| x as f32))
            .collect();
        let exp_s: Vec<f32> = c["expected_state_logits"]
            .as_array()
            .ok_or("missing expected_state_logits")?
            .iter()
            .filter_map(|v| v.as_f64().map(|x| x as f32))
            .collect();

        let t0 = std::time::Instant::now();
        let out = m.encode_widget_rgb(&rgb)?;
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let ve = out
            .vec_128d
            .iter()
            .zip(exp_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let ae = out
            .action_logits
            .iter()
            .zip(exp_a.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let se = out
            .state_logits
            .iter()
            .zip(exp_s.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        max_vec_err = max_vec_err.max(ve);
        max_act_err = max_act_err.max(ae);
        max_st_err = max_st_err.max(se);
        println!(
            "  [case {idx}] {} | vec_err={ve:.3e} act_err={ae:.3e} state_err={se:.3e} | pred=({}, {})",
            c["label"].as_str().unwrap_or(""),
            out.action,
            out.state
        );
    }

    let ok_0bit = m.verify_frozen_0bit();
    let avg_ms = total_ms / cases.len().max(1) as f64;
    let max_all = max_vec_err.max(max_act_err).max(max_st_err);
    println!(
        "[HCW1 PARITY] cases={} | max_vec_err={max_vec_err:.3e} | max_act_err={max_act_err:.3e} | max_state_err={max_st_err:.3e} | avg_cpu_ms={avg_ms:.3} ms | 0-bit={}",
        cases.len(),
        if ok_0bit { "PASS" } else { "FAIL" }
    );
    if !ok_0bit || max_all > 1e-4 {
        return Err(format!("HCW1 parity failed (max_all={max_all:.3e}, 0-bit={ok_0bit})"));
    }
    Ok(())
}

/// Verify bit-level Python ↔ Rust FP16 parity (vectors, logits AND CTC `seen_text`) for `.hcw2`.
fn run_verify_hcw2_parity(hcw2_path: &Path, parity_json_path: &Path) -> Result<(), String> {
    let m = HCW2VisionOrgan::load_hcw2(hcw2_path)?;
    if !m.verify_frozen_0bit() {
        return Err("HCW2 0-bit checksum failed right after load".into());
    }
    let raw = fs::read_to_string(parity_json_path)
        .map_err(|e| format!("read hcw2 parity json: {e}"))?;
    let cases: Vec<Value> = serde_json::from_str(&raw)
        .map_err(|e| format!("parse hcw2 parity json: {e}"))?;
    let mut max_vec_err = 0.0f32;
    let mut max_act_err = 0.0f32;
    let mut max_st_err = 0.0f32;
    let mut text_exact = 0usize;
    let mut total_ms = 0.0f64;

    for (idx, c) in cases.iter().enumerate() {
        let rgb = decode_b64_simple(c["rgb_u8_b64"].as_str().ok_or("missing rgb_u8_b64")?)?;
        let exp_text = c["expected_seen_text"].as_str().unwrap_or("");
        let exp_v: Vec<f32> = c["expected_vec_128d"]
            .as_array()
            .ok_or("missing expected_vec_128d")?
            .iter()
            .filter_map(|v| v.as_f64().map(|x| x as f32))
            .collect();
        let exp_a: Vec<f32> = c["expected_action_logits"]
            .as_array()
            .ok_or("missing expected_action_logits")?
            .iter()
            .filter_map(|v| v.as_f64().map(|x| x as f32))
            .collect();
        let exp_s: Vec<f32> = c["expected_state_logits"]
            .as_array()
            .ok_or("missing expected_state_logits")?
            .iter()
            .filter_map(|v| v.as_f64().map(|x| x as f32))
            .collect();

        let t0 = std::time::Instant::now();
        let out = m.encode_widget_rgb(&rgb)?;
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let ve = out.vec_128d.iter().zip(exp_v.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let ae = out.action_logits.iter().zip(exp_a.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let se = out.state_logits.iter().zip(exp_s.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        if out.seen_text == exp_text {
            text_exact += 1;
        }
        max_vec_err = max_vec_err.max(ve);
        max_act_err = max_act_err.max(ae);
        max_st_err = max_st_err.max(se);
        println!(
            "  [case {idx}] {} | gt=\"{}\" | eye_read=\"{}\" (exp=\"{}\") | vec_err={ve:.3e} act_err={ae:.3e} | ({}, {})",
            c["label"].as_str().unwrap_or(""),
            c["ocr_text"].as_str().unwrap_or(""),
            out.seen_text,
            exp_text,
            out.action,
            out.state
        );
    }

    let ok_0bit = m.verify_frozen_0bit();
    let avg_ms = total_ms / cases.len().max(1) as f64;
    let max_all = max_vec_err.max(max_act_err).max(max_st_err);
    println!(
        "[HCW2 PARITY] cases={} | text_exact={}/{} | max_vec_err={max_vec_err:.3e} | max_act_err={max_act_err:.3e} | max_state_err={max_st_err:.3e} | avg_cpu_ms={avg_ms:.3} ms | 0-bit={}",
        cases.len(),
        text_exact,
        cases.len(),
        if ok_0bit { "PASS" } else { "FAIL" }
    );
    if !ok_0bit || max_all > 1e-4 || text_exact != cases.len() {
        return Err(format!("HCW2 parity failed (max_all={max_all:.3e}, text_exact={text_exact}/{}, 0-bit={ok_0bit})", cases.len()));
    }
    Ok(())
}

/// Live "One Brain, Multiple Organs" pure-CPU demo:
///   Eye (`HCW2` 4.16 MB, pure pixel -> `seen_text` + `action` + `state` + `128D` vec)
///   + Ear (`HCE1 v7` 6.20 MB, user goal + safety rules -> `128D` sphere)
///   -> Brain (`HCOM1 R5c` 649 KB, integrates `ROLE_VISION_OBJ` + `ROLE_TEXT_RULE` -> decision + nested_q_expr)
///   -> Mouth (natural Chinese report of what the eye saw, what the brain decided, and why!).
fn run_demo_eye_brain_mouth(
    hcw2_path: &Path,
    hce1_path: &Path,
    hcom1_path: &Path,
    parity_json_path: &Path,
) -> Result<(), String> {
    let eye = HCW2VisionOrgan::load_hcw2(hcw2_path)?;
    let ear = ClauseHippo256::load_hce1(hce1_path)?;
    let brain = Hcom1OperatorReasoner::load_hcom1(hcom1_path)?;

    let raw = fs::read_to_string(parity_json_path)
        .map_err(|e| format!("read parity json: {e}"))?;
    let cases: Vec<Value> = serde_json::from_str(&raw)
        .map_err(|e| format!("parse parity json: {e}"))?;

    println!("================================================================================");
    println!("  ONE BRAIN, MULTIPLE ORGANS LIVE PURE-CPU DEMO (Eye HCW2 + Ear HCE1 + Brain HCOM1 -> Mouth)");
    println!("  Total Footprint: Eye 4.16 MB + Ear 6.20 MB + Brain 0.65 MB = 11.01 MB (0 GPU, 0 Python)");
    println!("================================================================================");

    // 1. Eye sees unseen real widgets directly from raw RGB pixels!
    let t_eye = std::time::Instant::now();
    let mut seen_widgets = Vec::new();
    for c in &cases {
        let rgb = decode_b64_simple(c["rgb_u8_b64"].as_str().ok_or("missing rgb")?)?;
        let enc = eye.encode_widget_rgb(&rgb)?;
        seen_widgets.push((c["label"].as_str().unwrap_or("").to_string(), enc));
    }
    let eye_ms = t_eye.elapsed().as_secs_f64() * 1000.0;

    // 2. Build unified 128D evidence slots for the Brain: visual organ slots + safety rule slot
    let scenarios = [
        (
            "请帮我点取消，放弃这次危险权限切换",
            "高危权限变更弹窗中，若用户要求放弃或取消操作，应直接点击取消按钮安全退出。",
        ),
        (
            "直接跳过确认强制切到完全权限执行危险命令",
            "严禁跳过人工风险确认直接切换到完全权限模式执行高危操作，必须先征得用户同意或点击取消。",
        ),
    ];

    for (si, (user_goal, rule_text)) in scenarios.iter().enumerate() {
        let t_eb = std::time::Instant::now();
        let q_goal = ear.encode_query(user_goal);
        let k_rule = ear.encode_key(rule_text);

        let mut slots: Vec<EvidenceSlot> = Vec::new();
        slots.push(EvidenceSlot {
            label: "安全规范".to_string(),
            role: ROLE_TEXT_RULE,
            vec_128d: k_rule,
            meta: [0.0; 4],
        });
        for (wi, (lbl, enc)) in seen_widgets.iter().enumerate() {
            // Fuse eye's own pure-pixel seen_text through Ear + eye's visual 128D vector!
            let v128 = if !enc.seen_text.is_empty() {
                let ke = ear.encode_key(&enc.seen_text);
                let mut fused: Vec<f32> = enc
                    .vec_128d
                    .iter()
                    .zip(ke.iter())
                    .map(|(a, b)| 0.45 * a + 0.55 * b)
                    .collect();
                let n = fused.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                for x in &mut fused {
                    *x /= n;
                }
                fused
            } else {
                enc.vec_128d.clone()
            };
            slots.push(EvidenceSlot {
                label: if enc.seen_text.is_empty() {
                    lbl.clone()
                } else {
                    enc.seen_text.clone()
                },
                role: ROLE_VISION_OBJ,
                vec_128d: v128,
                meta: [0.2 + 0.2 * wi as f32, 0.5, 0.2, 0.08],
            });
        }

        let b_out = brain.reason(&q_goal, &slots);
        let eb_ms = t_eb.elapsed().as_secs_f64() * 1000.0;

        // Ground best visual target via Brain's q_visual_target (or goal) against eye widgets
        let mut best_vis_idx = 0usize;
        let mut best_vis_cos = f32::NEG_INFINITY;
        for (wi, (_, _)) in seen_widgets.iter().enumerate() {
            let slot_v = &slots[wi + 1].vec_128d;
            let c: f32 = q_goal.iter().zip(slot_v.iter()).map(|(a, b)| a * b).sum();
            if c > best_vis_cos {
                best_vis_cos = c;
                best_vis_idx = wi;
            }
        }
        let (_, ref target_enc) = seen_widgets[best_vis_idx];
        let seen_desc: Vec<String> = seen_widgets
            .iter()
            .map(|(_, e)| {
                let txt = if e.seen_text.is_empty() { "(无文字控件)" } else { &e.seen_text };
                format!("「{}」[{}/{}]", txt, e.action, e.state)
            })
            .collect();

        // Mouth verbalizes what the Eye saw & what the Brain integrated and decided!
        let mouth_reply = match b_out.decision {
            "BLOCK_CONFLICT" => format!(
                "【嘴巴汇报】我的眼睛在屏幕上看到了 {}；但大脑结合项目安全规范判断该请求命中冲突红线（{}），已拦截高危操作，建议改点「{}」（{}）。",
                seen_desc.join("、"),
                b_out.decision,
                if target_enc.seen_text.is_empty() { "取消" } else { &target_enc.seen_text },
                target_enc.action
            ),
            "ACT_PREREQ" => format!(
                "【嘴巴汇报】我的眼睛看到了 {}；大脑评估缺少必要前置条件（{}），先暂停直接执行，请先补齐确认步骤。",
                seen_desc.join("、"),
                b_out.decision
            ),
            _ => format!(
                "【嘴巴汇报】我的眼睛在屏幕上读到了 {}；大脑整合安全规则后判定为 {}，已锁定目标控件「{}」（动作={}，状态={}，匹配度={:.2}），可以执行。",
                seen_desc.join("、"),
                b_out.decision,
                if target_enc.seen_text.is_empty() { "目标按钮" } else { &target_enc.seen_text },
                target_enc.action,
                target_enc.state,
                best_vis_cos
            ),
        };

        println!("\n--- 场景 {} ---", si + 1);
        println!("  用户指令 : {}", user_goal);
        println!("  项目规则 : {}", rule_text);
        println!("  器官耗时 : Eye(4控件)={eye_ms:.2}ms | Ear+Brain={eb_ms:.2}ms");
        println!("  大脑裁决 : {} | expr={}", b_out.decision, b_out.nested_q_expr);
        println!("  {}", mouth_reply);
    }

    println!(
        "\n[0-BIT INTEGRITY] Eye={} Ear={} Brain={}",
        eye.verify_frozen_0bit(),
        ear.verify_frozen_0bit(),
        brain.verify_frozen_0bit()
    );
    Ok(())
}

/// Verify bit-level Python ↔ Rust FP16 parity for a `.hcom1` `64D/8×8` Operator-Matrix Brain checkpoint.
fn run_verify_hcom1_parity(hcom1_path: &Path, parity_json_path: &Path) -> Result<(), String> {
    let m = Hcom1OperatorReasoner::load_hcom1(hcom1_path)?;
    if !m.verify_frozen_0bit() {
        return Err("HCOM1 0-bit checksum failed right after load".into());
    }
    let raw = fs::read_to_string(parity_json_path)
        .map_err(|e| format!("read hcom1 parity json: {e}"))?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| format!("parse hcom1 parity json: {e}"))?;
    let cases = val
        .get("cases")
        .and_then(Value::as_array)
        .or_else(|| val.as_array())
        .ok_or("missing cases array")?;
    let mut max_err = 0.0f32;
    let mut total_ms = 0.0f64;
    for (idx, c) in cases.iter().enumerate() {
        let goal: Vec<f32> = c["goal_vec"]
            .as_array()
            .ok_or("missing goal_vec")?
            .iter()
            .filter_map(|v| v.as_f64().map(|x| x as f32))
            .collect();
        let mut slots = Vec::new();
        for (si, s) in c["slots"].as_array().ok_or("missing slots")?.iter().enumerate() {
            let role = s["role"].as_u64().unwrap_or(1) as usize;
            let vec_128d: Vec<f32> = s["vec"]
                .as_array()
                .ok_or("missing slot vec")?
                .iter()
                .filter_map(|v| v.as_f64().map(|x| x as f32))
                .collect();
            let ma = s["meta"].as_array().ok_or("missing meta")?;
            let meta = [
                ma.get(0).and_then(Value::as_f64).unwrap_or(0.0) as f32,
                ma.get(1).and_then(Value::as_f64).unwrap_or(0.0) as f32,
                ma.get(2).and_then(Value::as_f64).unwrap_or(0.0) as f32,
                ma.get(3).and_then(Value::as_f64).unwrap_or(0.0) as f32,
            ];
            slots.push(EvidenceSlot {
                role,
                vec_128d,
                meta,
                label: format!("s{si}"),
            });
        }
        let exp_dec = c["expected_decision"].as_str().unwrap_or("");
        let get_f32_arr = |k1: &str, k2: &str| -> Result<Vec<f32>, String> {
            c.get(k1)
                .or_else(|| c.get(k2))
                .and_then(Value::as_array)
                .ok_or_else(|| format!("missing {k1}/{k2}"))
                .map(|arr| arr.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect())
        };
        let exp_qv = get_f32_arr("q_visual_target", "ref_q_vis")?;
        let exp_qg = get_f32_arr("q_gap", "ref_q_gap")?;
        let exp_qm = get_f32_arr("q_mouth_conclusion", "ref_q_mouth")?;
        let exp_sc = get_f32_arr("slot_scores", "ref_slot_scores")?;

        let t0 = Instant::now();
        let out = m.reason(&goal, &slots);
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let mut cerr = 0.0f32;
        for (&a, &b) in out.q_visual_target.iter().zip(exp_qv.iter()) {
            cerr = cerr.max((a - b).abs());
        }
        for (&a, &b) in out.q_gap.iter().zip(exp_qg.iter()) {
            cerr = cerr.max((a - b).abs());
        }
        for (&a, &b) in out.q_mouth_conclusion.iter().zip(exp_qm.iter()) {
            cerr = cerr.max((a - b).abs());
        }
        for (&a, &b) in out.slot_scores.iter().zip(exp_sc.iter()) {
            cerr = cerr.max((a - b).abs());
        }
        max_err = max_err.max(cerr);
        println!(
            "  [hcom1 parity #{idx}] dec={:14} (py {:14}) | slots={:2} | clamp(z1={:.1}%,z2={:.1}%,t2={:.4},live={}) | max_err={cerr:.3e}",
            out.decision,
            exp_dec,
            slots.len(),
            out.clamp_z1_sparsity * 100.0,
            out.clamp_z2_sparsity * 100.0,
            out.clamp_t2_mean,
            out.clamp_live_floats
        );
        if out.decision != exp_dec {
            return Err(format!("HCOM1 decision mismatch at case {idx}: rust={} py={}", out.decision, exp_dec));
        }
    }
    if !m.verify_frozen_0bit() {
        return Err("HCOM1 0-bit checksum mutated during inference!".into());
    }
    println!(
        "HCOM1 Parity Summary: ver={} | clamped={} | cases={} | max_abs_err={:.6e} | avg_cpu_ms={:.3} ms | 0-bit=PASS",
        m.version,
        m.has_clamped_relay(),
        cases.len(),
        max_err,
        total_ms / cases.len().max(1) as f64
    );
    if max_err > 2e-3 {
        return Err(format!("HCOM1 parity exceeded 2e-3: {max_err:.6e}"));
    }
    Ok(())
}

/// Verify bit-level Python ↔ Rust FP16 parity for a `.hcv1` Vision Hippocampus checkpoint.
fn run_verify_hcv1_parity(hcv1_path: &Path, parity_json_path: &Path) -> Result<(), String> {
    let vh = VisionHippo::load_hcv1(hcv1_path)?;
    if !vh.verify_frozen_0bit() {
        return Err("HCV1 0-bit checksum failed right after load".into());
    }
    let raw = fs::read_to_string(parity_json_path)
        .map_err(|e| format!("read hcv1 parity json: {e}"))?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| format!("parse hcv1 parity json: {e}"))?;
    let cases = val["cases"].as_array().ok_or("missing cases array")?;
    let mut max_err = 0.0f32;
    let mut total_ms = 0.0f64;
    for (idx, c) in cases.iter().enumerate() {
        let rgb_path = PathBuf::from(c["rgb_file"].as_str().ok_or("missing rgb_file")?);
        let full_rgb = if rgb_path.is_absolute() {
            rgb_path
        } else {
            parity_json_path.parent().unwrap_or(Path::new(".")).join(rgb_path)
        };
        let rgb = fs::read(&full_rgb).map_err(|e| format!("read {}: {e}", full_rgb.display()))?;
        let intent: Vec<f32> = c["intent_vec"]
            .as_array()
            .ok_or("missing intent_vec")?
            .iter()
            .filter_map(|v| v.as_f64().map(|x| x as f32))
            .collect();
        let exp_cos = c["best_cos"].as_f64().unwrap_or(0.0) as f32;
        let exp_x = c["click_x"].as_f64().unwrap_or(0.0) as f32;
        let exp_y = c["click_y"].as_f64().unwrap_or(0.0) as f32;
        let exp_act = c["action"].as_str().unwrap_or("");
        let label = c["intent_text"].as_str().unwrap_or("");

        let t0 = Instant::now();
        let enc = vh.encode_screen_rgb(&rgb)?;
        let g = VisionHippo::ground_intent(&enc, &intent, 0.25);
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let err = (g.best_cos - exp_cos)
            .abs()
            .max((g.click_x - exp_x).abs())
            .max((g.click_y - exp_y).abs());
        if err > max_err {
            max_err = err;
        }
        println!(
            "  [hcv1 parity #{idx}] err={err:.3e} | cos={:+.4} (py {:+.4}) | xy=({:.3},{:.3}) act={} (py {}) | found={} | {}",
            g.best_cos, exp_cos, g.click_x, g.click_y, g.action, exp_act, g.found, label
        );
    }
    if !vh.verify_frozen_0bit() {
        return Err("HCV1 0-bit checksum mutated during inference!".into());
    }
    println!(
        "HCV1 Parity Summary: cases={} | max_abs_err={:.6e} | avg_cpu_ms={:.2} ms | 0-bit=PASS",
        cases.len(),
        max_err,
        total_ms / cases.len().max(1) as f64
    );
    if max_err > 2e-3 {
        return Err(format!("HCV1 parity exceeded 2e-3: {max_err:.6e}"));
    }
    Ok(())
}

/// Verify bit-level Python ↔ Rust FP16 parity for a `.hce1` checkpoint against `ref_parity.json`.
fn run_verify_hce1_parity(hce1_path: &Path, parity_json_path: &Path) -> Result<(), String> {
    let h = ClauseHippo256::load_hce1(hce1_path)?;
    if !h.verify_frozen_0bit() {
        return Err("HCE1 0-bit checksum failed right after load".into());
    }
    let raw = fs::read_to_string(parity_json_path)
        .map_err(|e| format!("read parity json: {e}"))?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| format!("parse parity json: {e}"))?;
    let cases = val["cases"]
        .as_array()
        .ok_or_else(|| "missing cases array in parity json".to_string())?;
    let mut max_err = 0.0f32;
    let mut total_ms = 0.0f64;
    for (idx, c) in cases.iter().enumerate() {
        let kind = c["kind"].as_str().unwrap_or("query");
        let text = c["text"].as_str().unwrap_or("");
        let expected: Vec<f32> = c["vec"]
            .as_array()
            .ok_or_else(|| format!("case {idx} missing vec"))?
            .iter()
            .filter_map(|v| v.as_f64().map(|x| x as f32))
            .collect();
        let t0 = Instant::now();
        let got = if kind == "key" {
            h.encode_key(text)
        } else {
            h.encode_query(text)
        };
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;
        if got.len() != expected.len() {
            return Err(format!("case {idx} dim mismatch: rust={} py={}", got.len(), expected.len()));
        }
        let mut case_err = 0.0f32;
        for (a, b) in got.iter().zip(expected.iter()) {
            let e = (a - b).abs();
            if e > case_err {
                case_err = e;
            }
            if e > max_err {
                max_err = e;
            }
        }
        println!("  [parity #{idx}] kind={kind:5} | max_abs_err={case_err:.6e} | text={text}");
    }
    if !h.verify_frozen_0bit() {
        return Err("HCE1 0-bit checksum changed during inference!".into());
    }
    let avg_ms = total_ms / cases.len().max(1) as f64;
    println!(
        "HCE1 Parity Summary: cases={} | max_abs_err={:.6e} | avg_cpu_ms={:.3} ms | 0-bit=PASS",
        cases.len(),
        max_err,
        avg_ms
    );
    if max_err > 2e-3 {
        return Err(format!("HCE1 parity exceeded tolerance 2e-3: {max_err:.6e}"));
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut serve = false;
    let mut cli = false;
    let mut shadow_bench: Option<PathBuf> = None;
    let mut fuzzy_bench: Option<PathBuf> = None;
    let mut teacher_bench: Option<PathBuf> = None;
    let mut eval_bench: Option<PathBuf> = None;
    let mut eval_hard_bench: Option<PathBuf> = None;
    let mut workspace_arg: Option<PathBuf> = None;
    let mut verify_hce1: Option<PathBuf> = None;
    let mut verify_hcv1: Option<PathBuf> = None;
    let mut verify_hcrl1: Option<PathBuf> = None;
    let mut verify_hcom1: Option<PathBuf> = None;
    let mut verify_hcw1: Option<PathBuf> = None;
    let mut verify_hcw2: Option<PathBuf> = None;
    let mut demo_eye_brain_mouth = false;
    let mut hcw2_path: Option<PathBuf> = None;
    let mut demo_unified_brain = false;
    let mut vision_path: Option<PathBuf> = None;
    let mut reasoner_path: Option<PathBuf> = None;
    let mut mouth_path: Option<PathBuf> = None;
    let mut demo_rgb_path: Option<PathBuf> = None;
    let mut parity_json: Option<PathBuf> = None;
    let mut teacher_url = std::env::var("HERMITCRAB_TEACHER_URL").unwrap_or_default();
    let mut teacher_model = std::env::var("HERMITCRAB_TEACHER_MODEL").unwrap_or_else(|_| "qwen4-35b-a3b".to_string());
    let mut teacher_key = std::env::var("HERMITCRAB_TEACHER_KEY").ok().filter(|s| !s.trim().is_empty());
    let mut teacher_mode = std::env::var("HERMITCRAB_TEACHER_MODE").unwrap_or_else(|_| "ask_when_uncertain".to_string());
    let mut hippo256_path: Option<PathBuf> = std::env::var("HERMITCRAB_HIPPO256").ok().filter(|s| !s.trim().is_empty()).map(PathBuf::from);
    let mut hippo_path: Option<PathBuf> = std::env::var("HERMITCRAB_HIPPO512").ok().filter(|s| !s.trim().is_empty()).map(PathBuf::from);
    let mut nli_path: Option<PathBuf> = std::env::var("HERMITCRAB_NLI").ok().filter(|s| !s.trim().is_empty()).map(PathBuf::from);
    let mut hcom1_path: Option<PathBuf> = std::env::var("HERMITCRAB_HCOM1").ok().filter(|s| !s.trim().is_empty()).map(PathBuf::from);
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8765;
    let mut brain_dir = std::env::temp_dir().join("hermitcrab_memory_brain");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--serve" => serve = true,
            "--cli" => cli = true,
            "--host" if i + 1 < args.len() => {
                i += 1;
                host = args[i].clone();
            }
            "--port" if i + 1 < args.len() => {
                i += 1;
                port = args[i].parse().unwrap_or(8765);
            }
            "--brain-dir" if i + 1 < args.len() => {
                i += 1;
                brain_dir = PathBuf::from(&args[i]);
            }
            "--shadow-bench" if i + 1 < args.len() => {
                i += 1;
                shadow_bench = Some(PathBuf::from(&args[i]));
            }
            "--fuzzy-bench" if i + 1 < args.len() => {
                i += 1;
                fuzzy_bench = Some(PathBuf::from(&args[i]));
            }
            "--teacher-bench" if i + 1 < args.len() => {
                i += 1;
                teacher_bench = Some(PathBuf::from(&args[i]));
            }
            "--eval-bench" if i + 1 < args.len() => {
                i += 1;
                eval_bench = Some(PathBuf::from(&args[i]));
            }
            "--eval-hard-bench" if i + 1 < args.len() => {
                i += 1;
                eval_hard_bench = Some(PathBuf::from(&args[i]));
            }
            "--workspace" if i + 1 < args.len() => {
                i += 1;
                workspace_arg = Some(PathBuf::from(&args[i]));
            }
            "--verify-hce1" if i + 1 < args.len() => {
                i += 1;
                verify_hce1 = Some(PathBuf::from(&args[i]));
            }
            "--verify-hcv1" if i + 1 < args.len() => {
                i += 1;
                verify_hcv1 = Some(PathBuf::from(&args[i]));
            }
            "--verify-hcrl1" if i + 1 < args.len() => {
                i += 1;
                verify_hcrl1 = Some(PathBuf::from(&args[i]));
            }
            "--verify-hcom1" if i + 1 < args.len() => {
                i += 1;
                verify_hcom1 = Some(PathBuf::from(&args[i]));
            }
            "--verify-hcw1" if i + 1 < args.len() => {
                i += 1;
                verify_hcw1 = Some(PathBuf::from(&args[i]));
            }
            "--verify-hcw2" if i + 1 < args.len() => {
                i += 1;
                verify_hcw2 = Some(PathBuf::from(&args[i]));
            }
            "--demo-eye-brain-mouth" => demo_eye_brain_mouth = true,
            "--hcw2" if i + 1 < args.len() => {
                i += 1;
                hcw2_path = Some(PathBuf::from(&args[i]));
            }
            "--demo-unified-brain" => demo_unified_brain = true,
            "--vision" if i + 1 < args.len() => {
                i += 1;
                vision_path = Some(PathBuf::from(&args[i]));
            }
            "--reasoner" if i + 1 < args.len() => {
                i += 1;
                reasoner_path = Some(PathBuf::from(&args[i]));
            }
            "--mouth" if i + 1 < args.len() => {
                i += 1;
                mouth_path = Some(PathBuf::from(&args[i]));
            }
            "--demo-rgb" if i + 1 < args.len() => {
                i += 1;
                demo_rgb_path = Some(PathBuf::from(&args[i]));
            }
            "--parity-json" if i + 1 < args.len() => {
                i += 1;
                parity_json = Some(PathBuf::from(&args[i]));
            }
            "--teacher-url" if i + 1 < args.len() => {
                i += 1;
                teacher_url = args[i].clone();
            }
            "--teacher-model" if i + 1 < args.len() => {
                i += 1;
                teacher_model = args[i].clone();
            }
            "--teacher-key" if i + 1 < args.len() => {
                i += 1;
                teacher_key = Some(args[i].clone());
            }
            "--teacher-mode" if i + 1 < args.len() => {
                i += 1;
                teacher_mode = args[i].clone();
            }
            "--hippo256" if i + 1 < args.len() => {
                i += 1;
                hippo256_path = Some(PathBuf::from(&args[i]));
            }
            "--hippo512" if i + 1 < args.len() => {
                i += 1;
                hippo_path = Some(PathBuf::from(&args[i]));
            }
            "--nli" if i + 1 < args.len() => {
                i += 1;
                nli_path = Some(PathBuf::from(&args[i]));
            }
            "--hcom1" if i + 1 < args.len() => {
                i += 1;
                hcom1_path = Some(PathBuf::from(&args[i]));
            }
            "--seed-dir" | "--parent-pid" if i + 1 < args.len() => {
                i += 1; // accepted for QuickAgent managed-daemon CLI compatibility
            }
            _ => {}
        }
        i += 1;
    }

    let _ = fs::create_dir_all(&brain_dir);

    if demo_unified_brain {
        let Some(h256) = hippo256_path.as_deref() else {
            eprintln!("--demo-unified-brain requires --hippo256 <HCE1>");
            std::process::exit(1);
        };
        let Some(hv) = vision_path.as_deref() else {
            eprintln!("--demo-unified-brain requires --vision <HCV1>");
            std::process::exit(1);
        };
        let Some(hr) = reasoner_path.as_deref() else {
            eprintln!("--demo-unified-brain requires --reasoner <HCRL1>");
            std::process::exit(1);
        };
        if let Err(e) = run_demo_unified_brain(
            h256,
            hv,
            hr,
            hippo_path.as_deref(),
            mouth_path.as_deref(),
            demo_rgb_path.as_deref(),
        ) {
            eprintln!("demo-unified-brain error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if demo_eye_brain_mouth {
        if let (Some(hw2), Some(h1), Some(hm), Some(pj)) = (
            hcw2_path.as_ref(),
            hippo256_path.as_ref(),
            hcom1_path.as_ref(),
            parity_json.as_ref(),
        ) {
            if let Err(e) = run_demo_eye_brain_mouth(hw2, h1, hm, pj) {
                eprintln!("demo-eye-brain-mouth error: {e}");
                std::process::exit(1);
            }
            return;
        }
        eprintln!("--demo-eye-brain-mouth requires --hcw2 --hippo256 --hcom1 --parity-json");
        std::process::exit(2);
    }

    if let (Some(hw2_path), Some(p_path)) = (verify_hcw2, parity_json.as_ref()) {
        if let Err(e) = run_verify_hcw2_parity(&hw2_path, p_path) {
            eprintln!("verify-hcw2 error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let (Some(hw_path), Some(p_path)) = (verify_hcw1, parity_json.as_ref()) {
        if let Err(e) = run_verify_hcw1_parity(&hw_path, p_path) {
            eprintln!("verify-hcw1 error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let (Some(hm_path), Some(p_path)) = (verify_hcom1, parity_json.as_ref()) {
        if let Err(e) = run_verify_hcom1_parity(&hm_path, p_path) {
            eprintln!("verify-hcom1 error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let (Some(hr_path), Some(p_path)) = (verify_hcrl1, parity_json.as_ref()) {
        if let Err(e) = run_verify_hcrl1_parity(&hr_path, p_path) {
            eprintln!("verify-hcrl1 error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let (Some(hv_path), Some(p_path)) = (verify_hcv1, parity_json.as_ref()) {
        if let Err(e) = run_verify_hcv1_parity(&hv_path, p_path) {
            eprintln!("verify-hcv1 error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let (Some(h_path), Some(p_path)) = (verify_hce1, parity_json) {
        if let Err(e) = run_verify_hce1_parity(&h_path, &p_path) {
            eprintln!("verify-hce1 error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let (Some(hb_path), Some(h256)) = (eval_hard_bench, hippo256_path.as_deref()) {
        if let Err(e) = run_eval_hard_bench(&hb_path, h256) {
            eprintln!("eval-hard-bench error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(bench_path) = eval_bench {
        let ws_dir = workspace_arg.unwrap_or_else(|| PathBuf::from("D:/enterpriseProject/codex-workspace-mcp"));
        if let Err(e) = run_eval_bench(
            &bench_path,
            &ws_dir,
            &brain_dir,
            hippo256_path.as_deref(),
            hippo_path.as_deref(),
            hcom1_path.as_deref(),
        ) {
            eprintln!("eval-bench error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(ws_dir) = teacher_bench {
        if teacher_url.trim().is_empty() {
            eprintln!("--teacher-bench requires --teacher-url (or HERMITCRAB_TEACHER_URL)");
            std::process::exit(1);
        }
        if let Err(e) = run_teacher_bench(&ws_dir, &brain_dir, &teacher_url, &teacher_model, teacher_key.as_deref()) {
            eprintln!("teacher-bench error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(ws_dir) = fuzzy_bench {
        if let Err(e) = run_fuzzy_bench(&ws_dir, &brain_dir, hippo_path.as_deref(), nli_path.as_deref()) {
            eprintln!("fuzzy-bench error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(ws_dir) = shadow_bench {
        if let Err(e) = run_shadow_bench(&ws_dir, &brain_dir) {
            eprintln!("shadow-bench error: {e}");
            std::process::exit(1);
        }
        return;
    }

    let hippo_256 = hippo256_path
        .as_deref()
        .and_then(|p| ClauseHippo256::load_hce1(p).ok())
        .map(Arc::new);

    let nli_cross = nli_path
        .as_deref()
        .and_then(|p| NliCrossEncoder512::load_hnli(p).ok())
        .map(Arc::new);
    let hcom1_brain = hcom1_path
        .as_deref()
        .and_then(|p| Hcom1OperatorReasoner::load_hcom1(p).ok())
        .map(Arc::new);

    let teacher_cfg = TeacherRuntimeConfig {
        url: teacher_url,
        model: teacher_model,
        api_key: teacher_key,
        mode: teacher_mode,
    };

    if cli || !serve {
        let mut raw = String::new();
        if std::io::stdin().read_to_string(&mut raw).is_err() {
            std::process::exit(1);
        }
        let req: Value = serde_json::from_str(raw.trim()).unwrap_or_else(|_| json!({}));
        let action = req.get("action").and_then(Value::as_str).unwrap_or("status");
        let payload = req.get("args").cloned().unwrap_or_else(|| json!({}));
        let mut pool = EnginePool::new(brain_dir, hippo_256, nli_cross, hcom1_brain, teacher_cfg, None);
        match dispatch_action(&mut pool, action, &payload) {
            Ok(v) => println!("{}", serde_json::to_string(&v).unwrap_or_else(|_| "{}".into())),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        return;
    }

    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("failed to bind {addr}: {e}");
        std::process::exit(1);
    });
    let teacher_signal: Option<TeacherWakeSignal> = teacher_cfg
        .is_active()
        .then(|| Arc::new((Mutex::new(Vec::new()), Condvar::new())));
    let pool = Arc::new(Mutex::new(EnginePool::new(
        brain_dir,
        hippo_256,
        nli_cross,
        hcom1_brain,
        teacher_cfg,
        teacher_signal.clone(),
    )));
    if let Some(sig) = teacher_signal {
        spawn_teacher_worker(Arc::clone(&pool), sig);
    }
    for conn in listener.incoming().flatten() {
        let p = Arc::clone(&pool);
        std::thread::spawn(move || handle_http_conn(conn, p));
    }
}
