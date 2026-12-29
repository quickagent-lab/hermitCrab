//! R20: batch frozen inference only. This side never receives a correct index.
use hermitcrab_rs::hcom1_operator::Hcom1OperatorReasoner;
use hermitcrab_rs::hippocampus_v2::clause_hippo_256::ClauseHippo256;
use hermitcrab_rs::reasoning_layer::{EvidenceSlot, ROLE_HISTORY_DONE, ROLE_TEXT_RULE};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};

type Vector = Vec<f32>;
#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Encode(Vec<(bool, String)>),
    Probe {
        history: Vector,
        steps: [[Vector; 2]; 2],
        keys: [Vector; 8],
        goals: [Vector; 8],
    },
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!((a.len(), b.len()), (128, 128));
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn check(v: &[f32]) {
    assert!((dot(v, v) - 1.).abs() < 1e-4);
}
fn slot(role: usize, v: &[f32]) -> EvidenceSlot {
    check(v);
    EvidenceSlot {
        role,
        vec_128d: v.to_vec(),
        meta: [0.; 4],
        label: String::new(),
    }
}
fn run(req: Request, ear: &ClauseHippo256, brain: &Hcom1OperatorReasoner) -> Value {
    match req {
        Request::Encode(items) => {
            let rows: Vec<_> = items
                .par_iter()
                .map(|(query, text)| {
                    assert!(text.chars().count() <= ear.max_seq_len);
                    let v = if *query {
                        ear.encode_query(text)
                    } else {
                        ear.encode_key(text)
                    };
                    check(&v);
                    v
                })
                .collect();
            json!(rows)
        }
        Request::Probe {
            history,
            steps,
            keys,
            goals,
        } => {
            let rows: Vec<_> = goals
                .par_iter()
                .map(|goal| {
                    check(goal);
                    let mut readings = Vec::new();
                    let mut previous: Option<Vector> = None;
                    let mut drift = 0f32;
                    for [a, b] in &steps {
                        let mut slots = vec![
                            slot(ROLE_HISTORY_DONE, &history),
                            slot(ROLE_TEXT_RULE, a),
                            slot(ROLE_TEXT_RULE, b),
                        ];
                        let before = brain.reason(goal, &slots);
                        check(&before.q_gap);
                        if let Some(old) = &previous {
                            drift = old
                                .iter()
                                .zip(&before.q_gap)
                                .map(|(x, y)| (x - y).abs())
                                .fold(0., f32::max);
                        }
                        let scores: Vec<_> = keys
                            .iter()
                            .map(|key| {
                                slots.push(slot(ROLE_TEXT_RULE, key));
                                let full = brain.reason(goal, &slots);
                                slots.pop();
                                json!([dot(&before.q_gap, key), full.slot_scores[3], full.decision])
                            })
                            .collect();
                        previous = Some(before.q_gap);
                        readings.push(scores);
                    }
                    json!([readings, drift])
                })
                .collect();
            json!(rows)
        }
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let ear = ClauseHippo256::load_hce1(&args[1])?;
    let brain = Hcom1OperatorReasoner::load_hcom1(&args[2])?;
    assert!(brain.has_dynamic_gate() && brain.version == 3 && brain.in_dim == 128);
    let fingerprint = || {
        assert!(brain.verify_frozen_0bit() && ear.verify_frozen_0bit());
        json!([
            brain.version,
            brain.checksum().to_string(),
            ear.checksum().to_string()
        ])
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "{}", fingerprint())?;
    out.flush()?;
    for line in io::stdin().lock().lines() {
        let req = serde_json::from_str(&line?)?;
        writeln!(out, "{}", run(req, &ear, &brain))?;
        out.flush()?;
    }
    writeln!(out, "{}", fingerprint())?;
    Ok(())
}
