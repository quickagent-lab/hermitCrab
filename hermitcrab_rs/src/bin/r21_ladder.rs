//! R21 scoring: no task generator, hidden rule, answer index or symbolic execution.
use hermitcrab_rs::hcom1_operator::Hcom1OperatorReasoner;
use hermitcrab_rs::reasoning_layer::{EvidenceSlot, ROLE_HISTORY_DONE, ROLE_TEXT_RULE};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};

type Vector = Vec<f32>;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Trial {
    history: Option<Vector>,
    rules: Vec<Vector>,
    insert: usize,
    keys: [Vector; 8],
    goals: [Vector; 8],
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
fn score(t: Trial, brain: &Hcom1OperatorReasoner) -> Value {
    let visible: Vec<_> = t
        .history
        .iter()
        .map(|h| slot(ROLE_HISTORY_DONE, h))
        .chain(t.rules.iter().map(|r| slot(ROLE_TEXT_RULE, r)))
        .collect();
    let index = usize::from(t.history.is_some()) + t.insert;
    assert!(index <= visible.len());
    let rows: Vec<_> = t
        .goals
        .par_iter()
        .map(|g| {
            check(g);
            let before = brain.reason(g, &visible);
            let bare = brain.reason(g, &[]);
            check(&before.q_gap);
            check(&bare.q_gap);
            let mut slots = visible.clone();
            let scores: Vec<_> = t
                .keys
                .iter()
                .map(|k| {
                    slots.insert(index, slot(ROLE_TEXT_RULE, k));
                    let after = brain.reason(g, &slots);
                    slots.remove(index);
                    json!([
                        dot(g, k),
                        dot(&bare.q_gap, k),
                        dot(&before.q_gap, k),
                        after.slot_scores[index],
                        after.decision
                    ])
                })
                .collect();
            json!({"scores":scores,"left":before.layer_op_traces_l,"right":before.layer_op_traces_r,
               "decision":before.decision,"context_delta":before.q_gap.iter().zip(&bare.q_gap)
                   .map(|(a,b)|(a-b).abs()).fold(0f32,f32::max)})
        })
        .collect();
    json!(rows)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let brain = Hcom1OperatorReasoner::load_hcom1(std::env::args().nth(1).unwrap())?;
    assert!(brain.has_dynamic_gate() && brain.version == 3 && brain.in_dim == 128);
    let fingerprint = || {
        assert!(brain.verify_frozen_0bit());
        brain.checksum().to_string()
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "{}", fingerprint())?;
    out.flush()?;
    for line in io::stdin().lock().lines() {
        let t: Trial = serde_json::from_str(&line?)?;
        writeln!(out, "{}", score(t, &brain))?;
        out.flush()?;
    }
    writeln!(out, "{}", fingerprint())?;
    Ok(())
}
