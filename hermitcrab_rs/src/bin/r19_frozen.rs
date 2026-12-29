//! JSONL adapter for the frozen text stack; no task labels or operator execution.
use hermitcrab_rs::hcom1_operator::Hcom1OperatorReasoner;
use hermitcrab_rs::hippocampus_v2::clause_hippo_256::ClauseHippo256;
use hermitcrab_rs::reasoning_layer::{EvidenceSlot, ROLE_HISTORY_DONE, ROLE_TEXT_RULE};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashMap;
use std::io::{self, BufRead, Write};

#[derive(Deserialize)]
struct Request {
    goal: String,
    history: String,
    rules: [String; 3],
    missing: usize,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!((a.len(), b.len()), (128, 128));
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let ear = ClauseHippo256::load_hce1(&args[1])?;
    let brain = Hcom1OperatorReasoner::load_hcom1(&args[2])?;
    assert!(brain.has_dynamic_gate() && brain.version == 3 && brain.in_dim == 128);
    let fingerprint = || {
        assert!(brain.verify_frozen_0bit() && ear.verify_frozen_0bit());
        json!([brain.version, brain.checksum(), ear.checksum()])
    };
    let mut keys = HashMap::new();
    let mut queries = HashMap::new();
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "{}", fingerprint())?;
    out.flush()?;
    for line in io::stdin().lock().lines() {
        let r: Request = serde_json::from_str(&line?)?;
        let goal = queries
            .entry(r.goal.clone())
            .or_insert_with(|| ear.encode_query(&r.goal));
        let slots: Vec<_> = std::iter::once(r.history)
            .chain(r.rules)
            .enumerate()
            .map(|(i, label)| EvidenceSlot {
                role: if i == 0 {
                    ROLE_HISTORY_DONE
                } else {
                    ROLE_TEXT_RULE
                },
                vec_128d: keys
                    .entry(label.clone())
                    .or_insert_with(|| ear.encode_key(&label))
                    .clone(),
                meta: [0.; 4],
                label,
            })
            .collect();
        let index = 1 + r.missing;
        let key = &slots[index].vec_128d;
        let masked: Vec<_> = slots
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != index)
            .map(|(_, s)| s.clone())
            .collect();
        let before = brain.reason(goal, &masked);
        let after = brain.reason(goal, &slots);
        let mut features = vec![dot(goal, key), dot(goal, &slots[0].vec_128d)];
        features.extend(after.decision_logits);
        features.push(after.slot_scores[index]);
        features.push(dot(&before.q_gap, key));
        assert!(features.iter().all(|x| x.is_finite()));
        writeln!(out, "{}", serde_json::to_string(&features)?)?;
        out.flush()?;
    }
    writeln!(out, "{}", fingerprint())?;
    Ok(())
}
