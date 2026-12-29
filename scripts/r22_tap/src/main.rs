//! Read-only R22 instrumentation. No candidates, labels or permutation logic.
use hermitcrab_rs::{hcom1_operator as original, reasoning_layer};
use rayon::prelude::*;
use reasoning_layer::{EvidenceSlot, ROLE_HISTORY_DONE};
use std::io::{self, BufRead, Write};
include!(concat!(env!("OUT_DIR"), "/wrapper.rs"));

type Row = (Vec<f32>, Option<Vec<f32>>);
fn check(v: &[f32]) {
    assert_eq!(v.len(), 128);
    assert!((v.iter().map(|x| x * x).sum::<f32>() - 1.).abs() < 1e-4);
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).unwrap();
    let model = tapped::Hcom1OperatorReasoner::load_hcom1(&path)?;
    let baseline = original::Hcom1OperatorReasoner::load_hcom1(&path)?;
    assert!(model.version == 3 && model.has_dynamic_gate());
    let pin = || {
        assert!(baseline.verify_frozen_0bit() && model.verify_frozen_0bit());
        assert_eq!(baseline.checksum(), model.checksum());
        model.checksum()
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "{}", pin())?;
    out.flush()?;
    for line in io::stdin().lock().lines() {
        let batch: Vec<Row> = serde_json::from_str(&line?)?;
        let results: Vec<_> = batch
            .into_par_iter()
            .map(|(goal, history)| {
                check(&goal);
                let slots: Vec<_> = history
                    .into_iter()
                    .map(|v| {
                        check(&v);
                        EvidenceSlot {
                            role: ROLE_HISTORY_DONE,
                            vec_128d: v,
                            label: String::new(),
                            meta: [0.; 4],
                        }
                    })
                    .collect();
                let y = model.reason(&goal, &slots);
                let reference = baseline.reason(&goal, &slots);
                check(&y.q_gap);
                assert!(y
                    .q_gap
                    .iter()
                    .zip(&reference.q_gap)
                    .all(|(x, y)| x.to_bits() == y.to_bits()));
                assert_eq!(y.decision_id, reference.decision_id);
                (y.r22_goal.to_vec(), y.q_gap)
            })
            .collect();
        serde_json::to_writer(&mut out, &results)?;
        writeln!(out)?;
        out.flush()?;
    }
    writeln!(out, "{}", pin())?;
    Ok(())
}
