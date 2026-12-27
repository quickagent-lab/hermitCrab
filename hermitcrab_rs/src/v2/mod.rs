//! Core `64D / 8×8` (`GL(8)`) non-commutative matrix algebra primitives (`math64`).

pub mod clamped_relay;
pub mod math64;
pub use math64::{Mat8, Rng64, Vec64, D, S};
