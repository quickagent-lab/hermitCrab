//! HermitCrab Multi-Organ Hippocampus Suite (`一脑多官`).
//!
//! All sensory organs project read-only frozen representations into the shared `128D`
//! unit sphere (`S^{127}`) so the `64D / 8×8` Operator-Matrix Brain (`HCOM1`) can integrate
//! text rules, visual widgets, and episodic memories cleanly:
//!   - [`clause_hippo_256`]: `HCE1` Text Semantic Ear (`6.20 MB` FP16, pure CPU `< 2 ms`)
//!   - [`vision_hippo`]: `HCV1` / `HCW1` / `HCW2` Stroke-Preserving Character-Reading Vision Organ
//!   - [`nli_cross`]: `HNLI` Cross-Encoder Contradiction Guard

pub mod clause_hippo_256;
pub mod nli_cross;
pub mod vision_hippo;
