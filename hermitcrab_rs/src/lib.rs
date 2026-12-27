//! HermitCrab library crate root.
//!
//! Currently exposes the isolated V2 architecture (`v2`) cleanly without disturbing
//! legacy binary modules in `src/main.rs`.

pub mod hcom1_operator;
pub mod hippocampus_v2;
pub mod memory_engine;
pub mod reasoning_layer;
pub mod v2;
