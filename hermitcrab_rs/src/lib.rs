//! HermitCrab (`hermitcrab_rs`) — Pure-CPU `64D / 8×8` Operator-Matrix Brain & Multi-Organ Smart-RAG Engine.
//!
//! Core architecture ("One Brain, Multiple Organs"):
//!   - [`hcom1_operator`]: `HCOM1` `64D / 8×8` Non-Commutative Operator-Matrix Brain (ZERO Softmax, ZERO blind residual, ZERO giant FFN)
//!   - [`hippocampus_v2`]: Read-only frozen sensory organs (`HCE1` Text Ear, `HCW2` CTC Vision Organ, `HNLI` Contradiction Guard)
//!   - [`memory_engine`]: Incremental SQLite WAL Smart-RAG & Continual Self-Asking Memory Engine
//!   - [`reasoning_layer`]: Shared cross-modal evidence slot & decision contracts (`ROLE_GOAL`, `ROLE_TEXT_RULE`, `ROLE_VISION_OBJ`, `ROLE_HISTORY_DONE`)
//!   - [`v2::math64`]: `64D / 8×8` (`GL(8)`) algebraic primitives

pub mod hcom1_operator;
pub mod hippocampus_v2;
pub mod memory_engine;
pub mod reasoning_layer;
pub mod v2;
