// Adapted by Isleward from Rapier b0f27467, src/dynamics/island_manager/mod.rs (Apache-2.0, see LICENSE-RAPIER).
pub use manager::IslandManager;

pub(crate) use island::Island;
pub(crate) use persistent::{INVALID_ISLAND, ImpulseJointIslandEvent, PersistentIslands};
pub(crate) use substep_groups::SolveGroup;

mod global_split;
mod island;
mod local_split;
mod manager;
mod persistent;
mod sleep;
mod substep_groups;
