//! CPU reference for E2 R2: same-level, exact-grid perimeter subdivision.
//!
//! The logical keys below index a published geometry generation, not a frame's
//! visibility IDs. The forward adapter binds each original frame ordinal to its
//! original primitive and expands it in place; Resolve's directory is unchanged.
mod geometry;
mod topology;

pub use geometry::*;
pub use topology::*;

#[cfg(test)]
mod tests;
