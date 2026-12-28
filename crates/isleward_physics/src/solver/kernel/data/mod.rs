// Adapted by Isleward from Rapier b0f27467, src/data/mod.rs (Apache-2.0, see LICENSE-RAPIER).
pub use self::slots::{Claims, Key, Slots};

pub use self::coarena::Coarena;

pub use self::modified_objects::{HasModifiedFlag, ModifiedObjects};

mod slots;

mod coarena;

pub(crate) mod graph;

mod modified_objects;

pub(crate) mod union_find;
