pub use isleward_logic::{logic, part, placement};

#[cfg(feature = "workshop")]
#[path = "../examples/workshop/mod.rs"]
pub mod workshop;
