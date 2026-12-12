//! Independent R5 protocol and shader adapters. Registration/CLI/raster
//! integration is deliberately left to the owner of the shared E2 module.

pub mod gpu;
pub mod protocol;
pub mod runner;
pub mod shader;

mod asset;
mod capture;

pub use asset::Asset;

#[cfg(test)]
mod shader_tests;
