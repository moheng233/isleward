//! E1 独立真值（MiniMax）。
//!
//! 只读引用 `mechanical_replay` 的 `view` / `workload` 模块（经 `#[path]`），不修改
//! 任何现有文件。核心模块见 `mechanical_truth/mt.rs`；`oracle.rs` 是
//! `src/gpu/tree64/tests/reference.rs` 的副本（仅放宽可见性 + 末尾 BVH 扩展段）。
#![allow(dead_code)]

#[path = "mechanical_replay/view.rs"]
pub mod view;
#[path = "mechanical_replay/workload.rs"]
pub mod workload;

pub use voxel_render::scene;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// 与 `mechanical_replay/view.rs:6-7` 相同的近/远裁剪（米）。
/// tree64 原单实体诊断的 FAR=2048 不适用于机械回放。
pub mod draw {
    pub const NEAR: f64 = 0.025;
    pub const FAR: f64 = 512.;
}

#[path = "mechanical_truth/mt.rs"]
mod mt;

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match mt::main(&args) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("mechanical_truth: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
