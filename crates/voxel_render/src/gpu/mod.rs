//! GPU 区域平面重建与矩形 IR 模块（PLAN §3.2、§9）。
//!
//! Phase 4 切片一仅冻结 CPU/WGSL 共享 POD ABI 与常量；
//! source_heap/workspace/mesher/generation 等后续切片落地。
pub mod abi;
