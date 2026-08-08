//! GPU 区域平面重建与矩形 IR 模块（PLAN §3.2、§9）。
//!
//! - 切片一冻结 CPU/WGSL 共享 POD ABI 与常量（[`abi`]）；
//! - 切片二落地持久 source heap、key/模板上传、稳定 `GpuPlaneTask` 构造、
//!   容量拒绝与延迟回收（[`source_heap`]）；
//! - workspace/mesher/generation 等后续切片落地。
pub mod abi;
pub mod source_heap;
