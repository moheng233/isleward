//! GPU 区域平面重建与矩形 IR 模块（PLAN §3.2、§9）。
//!
//! - 切片一冻结 CPU/WGSL 共享 POD ABI 与常量（[`abi`]）；
//! - 切片二落地持久 source heap、key/模板上传、稳定 `GpuPlaneTask` 构造、
//!   容量拒绝与延迟回收（[`source_heap`]）；
//! - 切片三落地工作区（[`workspace`]：面键网格/覆盖位图/计数 scratch，
//!   每平面独立网格、工作波次复用）与 mesher（[`mesher`]：G0-G6 compute
//!   编排、内嵌 G3 前缀和、build 输出与 headless 读回）；
//! - generation/scheduler 等后续切片落地。
pub mod abi;
pub mod mesher;
pub mod source_heap;
pub mod workspace;
