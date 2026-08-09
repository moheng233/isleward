//! GPU 测试支持基建（仅测试编译；由 [`crate::gpu`] 的
//! `#[cfg(test)] mod test_support;` 挂载）。
//!
//! 当前提供 headless 设备基建（[`headless`]），C3 entity_buffers 测试复用。

pub mod headless;
