//! 未改动的 `src/gpu/tree64/tests/reference.rs`（经 `#[path]` 原样引入），
//! 只暴露一个位级指纹入口，供 `selftest` 与 `oracle.rs` 副本互证。
//!
//! `reference` 的祖父模块必须提供 `draw`，因此本文件作为 `crate::mt::orig_tests`
//! 被声明（`super::super::draw` = `crate::mt::draw`）。

#[path = "../../src/gpu/tree64/tests/reference.rs"]
pub mod reference;

use reference::{Oracle, Ray};
use voxel::ModelVersion;

pub type Fingerprint = Option<(u64, u8, u8, [i32; 3], [u64; 3])>;

pub fn one(model: &ModelVersion, eye: glam::DVec3, dir: glam::DVec3, right: glam::DVec3, down: glam::DVec3) -> Fingerprint {
    fingerprint(model, &[Ray { eye, dir, right, down }]).remove(0)
}

/// 对每条射线返回 `(depth 位型, 材质, 面, 体素, 局部法线位型)`。
pub fn fingerprint(model: &ModelVersion, rays: &[Ray]) -> Vec<Fingerprint> {
    let oracle = Oracle::new(model);
    rays.iter()
        .map(|ray| {
            oracle.trace(ray).map(|s| {
                (
                    s.depth.to_bits(),
                    s.material,
                    s.face,
                    s.voxel.unwrap().to_array(),
                    [
                        s.normal.x.to_bits(),
                        s.normal.y.to_bits(),
                        s.normal.z.to_bits(),
                    ],
                )
            })
        })
        .collect()
}
