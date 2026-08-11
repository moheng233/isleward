//! LOD 距离选择器（PLAN §Phase G 工作项 2）：纯 Rust 状态机，零 GPU 依赖。
//!
//! # 定位
//!
//! LOD0 全分辨率矩形 / LOD1 降采样矩形的生成在 `crate::cpu::lod`（工作项
//! 1）；本模块负责**运行期选择**：按 merge 区域中心到相机的距离在
//! LOD0/LOD1 间切换，带宽（hysteresis）防抖。
//!
//! ```text
//! distance(region_center, eye) ──▶ LodSelector::select(current, distance)
//!                                        │ Lod0（近）：全分辨率矩形
//!                                        └ Lod1（远）：降采样矩形
//! ```
//!
//! # 语义（策划定案，不得偏离）
//!
//! - 双阈值：`enter_lod1`（distance > enter_lod1 时降级 LOD0→LOD1）、
//!   `exit_lod1`（distance < exit_lod1 时升级 LOD1→LOD0）；带宽区间
//!   `[exit_lod1, enter_lod1]` 内**保持当前级**，杜绝逐帧抖动。
//! - `new` 以 `exit = enter / bandwidth_ratio` 派生（ratio > 1 ⇒ exit < enter）；
//!   默认带宽比 [`DEFAULT_HYSTERESIS_RATIO`]。
//! - 首次选择由调用方用 [`LodSelector::select_instant`]（或把 current 当
//!   Lod0 起点）落定，不引入振荡。
//! - 度量只用**距离**（merge 区域世界 AABB 中心到相机，helper
//!   [`region_center`]/[`distance`]）；**屏幕面积度量留 Phase H**（PLAN 允许
//!   距离或屏幕面积二选一，距离先行）。
//!
//! # 消费方（Phase H）
//!
//! 本模块不接线 RenderScheduler（Phase H 落点）；`gpu/lod.rs` 的 headless
//! 测试负责「LOD1 以 2× 缩放绘制 == LOD0 同位置」的端到端冒烟验证。
//! 缩放经 CPU 侧 view_proj 合成（`view_proj · T(origin) · S(2.0)`），
//! rect_pull.wgsl / 各管线零改动（见本模块测试注释）。

use voxel::model::I3;

use crate::gpu::entity_buffers::LodLevel;

/// 默认 hysteresis 带宽比：`exit_lod1 = enter_lod1 / 1.5`（带宽区间为
/// enter 的 1/3，兼顾防抖与响应）。
pub const DEFAULT_HYSTERESIS_RATIO: f32 = 1.5;

/// LOD 距离选择器：按 merge 区域中心到相机距离选择 LOD0/LOD1，带宽
/// hysteresis 防抖。
///
/// 纯数据对象，无 GPU 状态；线程安全（`Copy`）。
#[derive(Clone, Copy, Debug)]
pub struct LodSelector {
    /// 降级（LOD0→LOD1）距离阈值：distance > enter_lod1 时切 LOD1。
    pub enter_lod1: f32,
    /// 升级（LOD1→LOD0）距离阈值：distance < exit_lod1 时切回 LOD0。
    ///
    /// 恒满足 `exit_lod1 < enter_lod1`（带宽区间防抖）；由 [`LodSelector::new`]
    /// 以 `enter / bandwidth_ratio` 派生。
    pub exit_lod1: f32,
}

impl LodSelector {
    /// 由降级阈值与带宽比构造（`exit_lod1 = enter_lod1 / bandwidth_ratio`）。
    ///
    /// # Panics
    ///
    /// - `enter_lod1 <= 0`（距离阈值必须为正）；
    /// - `bandwidth_ratio <= 1.0`（必须严格大于 1 才能保证 `exit < enter`
    ///   的带宽区间成立）。
    pub fn new(enter_lod1: f32, bandwidth_ratio: f32) -> Self {
        assert!(enter_lod1 > 0.0, "enter_lod1 必须为正，实测 {enter_lod1}");
        assert!(
            bandwidth_ratio > 1.0,
            "bandwidth_ratio 必须大于 1（保证 exit < enter 带宽区间），实测 {bandwidth_ratio}"
        );
        Self {
            enter_lod1,
            exit_lod1: enter_lod1 / bandwidth_ratio,
        }
    }

    /// 瞬时选择（无 hysteresis）：`distance > enter_lod1` → LOD1，否则 LOD0。
    ///
    /// 供首次选择 / 独立查询使用；不消费当前级、不依赖历史。
    #[inline]
    pub fn select_instant(&self, distance: f32) -> LodLevel {
        if distance > self.enter_lod1 {
            LodLevel::Lod1
        } else {
            LodLevel::Lod0
        }
    }

    /// 状态机选择：结合当前级别做 hysteresis。
    ///
    /// - current = Lod0：`distance > enter_lod1` → Lod1，否则保持 Lod0；
    /// - current = Lod1：`distance < exit_lod1` → Lod0，否则保持 Lod1；
    /// - 带宽区间 `[exit_lod1, enter_lod1]` 内恒保持 current（防抖）。
    ///
    /// 首次选择请把 current 置 Lod0（与 [`LodSelector::select_instant`] 等价，
    /// 按瞬时规则落定，不引入振荡）。
    #[inline]
    pub fn select(&self, current: LodLevel, distance: f32) -> LodLevel {
        match current {
            LodLevel::Lod0 => {
                if distance > self.enter_lod1 {
                    LodLevel::Lod1
                } else {
                    LodLevel::Lod0
                }
            }
            LodLevel::Lod1 => {
                if distance < self.exit_lod1 {
                    LodLevel::Lod0
                } else {
                    LodLevel::Lod1
                }
            }
        }
    }
}

/// merge 区域中心（世界坐标）：区域原点 + 半边长。
///
/// `merge_region * voxels_axis` 为区域原点，`voxels_axis / 2` 为半边长。
/// `voxels_axis` 传 LOD0 profile 的 `voxels_axis()` 即得**世界坐标**中心，
/// 与 LOD 无关（LOD1 模型坐标 ×2 后中心同值）；负区域正确（算术右移
/// floor 语义下 `region * voxels_axis` 即区域原点）。
#[inline]
pub fn region_center(merge_region: I3, voxels_axis: u32) -> [f32; 3] {
    let side = voxels_axis as f32;
    let half = side * 0.5;
    [
        merge_region.x as f32 * side + half,
        merge_region.y as f32 * side + half,
        merge_region.z as f32 * side + half,
    ]
}

/// 两点欧氏距离（f32，无 glam 依赖）。
#[inline]
pub fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[cfg(test)]
mod tests;
