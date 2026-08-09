//! CPU/WGSL 共享的 POD ABI（Phase C 第二切片）。
//!
//! 三个 `#[repr(C)]` + `bytemuck::Pod` 布局（矩形记录 [`RecordWords`] 直接
//! 复用 `voxel::surface_ir` 的 POD，不在此重复定义），与 WGSL `struct`
//! 一一对应。
//! 遵循 PLAN §9.1：GPU ABI 只用标量（`u32`/`f32`）与定长数组，**不用**
//! `vec3`/`vec2`，避免 WGSL 的 16 字节 `vec3` 对齐差异。
//!
//! | 类型 | size | align | 与 WGSL 的对应 |
//! |---|---|---|---|
//! | [`RecordWords`]（`voxel::surface_ir`） | 8 | 4 | 矩形记录 64 位位段的两个 `u32` |
//! | [`GpuTemplateVertex`] | 36 | 4 | 模板网格顶点（位置/法线/UV/材质） |
//! | [`EntityTransformUniform`] | 80 | 4 | 实体变换 + profile 缩放 uniform |
//! | [`DrawIndirectArgs`] | 16 | 4 | `draw_indirect` 契约四字段 |
//!
//! 布局由编译期断言（[`std::mem::size_of`]/[`std::mem::align_of`]/
//! [`std::mem::offset_of!`]）锁定，不依赖手写字节数。

use voxel::surface_ir::RecordWords;

use crate::cpu::template_mesh::TemplateVertex;

/// 模板网格顶点（GPU 布局；CPU 侧为 [`TemplateVertex`]）。
///
/// `material` 用 `u32`（CPU 侧 `u8`），转换无损（`u8 → u32` 零扩展）。
/// `position`/`normal`/`uv` 保持 CPU 侧的 `[f32; N]` 数组布局，避免 WGSL
/// `vec3` 16 字节对齐差异（PLAN §9.1）。
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuTemplateVertex {
    /// 区域局部坐标（f32 体素单位）。
    pub position: [f32; 3],
    /// 单位法线（外向）。
    pub normal: [f32; 3],
    /// 切向投影 UV。
    pub uv: [f32; 2],
    /// 材质号（`MergeKeyId` 低 8 位，零扩展）。
    pub material: u32,
}

impl From<&TemplateVertex> for GpuTemplateVertex {
    #[inline]
    fn from(v: &TemplateVertex) -> Self {
        Self {
            position: v.position,
            normal: v.normal,
            uv: v.uv,
            material: v.material as u32,
        }
    }
}

/// 实体变换 uniform：变换矩阵 + profile 缩放。
///
/// `transform` 为实体（区域）变换矩阵；`profile_scale` 为区域边长缩放
/// （`[voxels_axis, voxels_axis, voxels_axis, 1]` 形式的 vec4，未用分量填 0）。
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EntityTransformUniform {
    /// 变换矩阵（行主序，4×4 f32）。
    pub transform: [[f32; 4]; 4],
    /// profile 缩放（vec4）。
    pub profile_scale: [f32; 4],
}

/// 间接绘制参数（`draw_indirect` 契约四字段，wgpu 30 无现成缓存结构）。
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrawIndirectArgs {
    /// 顶点数。
    pub vertex_count: u32,
    /// 实例数。
    pub instance_count: u32,
    /// 首顶点索引。
    pub first_vertex: u32,
    /// 首实例索引。
    pub first_instance: u32,
}

// ---------------------------------------------------------------------------
// 编译期布局锁定：size/align/offset 全部用 std::mem 实测，不写死字节数以外
// 的任何假设。任何字段顺序/类型改动都会在这里编译失败。
// ---------------------------------------------------------------------------

const _: () = {
    // 全部用完全限定路径（const 块内不用 use 导入宏，避免歧义）。
    // 矩形记录 POD（voxel::surface_ir::RecordWords，8B/4 对齐）的消费契约：
    // voxel 侧已有 size/align 编译期断言，此处渲染侧再锁定，防跨 crate 漂移。
    assert!(std::mem::size_of::<RecordWords>() == 8);
    assert!(std::mem::align_of::<RecordWords>() == 4);
    assert!(std::mem::offset_of!(RecordWords, lo) == 0);
    assert!(std::mem::offset_of!(RecordWords, hi) == 4);

    // 12（position）+ 12（normal）+ 8（uv）+ 4（material）= 36，align 4 → 无尾填充。
    assert!(std::mem::size_of::<GpuTemplateVertex>() == 36);
    assert!(std::mem::align_of::<GpuTemplateVertex>() == 4);
    assert!(std::mem::offset_of!(GpuTemplateVertex, position) == 0);
    assert!(std::mem::offset_of!(GpuTemplateVertex, normal) == 12);
    assert!(std::mem::offset_of!(GpuTemplateVertex, uv) == 24);
    assert!(std::mem::offset_of!(GpuTemplateVertex, material) == 32);

    assert!(std::mem::size_of::<EntityTransformUniform>() == 80);
    assert!(std::mem::align_of::<EntityTransformUniform>() == 4);
    assert!(std::mem::offset_of!(EntityTransformUniform, transform) == 0);
    assert!(std::mem::offset_of!(EntityTransformUniform, profile_scale) == 64);

    assert!(std::mem::size_of::<DrawIndirectArgs>() == 16);
    assert!(std::mem::align_of::<DrawIndirectArgs>() == 4);
    assert!(std::mem::offset_of!(DrawIndirectArgs, vertex_count) == 0);
    assert!(std::mem::offset_of!(DrawIndirectArgs, instance_count) == 4);
    assert!(std::mem::offset_of!(DrawIndirectArgs, first_vertex) == 8);
    assert!(std::mem::offset_of!(DrawIndirectArgs, first_instance) == 12);
};

#[cfg(test)]
mod tests {
    use super::*;
    // MergeKeyId 在 codec.rs 定义但未从 surface_ir 根 re-export，走 codec 路径。
    use voxel::surface_ir::codec::MergeKeyId;
    use voxel::surface_ir::{SurfaceFamily, SurfaceRecord};
    use voxel::MergeProfile;

    /// 布局断言（与编译期 const 断言同值；此处输出可读）。
    #[test]
    fn pod_layouts_are_locked() {
        // 矩形记录 POD（voxel::surface_ir::RecordWords）消费契约再锁定。
        assert_eq!(std::mem::size_of::<RecordWords>(), 8);
        assert_eq!(std::mem::align_of::<RecordWords>(), 4);
        assert_eq!(std::mem::offset_of!(RecordWords, lo), 0);
        assert_eq!(std::mem::offset_of!(RecordWords, hi), 4);

        assert_eq!(std::mem::size_of::<GpuTemplateVertex>(), 36);
        assert_eq!(std::mem::align_of::<GpuTemplateVertex>(), 4);
        assert_eq!(std::mem::offset_of!(GpuTemplateVertex, position), 0);
        assert_eq!(std::mem::offset_of!(GpuTemplateVertex, normal), 12);
        assert_eq!(std::mem::offset_of!(GpuTemplateVertex, uv), 24);
        assert_eq!(std::mem::offset_of!(GpuTemplateVertex, material), 32);

        assert_eq!(std::mem::size_of::<EntityTransformUniform>(), 80);
        assert_eq!(std::mem::align_of::<EntityTransformUniform>(), 4);
        assert_eq!(std::mem::offset_of!(EntityTransformUniform, transform), 0);
        assert_eq!(
            std::mem::offset_of!(EntityTransformUniform, profile_scale),
            64
        );

        assert_eq!(std::mem::size_of::<DrawIndirectArgs>(), 16);
        assert_eq!(std::mem::align_of::<DrawIndirectArgs>(), 4);
        assert_eq!(std::mem::offset_of!(DrawIndirectArgs, vertex_count), 0);
        assert_eq!(std::mem::offset_of!(DrawIndirectArgs, instance_count), 4);
        assert_eq!(std::mem::offset_of!(DrawIndirectArgs, first_vertex), 8);
        assert_eq!(std::mem::offset_of!(DrawIndirectArgs, first_instance), 12);
    }

    /// `SurfaceRecord::encode(profile)` → [`RecordWords`] → 字节（小端）→
    /// decode 回同记录。四档 profile 参数化，每档覆盖轴向面（下缘/上缘层）
    /// 与斜面族样本，key 覆盖高低 16 位。
    #[test]
    fn record_words_roundtrip_across_profiles() {
        for profile in [
            MergeProfile::Profile32,
            MergeProfile::Profile64,
            MergeProfile::Profile128,
            MergeProfile::Profile256,
        ] {
            let axis = profile.voxels_axis();
            let samples = [
                // 轴向面 +X：下缘层（layer=0）、全宽条带。
                SurfaceRecord {
                    family: SurfaceFamily::PosX,
                    layer: 0,
                    row: 0,
                    start: 0,
                    width: axis,
                    height: 1,
                    key: MergeKeyId(0x1234),
                },
                // 轴向面 +Z：上缘层（layer=voxels_axis）、角落单格、key 高 16 位。
                SurfaceRecord {
                    family: SurfaceFamily::PosZ,
                    layer: axis as i16,
                    row: axis - 1,
                    start: axis - 1,
                    width: 1,
                    height: 1,
                    key: MergeKeyId(0xFEDC),
                },
                // 斜面族（family 6）：全宽条带，覆盖层偏置编码路径。
                SurfaceRecord {
                    family: SurfaceFamily::SlopeUpXPos,
                    layer: 0,
                    row: 0,
                    start: 0,
                    width: axis,
                    height: 1,
                    key: MergeKeyId(0x00FF),
                },
            ];
            for record in samples {
                let words = record.encode(profile).expect("合法记录必须可编码");
                // 字节级往返：POD 按 8 字节小端拷贝无损。
                let bytes = bytemuck::bytes_of(&words);
                let words_again: &RecordWords = bytemuck::from_bytes(bytes);
                let decoded = SurfaceRecord::decode(*words_again, profile)
                    .expect("字节往返后必须可解码");
                assert_eq!(decoded, record, "profile={profile:?} 下 roundtrip 失败");
            }
        }
    }

    /// [`TemplateVertex`] → [`GpuTemplateVertex`] 字段一致（material u8→u32 无损）。
    #[test]
    fn template_vertex_gpu_conversion_is_lossless() {
        let tv = TemplateVertex {
            position: [1.5, -2.0, 3.25],
            normal: [0.0, 1.0, 0.0],
            uv: [0.5, 0.75],
            material: 255,
        };
        let gv = GpuTemplateVertex::from(&tv);
        assert_eq!(gv.position, tv.position);
        assert_eq!(gv.normal, tv.normal);
        assert_eq!(gv.uv, tv.uv);
        assert_eq!(gv.material, 255u32);
    }
}
