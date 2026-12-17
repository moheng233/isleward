//! 模板实例：半格三角面、角形面与无法表达为完整连续格面的几何入口。
//!
//! 这些形状不进入 [`crate::surface_ir::codec::SurfaceRecord`] 的连续矩形
//! 路径，而由独立的模板池承载（PLAN §5.4）。模板排序固定为
//! `template_id -> position.z -> position.y -> position.x -> key`，**不使用**
//! `HashMap` 迭代顺序。
//!
//! 完整格面与半格模板面互不重复：可见性由形状模板与邻接覆盖关系共同决定，
//! 不能只复制 `Shape::faces`（PLAN §7.2 第 5 步）。
//!
//! ## 互补半格升整格（PLAN §5.4、§7.2 第 5 步）
//!
//! 两个半格三角面在接触面上互补为完整矩形时（遮挡判定为
//! [`FaceOcclusion::Complementary`]），可把两个模板合并为一个完整连续格面。
//! **升整格不是默认行为**：两侧合并键必须在材质、渲染类、纹理/采样/几何
//! 标志上全部匹配（[`complementary_can_upgrade`]）——否则保留为两个模板。

use crate::shape::FaceOcclusion;
use crate::surface_ir::codec::{MergeKey, MergeKeyId};

/// 模板实例（半格/角形/不可连续化面）。
///
/// 位置是**区域局部体素坐标**，范围 `0..profile.voxels_axis()`（区域 profile
/// 由调用方约束；本结构不内嵌 profile，避免渲染语义渗入 `voxel` 的存储层；
/// 四个 profile 下上界为 32/64/128/256，u16 坐标 ABI 不变）。
/// `visible_face_mask` 由形状模板与邻接覆盖关系共同决定。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TemplateInstance {
    /// 模板 ID（形状 → 模板映射的稳定 ID）。
    pub template_id: u16,
    /// 几何编号（`0..SHAPE_COUNT`，见 [`crate::Shape`]）。
    pub shape: u8,
    /// 形状局部可见面掩码：6 个轴向槽和至多 2 个非轴面槽。
    pub visible_face_mask: u16,
    /// 区域局部体素坐标 `[0, REGION_VOXELS]`。
    pub position: [u16; 3],
    /// 批内合并键 ID。
    pub key: MergeKeyId,
    /// 模板标志位（互补半格升整格、纹理补丁等，PLAN §5.4）。
    pub flags: u16,
}

impl TemplateInstance {
    /// 模板排序键（固定：`template_id -> z -> y -> x -> key`）。
    ///
    /// 用于把模板序列稳定化——`HashMap` 迭代顺序不可参与排序（PLAN §5.4
    /// 不可妥协点）。
    #[inline]
    pub fn sort_key(self) -> (u16, u16, u16, u16, u16) {
        (
            self.template_id,
            self.position[2],
            self.position[1],
            self.position[0],
            self.key.0,
        )
    }
}

/// 两个互补半格是否可以升整格（PLAN §7.2 第 5 步）。
///
/// 条件（全部满足才可升）：
///
/// 1. 两侧遮挡判定都是 [`FaceOcclusion::Complementary`]（接触面上半格互补、
///    无正面积重叠且并集完整）。
/// 2. 两侧合并键兼容：材质、渲染类、纹理模式/标志、采样标志、几何标志全部
///    一致（[`MergeKey::complementary_compatible`]）。
///
/// 升整格只改变表达形式（两个模板 → 一个完整矩形），不改变覆盖与字段；
/// 不兼容时保留两个模板面，仍是正确几何。
#[inline]
pub fn complementary_can_upgrade(
    a_occlusion: FaceOcclusion,
    b_occlusion: FaceOcclusion,
    a_key: MergeKey,
    b_key: MergeKey,
) -> bool {
    matches!(a_occlusion, FaceOcclusion::Complementary)
        && matches!(b_occlusion, FaceOcclusion::Complementary)
        && a_key.complementary_compatible(b_key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sort_key_is_template_then_z_y_x_key() {
        let a = TemplateInstance {
            template_id: 1,
            shape: 0,
            visible_face_mask: 0,
            position: [1, 2, 3],
            key: MergeKeyId(7),
            flags: 0,
        };
        let b = TemplateInstance {
            template_id: 1,
            shape: 0,
            visible_face_mask: 0,
            position: [1, 2, 4],
            key: MergeKeyId(7),
            flags: 0,
        };
        // b 的 z 更大 → a < b。
        assert!(a.sort_key() < b.sort_key());
        // 相同位置不同 template_id 也按 template_id 排序。
        let c = TemplateInstance {
            template_id: 0,
            ..b
        };
        assert!(c.sort_key() < b.sort_key());
    }

    #[test]
    fn complementary_half_faces_upgrade_only_when_compatible() {
        use crate::shape::FaceOcclusion::Complementary;
        use crate::surface_ir::codec::RenderClass;
        let a_key = MergeKey {
            material: 5,
            render_class: RenderClass::Opaque,
            family_variant: 0,
            uv_mode: 0,
            uv_flags: 0,
            geometry_flags: 0,
            sample_flags: 0,
        };
        // 两侧互补 + 键全匹配 → 可升整格。
        assert!(complementary_can_upgrade(
            Complementary,
            Complementary,
            a_key,
            a_key
        ));
        // 材质不同 → 不可升。
        let b_key = MergeKey {
            material: 6,
            ..a_key
        };
        assert!(!complementary_can_upgrade(
            Complementary,
            Complementary,
            a_key,
            b_key
        ));
        // 渲染类不同 → 不可升。
        let b_key = MergeKey {
            render_class: RenderClass::Masked,
            ..a_key
        };
        assert!(!complementary_can_upgrade(
            Complementary,
            Complementary,
            a_key,
            b_key
        ));
        // 采样标志不同 → 不可升。
        let b_key = MergeKey {
            sample_flags: 1,
            ..a_key
        };
        assert!(!complementary_can_upgrade(
            Complementary,
            Complementary,
            a_key,
            b_key
        ));
        // 几何标志不同 → 不可升。
        let b_key = MergeKey {
            geometry_flags: 1,
            ..a_key
        };
        assert!(!complementary_can_upgrade(
            Complementary,
            Complementary,
            a_key,
            b_key
        ));
        // 族内变体差异不阻碍升整格（互补半格两侧变体固有不同）。
        let b_key = MergeKey {
            family_variant: 3,
            ..a_key
        };
        assert!(complementary_can_upgrade(
            Complementary,
            Complementary,
            a_key,
            b_key
        ));
        // 一侧不是互补（部分覆盖/完整覆盖/无覆盖）→ 不可升。
        use crate::shape::FaceOcclusion::{Full, None as OccNone, Partial};
        assert!(!complementary_can_upgrade(
            Partial,
            Complementary,
            a_key,
            a_key
        ));
        assert!(!complementary_can_upgrade(
            Full,
            Complementary,
            a_key,
            a_key
        ));
        assert!(!complementary_can_upgrade(
            OccNone,
            Complementary,
            a_key,
            a_key
        ));
        assert!(!complementary_can_upgrade(
            Complementary,
            Partial,
            a_key,
            a_key
        ));
    }
}
