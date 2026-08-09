//! 14 个表面族与固定坐标映射。
//!
//! 族编号（[`SurfaceFamily`]）是规范顺序的一部分：6 个轴向完整格面在前，
//! 8 个 45 度斜面在后。CPU 与 GPU 都使用显式族参数表，不依赖 Rust `enum`
//! 排列。
//!
//! ## 轴向面（family `0..6`）
//!
//! 与 voxel 的 6 面位约定一致（[`crate::FACE_NEG_X`]..[`crate::FACE_POS_Z`]）：
//! `layer` 为有符号层常数，沿法线轴取值 `[0, REGION_VOXELS]`，正方向面层 =
//! 体素层 + 1（面落在体素上缘）。
//!
//! ## 斜面族（family `6..14`）
//!
//! 4 个水平朝向（±X/±Y）× `Up`/`Down` 的 45 度斜面。斜面层使用**族相关的
//! 有符号编码**——任何把斜面方程常数直接转 `u16` 的写法都应在 code review
//! 中拒绝。族对 `Row`/`Column` 的含义由 [`PlaneMapping::u_axis`]/
//! [`PlaneMapping::v_axis`] 给出，不能由调用方自行约定。

use crate::consts::{AXIS_X, AXIS_Y, AXIS_Z, DefaultRegionProfile, MergeProfile, RegionProfile};

/// 14 个表面族。族编号是规范顺序的一部分，不依赖枚举排列。
///
/// 前 6 个为轴向完整格面；后 8 个为 4 水平朝向 × `Up`/`Down` 的 45 度斜面。
/// 外凸角/内凹角不是额外族——它们由两个或多个斜面模板面组合，通过
/// [`crate::surface_ir::TemplateInstance`] 保存形状特有的面掩码。
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum SurfaceFamily {
    /// -X 轴向面。
    NegX = 0,
    /// +X 轴向面。
    PosX = 1,
    /// -Y 轴向面。
    NegY = 2,
    /// +Y 轴向面。
    PosY = 3,
    /// -Z 轴向面。
    NegZ = 4,
    /// +Z 轴向面。
    PosZ = 5,
    /// 斜面朝上、低侧 +X。
    SlopeUpXPos = 6,
    /// 斜面朝上、低侧 -X。
    SlopeUpXNeg = 7,
    /// 斜面朝上、低侧 +Y。
    SlopeUpYPos = 8,
    /// 斜面朝上、低侧 -Y。
    SlopeUpYNeg = 9,
    /// 斜面朝下、低侧 +X。
    SlopeDownXPos = 10,
    /// 斜面朝下、低侧 -X。
    SlopeDownXNeg = 11,
    /// 斜面朝下、低侧 +Y。
    SlopeDownYPos = 12,
    /// 斜面朝下、低侧 -Y。
    SlopeDownYNeg = 13,
}

/// 最大区域域（256³）的每轴体素数：`FAMILY_MAPPINGS` 静态表按该最大域定义
/// 层范围（`layer_max = REGION_VOXELS`）。按 profile 的收窄在
/// [`PlaneMapping::layer_max_in`] / [`PlaneMapping::valid_layer_in`] 中判定，
/// 不在此表内做 profile 分支。
const REGION_VOXELS: i16 = <DefaultRegionProfile as RegionProfile>::VOXELS_AXIS as i16;

// 表面族总数（轴向 6 + 斜面 8）。
pub const SURFACE_FAMILY_COUNT: usize = 14;

/// 平面映射：族固定的坐标轴与层范围。
///
/// - `normal_axis`：法线轴（0=X、1=Y、2=Z）。
/// - `u_axis` / `v_axis`：平面内切向轴（贪婪合并矩形的行/列方向）。
/// - `layer_bias`：族相关偏置，把斜面方程常数映射为有符号 `layer_code`。
/// - `layer_min` / `layer_max`：合法层闭区间（族相关）。`layer_max` 按
///   **最大区域域（256³）**定义；具体 profile 下的上界用
///   [`PlaneMapping::layer_max_in`] 收窄。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlaneMapping {
    /// 法线轴（0/1/2）。
    pub normal_axis: u8,
    /// 平面内行轴（u 轴，0/1/2）。
    pub u_axis: u8,
    /// 平面内列轴（v 轴，0/1/2）。
    pub v_axis: u8,
    /// 把有符号层映射为非负 `layer_code` 的偏置。
    pub layer_bias: i16,
    /// 合法层最小值（含，族相关）。
    pub layer_min: i16,
    /// 合法层最大值（含，族相关；最大区域域 256³ 下的上界）。
    pub layer_max: i16,
}

impl PlaneMapping {
    /// 该族在给定区域边长下的合法层闭区间上界（`layer_max` 收窄到
    /// `voxels_axis`；轴向面正方向面层可落到该上界）。
    #[inline]
    pub fn layer_max_in(self, voxels_axis: i16) -> i16 {
        self.layer_max.min(voxels_axis)
    }

    /// 层是否在该族于给定区域边长下的合法闭区间内（轴向族层 ∈
    /// `[layer_min, voxels_axis]`，斜面族同理按 `layer_min`/`layer_max`
    /// 收窄到 `voxels_axis`）。
    #[inline]
    pub fn valid_layer_in(self, layer: i16, voxels_axis: i16) -> bool {
        layer >= self.layer_min && layer <= self.layer_max_in(voxels_axis)
    }
}

/// 平面单元坐标（层 + 平面内 row/column）。
///
/// `layer` 是族相关的有符号编码；`row` / `column` 是平面内局部体素坐标，
/// 半开区间 `[0, REGION_VOXELS)`。轴向面：`layer` = 法线轴层；斜面：
/// `layer` = 族相关偏置后的层常数（见 [`PlaneMapping::layer_bias`]）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlaneCell {
    /// 层（族相关有符号编码）。
    pub layer: i16,
    /// 平面内行坐标（`u` 轴）。
    pub row: u16,
    /// 平面内列坐标（`v` 轴）。
    pub column: u16,
}

/// 表面族信息：固定坐标映射与投影规则。
///
/// 每个 [`SurfaceFamily`] 实现本 trait，给出 [`PlaneMapping`]、平面投影与
/// 层合法性检查。**斜面方程常数不得**直接转 `u16`——必须经过
/// [`PlaneMapping::layer_bias`] 偏置。
pub trait SurfaceFamilyInfo {
    /// 本族的固定映射。
    fn mapping(self) -> PlaneMapping;
    /// 把体素坐标投影到平面单元（体素不在该族平面上、或平面内坐标/层
    /// 超出 `profile` 区域域时返回 `None`）。
    fn project(self, voxel: [i32; 3], profile: MergeProfile) -> Option<PlaneCell>;
    /// 层是否在该族合法范围内（按**最大区域域** 256³ 判定；profile 收窄见
    /// [`PlaneMapping::valid_layer_in`]）。
    fn valid_layer(self, layer: i16) -> bool;
}

impl SurfaceFamily {
    /// 族编号（`u8` 规范序，`0..SURFACE_FAMILY_COUNT`）。
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// 族编号 → 族（非法编号返回 `None`）。
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::NegX),
            1 => Some(Self::PosX),
            2 => Some(Self::NegY),
            3 => Some(Self::PosY),
            4 => Some(Self::NegZ),
            5 => Some(Self::PosZ),
            6 => Some(Self::SlopeUpXPos),
            7 => Some(Self::SlopeUpXNeg),
            8 => Some(Self::SlopeUpYPos),
            9 => Some(Self::SlopeUpYNeg),
            10 => Some(Self::SlopeDownXPos),
            11 => Some(Self::SlopeDownXNeg),
            12 => Some(Self::SlopeDownYPos),
            13 => Some(Self::SlopeDownYNeg),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// 静态映射表：14 个族的固定坐标轴与层范围
// ---------------------------------------------------------------------------

/// 14 个族的 [`PlaneMapping`] 静态表（按 [`SurfaceFamily`] 规范序排列）。
///
/// 轴向面：`normal_axis` = 法线轴，`u`/`v` = 另两轴的法线无关切向，层偏置 0，
/// 层范围 `[0, REGION_VOXELS]`（正方向面层可落到 REGION_VOXELS，对应体素上缘）。
/// 斜面族：层偏置为族相关常量，层范围目前按最大域 `REGION_VOXELS`（256³）
/// 量级给出；精确斜面层映射在 Phase 1 续期由模板几何决定，不在此表内固化
/// 数学公式。
///
/// `layer_max` 语义 = **最大区域域（256³）下的上界**；按 profile 的收窄在
/// [`PlaneMapping::valid_layer_in`]（轴向族层 ∈ `[layer_min, voxels_axis]`，
/// 斜面族同理按其 `layer_min`/`layer_max` 收窄到 `voxels_axis`）判定。
///
/// 注意：层范围是**区域级体素层**，不是区块内层（区块内层见 [`crate::consts::BLOCK_SIZE`]）。
pub const FAMILY_MAPPINGS: [PlaneMapping; SURFACE_FAMILY_COUNT] = [
    // 0 NegX：法线 -X，u=Y、v=Z。
    PlaneMapping {
        normal_axis: AXIS_X as u8,
        u_axis: AXIS_Y as u8,
        v_axis: AXIS_Z as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
    // 1 PosX：法线 +X，u=Y、v=Z。
    PlaneMapping {
        normal_axis: AXIS_X as u8,
        u_axis: AXIS_Y as u8,
        v_axis: AXIS_Z as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
    // 2 NegY：法线 -Y，u=X、v=Z。
    PlaneMapping {
        normal_axis: AXIS_Y as u8,
        u_axis: AXIS_X as u8,
        v_axis: AXIS_Z as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
    // 3 PosY：法线 +Y，u=X、v=Z。
    PlaneMapping {
        normal_axis: AXIS_Y as u8,
        u_axis: AXIS_X as u8,
        v_axis: AXIS_Z as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
    // 4 NegZ：法线 -Z，u=X、v=Y。
    PlaneMapping {
        normal_axis: AXIS_Z as u8,
        u_axis: AXIS_X as u8,
        v_axis: AXIS_Y as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
    // 5 PosZ：法线 +Z，u=X、v=Y。
    PlaneMapping {
        normal_axis: AXIS_Z as u8,
        u_axis: AXIS_X as u8,
        v_axis: AXIS_Y as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
    // 6..9 SlopeUp*：斜面朝上，层常数来自斜面方程；Phase 1 续期确定偏置。
    PlaneMapping {
        normal_axis: AXIS_Z as u8,
        u_axis: AXIS_X as u8,
        v_axis: AXIS_Y as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
    PlaneMapping {
        normal_axis: AXIS_Z as u8,
        u_axis: AXIS_X as u8,
        v_axis: AXIS_Y as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
    PlaneMapping {
        normal_axis: AXIS_Z as u8,
        u_axis: AXIS_X as u8,
        v_axis: AXIS_Y as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
    PlaneMapping {
        normal_axis: AXIS_Z as u8,
        u_axis: AXIS_X as u8,
        v_axis: AXIS_Y as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
    // 10..13 SlopeDown*：斜面朝下，同上。
    PlaneMapping {
        normal_axis: AXIS_Z as u8,
        u_axis: AXIS_X as u8,
        v_axis: AXIS_Y as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
    PlaneMapping {
        normal_axis: AXIS_Z as u8,
        u_axis: AXIS_X as u8,
        v_axis: AXIS_Y as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
    PlaneMapping {
        normal_axis: AXIS_Z as u8,
        u_axis: AXIS_X as u8,
        v_axis: AXIS_Y as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
    PlaneMapping {
        normal_axis: AXIS_Z as u8,
        u_axis: AXIS_X as u8,
        v_axis: AXIS_Y as u8,
        layer_bias: 0,
        layer_min: 0,
        layer_max: REGION_VOXELS,
    },
];

impl SurfaceFamilyInfo for SurfaceFamily {
    #[inline]
    fn mapping(self) -> PlaneMapping {
        FAMILY_MAPPINGS[self as usize]
    }

    fn project(self, voxel: [i32; 3], profile: MergeProfile) -> Option<PlaneCell> {
        let m = self.mapping();
        let axis = profile.voxels_axis() as i32;
        // 体素坐标必须落在 profile 区域内（半开 `[0, voxels_axis)`）。平面内
        // 切向坐标（u/v）与法线轴坐标都须在域内；法线轴坐标的域检查先于层
        // 编码——面层域 `[0, voxels_axis]` 是体素域 `[0, voxels_axis)` 的扩展
        // （正方向面层 = 体素层 + 1，上缘层 `voxels_axis` 合法），不能替代
        // 体素坐标自身的域校验。
        let u = voxel[m.u_axis as usize];
        let v = voxel[m.v_axis as usize];
        let n = voxel[m.normal_axis as usize];
        if u < 0 || u >= axis || v < 0 || v >= axis || n < 0 || n >= axis {
            return None;
        }
        let layer = self.encode_axis_layer(n as i16, axis as i16).ok()?;
        Some(PlaneCell {
            layer,
            row: u as u16,
            column: v as u16,
        })
    }

    #[inline]
    fn valid_layer(self, layer: i16) -> bool {
        // 静态表按最大域（REGION_VOXELS）定义；profile 收窄见
        // [`PlaneMapping::valid_layer_in`]。
        self.mapping().valid_layer_in(layer, REGION_VOXELS)
    }
}

impl SurfaceFamily {
    /// 轴向面：把体素层常数编码为合法 layer（正方向面 +1）。
    ///
    /// 斜面族目前直接返回体素层（Phase 1 续期由模板几何决定精确偏置）。
    /// 层合法性按给定区域边长（`voxels_axis`）判定。返回 `Err` 表示层超出
    /// 族在该区域边长下的合法范围。
    #[inline]
    fn encode_axis_layer(
        self,
        voxel_layer: i16,
        voxels_axis: i16,
    ) -> Result<i16, RecordLayerError> {
        let m = self.mapping();
        let layer = match self {
            Self::PosX | Self::PosY | Self::PosZ => voxel_layer + 1,
            _ => voxel_layer,
        };
        if !m.valid_layer_in(layer, voxels_axis) {
            return Err(RecordLayerError::OutOfRange);
        }
        Ok(layer)
    }
}

/// 层编码错误（族相关，由 [`SurfaceFamilyInfo`] 内部使用）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RecordLayerError {
    /// 层超出族合法范围。
    OutOfRange,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn family_count_is_fourteen() {
        assert_eq!(SURFACE_FAMILY_COUNT, 14);
        assert_eq!(SurfaceFamily::from_u8(14), None);
        for i in 0..SURFACE_FAMILY_COUNT as u8 {
            assert!(SurfaceFamily::from_u8(i).is_some(), "族 {i} 应存在");
        }
    }

    #[test]
    fn family_roundtrip() {
        for f in 0..SURFACE_FAMILY_COUNT as u8 {
            let family = SurfaceFamily::from_u8(f).unwrap();
            assert_eq!(family.as_u8(), f, "族 {f} roundtrip 失败");
        }
    }

    #[test]
    fn axial_mapping_axes_are_distinct() {
        for f in [
            SurfaceFamily::NegX,
            SurfaceFamily::PosX,
            SurfaceFamily::NegY,
            SurfaceFamily::PosY,
            SurfaceFamily::NegZ,
            SurfaceFamily::PosZ,
        ] {
            let m = f.mapping();
            assert_ne!(m.normal_axis, m.u_axis, "{f:?} normal==u");
            assert_ne!(m.normal_axis, m.v_axis, "{f:?} normal==v");
            assert_ne!(m.u_axis, m.v_axis, "{f:?} u==v");
            assert!(m.layer_bias == 0, "{f:?} 轴向面 bias 应为 0");
        }
    }

    #[test]
    fn pos_face_layer_is_voxel_plus_one() {
        use crate::consts::MergeProfile;
        let profile = MergeProfile::Profile256;
        // +X 面：体素层 0 → 面层 1（落在体素上缘）。
        let cell = SurfaceFamily::PosX.project([0, 5, 7], profile).unwrap();
        assert_eq!(cell.layer, 1);
        assert_eq!(cell.row, 5);
        assert_eq!(cell.column, 7);
        // -X 面：体素层 0 → 面层 0。
        let cell = SurfaceFamily::NegX.project([0, 5, 7], profile).unwrap();
        assert_eq!(cell.layer, 0);
    }

    #[test]
    fn axial_layer_out_of_range_rejected() {
        // 体素层 REGION_VOXELS → +Z 面层 REGION_VOXELS + 1，超出 [0, REGION_VOXELS]。
        assert!(!SurfaceFamily::PosZ.valid_layer(REGION_VOXELS + 1));
        // 负层被拒。
        assert!(!SurfaceFamily::NegX.valid_layer(-1));
    }

    /// 层域按 profile 收窄：轴向族层 ∈ [layer_min, voxels_axis]，斜面族同理；
    /// 负层在所有 profile 下均拒绝。
    #[test]
    fn layer_domain_narrows_by_profile() {
        use crate::consts::MergeProfile;
        for f in 0..SURFACE_FAMILY_COUNT as u8 {
            let family = SurfaceFamily::from_u8(f).unwrap();
            let m = family.mapping();
            for profile in [
                MergeProfile::Profile32,
                MergeProfile::Profile64,
                MergeProfile::Profile128,
                MergeProfile::Profile256,
            ] {
                let axis = profile.voxels_axis() as i16;
                let max = m.layer_max_in(axis);
                // 下界含（轴向族 0；斜面族按表）。
                assert!(
                    m.valid_layer_in(m.layer_min, axis),
                    "{family:?}@{profile:?} 下界层应合法"
                );
                // 上界 = layer_max 收窄到 axis。
                assert!(
                    m.valid_layer_in(max, axis),
                    "{family:?}@{profile:?} 上界层应合法"
                );
                // 超上界拒绝。
                assert!(
                    !m.valid_layer_in(max + 1, axis),
                    "{family:?}@{profile:?} 超上界应拒绝"
                );
                // 负层拒绝。
                assert!(
                    !m.valid_layer_in(m.layer_min - 1, axis),
                    "{family:?}@{profile:?} 负层应拒绝"
                );
                // 各 profile 下同一最大域层常量一致。
                assert_eq!(family.mapping().layer_max, REGION_VOXELS);
            }
            // 最大域（256）下 valid_layer 与 valid_layer_in 一致。
            assert!(family.valid_layer(m.layer_min));
            assert!(family.valid_layer(m.layer_max));
            assert!(!family.valid_layer(m.layer_min - 1));
        }
    }

    /// `project` 按 profile 拒绝平面外坐标：平面内坐标/法线层超出区域域 →
    /// `None`。
    #[test]
    fn project_rejects_out_of_domain_coordinates() {
        use crate::consts::MergeProfile;
        // PosX：u=Y、v=Z；Profile32 下平面内坐标 ≥ 32 拒绝。
        assert!(SurfaceFamily::PosX
            .project([0, 32, 0], MergeProfile::Profile32)
            .is_none());
        assert!(SurfaceFamily::PosX
            .project([0, 0, 32], MergeProfile::Profile32)
            .is_none());
        // 平面内负坐标拒绝。
        assert!(SurfaceFamily::PosX
            .project([0, -1, 0], MergeProfile::Profile32)
            .is_none());
        // 法线轴体素坐标越域：体素层 32 越出 voxel 域 `[0, 32)`。+X 面会
        // 编码为面层 33 > 32；-X 面编码为面层 32 恰在面层域上界（32 == 32），
        // 但体素坐标本身已越域，同样拒绝。
        assert!(SurfaceFamily::PosX
            .project([32, 0, 0], MergeProfile::Profile32)
            .is_none());
        assert!(SurfaceFamily::NegX
            .project([32, 0, 0], MergeProfile::Profile32)
            .is_none());
        // Profile256 下同坐标在域内。
        assert!(SurfaceFamily::PosX
            .project([0, 32, 0], MergeProfile::Profile256)
            .is_some());
    }
}
