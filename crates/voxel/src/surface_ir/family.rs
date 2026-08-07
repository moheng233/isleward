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

use crate::consts::{AXIS_X, AXIS_Y, AXIS_Z, DefaultRegionProfile, RegionProfile};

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

/// 当前默认区域 profile 的每轴体素数（层合法上界）。
const REGION_VOXELS: i16 = <DefaultRegionProfile as RegionProfile>::VOXELS_AXIS as i16;

// 表面族总数（轴向 6 + 斜面 8）。
pub const SURFACE_FAMILY_COUNT: usize = 14;

/// 平面映射：族固定的坐标轴与层范围。
///
/// - `normal_axis`：法线轴（0=X、1=Y、2=Z）。
/// - `u_axis` / `v_axis`：平面内切向轴（贪婪合并矩形的行/列方向）。
/// - `layer_bias`：族相关偏置，把斜面方程常数映射为有符号 `layer_code`。
/// - `layer_min` / `layer_max`：合法层闭区间（族相关）。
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
    /// 合法层最大值（含，族相关）。
    pub layer_max: i16,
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
    /// 把体素坐标投影到平面单元（体素不在该族平面上时返回 `None`）。
    fn project(self, voxel: [i32; 3]) -> Option<PlaneCell>;
    /// 层是否在该族合法范围内。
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
/// 斜面族：层偏置为族相关常量，层范围目前按 `REGION_VOXELS` 量级给出；精确斜面
/// 层映射在 Phase 1 续期由模板几何决定，不在此表内固化数学公式。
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

    fn project(self, voxel: [i32; 3]) -> Option<PlaneCell> {
        let m = self.mapping();
        let layer = match m.normal_axis as usize {
            0 => {
                let n_axis = m.normal_axis as usize;
                let v = voxel[n_axis] as i16;
                self.encode_axis_layer(v).ok()?
            }
            1 => {
                let n_axis = m.normal_axis as usize;
                let v = voxel[n_axis] as i16;
                self.encode_axis_layer(v).ok()?
            }
            2 => {
                let n_axis = m.normal_axis as usize;
                let v = voxel[n_axis] as i16;
                self.encode_axis_layer(v).ok()?
            }
            _ => return None,
        };
        Some(PlaneCell {
            layer,
            row: voxel[m.u_axis as usize] as u16,
            column: voxel[m.v_axis as usize] as u16,
        })
    }

    #[inline]
    fn valid_layer(self, layer: i16) -> bool {
        let m = self.mapping();
        layer >= m.layer_min && layer <= m.layer_max
    }
}

impl SurfaceFamily {
    /// 轴向面：把体素层常数编码为合法 layer（正方向面 +1）。
    ///
    /// 斜面族目前直接返回体素层（Phase 1 续期由模板几何决定精确偏置）。
    /// 返回 `Err` 表示层超出族合法范围。
    #[inline]
    fn encode_axis_layer(self, voxel_layer: i16) -> Result<i16, RecordLayerError> {
        let m = self.mapping();
        let layer = match self {
            Self::PosX | Self::PosY | Self::PosZ => voxel_layer + 1,
            _ => voxel_layer,
        };
        if !(m.layer_min..=m.layer_max).contains(&layer) {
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
        // +X 面：体素层 0 → 面层 1（落在体素上缘）。
        let cell = SurfaceFamily::PosX.project([0, 5, 7]).unwrap();
        assert_eq!(cell.layer, 1);
        assert_eq!(cell.row, 5);
        assert_eq!(cell.column, 7);
        // -X 面：体素层 0 → 面层 0。
        let cell = SurfaceFamily::NegX.project([0, 5, 7]).unwrap();
        assert_eq!(cell.layer, 0);
    }

    #[test]
    fn axial_layer_out_of_range_rejected() {
        // 体素层 REGION_VOXELS → +Z 面层 REGION_VOXELS + 1，超出 [0, REGION_VOXELS]。
        assert!(!SurfaceFamily::PosZ.valid_layer(REGION_VOXELS + 1));
        // 负层被拒。
        assert!(!SurfaceFamily::NegX.valid_layer(-1));
    }
}
