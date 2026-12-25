use std::sync::LazyLock;

use glam::{Mat3, Vec3};

use crate::consts::*;
use crate::{Orientation, ShapeKind, geometry_frame, geometry_kind};

mod adjacency;
pub use adjacency::{ADJACENCY, FaceOcclusion, ShapeAdjacency};

mod template;
pub use template::{
    AxisCoverage, SHAPE_FACES, SHAPE_TEMPLATES, ShapeFaces, ShapeTemplate, TemplateSurface,
    TemplateTriangle,
};

macro_rules! define_shapes {
    ($($(#[$variant_doc:meta])* $shape:ident = $id:literal => $name:literal),+ $(,)?) => {
        /// 体素几何编号；同一几何可由多个语义姿态表示。
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        #[repr(u8)]
        pub enum Shape {
            $($(#[$variant_doc])* $shape = $id),+
        }

        impl Shape {
            const BY_ID: &'static [Self] = &[$(Self::$shape),+];

            pub const fn name(self) -> &'static str {
                match self { $(Self::$shape => $name),+ }
            }
        }
    };
}

define_shapes! {
    /// 空气（无面、无体积）。
    Air = 0 => "空气",
    /// 完整方块。
    Full = 1 => "完整方块",
    /// 斜坡朝上，低侧 +X。
    RampUpXPos = 2 => "斜坡朝上·低侧+X",
    /// 斜坡朝上，低侧 -X。
    RampUpXNeg = 3 => "斜坡朝上·低侧-X",
    /// 斜坡朝上，低侧 +Y。
    RampUpYPos = 4 => "斜坡朝上·低侧+Y",
    /// 斜坡朝上，低侧 -Y。
    RampUpYNeg = 5 => "斜坡朝上·低侧-Y",
    /// 斜坡朝下，低侧 +X。
    RampDownXPos = 6 => "斜坡朝下·低侧+X",
    /// 斜坡朝下，低侧 -X。
    RampDownXNeg = 7 => "斜坡朝下·低侧-X",
    /// 斜坡朝下，低侧 +Y。
    RampDownYPos = 8 => "斜坡朝下·低侧+Y",
    /// 斜坡朝下，低侧 -Y。
    RampDownYNeg = 9 => "斜坡朝下·低侧-Y",
    /// 外凸角朝上（屋顶角），低侧 +X,+Y。
    OuterCornerUpXPosYPos = 10 => "外凸角朝上·低侧+X+Y",
    /// 外凸角朝上，低侧 -X,+Y。
    OuterCornerUpXNegYPos = 11 => "外凸角朝上·低侧-X+Y",
    /// 外凸角朝上，低侧 +X,-Y。
    OuterCornerUpXPosYNeg = 12 => "外凸角朝上·低侧+X-Y",
    /// 外凸角朝上，低侧 -X,-Y。
    OuterCornerUpXNegYNeg = 13 => "外凸角朝上·低侧-X-Y",
    /// 外凸角朝下，低侧 +X,+Y。
    OuterCornerDownXPosYPos = 14 => "外凸角朝下·低侧+X+Y",
    /// 外凸角朝下，低侧 -X,+Y。
    OuterCornerDownXNegYPos = 15 => "外凸角朝下·低侧-X+Y",
    /// 外凸角朝下，低侧 +X,-Y。
    OuterCornerDownXPosYNeg = 16 => "外凸角朝下·低侧+X-Y",
    /// 外凸角朝下，低侧 -X,-Y。
    OuterCornerDownXNegYNeg = 17 => "外凸角朝下·低侧-X-Y",
    /// 内凹角（方块切去顶角），低侧 +X,+Y。
    InnerCornerUpXPosYPos = 18 => "内凹角朝上·低侧+X+Y",
    /// 内凹角（方块切去顶角），低侧 -X,+Y。
    InnerCornerUpXNegYPos = 19 => "内凹角朝上·低侧-X+Y",
    /// 内凹角（方块切去顶角），低侧 +X,-Y。
    InnerCornerUpXPosYNeg = 20 => "内凹角朝上·低侧+X-Y",
    /// 内凹角（方块切去顶角），低侧 -X,-Y。
    InnerCornerUpXNegYNeg = 21 => "内凹角朝上·低侧-X-Y",
    /// 内凹角（方块切去底角），低侧 +X,+Y。
    InnerCornerDownXPosYPos = 22 => "内凹角朝下·低侧+X+Y",
    /// 内凹角（方块切去底角），低侧 -X,+Y。
    InnerCornerDownXNegYPos = 23 => "内凹角朝下·低侧-X+Y",
    /// 内凹角（方块切去底角），低侧 +X,-Y。
    InnerCornerDownXPosYNeg = 24 => "内凹角朝下·低侧+X-Y",
    /// 内凹角（方块切去底角），低侧 -X,-Y。
    InnerCornerDownXNegYNeg = 25 => "内凹角朝下·低侧-X-Y",
    RampXYXPosYPos = 26 => "侧向斜坡·法线+X+Y",
    RampXYXNegYPos = 27 => "侧向斜坡·法线-X+Y",
    RampXYXPosYNeg = 28 => "侧向斜坡·法线+X-Y",
    RampXYXNegYNeg = 29 => "侧向斜坡·法线-X-Y",
    OuterCornerNegXSpin0 = 30 => "侧向外凸角·底面-X·旋转0°",
    OuterCornerNegXSpin1 = 31 => "侧向外凸角·底面-X·旋转90°",
    OuterCornerNegXSpin2 = 32 => "侧向外凸角·底面-X·旋转180°",
    OuterCornerNegXSpin3 = 33 => "侧向外凸角·底面-X·旋转270°",
    OuterCornerPosXSpin0 = 34 => "侧向外凸角·底面+X·旋转0°",
    OuterCornerPosXSpin1 = 35 => "侧向外凸角·底面+X·旋转90°",
    OuterCornerPosXSpin2 = 36 => "侧向外凸角·底面+X·旋转180°",
    OuterCornerPosXSpin3 = 37 => "侧向外凸角·底面+X·旋转270°",
    OuterCornerNegYSpin0 = 38 => "侧向外凸角·底面-Y·旋转0°",
    OuterCornerNegYSpin1 = 39 => "侧向外凸角·底面-Y·旋转90°",
    OuterCornerNegYSpin2 = 40 => "侧向外凸角·底面-Y·旋转180°",
    OuterCornerNegYSpin3 = 41 => "侧向外凸角·底面-Y·旋转270°",
    OuterCornerPosYSpin0 = 42 => "侧向外凸角·底面+Y·旋转0°",
    OuterCornerPosYSpin1 = 43 => "侧向外凸角·底面+Y·旋转90°",
    OuterCornerPosYSpin2 = 44 => "侧向外凸角·底面+Y·旋转180°",
    OuterCornerPosYSpin3 = 45 => "侧向外凸角·底面+Y·旋转270°",
    InnerCornerNegXSpin0 = 46 => "侧向内凹角·底面-X·旋转0°",
    InnerCornerNegXSpin1 = 47 => "侧向内凹角·底面-X·旋转90°",
    InnerCornerNegXSpin2 = 48 => "侧向内凹角·底面-X·旋转180°",
    InnerCornerNegXSpin3 = 49 => "侧向内凹角·底面-X·旋转270°",
    InnerCornerPosXSpin0 = 50 => "侧向内凹角·底面+X·旋转0°",
    InnerCornerPosXSpin1 = 51 => "侧向内凹角·底面+X·旋转90°",
    InnerCornerPosXSpin2 = 52 => "侧向内凹角·底面+X·旋转180°",
    InnerCornerPosXSpin3 = 53 => "侧向内凹角·底面+X·旋转270°",
    InnerCornerNegYSpin0 = 54 => "侧向内凹角·底面-Y·旋转0°",
    InnerCornerNegYSpin1 = 55 => "侧向内凹角·底面-Y·旋转90°",
    InnerCornerNegYSpin2 = 56 => "侧向内凹角·底面-Y·旋转180°",
    InnerCornerNegYSpin3 = 57 => "侧向内凹角·底面-Y·旋转270°",
    InnerCornerPosYSpin0 = 58 => "侧向内凹角·底面+Y·旋转0°",
    InnerCornerPosYSpin1 = 59 => "侧向内凹角·底面+Y·旋转90°",
    InnerCornerPosYSpin2 = 60 => "侧向内凹角·底面+Y·旋转180°",
    InnerCornerPosYSpin3 = 61 => "侧向内凹角·底面+Y·旋转270°",
}

pub const SHAPE_COUNT: usize = Shape::BY_ID.len();

const _: () = {
    assert!(SHAPE_COUNT <= MAX_SHAPES);
    let mut id = 0;
    while id < SHAPE_COUNT {
        assert!(Shape::BY_ID[id] as usize == id);
        id += 1;
    }
};

impl Shape {
    pub fn axis_sectors(self) -> [u8; 6] {
        template::AXIS_MASKS[self as usize]
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        let id = v as usize;
        if id < SHAPE_COUNT {
            Some(Self::BY_ID[id])
        } else {
            None
        }
    }

    const fn id_range<const N: usize>(first: Self) -> [Self; N] {
        let mut shapes = [first; N];
        let mut i = 0;
        while i < N {
            shapes[i] = Self::BY_ID[first as usize + i];
            i += 1;
        }
        shapes
    }

    pub const fn solids() -> [Shape; SHAPE_COUNT - 1] {
        Self::id_range(Self::Full)
    }

    const fn of_kind<const N: usize>(kind: ShapeKind) -> [Self; N] {
        let mut shapes = [Self::Air; N];
        let mut count = 0;
        let mut id = 0;
        while id < SHAPE_COUNT {
            let shape = Self::BY_ID[id];
            if geometry_kind(shape) as u8 == kind as u8 {
                shapes[count] = shape;
                count += 1;
            }
            id += 1;
        }
        assert!(count == N);
        shapes
    }

    pub const fn ramps() -> [Shape; 12] {
        const { Self::of_kind(ShapeKind::Ramp) }
    }

    pub const fn outer_corners() -> [Shape; 24] {
        const { Self::of_kind(ShapeKind::OuterCorner) }
    }

    pub const fn inner_corners() -> [Shape; 24] {
        const { Self::of_kind(ShapeKind::InnerCorner) }
    }
}

/// 形状注册表项：该形状在一个体素单元内的静态几何信息。
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ShapeInfo {
    /// 6 面覆盖掩码：该形状实际存在的面（空气形状 = 0）。
    pub faces: u8,
    /// 体积分数（0..=1）：体素单元内被该形状占据的体积比例。
    pub volume: f32,
    /// 固有质心偏移（格单位，格心为原点）。
    pub centroid: Vec3,
}

pub static SHAPES: LazyLock<[ShapeInfo; MAX_SHAPES]> = LazyLock::new(build_shapes);

impl ShapeKind {
    pub const fn volume_fraction(self) -> f64 {
        match self {
            Self::Air => 0.,
            Self::Cube => 1.,
            Self::Ramp => 0.5,
            Self::OuterCorner => 1. / 3.,
            Self::InnerCorner => 2. / 3.,
        }
    }
}

fn rotation(frame: Orientation) -> Mat3 {
    let [x, y, z] = frame.axes().map(|v| Vec3::from_array(v.map(f32::from)));
    Mat3::from_cols(x, y, z)
}

fn build_shapes() -> [ShapeInfo; MAX_SHAPES] {
    std::array::from_fn(|id| {
        let shape = Shape::from_u8(id as u8).unwrap_or(Shape::Air);
        let kind = geometry_kind(shape);
        let centroid = match kind {
            ShapeKind::Air | ShapeKind::Cube => Vec3::ZERO,
            ShapeKind::Ramp => Vec3::new(-1.0, 0.0, -1.0) / 6.0,
            ShapeKind::OuterCorner => Vec3::new(-1.0, -1.0, -2.0) / 8.0,
            ShapeKind::InnerCorner => Vec3::new(-1.0, -1.0, -2.0) / 16.0,
        };
        let faces = template::AXIS_MASKS[id]
            .iter()
            .enumerate()
            .fold(0, |bits, (face, &mask)| {
                bits | (u8::from(mask != 0) << face)
            });
        ShapeInfo {
            faces,
            volume: kind.volume_fraction() as f32,
            centroid: rotation(geometry_frame(shape)) * centroid,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 断言两浮点接近（带上下文）。
    fn assert_close(a: f32, b: f32, eps: f32, ctx: &str) {
        assert!(
            (a - b).abs() <= eps,
            "{ctx}: 期望 {b:.4}，实际 {a:.4}（容差 {eps}）"
        );
    }

    fn info(s: Shape) -> &'static ShapeInfo {
        &SHAPES[s as usize]
    }

    #[test]
    fn shape_count_is_fixed() {
        assert_eq!(SHAPE_COUNT, 62);
        assert_eq!(Shape::from_u8(0), Some(Shape::Air));
        for v in SHAPE_COUNT as u8..=u8::MAX {
            assert_eq!(Shape::from_u8(v), None);
        }
        for (i, shape) in Shape::solids().into_iter().enumerate() {
            assert_eq!(shape.as_u8(), (i + 1) as u8);
            assert_eq!(Shape::from_u8((i + 1) as u8), Some(shape));
        }
        assert!(
            Shape::ramps()
                .map(Shape::as_u8)
                .into_iter()
                .eq((2..10).chain(26..30))
        );
        assert!(
            Shape::outer_corners()
                .map(Shape::as_u8)
                .into_iter()
                .eq((10..18).chain(30..46))
        );
        assert!(
            Shape::inner_corners()
                .map(Shape::as_u8)
                .into_iter()
                .eq((18..26).chain(46..62))
        );
    }

    #[test]
    fn air_and_full() {
        assert_eq!(info(Shape::Air).faces, 0);
        assert_close(info(Shape::Air).volume, 0.0, 1e-6, "空气体积");
        assert_eq!(info(Shape::Full).faces, FACE_ALL);
        assert_close(info(Shape::Full).volume, 1.0, 0.01, "立方体体积");
        assert_close(info(Shape::Full).centroid[0], 0.0, 0.02, "立方体质心 x");
        assert_close(info(Shape::Full).centroid[1], 0.0, 0.02, "立方体质心 y");
        assert_close(info(Shape::Full).centroid[2], 0.0, 0.02, "立方体质心 z");
    }

    #[test]
    fn volumes_match_analytic_values() {
        for s in Shape::solids() {
            let expected = match s.as_u8() {
                1 => 1.0,
                2..=9 | 26..=29 => 0.5,
                10..=17 | 30..=45 => 1.0 / 3.0,
                18..=25 | 46..=61 => 2.0 / 3.0,
                _ => unreachable!(),
            };
            assert_eq!(info(s).volume, expected, "{} 体积", s.name());
        }
    }

    #[test]
    fn faces_match_analytic_patterns() {
        let f = |s: Shape| info(s).faces;
        // 斜坡：底面/顶面 + 高侧垂直面 + 两个侧向垂直面。
        assert_eq!(
            f(Shape::RampUpXPos),
            FACE_NEG_X | FACE_NEG_Y | FACE_POS_Y | FACE_NEG_Z
        );
        assert_eq!(
            f(Shape::RampUpXNeg),
            FACE_POS_X | FACE_NEG_Y | FACE_POS_Y | FACE_NEG_Z
        );
        assert_eq!(
            f(Shape::RampUpYPos),
            FACE_NEG_Y | FACE_NEG_X | FACE_POS_X | FACE_NEG_Z
        );
        assert_eq!(
            f(Shape::RampUpYNeg),
            FACE_POS_Y | FACE_NEG_X | FACE_POS_X | FACE_NEG_Z
        );
        assert_eq!(
            f(Shape::RampDownXPos),
            FACE_NEG_X | FACE_NEG_Y | FACE_POS_Y | FACE_POS_Z
        );
        assert_eq!(
            f(Shape::RampDownXNeg),
            FACE_POS_X | FACE_NEG_Y | FACE_POS_Y | FACE_POS_Z
        );
        assert_eq!(
            f(Shape::RampDownYPos),
            FACE_NEG_Y | FACE_NEG_X | FACE_POS_X | FACE_POS_Z
        );
        assert_eq!(
            f(Shape::RampDownYNeg),
            FACE_POS_Y | FACE_NEG_X | FACE_POS_X | FACE_POS_Z
        );
        // 外凸角：底面/顶面 + 两个高侧垂直面（3 面）。
        assert_eq!(
            f(Shape::OuterCornerUpXPosYPos),
            FACE_NEG_X | FACE_NEG_Y | FACE_NEG_Z
        );
        assert_eq!(
            f(Shape::OuterCornerUpXNegYPos),
            FACE_POS_X | FACE_NEG_Y | FACE_NEG_Z
        );
        assert_eq!(
            f(Shape::OuterCornerUpXPosYNeg),
            FACE_NEG_X | FACE_POS_Y | FACE_NEG_Z
        );
        assert_eq!(
            f(Shape::OuterCornerUpXNegYNeg),
            FACE_POS_X | FACE_POS_Y | FACE_NEG_Z
        );
        assert_eq!(
            f(Shape::OuterCornerDownXPosYPos),
            FACE_NEG_X | FACE_NEG_Y | FACE_POS_Z
        );
        assert_eq!(
            f(Shape::OuterCornerDownXNegYPos),
            FACE_POS_X | FACE_NEG_Y | FACE_POS_Z
        );
        assert_eq!(
            f(Shape::OuterCornerDownXPosYNeg),
            FACE_NEG_X | FACE_POS_Y | FACE_POS_Z
        );
        assert_eq!(
            f(Shape::OuterCornerDownXNegYNeg),
            FACE_POS_X | FACE_POS_Y | FACE_POS_Z
        );
        let cut_faces = [
            FACE_POS_Z, FACE_NEG_Z, FACE_POS_X, FACE_NEG_X, FACE_POS_Y, FACE_NEG_Y,
        ];
        for (group, cut) in Shape::inner_corners()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(cut_faces)
        {
            for &s in group {
                assert_eq!(f(s), FACE_ALL & !cut, "{} 面掩码", s.name());
            }
        }
        for (i, &x) in [FACE_NEG_X, FACE_POS_X].iter().enumerate() {
            for (j, &y) in [FACE_NEG_Y, FACE_POS_Y].iter().enumerate() {
                let s = Shape::from_u8((26 + i + 2 * j) as u8).unwrap();
                assert_eq!(f(s), x | y | FACE_NEG_Z | FACE_POS_Z, "{s:?}");
            }
        }
        for (i, &base) in [FACE_NEG_X, FACE_POS_X, FACE_NEG_Y, FACE_POS_Y]
            .iter()
            .enumerate()
        {
            let mut outer_masks = Vec::new();
            for spin in 0..4 {
                let outer = Shape::from_u8((30 + i * 4 + spin) as u8).unwrap();
                assert_eq!(f(outer).count_ones(), 3, "{outer:?}");
                assert_ne!(f(outer) & base, 0, "{outer:?}");
                outer_masks.push(f(outer));
            }
            outer_masks.sort_unstable();
            outer_masks.dedup();
            assert_eq!(outer_masks.len(), 4);
        }
        assert!(SHAPES[SHAPE_COUNT..].iter().all(|info| info.faces == 0));
    }

    #[test]
    fn centroids_match_analytic_values() {
        let c = |s: Shape| info(s).centroid;
        // 斜坡朝上低侧 +X：质心 (-1/6, 0, -1/6)；朝下 z 反号。
        let up_x = c(Shape::RampUpXPos);
        assert_close(up_x[0], -1.0 / 6.0, 0.02, "斜坡朝上+X 质心 x");
        assert_close(up_x[1], 0.0, 0.02, "斜坡朝上+X 质心 y");
        assert_close(up_x[2], -1.0 / 6.0, 0.02, "斜坡朝上+X 质心 z");
        let down_x = c(Shape::RampDownXPos);
        assert_close(down_x[0], -1.0 / 6.0, 0.02, "斜坡朝下+X 质心 x");
        assert_close(down_x[1], 0.0, 0.02, "斜坡朝下+X 质心 y");
        assert_close(down_x[2], 1.0 / 6.0, 0.02, "斜坡朝下+X 质心 z");
        // 方向镜像对称：XNeg 镜像 x 分量。
        assert_close(
            c(Shape::RampUpXNeg)[0],
            1.0 / 6.0,
            0.02,
            "斜坡朝上-X 质心 x",
        );
        assert_close(
            c(Shape::RampDownXNeg)[0],
            1.0 / 6.0,
            0.02,
            "斜坡朝下-X 质心 x",
        );
        // 外凸角朝上低侧 +X+Y：(-1/8, -1/8, -1/4)。
        let oup = c(Shape::OuterCornerUpXPosYPos);
        assert_close(oup[0], -1.0 / 8.0, 0.02, "外凸角朝上+X+Y 质心 x");
        assert_close(oup[1], -1.0 / 8.0, 0.02, "外凸角朝上+X+Y 质心 y");
        assert_close(oup[2], -1.0 / 4.0, 0.02, "外凸角朝上+X+Y 质心 z");
        let odown = c(Shape::OuterCornerDownXPosYPos);
        assert_close(odown[0], -1.0 / 8.0, 0.02, "外凸角朝下+X+Y 质心 x");
        assert_close(odown[2], 1.0 / 4.0, 0.02, "外凸角朝下+X+Y 质心 z");
        // 内凹角朝上低侧 +X+Y：(-1/16, -1/16, -1/8)。
        let iup = c(Shape::InnerCornerUpXPosYPos);
        assert_close(iup[0], -1.0 / 16.0, 0.02, "内凹角朝上+X+Y 质心 x");
        assert_close(iup[1], -1.0 / 16.0, 0.02, "内凹角朝上+X+Y 质心 y");
        assert_close(iup[2], -1.0 / 8.0, 0.02, "内凹角朝上+X+Y 质心 z");
        let idown = c(Shape::InnerCornerDownXPosYPos);
        assert_close(idown[2], 1.0 / 8.0, 0.02, "内凹角朝下+X+Y 质心 z");
    }

    #[test]
    fn up_down_flip_symmetry() {
        // 朝上/朝下互为水平翻转：x/y 质心相同，z 质心反号。
        for up in [
            Shape::RampUpXPos,
            Shape::RampUpXNeg,
            Shape::RampUpYPos,
            Shape::RampUpYNeg,
        ] {
            let down = Shape::from_u8(up as u8 + 4).unwrap();
            let cu = info(up).centroid;
            let cd = info(down).centroid;
            assert_close(cu[0], cd[0], 0.02, &format!("{} 翻转质心 x", up.name()));
            assert_close(cu[1], cd[1], 0.02, &format!("{} 翻转质心 y", up.name()));
            assert_close(cu[2], -cd[2], 0.02, &format!("{} 翻转质心 z", up.name()));
        }
    }

    #[test]
    fn analytic_mass_matches_boundary_integrals_for_all_geometries() {
        for shape in Shape::solids() {
            let template = &SHAPE_TEMPLATES[shape as usize];
            let actual = info(shape);
            assert_close(actual.volume, template.volume(), 1e-6, shape.name());
            let from_mesh = template.centroid() - Vec3::splat(0.5);
            assert!(actual.centroid.abs_diff_eq(from_mesh, 1e-6), "{shape:?}");
        }
    }

    #[test]
    fn registered_faces_match_exact_template_areas() {
        for shape in Shape::solids() {
            for face in 0..6 {
                let expected = SHAPE_FACES[shape as usize].axis_face_area(face) > 0.0;
                assert_eq!(
                    info(shape).faces & (1 << face) != 0,
                    expected,
                    "{shape:?}, {face}"
                );
            }
        }
    }
}
