//! 形状对邻接表：`[a][b][axis]` = 形状 a 与 b 在接触面上互相遮挡的判定位。
//!
//! 接触面 = a 的 +axis 面 = b 的 -axis 面。每项存两个**包含判定位**：
//!
//! - `OCC_BIT_A_SUBSET_B`：a 覆盖 ⊆ b 覆盖 → a 的 +axis 面被 b 完全遮挡
//!   （查询面：a 的 +axis 面，邻居 b 在 +axis 侧；[`ShapeAdjacency::occlusion`]）。
//! - `OCC_BIT_B_SUBSET_A`：b 覆盖 ⊆ a 覆盖 → b 的 -axis 面被 a 完全遮挡
//!   （查询面：任意 x 的 -axis 面，邻居 n 在 -axis 侧 → 落在 (n, x, axis)
//!   项的此位，见 [`ShapeAdjacency::occludes_neg`]）。
//!
//! 由接触面采样判定（[`super::OCCLUSION_N`]² 点）。无覆盖侧的包含位不置位
//! （该面不存在，遮挡无意义），保证表项语义自洽。
//!
//! ## 方向约定（发射表的查询语义）
//!
//! 表项固定以 **b 在 a 的 +axis 侧**构造。[`ShapeAdjacency::occlusion`] 只回答
//! a 的 **+axis 面**（接触面）：a 覆盖 ⊆ b 覆盖时该面被 b 完全遮挡。
//! 查询 a 的 **-axis 面**（邻居 c 在 -axis 侧）必须用
//! [`ShapeAdjacency::occludes_neg`]——接触面为 a 的 -axis 面 = c 的 +axis 面，
//! 即 (c, a, axis) 项的 `b ⊆ a` 判定位。**不要**用"对称查询 +axis 面"的
//! 方式推断 -axis 面：互补可见性在部分覆盖场景不成立（方向会反）。

use std::sync::LazyLock;

use simba::simd::{f32x8, SimdBool, SimdValue};

use super::{ShapeSpec, OCCLUSION_N, SHAPE_COUNT, SPECS};
use crate::consts::*;

/// 形状对邻接表：`[a][b][axis]` = 形状 a 与 b 在接触面上互相遮挡的判定位
/// （见模块文档）。
pub static ADJACENCY: LazyLock<ShapeAdjacency> = LazyLock::new(ShapeAdjacency::build);

/// 表项位：a 覆盖 ⊆ b 覆盖（接触面上）→ a 的 +axis 面被 b 完全遮挡。
const OCC_BIT_A_SUBSET_B: u8 = 1 << 0;
/// 表项位：b 覆盖 ⊆ a 覆盖（接触面上）→ b 的 -axis 面被 a 完全遮挡。
const OCC_BIT_B_SUBSET_A: u8 = 1 << 1;

/// 形状对邻接表的存储形态（32×32×3 字节，26..=31 槽位恒为 0）。
pub struct ShapeAdjacency {
    data: [[[u8; 3]; MAX_SHAPES]; MAX_SHAPES],
}

impl ShapeAdjacency {
    /// 采样构建（全形状对 × 全轴，一次性）。
    fn build() -> Self {
        let mut data = [[[0u8; 3]; MAX_SHAPES]; MAX_SHAPES];
        for a in 0..SHAPE_COUNT {
            for b in 0..SHAPE_COUNT {
                for axis in [AXIS_X, AXIS_Y, AXIS_Z] {
                    data[a][b][axis] = occlusion_pair(&SPECS[a], &SPECS[b], axis);
                }
            }
        }
        Self { data }
    }

    /// 查询形状 a 沿 axis 与形状 b 紧邻（b 在 a 的 +axis 侧）时，
    /// a 被 b 遮挡的面掩码：`a 的 +axis 面`被 b 完全遮挡时返回
    /// `pos_face(axis)`，否则 0。
    #[inline]
    pub fn occlusion(&self, a: u8, b: u8, axis: usize) -> u8 {
        if self.data[a as usize][b as usize][axis] & OCC_BIT_A_SUBSET_B != 0 {
            pos_face(axis)
        } else {
            0
        }
    }

    /// a 的 **-axis 面**（其 -axis 侧邻居 b）是否被 b 完全遮挡。
    ///
    /// 方向约定：a 的 -axis 面与 b 的 +axis 面是同一接触面（a 在 b 的
    /// +axis 侧），故查 (b, a, axis) 项的 `OCC_BIT_B_SUBSET_A` 位。
    #[inline]
    pub fn occludes_neg(&self, a: u8, b: u8, axis: usize) -> bool {
        self.data[b as usize][a as usize][axis] & OCC_BIT_B_SUBSET_A != 0
    }
}

/// 接触面（a 的 +axis 面 = b 的 -axis 面）上的**双向包含判定**：
/// 采样判定 `a 覆盖 ⊆ b 覆盖` 与 `b 覆盖 ⊆ a 覆盖`，返回对应位。
///
/// 无覆盖侧不置位：该面不存在，遮挡无意义（保证空气等形状的表项自洽）。
///
/// SIMD：接触面 (u, v) 网格 8 车道成块，`in_a`/`in_b` 为掩码；块内任一点
/// 违反包含即清位（`(in_a & !in_b).any()`），与逐点扫描语义逐位一致。
fn occlusion_pair(a: &ShapeSpec, b: &ShapeSpec, axis: usize) -> u8 {
    let lanes = f32x8::LANES;
    let n = OCCLUSION_N;
    let step = 1.0 / n as f32;
    let (mut a_seen, mut b_seen) = (false, false);
    let (mut a_subset_b, mut b_subset_a) = (true, true);
    for i in (0..n).step_by(lanes) {
        let u = f32x8::from(core::array::from_fn(|lane| ((i + lane) as f32 + 0.5) * step));
        for j in (0..n).step_by(lanes) {
            let v = f32x8::from(core::array::from_fn(|lane| ((j + lane) as f32 + 0.5) * step));
            let (pa, pb) = match axis {
                AXIS_X => ((f32x8::splat(1.0), u, v), (f32x8::splat(0.0), u, v)),
                AXIS_Y => ((u, f32x8::splat(1.0), v), (u, f32x8::splat(0.0), v)),
                AXIS_Z => ((u, v, f32x8::splat(1.0)), (u, v, f32x8::splat(0.0))),
                _ => unreachable!("轴越界"),
            };
            let in_a = a.contains(pa.0, pa.1, pa.2);
            let in_b = b.contains(pb.0, pb.1, pb.2);
            a_seen |= in_a.any();
            b_seen |= in_b.any();
            if (in_a & !in_b).any() {
                a_subset_b = false;
            }
            if (in_b & !in_a).any() {
                b_subset_a = false;
            }
        }
    }
    let mut bits = 0;
    if a_seen && a_subset_b {
        bits |= OCC_BIT_A_SUBSET_B;
    }
    if b_seen && b_subset_a {
        bits |= OCC_BIT_B_SUBSET_A;
    }
    bits
}

impl core::fmt::Debug for ShapeAdjacency {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "ShapeAdjacency(32×32×3)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::Shape;

    /// 标量参考实现（神谕）：逐点双向包含判定，用于 SIMD 版一致性对照。
    fn occlusion_pair_scalar(a: &ShapeSpec, b: &ShapeSpec, axis: usize) -> u8 {
        let n = OCCLUSION_N;
        let step = 1.0 / n as f32;
        let (mut a_seen, mut b_seen) = (false, false);
        let (mut a_subset_b, mut b_subset_a) = (true, true);
        for i in 0..n {
            let u = (i as f32 + 0.5) * step;
            for j in 0..n {
                let v = (j as f32 + 0.5) * step;
                let (pa, pb) = match axis {
                    AXIS_X => ((1.0, u, v), (0.0, u, v)),
                    AXIS_Y => ((u, 1.0, v), (u, 0.0, v)),
                    AXIS_Z => ((u, v, 1.0), (u, v, 0.0)),
                    _ => unreachable!("轴越界"),
                };
                let in_a = a.contains(pa.0, pa.1, pa.2);
                let in_b = b.contains(pb.0, pb.1, pb.2);
                if in_a {
                    a_seen = true;
                    if !in_b {
                        a_subset_b = false;
                    }
                }
                if in_b {
                    b_seen = true;
                    if !in_a {
                        b_subset_a = false;
                    }
                }
            }
        }
        let mut bits = 0;
        if a_seen && a_subset_b {
            bits |= OCC_BIT_A_SUBSET_B;
        }
        if b_seen && b_subset_a {
            bits |= OCC_BIT_B_SUBSET_A;
        }
        bits
    }

    #[test]
    fn simd_occlusion_matches_scalar() {
        // SIMD 版与标量神谕对照：全形状对 × 全轴必须精确一致。
        for (a, spec_a) in SPECS.iter().enumerate() {
            for (b, spec_b) in SPECS.iter().enumerate() {
                for axis in [AXIS_X, AXIS_Y, AXIS_Z] {
                    assert_eq!(
                        occlusion_pair(spec_a, spec_b, axis),
                        occlusion_pair_scalar(spec_a, spec_b, axis),
                        "遮挡判定不一致 (a={a}, b={b}, axis={axis})"
                    );
                }
            }
        }
    }

    /// 基准报告：mean/min/加速比（SIMD 相对标量，基于 benchmark crate 采样）。
    fn report(name: &str, simd: &[benchmark::Duration], scalar: &[benchmark::Duration]) {
        let mean = |v: &[benchmark::Duration]| -> f64 {
            v.iter().map(|d| d.as_nanos() as f64).sum::<f64>() / v.len() as f64
        };
        let min = |v: &[benchmark::Duration]| -> u128 {
            v.iter().map(|d| d.as_nanos()).min().unwrap_or_default()
        };
        let ma = mean(simd);
        let mb = mean(scalar);
        println!(
            "{name}: SIMD mean={ma:.0}ns min={}ns | 标量 mean={mb:.0}ns min={}ns | 加速 {:.2}×",
            min(simd),
            min(scalar),
            mb / ma.max(1e-12)
        );
    }

    /// SIMD 遮挡判定 vs 标量神谕的微基准（benchmark crate；默认忽略；release 运行）：
    /// `cargo test --release -p voxel -- --ignored --nocapture`
    #[test]
    #[ignore = "性能基准（release 手动运行）"]
    fn bench_occlusion_simd_vs_scalar() {
        use benchmark::benchmark_block;
        let rounds = 50usize;
        let simd = benchmark_block!(rounds, {
            for spec_a in SPECS.iter() {
                for spec_b in SPECS.iter() {
                    for axis in [AXIS_X, AXIS_Y, AXIS_Z] {
                        std::hint::black_box(occlusion_pair(spec_a, spec_b, axis));
                    }
                }
            }
        });
        let scalar = benchmark_block!(rounds, {
            for spec_a in SPECS.iter() {
                for spec_b in SPECS.iter() {
                    for axis in [AXIS_X, AXIS_Y, AXIS_Z] {
                        std::hint::black_box(occlusion_pair_scalar(spec_a, spec_b, axis));
                    }
                }
            }
        });
        report("occlusion_pair 26²×3 轴", &simd, &scalar);
    }

    #[test]
    fn adjacency_cube_semantics() {
        let a = Shape::Full as u8;
        let air = Shape::Air as u8;
        // 空气形状不遮挡。
        for axis in [AXIS_X, AXIS_Y, AXIS_Z] {
            assert_eq!(ADJACENCY.occlusion(a, air, axis), 0);
            assert_eq!(ADJACENCY.occlusion(air, a, axis), 0);
        }
        // 立方体对立方体：接触面全遮挡。
        assert_eq!(ADJACENCY.occlusion(a, a, AXIS_X), FACE_POS_X);
        assert_eq!(ADJACENCY.occlusion(a, a, AXIS_Y), FACE_POS_Y);
        assert_eq!(ADJACENCY.occlusion(a, a, AXIS_Z), FACE_POS_Z);
    }

    #[test]
    fn adjacency_ramp_directionality() {
        let full = Shape::Full as u8;
        // b = 斜坡朝上低侧+X：在 b 的 x=0 面（接触面）全高 → 完全遮挡立方体 +X 面。
        let up_xpos = Shape::RampUpXPos as u8;
        assert_eq!(ADJACENCY.occlusion(full, up_xpos, AXIS_X), FACE_POS_X);
        // b = 斜坡朝上低侧-X：在 b 的 x=0 面仅底部一条线 → 不遮挡。
        let up_xneg = Shape::RampUpXNeg as u8;
        assert_eq!(ADJACENCY.occlusion(full, up_xneg, AXIS_X), 0);
        // 高侧贴住：斜坡的 -X 面（全高矩形）被其 -X 侧立方体完全遮挡。
        assert!(ADJACENCY.occludes_neg(up_xpos, full, AXIS_X));
        // 低侧贴住：斜坡的 +X 面（无厚度）本就不存在，遮挡判定不置位。
        assert!(!ADJACENCY.occludes_neg(up_xneg, full, AXIS_X));
        // 斜坡朝下低侧+X 的 -X 面（全高矩形）被 -X 侧立方体遮挡。
        let down_xpos = Shape::RampDownXPos as u8;
        assert!(ADJACENCY.occludes_neg(down_xpos, full, AXIS_X));
    }

    #[test]
    fn adjacency_z_axis_floor_ceiling() {
        let full = Shape::Full as u8;
        // 立方体顶面被上方立方体底面全挡。
        assert_eq!(ADJACENCY.occlusion(full, full, AXIS_Z), FACE_POS_Z);
        // 立方体顶面 vs 斜坡朝下低侧+X（底面斜、z=0 处仅 x=0 线覆盖）→ 不遮挡。
        let down_xpos = Shape::RampDownXPos as u8;
        assert_eq!(ADJACENCY.occlusion(full, down_xpos, AXIS_Z), 0);
        // 立方体顶面 vs 斜坡朝上低侧+X（底面全平）→ 完全遮挡。
        let up_xpos = Shape::RampUpXPos as u8;
        assert_eq!(ADJACENCY.occlusion(full, up_xpos, AXIS_Z), FACE_POS_Z);
        // 立方体底面（-Z）被下方斜坡朝上低侧+X 的顶面（仅单点）遮挡？不——几乎全露。
        assert!(!ADJACENCY.occludes_neg(full, up_xpos, AXIS_Z));
        // 立方体底面被下方立方体顶面全挡。
        assert!(ADJACENCY.occludes_neg(full, full, AXIS_Z));
    }

    #[test]
    fn adjacency_corner_occlusion() {
        let full = Shape::Full as u8;
        // 外凸角朝上低侧+X+Y 的 -X 面（高侧三角形）被其 -X 侧立方体完全遮挡。
        let oc = Shape::OuterCornerUpXPosYPos as u8;
        assert!(ADJACENCY.occludes_neg(oc, full, AXIS_X));
        // 外凸角朝上低侧-X+Y 的 +X 面（高侧三角形）被其 +X 侧立方体完全遮挡。
        let oc2 = Shape::OuterCornerUpXNegYPos as u8;
        assert_eq!(ADJACENCY.occlusion(oc2, full, AXIS_X), FACE_POS_X);
        // 内凹角朝上低侧+X+Y 的 +X 面（三角形凹槽壁）被其 +X 侧立方体完全遮挡。
        let ic = Shape::InnerCornerUpXPosYPos as u8;
        assert_eq!(ADJACENCY.occlusion(ic, full, AXIS_X), FACE_POS_X);
        // 内凹角的 -X 面（全高矩形）被其 -X 侧立方体完全遮挡。
        assert!(ADJACENCY.occludes_neg(ic, full, AXIS_X));
        // 立方体的 +X 面也被内凹角的 -X 面（全高矩形）完全遮挡。
        assert_eq!(ADJACENCY.occlusion(full, ic, AXIS_X), FACE_POS_X);
    }
}
