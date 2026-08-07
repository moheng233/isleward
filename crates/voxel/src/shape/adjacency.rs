//! 形状对邻接表：`[a][b][axis]` = 形状 a 与 b 在接触面上的**四态遮挡**信息。
//!
//! 接触面 = a 的 +axis 面 = b 的 -axis 面。每项存六个**覆盖关系位**（A = a 在
//! 接触面上的覆盖，B = b 的覆盖）：
//!
//! - `BIT_A_SEEN` / `BIT_B_SEEN`：该侧覆盖非空（面存在）。
//! - `BIT_A_SUBSET_B`：A ⊆ B（A 非空）→ a 的 +axis 面被 b 完全遮挡。
//! - `BIT_B_SUBSET_A`：B ⊆ A（B 非空）→ b 的 -axis 面被 a 完全遮挡。
//! - `BIT_DISJOINT`：A ∩ B 的**开内部**为空（两侧覆盖至多在边界相切，无正
//!   面积重叠；互补半格共享边界是零面积相切，不视为重叠）。
//! - `BIT_UNION_FULL`：A ∪ B（闭）覆盖整个接触面 → 两侧覆盖互补为整格。
//!
//! 由接触面采样判定（[`super::OCCLUSION_N`]² 点）。无覆盖侧的包含位不置位
//! （该面不存在，遮挡无意义），保证表项语义自洽。
//!
//! `DISJOINT` 用开内部判定（[`super::ShapeSpec::contains_open`]）：闭合采样
//! 会把共享边界上的采样点计为重叠而漏判互补；严格内部无重叠才是"可升整格"
//! 的几何前提。
//!
//! ## 四态查询（PLAN §7.2 第 4 步、§13 Phase 1 第 4 项）
//!
//! [`FaceOcclusion`] 把遮挡判定细化为四个状态：**完整覆盖**（面隐藏）、
//! **部分覆盖**（面部分可见）、**互补半格**（两半格拼成整格，可升整格）、
//! **无覆盖**（面完全可见）。
//!
//! ## 方向约定（发射表的查询语义）
//!
//! 表项固定以 **b 在 a 的 +axis 侧**构造。[`ShapeAdjacency::occlusion`] 与
//! [`ShapeAdjacency::occlusion_four_state`] 只回答 a 的 **+axis 面**。查询 a
//! 的 **-axis 面**（邻居 c 在 -axis 侧）必须用
//! [`ShapeAdjacency::occludes_neg`] / [`ShapeAdjacency::occlusion_four_state_neg`]
//! ——接触面为 a 的 -axis 面 = c 的 +axis 面，即 (c, a, axis) 项。**不要**用
//! "对称查询 +axis 面"的方式推断 -axis 面：互补可见性在部分覆盖场景不成立
//! （方向会反）。

use std::sync::LazyLock;

use simba::simd::{f32x8, SimdBool, SimdValue};

use super::{ShapeSpec, OCCLUSION_N, SHAPE_COUNT, SPECS};
use crate::consts::*;

/// 形状对邻接表：`[a][b][axis]` = 形状 a 与 b 在接触面上互相遮挡的判定位
/// （见模块文档）。
pub static ADJACENCY: LazyLock<ShapeAdjacency> = LazyLock::new(ShapeAdjacency::build);

/// 表项位：A 覆盖非空（a 在该接触面上有面）。
const BIT_A_SEEN: u8 = 1 << 0;
/// 表项位：B 覆盖非空（b 在该接触面上有面）。
const BIT_B_SEEN: u8 = 1 << 1;
/// 表项位：A ⊆ B（A 非空）→ a 的 +axis 面被 b 完全遮挡。
const BIT_A_SUBSET_B: u8 = 1 << 2;
/// 表项位：B ⊆ A（B 非空）→ b 的 -axis 面被 a 完全遮挡。
const BIT_B_SUBSET_A: u8 = 1 << 3;
/// 表项位：A ∩ B 的开内部为空（边界相切不计，见模块文档）。
const BIT_DISJOINT: u8 = 1 << 4;
/// 表项位：A ∪ B 覆盖整个接触面（互补为整格）。
const BIT_UNION_FULL: u8 = 1 << 5;

/// 有方向的遮挡查询结果（PLAN §7.2 第 4 步、§13 Phase 1 第 4 项）。
///
/// 四种状态回答"本面相对其侧邻居的可见性"：
///
/// - [`FaceOcclusion::Full`]：邻居完全覆盖本面 → 本面隐藏，不发射。
/// - [`FaceOcclusion::Partial`]：邻居部分覆盖本面 → 本面部分可见。
/// - [`FaceOcclusion::Complementary`]：本面与邻居面为互补半格（不相交且并集
///   完整）→ 覆盖/材质/采样/几何标志全部匹配时可升整格（PLAN §7.2 第 5 步）。
/// - [`FaceOcclusion::None`]：邻居完全不覆盖本面 → 本面完全可见。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FaceOcclusion {
    /// 邻居完全不覆盖本面 → 本面完全可见。
    None,
    /// 邻居部分覆盖本面 → 本面部分可见（发射可见部分或模板）。
    Partial,
    /// 邻居完全覆盖本面 → 本面隐藏。
    Full,
    /// 本面与邻居面为互补半格（可升整格，须 key 兼容）。
    Complementary,
}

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
    ///
    /// 语义等价于 [`Self::occlusion_four_state`] == [`FaceOcclusion::Full`]。
    #[inline]
    pub fn occlusion(&self, a: u8, b: u8, axis: usize) -> u8 {
        if self.data[a as usize][b as usize][axis] & BIT_A_SUBSET_B != 0 {
            pos_face(axis)
        } else {
            0
        }
    }

    /// a 的 **-axis 面**（其 -axis 侧邻居 b）是否被 b 完全遮挡。
    ///
    /// 方向约定：a 的 -axis 面与 b 的 +axis 面是同一接触面（a 在 b 的
    /// +axis 侧），故查 (b, a, axis) 项的 `BIT_B_SUBSET_A` 位。
    #[inline]
    pub fn occludes_neg(&self, a: u8, b: u8, axis: usize) -> bool {
        self.data[b as usize][a as usize][axis] & BIT_B_SUBSET_A != 0
    }

    /// 四态查询：a 的 **+axis 面**相对其 +axis 侧邻居 b 的遮挡状态。
    ///
    /// 面不存在（a 在该接触面无覆盖）时返回 [`FaceOcclusion::None`]
    /// （防御性；调用方应先用 [`crate::ShapeInfo::faces`] 或形状模板跳过）。
    #[inline]
    pub fn occlusion_four_state(&self, a: u8, b: u8, axis: usize) -> FaceOcclusion {
        let bits = self.data[a as usize][b as usize][axis];
        if bits & BIT_A_SEEN == 0 {
            return FaceOcclusion::None;
        }
        four_state(bits, BIT_A_SUBSET_B, BIT_B_SEEN)
    }

    /// 四态查询：a 的 **-axis 面**相对其 -axis 侧邻居 b 的遮挡状态。
    ///
    /// 方向约定：a 的 -axis 面 = b 的 +axis 面是同一接触面（a 在 b 的
    /// +axis 侧），故查 (b, a, axis) 项，且本面的覆盖是该项的 B 侧。
    #[inline]
    pub fn occlusion_four_state_neg(&self, a: u8, b: u8, axis: usize) -> FaceOcclusion {
        let bits = self.data[b as usize][a as usize][axis];
        if bits & BIT_B_SEEN == 0 {
            return FaceOcclusion::None;
        }
        four_state(bits, BIT_B_SUBSET_A, BIT_A_SEEN)
    }
}

/// 由表项位推导四态结果。`covered_bit` 是"本面覆盖 ⊆ 邻居覆盖"的位，
/// `neighbor_seen_bit` 是"邻居侧覆盖非空"的位（调用方已保证本面侧非空）。
///
/// 判定顺序（PLAN §5.4 互补半格规则）：完全覆盖优先；其次**两侧都非空**且
/// 不相交时检查并集是否完整（互补）；否则部分覆盖或完全可见。空邻居侧
/// 不存在面，即使并集"完整"（=本面本身）也**不是**互补半格。
#[inline]
fn four_state(bits: u8, covered_bit: u8, neighbor_seen_bit: u8) -> FaceOcclusion {
    if bits & covered_bit != 0 {
        FaceOcclusion::Full
    } else if bits & BIT_DISJOINT != 0 {
        if bits & BIT_UNION_FULL != 0 && bits & neighbor_seen_bit != 0 {
            FaceOcclusion::Complementary
        } else {
            FaceOcclusion::None
        }
    } else {
        FaceOcclusion::Partial
    }
}

/// 接触面（a 的 +axis 面 = b 的 -axis 面）上的**覆盖关系判定**：
/// 采样判定 `a 覆盖 ⊆ b 覆盖`、`b 覆盖 ⊆ a 覆盖`、`a ∩ b = ∅` 与
/// `a ∪ b = 全接触面`，返回对应位（见模块文档位表）。
///
/// 无覆盖侧不置位：该面不存在，遮挡无意义（保证空气等形状的表项自洽）。
///
/// SIMD：接触面 (u, v) 网格按 **u 方向 8 车道**成块、v 方向标量外循环，
/// 覆盖全部 `96 × 96` 采样点（每个点恰好评估一次）。`in_a`/`in_b` 为车道
/// 掩码；块内任一点违反关系即清位（`(in_a & !in_b).any()` 等），与逐点
/// 扫描语义逐位一致。
///
/// `DISJOINT` 使用开内部判定（`contains_open`）：两个面只在边界相切时
/// 视为不相交（互补半格的几何前提），闭合采样会把共享边界计为重叠。
///
/// ⚠️ 勿把 u/v 都做成 8 车道向量后直接 lane-wise 求交：u 与 v 共享车道索引
/// 只会采样每个 8×8 块的对角线（1152/9216 点），`DISJOINT`/`UNION_FULL`
/// 会漏采（曾致 SIMD 与标量神谕不一致）。
fn occlusion_pair(a: &ShapeSpec, b: &ShapeSpec, axis: usize) -> u8 {
    let lanes = f32x8::LANES;
    let n = OCCLUSION_N;
    let step = 1.0 / n as f32;
    let (mut a_seen, mut b_seen) = (false, false);
    let (mut a_subset_b, mut b_subset_a) = (true, true);
    let (mut disjoint, mut union_full) = (true, true);
    for i in (0..n).step_by(lanes) {
        let u = f32x8::from(core::array::from_fn(|lane| ((i + lane) as f32 + 0.5) * step));
        for j in 0..n {
            let v = f32x8::splat((j as f32 + 0.5) * step);
            let (pa, pb) = match axis {
                AXIS_X => ((f32x8::splat(1.0), u, v), (f32x8::splat(0.0), u, v)),
                AXIS_Y => ((u, f32x8::splat(1.0), v), (u, f32x8::splat(0.0), v)),
                AXIS_Z => ((u, v, f32x8::splat(1.0)), (u, v, f32x8::splat(0.0))),
                _ => unreachable!("轴越界"),
            };
            let in_a = a.contains(pa.0, pa.1, pa.2);
            let in_b = b.contains(pb.0, pb.1, pb.2);
            // 正面积重叠判定：开内部相交才算（边界相切不计）。
            let in_a_open = a.contains_open(pa.0, pa.1, pa.2);
            let in_b_open = b.contains_open(pb.0, pb.1, pb.2);
            a_seen |= in_a.any();
            b_seen |= in_b.any();
            if (in_a & !in_b).any() {
                a_subset_b = false;
            }
            if (in_b & !in_a).any() {
                b_subset_a = false;
            }
            if (in_a_open & in_b_open).any() {
                disjoint = false;
            }
            if (!(in_a | in_b)).any() {
                union_full = false;
            }
        }
    }
    let mut bits = 0;
    if a_seen {
        bits |= BIT_A_SEEN;
        if a_subset_b {
            bits |= BIT_A_SUBSET_B;
        }
    }
    if b_seen {
        bits |= BIT_B_SEEN;
        if b_subset_a {
            bits |= BIT_B_SUBSET_A;
        }
    }
    if disjoint {
        bits |= BIT_DISJOINT;
    }
    if union_full {
        bits |= BIT_UNION_FULL;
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

    /// 标量参考实现（神谕）：逐点覆盖关系判定，用于 SIMD 版一致性对照。
    fn occlusion_pair_scalar(a: &ShapeSpec, b: &ShapeSpec, axis: usize) -> u8 {
        let n = OCCLUSION_N;
        let step = 1.0 / n as f32;
        let (mut a_seen, mut b_seen) = (false, false);
        let (mut a_subset_b, mut b_subset_a) = (true, true);
        let (mut disjoint, mut union_full) = (true, true);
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
                // 正面积重叠判定：开内部相交才算（边界相切不计）。
                let in_a_open = a.contains_open(pa.0, pa.1, pa.2);
                let in_b_open = b.contains_open(pb.0, pb.1, pb.2);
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
                if in_a_open && in_b_open {
                    disjoint = false;
                }
                if !in_a && !in_b {
                    union_full = false;
                }
            }
        }
        let mut bits = 0;
        if a_seen {
            bits |= BIT_A_SEEN;
            if a_subset_b {
                bits |= BIT_A_SUBSET_B;
            }
        }
        if b_seen {
            bits |= BIT_B_SEEN;
            if b_subset_a {
                bits |= BIT_B_SUBSET_A;
            }
        }
        if disjoint {
            bits |= BIT_DISJOINT;
        }
        if union_full {
            bits |= BIT_UNION_FULL;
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

    #[test]
    fn occlusion_four_state_cube_and_ramp_directionality() {
        // PLAN §4.5 血泪教训的正式化：+axis 面与 -axis 面**不对称**。
        let full = Shape::Full as u8;
        let ramp = Shape::RampUpXPos as u8; // 低侧 +X：-X 面全高、+X 面退化
        // 立方体的 +X 面（邻居斜坡在 +X 侧）：斜坡 -X 面全高 → 完全遮挡。
        assert_eq!(
            ADJACENCY.occlusion_four_state(full, ramp, AXIS_X),
            FaceOcclusion::Full
        );
        // 立方体的 -X 面（同一斜坡在 -X 侧）：斜坡 +X 面退化（无覆盖）→ 完全可见。
        // 若用"对称查询"推断会得到错误结果——方向性由此锁定。
        assert_eq!(
            ADJACENCY.occlusion_four_state_neg(full, ramp, AXIS_X),
            FaceOcclusion::None
        );
        // 兼容性：四态 Full 与旧位掩码 API 一致。
        assert_eq!(ADJACENCY.occlusion(full, ramp, AXIS_X), FACE_POS_X);
        assert!(!ADJACENCY.occludes_neg(full, ramp, AXIS_X));
    }

    #[test]
    fn occlusion_partial_is_directional() {
        // 两个斜坡面对面：RampUpXPos 的 +Y 面（三角形 z≤1-x）与
        // RampUpXNeg 的 -Y 面（三角形 z≤x）部分重叠且互不包含 → Partial。
        let up_xpos = Shape::RampUpXPos as u8;
        let up_xneg = Shape::RampUpXNeg as u8;
        assert_eq!(
            ADJACENCY.occlusion_four_state(up_xpos, up_xneg, AXIS_Y),
            FaceOcclusion::Partial
        );
        // 反向：RampUpXNeg 的 +Y 面（z≤x 三角形）相对 RampUpXPos 的 -Y 面
        // （z≤1-x 三角形）同样是 Partial——部分覆盖在两侧对称存在。
        assert_eq!(
            ADJACENCY.occlusion_four_state(up_xneg, up_xpos, AXIS_Y),
            FaceOcclusion::Partial
        );
        // 完整覆盖不对称：用内凹角（-Y 面全高矩形、+Y 面 z≤1-x 三角形）。
        let full = Shape::Full as u8;
        let ic = Shape::InnerCornerUpXPosYPos as u8;
        // full 的 +Y 面（全矩形）被内凹角的 -Y 面（全矩形）完全遮挡 → Full。
        assert_eq!(
            ADJACENCY.occlusion_four_state(full, ic, AXIS_Y),
            FaceOcclusion::Full
        );
        // 但 full 的 -Y 面被内凹角的 +Y 面（z≤1-x 三角形）只部分遮挡 → Partial。
        // 若用"对称查询"推断会得到 Full——方向性由此锁定（PLAN §4.5）。
        assert_eq!(
            ADJACENCY.occlusion_four_state_neg(full, ic, AXIS_Y),
            FaceOcclusion::Partial
        );
    }

    #[test]
    fn complementary_half_faces_detected() {
        // 互补半格经典案例：RampUpXPos（z=1-x 顶面）与 RampDownXNeg
        // （l=1-x 底面）在接触面上互补成完整矩形 z∈[0,1]。
        // RampUpXPos 的 +Y 面：A = {z ≤ 1-x}（三角形）。
        // RampDownXNeg 的 -Y 面：B = {z ≥ 1-x}（三角形）。
        // A ∩ B = ∅（仅边界）、A ∪ B = 全矩形 → Complementary。
        let up_xpos = Shape::RampUpXPos as u8;
        let down_xneg = Shape::RampDownXNeg as u8;
        assert_eq!(
            ADJACENCY.occlusion_four_state(up_xpos, down_xneg, AXIS_Y),
            FaceOcclusion::Complementary
        );
        // 反向视角（-axis 查询）：RampDownXNeg 的 -Y 面相对 RampUpXPos 的
        // +Y 面同样是互补半格（对称）。
        assert_eq!(
            ADJACENCY.occlusion_four_state_neg(down_xneg, up_xpos, AXIS_Y),
            FaceOcclusion::Complementary
        );
        // 非互补对照：RampUpXPos 与 RampDownXPos（l=x）在 +Y 侧有交集
        // （{x ≤ z ≤ 1-x} 非空）→ Partial，不是互补。
        let down_xpos = Shape::RampDownXPos as u8;
        assert_eq!(
            ADJACENCY.occlusion_four_state(up_xpos, down_xpos, AXIS_Y),
            FaceOcclusion::Partial
        );
        // 完整覆盖优先于互补：Full 与 Full 是全包含（Full），不是互补。
        let full = Shape::Full as u8;
        assert_eq!(
            ADJACENCY.occlusion_four_state(full, full, AXIS_Z),
            FaceOcclusion::Full
        );
    }

    #[test]
    fn occlusion_four_state_air_and_full() {
        let air = Shape::Air as u8;
        let full = Shape::Full as u8;
        // 邻居是空气：不覆盖 → None。
        assert_eq!(
            ADJACENCY.occlusion_four_state(full, air, AXIS_X),
            FaceOcclusion::None
        );
        // 本面不存在（空气的面）→ None（防御性）。
        assert_eq!(
            ADJACENCY.occlusion_four_state(air, full, AXIS_X),
            FaceOcclusion::None
        );
        // 立方体之间沿 Z：顶面被上方立方体底面完全遮挡。
        assert_eq!(
            ADJACENCY.occlusion_four_state(full, full, AXIS_Z),
            FaceOcclusion::Full
        );
    }
}
