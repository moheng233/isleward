//! 形状系统：**固定的 25 种实体形状 + 空气**，及全局静态注册表与形状对邻接表。
//!
//! ## 形状集合（26 个形状号，落在 5 位形状位段内）
//!
//! | 形状号 | 形状 | 变体数 |
//! |---|---|---|
//! | 0 | 空气 | 1 |
//! | 1 | 完整方块 | 1 |
//! | 2..=9 | 斜坡（楔形）：4 水平方向 × 朝上/朝下 | 8 |
//! | 10..=17 | 外凸角楔（屋顶角）：4 朝向 × 朝上/朝下 | 8 |
//! | 18..=25 | 内凹角（=方块切去一角）：4 朝向 × 朝上/朝下 | 8 |
//!
//! 编号 26..=31 为保留区（无效形状，`Shape::from_u8` 返回 `None`）。
//! 方向命名：`XPos` = 低侧在 +X（该水平方向最薄）；`Up` = 顶面倾斜
//! （底面平）、`Down` = 底面倾斜（顶面平）。
//!
//! ## 几何描述（z-高度场）
//!
//! 所有形状都是 **z-单射**：每个 (x, y) 对应一个连续 z 区间 `[l(x,y), u(x,y)]`，
//! 形状 = `{ l ≤ z ≤ u }`。`l`/`u` 是 x、y 一次函数的 min/max 组合：
//!
//! - 斜坡朝上（低侧 +X）：`l = 0`，`u = min(1-x, 1)`
//! - 斜坡朝下（低侧 +X）：`l = max(x, 0)`，`u = 1`
//! - 外凸角朝上（低侧 +X,+Y）：`l = 0`，`u = min(1-x, 1-y)`
//! - 内凹角朝上（低侧 +X,+Y）：`l = 0`，`u = max(1-x, 1-y)`
//!
//! ## 构建（运行时一次，LazyLock 懒初始化）
//!
//! 注册表与邻接表由**数值积分**生成：faces 按面采样覆盖判定、体积/质心按
//! 体积采样积分、邻接遮挡按接触面采样做"b ⊇ a 覆盖"包含判定。采样构建的
//! 精度由测试用解析值（体积 1/2、1/3、2/3，质心关键点，面掩码模式）锁定。
//! 生成后表项**不再变化**，mesh 化热循环依旧只做字节级加载 + 位测试。
//!
//! 这两张表位于区块之外：mesh 化的热循环只碰
//! [`crate::EmissionTable`]，从不随机访问注册表；它们只在
//! **编辑事务结算时**被读取一次（符号组成变化才重建发射表，微秒级）。
//!
//! ## 模块布局
//!
//! - 本文件：`Shape` 枚举、[`ShapeInfo`]、[`SHAPES`] 注册表及数值采样构建。
//! - `adjacency`（私有子模块）：`ShapeAdjacency` / [`ADJACENCY`] 形状对邻接表
//!   （接触面双向包含判定，方向约定见其模块文档）。

use std::sync::LazyLock;

use glam::Vec3;
use simba::simd::{SimdBool, SimdComplexField, SimdPartialOrd, SimdRealField, SimdValue, f32x8};

use crate::consts::*;

mod adjacency;
pub use adjacency::{ADJACENCY, FaceOcclusion, ShapeAdjacency};

mod template;
pub use template::{
    AxisCoverage, SHAPE_FACES, SHAPE_TEMPLATES, ShapeFaces, ShapeTemplate, TemplateSurface,
    TemplateTriangle,
};

/// 实体形状总数（形状号 0..=25；26..=31 为保留区）。
pub const SHAPE_COUNT: usize = 26;

/// 编译期契约：形状集合必须落在 5 位形状位段（0..=31）内。
const _: () = assert!(SHAPE_COUNT <= (1 << 5));

/// 形状系统固定集合（形状号 0..=25）。
///
/// 命名：`XPos`/`XNeg`/`YPos`/`YNeg` = 低侧（最薄方向）的水平方位；
/// `Up` = 顶面倾斜（底面平）、`Down` = 底面倾斜（顶面平）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Shape {
    /// 空气（无面、无体积）。
    Air = 0,
    /// 完整方块。
    Full = 1,
    /// 斜坡朝上，低侧 +X。
    RampUpXPos = 2,
    /// 斜坡朝上，低侧 -X。
    RampUpXNeg = 3,
    /// 斜坡朝上，低侧 +Y。
    RampUpYPos = 4,
    /// 斜坡朝上，低侧 -Y。
    RampUpYNeg = 5,
    /// 斜坡朝下，低侧 +X。
    RampDownXPos = 6,
    /// 斜坡朝下，低侧 -X。
    RampDownXNeg = 7,
    /// 斜坡朝下，低侧 +Y。
    RampDownYPos = 8,
    /// 斜坡朝下，低侧 -Y。
    RampDownYNeg = 9,
    /// 外凸角朝上（屋顶角），低侧 +X,+Y。
    OuterCornerUpXPosYPos = 10,
    /// 外凸角朝上，低侧 -X,+Y。
    OuterCornerUpXNegYPos = 11,
    /// 外凸角朝上，低侧 +X,-Y。
    OuterCornerUpXPosYNeg = 12,
    /// 外凸角朝上，低侧 -X,-Y。
    OuterCornerUpXNegYNeg = 13,
    /// 外凸角朝下，低侧 +X,+Y。
    OuterCornerDownXPosYPos = 14,
    /// 外凸角朝下，低侧 -X,+Y。
    OuterCornerDownXNegYPos = 15,
    /// 外凸角朝下，低侧 +X,-Y。
    OuterCornerDownXPosYNeg = 16,
    /// 外凸角朝下，低侧 -X,-Y。
    OuterCornerDownXNegYNeg = 17,
    /// 内凹角（方块切去顶角），低侧 +X,+Y。
    InnerCornerUpXPosYPos = 18,
    /// 内凹角（方块切去顶角），低侧 -X,+Y。
    InnerCornerUpXNegYPos = 19,
    /// 内凹角（方块切去顶角），低侧 +X,-Y。
    InnerCornerUpXPosYNeg = 20,
    /// 内凹角（方块切去顶角），低侧 -X,-Y。
    InnerCornerUpXNegYNeg = 21,
    /// 内凹角（方块切去底角），低侧 +X,+Y。
    InnerCornerDownXPosYPos = 22,
    /// 内凹角（方块切去底角），低侧 -X,+Y。
    InnerCornerDownXNegYPos = 23,
    /// 内凹角（方块切去底角），低侧 +X,-Y。
    InnerCornerDownXPosYNeg = 24,
    /// 内凹角（方块切去底角），低侧 -X,-Y。
    InnerCornerDownXNegYNeg = 25,
}

impl Shape {
    /// 形状号。
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// 形状号 → 形状（26..=31 保留区返回 `None`）。
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Shape> {
        match v {
            0 => Some(Shape::Air),
            1 => Some(Shape::Full),
            2 => Some(Shape::RampUpXPos),
            3 => Some(Shape::RampUpXNeg),
            4 => Some(Shape::RampUpYPos),
            5 => Some(Shape::RampUpYNeg),
            6 => Some(Shape::RampDownXPos),
            7 => Some(Shape::RampDownXNeg),
            8 => Some(Shape::RampDownYPos),
            9 => Some(Shape::RampDownYNeg),
            10 => Some(Shape::OuterCornerUpXPosYPos),
            11 => Some(Shape::OuterCornerUpXNegYPos),
            12 => Some(Shape::OuterCornerUpXPosYNeg),
            13 => Some(Shape::OuterCornerUpXNegYNeg),
            14 => Some(Shape::OuterCornerDownXPosYPos),
            15 => Some(Shape::OuterCornerDownXNegYPos),
            16 => Some(Shape::OuterCornerDownXPosYNeg),
            17 => Some(Shape::OuterCornerDownXNegYNeg),
            18 => Some(Shape::InnerCornerUpXPosYPos),
            19 => Some(Shape::InnerCornerUpXNegYPos),
            20 => Some(Shape::InnerCornerUpXPosYNeg),
            21 => Some(Shape::InnerCornerUpXNegYNeg),
            22 => Some(Shape::InnerCornerDownXPosYPos),
            23 => Some(Shape::InnerCornerDownXNegYPos),
            24 => Some(Shape::InnerCornerDownXPosYNeg),
            25 => Some(Shape::InnerCornerDownXNegYNeg),
            _ => None,
        }
    }

    /// 全部 25 种实体形状（不含空气）。
    pub const fn solids() -> [Shape; SHAPE_COUNT - 1] {
        [
            Shape::Full,
            Shape::RampUpXPos,
            Shape::RampUpXNeg,
            Shape::RampUpYPos,
            Shape::RampUpYNeg,
            Shape::RampDownXPos,
            Shape::RampDownXNeg,
            Shape::RampDownYPos,
            Shape::RampDownYNeg,
            Shape::OuterCornerUpXPosYPos,
            Shape::OuterCornerUpXNegYPos,
            Shape::OuterCornerUpXPosYNeg,
            Shape::OuterCornerUpXNegYNeg,
            Shape::OuterCornerDownXPosYPos,
            Shape::OuterCornerDownXNegYPos,
            Shape::OuterCornerDownXPosYNeg,
            Shape::OuterCornerDownXNegYNeg,
            Shape::InnerCornerUpXPosYPos,
            Shape::InnerCornerUpXNegYPos,
            Shape::InnerCornerUpXPosYNeg,
            Shape::InnerCornerUpXNegYNeg,
            Shape::InnerCornerDownXPosYPos,
            Shape::InnerCornerDownXNegYPos,
            Shape::InnerCornerDownXPosYNeg,
            Shape::InnerCornerDownXNegYNeg,
        ]
    }

    /// 8 种斜坡变体。
    pub const fn ramps() -> [Shape; 8] {
        [
            Shape::RampUpXPos,
            Shape::RampUpXNeg,
            Shape::RampUpYPos,
            Shape::RampUpYNeg,
            Shape::RampDownXPos,
            Shape::RampDownXNeg,
            Shape::RampDownYPos,
            Shape::RampDownYNeg,
        ]
    }

    /// 8 种外凸角变体。
    pub const fn outer_corners() -> [Shape; 8] {
        [
            Shape::OuterCornerUpXPosYPos,
            Shape::OuterCornerUpXNegYPos,
            Shape::OuterCornerUpXPosYNeg,
            Shape::OuterCornerUpXNegYNeg,
            Shape::OuterCornerDownXPosYPos,
            Shape::OuterCornerDownXNegYPos,
            Shape::OuterCornerDownXPosYNeg,
            Shape::OuterCornerDownXNegYNeg,
        ]
    }

    /// 8 种内凹角变体。
    pub const fn inner_corners() -> [Shape; 8] {
        [
            Shape::InnerCornerUpXPosYPos,
            Shape::InnerCornerUpXNegYPos,
            Shape::InnerCornerUpXPosYNeg,
            Shape::InnerCornerUpXNegYNeg,
            Shape::InnerCornerDownXPosYPos,
            Shape::InnerCornerDownXNegYPos,
            Shape::InnerCornerDownXPosYNeg,
            Shape::InnerCornerDownXNegYNeg,
        ]
    }

    /// 形状的中文名（调试/工具用）。
    pub const fn name(self) -> &'static str {
        match self {
            Shape::Air => "空气",
            Shape::Full => "完整方块",
            Shape::RampUpXPos => "斜坡朝上·低侧+X",
            Shape::RampUpXNeg => "斜坡朝上·低侧-X",
            Shape::RampUpYPos => "斜坡朝上·低侧+Y",
            Shape::RampUpYNeg => "斜坡朝上·低侧-Y",
            Shape::RampDownXPos => "斜坡朝下·低侧+X",
            Shape::RampDownXNeg => "斜坡朝下·低侧-X",
            Shape::RampDownYPos => "斜坡朝下·低侧+Y",
            Shape::RampDownYNeg => "斜坡朝下·低侧-Y",
            Shape::OuterCornerUpXPosYPos => "外凸角朝上·低侧+X+Y",
            Shape::OuterCornerUpXNegYPos => "外凸角朝上·低侧-X+Y",
            Shape::OuterCornerUpXPosYNeg => "外凸角朝上·低侧+X-Y",
            Shape::OuterCornerUpXNegYNeg => "外凸角朝上·低侧-X-Y",
            Shape::OuterCornerDownXPosYPos => "外凸角朝下·低侧+X+Y",
            Shape::OuterCornerDownXNegYPos => "外凸角朝下·低侧-X+Y",
            Shape::OuterCornerDownXPosYNeg => "外凸角朝下·低侧+X-Y",
            Shape::OuterCornerDownXNegYNeg => "外凸角朝下·低侧-X-Y",
            Shape::InnerCornerUpXPosYPos => "内凹角朝上·低侧+X+Y",
            Shape::InnerCornerUpXNegYPos => "内凹角朝上·低侧-X+Y",
            Shape::InnerCornerUpXPosYNeg => "内凹角朝上·低侧+X-Y",
            Shape::InnerCornerUpXNegYNeg => "内凹角朝上·低侧-X-Y",
            Shape::InnerCornerDownXPosYPos => "内凹角朝下·低侧+X+Y",
            Shape::InnerCornerDownXNegYPos => "内凹角朝下·低侧-X+Y",
            Shape::InnerCornerDownXPosYNeg => "内凹角朝下·低侧+X-Y",
            Shape::InnerCornerDownXNegYNeg => "内凹角朝下·低侧-X-Y",
        }
    }
}

/// 形状注册表项：该形状在一个体素单元内的静态几何信息。
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ShapeInfo {
    /// 6 面覆盖掩码：该形状实际存在的面（空气形状 = 0）。
    pub faces: u8,
    /// 体积分数（0..=1）：体素单元内被该形状占据的体积比例。
    pub volume: f32,
    /// 固有质心偏移（格单位，格心为原点；数值积分生成，精度 ~1%）。
    pub centroid: Vec3,
}

// ---------------------------------------------------------------------------
// 内部几何：z-高度场描述
// ---------------------------------------------------------------------------

/// 一维线性函数 `a·t + b`（t ∈ {x, y}）。
#[derive(Clone, Copy)]
struct LinFn {
    a: f32,
    b: f32,
}

/// 两个一维函数分量的组合子。
#[derive(Clone, Copy)]
enum Combine {
    Min,
    Max,
}

/// 形状的高度场描述：`l(x,y) = lu(lx(x), ly(y))`，`u(x,y) = uu(ux(x), uy(y))`，
/// 形状 = `{ l ≤ z ≤ u }`（各分量 clamp 到 [0,1]）。
#[derive(Clone, Copy)]
struct ShapeSpec {
    lx: LinFn,
    ly: LinFn,
    lu: Combine,
    ux: LinFn,
    uy: LinFn,
    uu: Combine,
}

impl ShapeSpec {
    /// 下表面高度（车道泛型：`f32` 标量或 `f32x8` SIMD）。
    #[inline]
    fn l<T: SimdRealField>(&self, x: T, y: T) -> T {
        let fx = T::from_subset(&self.lx.a) * x + T::from_subset(&self.lx.b);
        let fy = T::from_subset(&self.ly.a) * y + T::from_subset(&self.ly.b);
        combine(self.lu, fx, fy).simd_clamp(T::from_subset(&0.0), T::from_subset(&1.0))
    }

    /// 上表面高度（车道泛型）。
    #[inline]
    fn u<T: SimdRealField>(&self, x: T, y: T) -> T {
        let fx = T::from_subset(&self.ux.a) * x + T::from_subset(&self.ux.b);
        let fy = T::from_subset(&self.uy.a) * y + T::from_subset(&self.uy.b);
        combine(self.uu, fx, fy).simd_clamp(T::from_subset(&0.0), T::from_subset(&1.0))
    }

    /// 点是否在形状内（车道泛型：返回 `bool` 或 SIMD 掩码）。
    #[inline]
    fn contains<T: SimdRealField + Copy>(&self, x: T, y: T, z: T) -> T::SimdBool {
        let l = self.l(x, y);
        let u = self.u(x, y);
        z.simd_ge(l) & z.simd_le(u)
    }

    /// 点是否在形状**开内部**（车道泛型）。
    ///
    /// 与 [`Self::contains`] 的唯一区别是边界用严格不等：`l < z < u`。
    /// 用于"正面积重叠"判定——两个形状只在边界相切（共享一条边/一个点）
    /// 时，开内部互不相交，可以视为互补半格；闭合区间会把边界上的采样点
    /// 计为重叠（见 [`super::adjacency::occlusion_pair`] 的 `DISJOINT` 位）。
    #[inline]
    fn contains_open<T: SimdRealField + Copy>(&self, x: T, y: T, z: T) -> T::SimdBool {
        let l = self.l(x, y);
        let u = self.u(x, y);
        z.simd_gt(l) & z.simd_lt(u)
    }
}

#[inline]
fn combine<T: SimdRealField>(op: Combine, a: T, b: T) -> T {
    match op {
        Combine::Min => a.simd_min(b),
        Combine::Max => a.simd_max(b),
    }
}

const fn lin(a: f32, b: f32) -> LinFn {
    LinFn { a, b }
}
/// 常数 0。
const ZERO: LinFn = lin(0.0, 0.0);
/// 常数 1。
const ONE: LinFn = lin(0.0, 1.0);
/// `x`（t 自身）。
const T: LinFn = lin(1.0, 0.0);
/// `1 - t`。
const ONE_MINUS_T: LinFn = lin(-1.0, 1.0);
/// min 组合子。
const MIN: Combine = Combine::Min;
/// max 组合子。
const MAX: Combine = Combine::Max;

const fn spec(lx: LinFn, ly: LinFn, lu: Combine, ux: LinFn, uy: LinFn, uu: Combine) -> ShapeSpec {
    ShapeSpec {
        lx,
        ly,
        lu,
        ux,
        uy,
        uu,
    }
}

/// 26 个形状号的规格表（顺序 = 形状号）。
static SPECS: [ShapeSpec; SHAPE_COUNT] = [
    // 0 Air：空集（l=1 > u=0）。
    spec(ONE, ONE, MIN, ZERO, ZERO, MIN),
    // 1 Full：l=0, u=1。
    spec(ZERO, ZERO, MIN, ONE, ONE, MIN),
    // 2 RampUpXPos：u = min(1-x, 1)。
    spec(ZERO, ZERO, MIN, ONE_MINUS_T, ONE, MIN),
    // 3 RampUpXNeg：u = min(x, 1)。
    spec(ZERO, ZERO, MIN, T, ONE, MIN),
    // 4 RampUpYPos：u = min(1, 1-y)。
    spec(ZERO, ZERO, MIN, ONE, ONE_MINUS_T, MIN),
    // 5 RampUpYNeg：u = min(1, y)。
    spec(ZERO, ZERO, MIN, ONE, T, MIN),
    // 6 RampDownXPos：l = max(x, 0), u = 1。
    spec(T, ZERO, MAX, ONE, ONE, MIN),
    // 7 RampDownXNeg：l = max(1-x, 0), u = 1。
    spec(ONE_MINUS_T, ZERO, MAX, ONE, ONE, MIN),
    // 8 RampDownYPos：l = max(y, 0), u = 1。
    spec(ZERO, T, MAX, ONE, ONE, MIN),
    // 9 RampDownYNeg：l = max(1-y, 0), u = 1。
    spec(ZERO, ONE_MINUS_T, MAX, ONE, ONE, MIN),
    // 10 OuterCornerUpXPosYPos：u = min(1-x, 1-y)。
    spec(ZERO, ZERO, MIN, ONE_MINUS_T, ONE_MINUS_T, MIN),
    // 11 OuterCornerUpXNegYPos：u = min(x, 1-y)。
    spec(ZERO, ZERO, MIN, T, ONE_MINUS_T, MIN),
    // 12 OuterCornerUpXPosYNeg：u = min(1-x, y)。
    spec(ZERO, ZERO, MIN, ONE_MINUS_T, T, MIN),
    // 13 OuterCornerUpXNegYNeg：u = min(x, y)。
    spec(ZERO, ZERO, MIN, T, T, MIN),
    // 14 OuterCornerDownXPosYPos：l = max(x, y), u = 1。
    spec(T, T, MAX, ONE, ONE, MIN),
    // 15 OuterCornerDownXNegYPos：l = max(1-x, y), u = 1。
    spec(ONE_MINUS_T, T, MAX, ONE, ONE, MIN),
    // 16 OuterCornerDownXPosYNeg：l = max(x, 1-y), u = 1。
    spec(T, ONE_MINUS_T, MAX, ONE, ONE, MIN),
    // 17 OuterCornerDownXNegYNeg：l = max(1-x, 1-y), u = 1。
    spec(ONE_MINUS_T, ONE_MINUS_T, MAX, ONE, ONE, MIN),
    // 18 InnerCornerUpXPosYPos：u = max(1-x, 1-y)。
    spec(ZERO, ZERO, MIN, ONE_MINUS_T, ONE_MINUS_T, MAX),
    // 19 InnerCornerUpXNegYPos：u = max(x, 1-y)。
    spec(ZERO, ZERO, MIN, T, ONE_MINUS_T, MAX),
    // 20 InnerCornerUpXPosYNeg：u = max(1-x, y)。
    spec(ZERO, ZERO, MIN, ONE_MINUS_T, T, MAX),
    // 21 InnerCornerUpXNegYNeg：u = max(x, y)。
    spec(ZERO, ZERO, MIN, T, T, MAX),
    // 22 InnerCornerDownXPosYPos：l = min(x, y), u = 1。
    spec(T, T, MIN, ONE, ONE, MIN),
    // 23 InnerCornerDownXNegYPos：l = min(1-x, y), u = 1。
    spec(ONE_MINUS_T, T, MIN, ONE, ONE, MIN),
    // 24 InnerCornerDownXPosYNeg：l = min(x, 1-y), u = 1。
    spec(T, ONE_MINUS_T, MIN, ONE, ONE, MIN),
    // 25 InnerCornerDownXNegYNeg：l = min(1-x, 1-y), u = 1。
    spec(ONE_MINUS_T, ONE_MINUS_T, MIN, ONE, ONE, MIN),
];

// ---------------------------------------------------------------------------
// 数值采样构建
// ---------------------------------------------------------------------------

/// 体积/质心数值积分分辨率（误差 ~1/N）。
const INTEGRATE_N: usize = 128;
/// 面覆盖采样分辨率。
const FACE_N: usize = 128;
/// 邻接遮挡采样分辨率。
const OCCLUSION_N: usize = 96;

/// 形状注册表：`SHAPES[shape]`。形状 0 恒为空气形状；26..=31 为保留项
/// （无面、无体积，视为不可用形状）。
pub static SHAPES: LazyLock<[ShapeInfo; MAX_SHAPES]> = LazyLock::new(build_shapes);

/// 构建形状注册表（运行时数值积分，一次性）。
fn build_shapes() -> [ShapeInfo; MAX_SHAPES] {
    let mut t = [ShapeInfo {
        faces: 0,
        volume: 0.0,
        centroid: Vec3::ZERO,
    }; MAX_SHAPES];
    for (i, spec) in SPECS.iter().enumerate() {
        let mut faces = 0u8;
        for f in 0..6 {
            if face_covered(spec, 1u8 << f) {
                faces |= 1u8 << f;
            }
        }
        let (volume, centroid) = integrate(spec);
        t[i] = ShapeInfo {
            faces,
            volume,
            centroid,
        };
    }
    t
}

/// 体积分数与质心（相对格心）数值积分（SIMD：z 方向 8 车道）。
///
/// 对每个 (x, y) 列，`l`/`u` 是该列常数（`f32x8::splat`），z 方向用一条
/// 8 车道向量一次比较 8 个连续采样点：计数走 `bitmask + popcnt`，质心走
/// `select + 水平求和`。采样网格与标量参考完全一致 ⇒ 体积计数精确相等
/// （一致性测试锁定）。
fn integrate(spec: &ShapeSpec) -> (f32, Vec3) {
    let lanes = f32x8::LANES;
    let n = INTEGRATE_N;
    let step = 1.0 / n as f32;
    let mut vol = 0u64;
    let (mut sx, mut sy, mut sz) = (0f64, 0f64, 0f64);
    for i in 0..n {
        let x = f32x8::splat((i as f32 + 0.5) * step);
        for j in 0..n {
            let y = f32x8::splat((j as f32 + 0.5) * step);
            // 列常数：l/u 只依赖 (x, y)，一次算好，16 个 z 块共享。
            let l = spec.l(x, y);
            let u = spec.u(x, y);
            let mut k = 0usize;
            while k < n {
                let z = f32x8::from(core::array::from_fn(|lane| {
                    ((k + lane) as f32 + 0.5) * step
                }));
                let inside = z.simd_ge(l) & z.simd_le(u);
                let cnt = inside.bitmask().count_ones() as u64;
                vol += cnt;
                sx += x.extract(0) as f64 * cnt as f64;
                sy += y.extract(0) as f64 * cnt as f64;
                sz += z.select(inside, f32x8::splat(0.0)).simd_horizontal_sum() as f64;
                k += lanes;
            }
        }
    }
    let count = (n * n * n) as f64;
    let volume = (vol as f64 / count) as f32;
    let centroid = if vol > 0 {
        Vec3::new(
            (sx / vol as f64 - 0.5) as f32,
            (sy / vol as f64 - 0.5) as f32,
            (sz / vol as f64 - 0.5) as f32,
        )
    } else {
        Vec3::ZERO
    };
    (volume, centroid)
}

/// 面内采样：该面是否存在任何覆盖（SIMD：每块 8 个采样点，`any` 早退）。
fn face_covered(spec: &ShapeSpec, face: u8) -> bool {
    let lanes = f32x8::LANES;
    let n = FACE_N;
    let step = 1.0 / n as f32;
    for i in (0..n).step_by(lanes) {
        let u = f32x8::from(core::array::from_fn(|lane| {
            ((i + lane) as f32 + 0.5) * step
        }));
        for j in (0..n).step_by(lanes) {
            let v = f32x8::from(core::array::from_fn(|lane| {
                ((j + lane) as f32 + 0.5) * step
            }));
            let (x, y, z) = match face {
                FACE_NEG_X => (f32x8::splat(0.0), u, v),
                FACE_POS_X => (f32x8::splat(1.0), u, v),
                FACE_NEG_Y => (u, f32x8::splat(0.0), v),
                FACE_POS_Y => (u, f32x8::splat(1.0), v),
                FACE_NEG_Z => (u, v, f32x8::splat(0.0)),
                FACE_POS_Z => (u, v, f32x8::splat(1.0)),
                _ => unreachable!("面位越界"),
            };
            if spec.contains(x, y, z).any() {
                return true;
            }
        }
    }
    false
}

/// 形状对邻接表、采样判定与 `ShapeAdjacency` 见 [`adjacency`] 模块。
/// 注意：`SHAPES` 注册表仍在本文件定义（`build_shapes` 仅依赖自身采样）。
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

    /// 标量参考实现（神谕）：逐体素扫描积分，用于 SIMD 版逐位一致性对照。
    fn integrate_scalar(spec: &ShapeSpec) -> (f32, Vec3) {
        let n = INTEGRATE_N;
        let step = 1.0 / n as f32;
        let mut vol = 0u64;
        let (mut sx, mut sy, mut sz) = (0f64, 0f64, 0f64);
        for i in 0..n {
            let x = (i as f32 + 0.5) * step;
            for j in 0..n {
                let y = (j as f32 + 0.5) * step;
                for k in 0..n {
                    let z = (k as f32 + 0.5) * step;
                    if spec.contains(x, y, z) {
                        vol += 1;
                        sx += x as f64;
                        sy += y as f64;
                        sz += z as f64;
                    }
                }
            }
        }
        let count = (n * n * n) as f64;
        let volume = (vol as f64 / count) as f32;
        let centroid = if vol > 0 {
            Vec3::new(
                (sx / vol as f64 - 0.5) as f32,
                (sy / vol as f64 - 0.5) as f32,
                (sz / vol as f64 - 0.5) as f32,
            )
        } else {
            Vec3::ZERO
        };
        (volume, centroid)
    }

    /// 标量参考实现（神谕）：逐点面覆盖扫描。
    fn face_covered_scalar(spec: &ShapeSpec, face: u8) -> bool {
        let n = FACE_N;
        let step = 1.0 / n as f32;
        for i in 0..n {
            let u = (i as f32 + 0.5) * step;
            for j in 0..n {
                let v = (j as f32 + 0.5) * step;
                let (x, y, z) = match face {
                    FACE_NEG_X => (0.0, u, v),
                    FACE_POS_X => (1.0, u, v),
                    FACE_NEG_Y => (u, 0.0, v),
                    FACE_POS_Y => (u, 1.0, v),
                    FACE_NEG_Z => (u, v, 0.0),
                    FACE_POS_Z => (u, v, 1.0),
                    _ => unreachable!("面位越界"),
                };
                if spec.contains(x, y, z) {
                    return true;
                }
            }
        }
        false
    }

    #[test]
    fn shape_count_is_fixed() {
        assert_eq!(SHAPE_COUNT, 26);
        // 保留区 26..=31 无效。
        for v in SHAPE_COUNT as u8..32 {
            assert_eq!(Shape::from_u8(v), None);
        }
        // 全集合覆盖。
        assert_eq!(Shape::solids().len(), 25);
        assert_eq!(Shape::ramps().len(), 8);
        assert_eq!(Shape::outer_corners().len(), 8);
        assert_eq!(Shape::inner_corners().len(), 8);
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
        for s in Shape::ramps() {
            assert_close(info(s).volume, 0.5, 0.01, &format!("{} 体积", s.name()));
        }
        for s in Shape::outer_corners() {
            assert_close(
                info(s).volume,
                1.0 / 3.0,
                0.01,
                &format!("{} 体积", s.name()),
            );
        }
        for s in Shape::inner_corners() {
            assert_close(
                info(s).volume,
                2.0 / 3.0,
                0.01,
                &format!("{} 体积", s.name()),
            );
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
        // 内凹角：6 面 - 被切去一侧的面。
        for s in Shape::inner_corners() {
            let up = matches!(
                s,
                Shape::InnerCornerUpXPosYPos
                    | Shape::InnerCornerUpXNegYPos
                    | Shape::InnerCornerUpXPosYNeg
                    | Shape::InnerCornerUpXNegYNeg
            );
            let expect = if up {
                FACE_ALL & !FACE_POS_Z
            } else {
                FACE_ALL & !FACE_NEG_Z
            };
            assert_eq!(f(s), expect, "{} 面掩码", s.name());
        }
        // 保留区无面。
        assert_eq!(SHAPES[SHAPE_COUNT].faces, 0);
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
    fn simd_integration_matches_scalar() {
        // SIMD 版与标量神谕对照：体积计数必须精确相等（同一采样网格、同一判定），
        // 质心因累加顺序不同允许末位浮点差（f32 水平归约引入，容差 1e-6）。
        for (i, spec) in SPECS.iter().enumerate() {
            let (v_simd, c_simd) = integrate(spec);
            let (v_scalar, c_scalar) = integrate_scalar(spec);
            assert_eq!(v_simd, v_scalar, "体积不一致（形状 {i}）");
            for d in 0..3 {
                assert!(
                    (c_simd[d] - c_scalar[d]).abs() <= 1e-6,
                    "质心不一致（形状 {i}, 轴 {d}）：SIMD={} 标量={}",
                    c_simd[d],
                    c_scalar[d]
                );
            }
        }
    }

    #[test]
    fn simd_face_covered_matches_scalar() {
        // 面覆盖判定（`any` 早退）必须与逐点扫描结果精确一致。
        for (i, spec) in SPECS.iter().enumerate() {
            for f in 0..6 {
                assert_eq!(
                    face_covered(spec, 1u8 << f),
                    face_covered_scalar(spec, 1u8 << f),
                    "面覆盖不一致（形状 {i}, 面 {f}）"
                );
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

    /// SIMD 积分 vs 标量神谕的微基准（benchmark crate；默认忽略；release 运行）：
    /// `cargo test --release -p voxel -- --ignored --nocapture`
    #[test]
    #[ignore = "性能基准（release 手动运行）"]
    fn bench_integration_simd_vs_scalar() {
        use benchmark::benchmark_block;
        let rounds = 200usize;
        let simd = benchmark_block!(rounds, {
            for spec in SPECS.iter() {
                std::hint::black_box(integrate(spec));
            }
        });
        let scalar = benchmark_block!(rounds, {
            for spec in SPECS.iter() {
                std::hint::black_box(integrate_scalar(spec));
            }
        });
        report("integrate 26 形状", &simd, &scalar);
    }
}
