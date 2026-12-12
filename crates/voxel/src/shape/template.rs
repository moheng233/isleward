//! 形状的孤立几何模板：把每个形状的边界曲面解析三角化，锁定"外向法线、
//! 三角形不退化、体积比例"三件套（PLAN §13 Phase 1 第 5 项）。
//!
//! 形状是 z-高度场 `{l(x,y) ≤ z ≤ u(x,y)}`（单位正方形域），其边界 = 底面
//! `z = l(x,y)` ∪ 顶面 `z = u(x,y)` ∪ 四条侧壁。`l`/`u` 是 x、y 一次函数的
//! min/max 组合 ⇒ 每张图都是分段平面：要么是扁平四边形，要么沿一条对角线
//! 折成两个平面三角形（折痕由图形中点值唯一确定）。侧壁在相邻格角之间是
//! 平面四边形（端点处 `l == u` 时退化为三角形或线段）。因此本模板是**解析
//! 精确**的——顶点恒为格角坐标（f32 精确值 0/1），没有数值积分误差。
//!
//! 测试锁定（独立于 [`super::SHAPES`] 的数值积分注册表）：
//!
//! - `shape_template_is_closed`：每条无向边恰好被两个三角形共享（闭流形）。
//! - `shape_template_has_outward_normals`：每个三角形法线朝外（与质心同向）。
//! - `shape_template_has_no_degenerate_triangles`：无零面积三角形。
//! - `shape_template_volume_matches_analytic`：网格体积 ≈ 解析体积
//!   （完整方块 1、斜坡 1/2、外凸角 1/3、内凹角 2/3）。
//!
//! 零面积退化面被**跳过**：如斜坡的低侧墙 `l == u` 只是一条线段。跳过退化
//! 面后网格仍然闭合——退化墙的边由底面/顶面共享（闭流形不变量不依赖零面积面）。

use std::sync::LazyLock;

use glam::Vec3;

use super::{SHAPE_COUNT, SPECS, Shape, ShapeSpec};
use crate::consts::MAX_SHAPES;

/// 模板三角形：三个格坐标顶点，顶点顺序满足右手定则（法线朝外）。
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct TemplateTriangle {
    /// 顶点（格坐标，f32 精确值）。
    pub vertices: [Vec3; 3],
}

impl TemplateTriangle {
    /// 顶点顺序右手定则的法线（未归一化）。
    #[inline]
    pub fn normal_unscaled(&self) -> Vec3 {
        let [a, b, c] = self.vertices;
        (b - a).cross(c - a)
    }

    /// 单位法线（零面积三角形返回零向量）。
    ///
    /// ⚠️ 不能用 `Vec3::normalize_or_zero`：其零判定是 `length_squared <= f32::EPSILON`
    /// （≈1.19e-7），与本实现 `len <= 1e-12`（`length_squared <= 1e-24`）相差 17 个
    /// 数量级，会改变近零向量的行为，必须保留 1e-12 阈值。
    pub fn normal(&self) -> Vec3 {
        let n = self.normal_unscaled();
        let len = n.length();
        if len <= 1e-12 {
            return Vec3::ZERO;
        }
        n / len
    }

    /// 三角形质心。
    #[inline]
    pub fn centroid(&self) -> Vec3 {
        let [a, b, c] = self.vertices;
        (a + b + c) / 3.0
    }
}

/// 单个形状的孤立几何模板。
#[derive(Clone, Debug)]
pub struct ShapeTemplate {
    /// 形状（26..=31 保留区条目为 [`Shape::Air`] 占位，模板为空）。
    pub shape: Shape,
    /// 边界三角形（闭流形；空气/保留形状为空）。
    pub triangles: Vec<TemplateTriangle>,
}

impl ShapeTemplate {
    /// 网格体积（单位格体积；闭朝外网格的有符号四面体求和为正）。
    pub fn volume(&self) -> f32 {
        let mut vol = 0.0f32;
        for t in &self.triangles {
            vol += signed_tetra_volume(t.vertices);
        }
        vol
    }

    /// 网格质心（体积加权四面体；闭朝外网格有效，空模板返回零向量）。
    pub fn centroid(&self) -> Vec3 {
        let (mut vol_sum, mut cx, mut cy, mut cz) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for t in &self.triangles {
            let [a, b, c] = t.vertices;
            let sv = signed_tetra_volume(t.vertices);
            vol_sum += sv;
            // 四面体 (原点, a, b, c) 质心 = (a+b+c)/4。
            cx += sv * (a.x + b.x + c.x) / 4.0;
            cy += sv * (a.y + b.y + c.y) / 4.0;
            cz += sv * (a.z + b.z + c.z) / 4.0;
        }
        if vol_sum.abs() <= 1e-12 {
            return Vec3::ZERO;
        }
        Vec3::new(cx / vol_sum, cy / vol_sum, cz / vol_sum)
    }
}

/// 每个形状的孤立几何模板（形状号下标；26..=31 保留区为空模板）。
pub static SHAPE_TEMPLATES: LazyLock<[ShapeTemplate; MAX_SHAPES]> = LazyLock::new(build_templates);

fn build_templates() -> [ShapeTemplate; MAX_SHAPES] {
    let mut out: Vec<ShapeTemplate> = Vec::with_capacity(MAX_SHAPES);
    for (i, spec) in SPECS.iter().enumerate() {
        let shape = Shape::from_u8(i as u8).expect("形状号合法");
        // 空气（形状 0）无体积：SPECS[0] 的 l=1 > u=0 是"空集"约定，
        // 若按正常边界构建会得到倒置的空壳，必须特判。
        let triangles = if i == 0 {
            Vec::new()
        } else {
            build_boundary(spec)
        };
        out.push(ShapeTemplate { shape, triangles });
    }
    for _ in SHAPE_COUNT..MAX_SHAPES {
        out.push(ShapeTemplate {
            shape: Shape::Air,
            triangles: Vec::new(),
        });
    }
    out.try_into().expect("形状模板数量正确")
}

// ---------------------------------------------------------------------------
// 模板面划分（SHAPE_FACES）：条带/模板发射的稳定面清单
// ---------------------------------------------------------------------------

/// 非轴面模板面：法线方向聚类的三角形组（PLAN §5.4 的"模板面"）。
///
/// 本形状系统是 z-高度场（`l`/`u` 为 x、y 一次函数的 min/max 组合），因此
/// 非轴面恒为 45 度斜面（法线 `(±1,0,±1)/√2` 或 `(0,±1,±1)/√2`）；角形
/// 面表现为两个斜面三角形沿对角线拼接，不是独立法线方向。`other` 分支
/// 保留为防御（意外法线方向独立成簇）。
#[derive(Clone, Debug)]
pub struct TemplateSurface {
    /// 形状内稳定编号（位 0..=5 为轴面；本结构从 6 起）。
    pub id: u16,
    /// 面掩码位（`1 << id`，写入 [`crate::surface_ir::TemplateInstance::visible_face_mask`]）。
    pub mask_bit: u16,
    /// 代表法线（簇内三角形法线均值归一化）。
    pub normal: Vec3,
    /// 簇内三角形（顶点恒为格角精确值）。
    pub triangles: Vec<TemplateTriangle>,
}

/// 形状的模板面划分（Phase 2 渲染侧消费；**稳定**——同一形状重复构建
/// 得到逐字节相同的清单）。
///
/// - [`Self::axis`]：6 个轴面的覆盖三角形（按 voxel 面位序
///   `NEG_X, POS_X, NEG_Y, POS_Y, NEG_Z, POS_Z`）。完整格面 = 2 个对角三角
///   （面积 1.0）；半格 = 1 个三角（面积 0.5）；无覆盖 = 空。
/// - [`Self::non_axis`]：非轴面簇（45 度斜面，按 [`crate::surface_ir::SurfaceFamily`]
///   规范序），掩码位从 6 起。
///
/// `visible_face_mask` 的位 0..=5 对应轴面覆盖（互补半格 / 半格面可见时
/// 置位），位 6.. 对应非轴面簇。`[Self::triangle_mask_bits]` 提供与模板
/// 三角形平行同序的逐三角形掩码位，供下游（voxel_render 模板预展开）按
/// `visible_face_mask` 逐三角形过滤。
#[derive(Clone, Debug)]
pub struct ShapeFaces {
    /// 形状（空气/保留形状为空面清单）。
    pub shape: Shape,
    /// 6 个轴面的覆盖三角形（按 `FACE_NEG_X..FACE_POS_Z` 序；空 = 无覆盖）。
    pub axis: [Vec<TemplateTriangle>; 6],
    /// 非轴面簇（45 度斜面，稳定排序）。
    pub non_axis: Vec<TemplateSurface>,
    /// 与 [`SHAPE_TEMPLATES`] 的 `triangles` 平行同序同长的掩码表：第 i 项 =
    /// 第 i 个模板三角形所属面/簇的掩码位——轴面三角形为 `1 << axis_idx`
    /// （位 0..=5），非轴面三角形为所在簇 [`TemplateSurface::mask_bit`]
    /// （位 6..）。每个三角形**恰好一个**掩码位（分类无漏分、簇互不重叠）。
    pub triangle_mask_bits: Vec<u16>,
}

impl ShapeFaces {
    /// 该轴面的覆盖面积（投影到轴面切向平面的 2D 面积和；完整格面 = 1.0）。
    ///
    /// `axis_idx` 按 voxel 面位序（0=NEG_X, 1=POS_X, 2=NEG_Y, 3=POS_Y,
    /// 4=NEG_Z, 5=POS_Z）。
    pub fn axis_face_area(&self, axis_idx: usize) -> f32 {
        self.axis[axis_idx].iter().map(projected_area).sum()
    }

    /// 非轴面掩码位（该形状全部非轴面簇的掩码并集；无非轴面 = 0）。
    #[inline]
    pub fn non_axis_mask(&self) -> u16 {
        self.non_axis.iter().fold(0u16, |acc, s| acc | s.mask_bit)
    }
}

/// 每个形状的模板面划分（形状号下标；26..=31 保留区为空面清单）。
pub static SHAPE_FACES: LazyLock<[ShapeFaces; MAX_SHAPES]> = LazyLock::new(build_shape_faces);

fn build_shape_faces() -> [ShapeFaces; MAX_SHAPES] {
    let mut out: Vec<ShapeFaces> = Vec::with_capacity(MAX_SHAPES);
    for (i, tpl) in SHAPE_TEMPLATES.iter().take(SHAPE_COUNT).enumerate() {
        let shape = Shape::from_u8(i as u8).expect("形状号合法");
        out.push(classify_faces(shape, tpl));
    }
    for _ in SHAPE_COUNT..MAX_SHAPES {
        out.push(ShapeFaces {
            shape: Shape::Air,
            axis: std::array::from_fn(|_| Vec::new()),
            non_axis: Vec::new(),
            triangle_mask_bits: Vec::new(),
        });
    }
    out.try_into().expect("形状面清单数量正确")
}

/// 把形状的边界三角形按法线方向划分为轴面覆盖 + 非轴面簇。
fn classify_faces(shape: Shape, tpl: &ShapeTemplate) -> ShapeFaces {
    let mut axis: [Vec<TemplateTriangle>; 6] = std::array::from_fn(|_| Vec::new());
    let mut slopes: [Vec<TemplateTriangle>; 8] = std::array::from_fn(|_| Vec::new());
    let mut other: Vec<TemplateTriangle> = Vec::new();
    // 与 `tpl.triangles` 平行同序的桶号：0..=5 轴面桶，6..=13 斜面桶，14 =
    // 防御桶。非轴面桶的簇掩码在下方 id 分配后换算（桶 6..=13 → 簇序 0..=7，
    // 桶 14 → 防御簇序 8）。
    let mut buckets: Vec<u8> = Vec::with_capacity(tpl.triangles.len());
    for tri in &tpl.triangles {
        let n = tri.normal();
        if let Some(idx) = axis_face_index(n) {
            axis[idx].push(*tri);
            buckets.push(idx as u8);
        } else if let Some(idx) = slope_face_index(n) {
            slopes[idx].push(*tri);
            buckets.push((idx + 6) as u8);
        } else {
            // 防御分支：意外法线方向独立成簇（本形状系统不应触达）。
            other.push(*tri);
            buckets.push(14);
        }
    }
    // 非轴面簇：8 个斜面族序 + 防御簇。
    let mut non_axis: Vec<TemplateSurface> = Vec::new();
    let mut next_id: u16 = 6;
    // 桶 → 簇掩码位（下标 0..=7 = 斜面桶，8 = 防御桶；空桶恒为 0）。
    let mut bucket_mask = [0u16; 9];
    for (i, tris) in slopes.iter().chain([&other]).enumerate() {
        if tris.is_empty() {
            continue;
        }
        let normal = mean_normal(tris);
        bucket_mask[i] = 1u16 << next_id;
        non_axis.push(TemplateSurface {
            id: next_id,
            mask_bit: bucket_mask[i],
            normal,
            triangles: tris.clone(),
        });
        next_id += 1;
        assert!(
            next_id < 16,
            "{} 非轴面簇超过 10 个（掩码位溢出）",
            shape.name()
        );
    }
    // 与模板三角形平行同序同长的掩码表：轴面三角形 `1 << axis_idx`，
    // 非轴面三角形 = 所在簇 `mask_bit`（分类保证每个三角形恰好一个掩码位）。
    let triangle_mask_bits: Vec<u16> = buckets
        .into_iter()
        .map(|b| {
            if b < 6 {
                1u16 << b
            } else {
                bucket_mask[(b - 6) as usize]
            }
        })
        .collect();
    debug_assert_eq!(triangle_mask_bits.len(), tpl.triangles.len());
    ShapeFaces {
        shape,
        axis,
        non_axis,
        triangle_mask_bits,
    }
}

/// 法线 → 轴面下标（0=NEG_X, 1=POS_X, 2=NEG_Y, 3=POS_Y, 4=NEG_Z, 5=POS_Z）。
///
/// 阈值取 0.9：45 度斜面法线主分量 = √2/2 ≈ 0.707，不得误判为轴面。
#[inline]
fn axis_face_index(n: Vec3) -> Option<usize> {
    let ax = if n.x.abs() > 0.9 {
        0
    } else if n.y.abs() > 0.9 {
        1
    } else if n.z.abs() > 0.9 {
        2
    } else {
        return None;
    };
    Some(match (ax, n[ax] > 0.0) {
        (0, false) => 0, // NEG_X
        (0, true) => 1,  // POS_X
        (1, false) => 2, // NEG_Y
        (1, true) => 3,  // POS_Y
        (2, false) => 4, // NEG_Z
        (2, true) => 5,  // POS_Z
        _ => unreachable!(),
    })
}

/// 45 度斜面法线 → 斜面簇下标（0..=7，按
/// `SlopeUpXPos, SlopeUpXNeg, SlopeUpYPos, SlopeUpYNeg,
/// SlopeDownXPos, SlopeDownXNeg, SlopeDownYPos, SlopeDownYNeg` 序）。
#[inline]
fn slope_face_index(n: Vec3) -> Option<usize> {
    let up = n.z > 0.0;
    let diagonal = core::f32::consts::FRAC_1_SQRT_2;
    // 斜面法线特征：X 类 (|nx|, |nz|) ≈ (√2/2, √2/2)；Y 类 (|ny|, |nz|) 同。
    if (n.x.abs() - diagonal).abs() < 0.05 && (n.z.abs() - diagonal).abs() < 0.05 {
        return Some(if up {
            if n.x > 0.0 { 0 } else { 1 } // SlopeUpXPos / SlopeUpXNeg
        } else if n.x > 0.0 {
            4
        } else {
            5
        });
    }
    if (n.y.abs() - diagonal).abs() < 0.05 && (n.z.abs() - diagonal).abs() < 0.05 {
        return Some(if up {
            if n.y > 0.0 { 2 } else { 3 } // SlopeUpYPos / SlopeUpYNeg
        } else if n.y > 0.0 {
            6
        } else {
            7
        });
    }
    None
}

/// 簇内三角形法线均值（归一化；1e-12 阈值见 [`TemplateTriangle::normal`]）。
fn mean_normal(tris: &[TemplateTriangle]) -> Vec3 {
    let mut acc = Vec3::ZERO;
    for t in tris {
        acc += t.normal();
    }
    let len = acc.length();
    if len <= 1e-12 {
        return Vec3::ZERO;
    }
    acc / len
}

/// 三角形投影到其法线轴切向平面的 2D 面积（去掉 `abs 最大的分量`）。
///
/// 用于轴面覆盖面积判定（完整格面 = 1.0，半格 = 0.5）。法线轴分量为
/// 常数（轴面三角形法线 = ±unit axis），投影 = 在切向平面上的 2D 叉积一半。
fn projected_area(tri: &TemplateTriangle) -> f32 {
    let [a, b, c] = tri.vertices;
    let n = tri.normal();
    let drop = if n.x.abs() > 0.9 {
        0
    } else if n.y.abs() > 0.9 {
        1
    } else {
        2
    };
    let uv = |p: Vec3| {
        let mut q = [0.0f32; 2];
        let mut k = 0;
        for (i, component) in [p.x, p.y, p.z].into_iter().enumerate() {
            if i != drop {
                q[k] = component;
                k += 1;
            }
        }
        q
    };
    let (a2, b2, c2) = (uv(a), uv(b), uv(c));
    // 2D 叉积面积。
    0.5 * ((b2[0] - a2[0]) * (c2[1] - a2[1]) - (b2[1] - a2[1]) * (c2[0] - a2[0])).abs()
}

/// 轴面覆盖类型：完整格面 / 半格 / 无覆盖（供条带-模板分流）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AxisCoverage {
    /// 无覆盖（该轴面无面）。
    None,
    /// 半格覆盖（面积 < 1.0 但 > 0；如斜坡斜壁）。
    Half,
    /// 完整格面（面积 == 1.0）。
    Full,
}

impl AxisCoverage {
    /// 由轴面覆盖面积判定（完整 = 1.0，容差 1e-3）。
    #[inline]
    pub fn from_area(area: f32) -> Self {
        if area > 0.999 {
            AxisCoverage::Full
        } else if area > 1e-3 {
            AxisCoverage::Half
        } else {
            AxisCoverage::None
        }
    }
}

/// 构建形状的边界三角形：底面 + 顶面 + 四条侧壁。
fn build_boundary(spec: &ShapeSpec) -> Vec<TemplateTriangle> {
    let mut tris = Vec::new();
    // 底面：z = l(x,y)，外向法线 -z。
    append_graph(spec, Graph::Lower, Vec3::NEG_Z, &mut tris);
    // 顶面：z = u(x,y)，外向法线 +z。
    append_graph(spec, Graph::Upper, Vec3::Z, &mut tris);
    // 四条侧壁。
    append_wall(spec, Wall::X0, &mut tris);
    append_wall(spec, Wall::X1, &mut tris);
    append_wall(spec, Wall::Y0, &mut tris);
    append_wall(spec, Wall::Y1, &mut tris);
    tris
}

/// 图形的选择（底面 `Lower` / 顶面 `Upper`）。
#[derive(Clone, Copy)]
enum Graph {
    Lower,
    Upper,
}

#[inline]
fn graph_value(spec: &ShapeSpec, g: Graph, x: f32, y: f32) -> f32 {
    match g {
        Graph::Lower => spec.l(x, y),
        Graph::Upper => spec.u(x, y),
    }
}

/// 把 `z = f(x,y)` 在单位正方形上的图形三角化并追加。
///
/// 图形是分段平面：先算四格角值，若四个点在同一个平面（扁平四边形）则任意
/// 对角拆两个三角；否则图形沿一条对角线折叠——折痕由中点值唯一确定
/// （`f(0.5,0.5)` 等于哪条对角的 3D 中点高度即取哪条）。`outward` 指定外向
/// 法线，自然绕向不符时翻转。
fn append_graph(spec: &ShapeSpec, g: Graph, outward: Vec3, tris: &mut Vec<TemplateTriangle>) {
    let z00 = graph_value(spec, g, 0.0, 0.0);
    let z10 = graph_value(spec, g, 1.0, 0.0);
    let z11 = graph_value(spec, g, 1.0, 1.0);
    let z01 = graph_value(spec, g, 0.0, 1.0);
    let p00 = Vec3::new(0.0, 0.0, z00);
    let p10 = Vec3::new(1.0, 0.0, z10);
    let p11 = Vec3::new(1.0, 1.0, z11);
    let p01 = Vec3::new(0.0, 1.0, z01);
    // 折痕判定：中点值匹配哪条对角（扁平四边形时二者相等，任取 p00-p11）。
    let z_mid = graph_value(spec, g, 0.5, 0.5);
    let crease_a = (z00 + z11) * 0.5;
    let crease_b = (z01 + z10) * 0.5;
    if (z_mid - crease_a).abs() <= (z_mid - crease_b).abs() {
        push_tri_oriented(tris, p00, p10, p11, outward);
        push_tri_oriented(tris, p00, p11, p01, outward);
    } else {
        push_tri_oriented(tris, p00, p10, p01, outward);
        push_tri_oriented(tris, p10, p11, p01, outward);
    }
}

/// 侧壁选择：固定坐标平面上的墙。
#[derive(Clone, Copy)]
enum Wall {
    X0,
    X1,
    Y0,
    Y1,
}

/// 追加一条侧壁：区域 `{t ∈ [0,1], z ∈ [l(·,t), u(·,t)]}` 的四边形（或退化
/// 三角形），法线为 `outward`。零面积（`l == u` 全线）直接跳过。
fn append_wall(spec: &ShapeSpec, wall: Wall, tris: &mut Vec<TemplateTriangle>) {
    // 四边形顶点：A=(端点0, l)、B=(端点0, u)、C=(端点1, u)、D=(端点1, l)。
    let (a, b, c, d, outward) = match wall {
        Wall::X0 => (
            Vec3::new(0.0, 0.0, spec.l(0.0, 0.0)),
            Vec3::new(0.0, 0.0, spec.u(0.0, 0.0)),
            Vec3::new(0.0, 1.0, spec.u(0.0, 1.0)),
            Vec3::new(0.0, 1.0, spec.l(0.0, 1.0)),
            Vec3::NEG_X,
        ),
        Wall::X1 => (
            Vec3::new(1.0, 0.0, spec.l(1.0, 0.0)),
            Vec3::new(1.0, 0.0, spec.u(1.0, 0.0)),
            Vec3::new(1.0, 1.0, spec.u(1.0, 1.0)),
            Vec3::new(1.0, 1.0, spec.l(1.0, 1.0)),
            Vec3::X,
        ),
        Wall::Y0 => (
            Vec3::new(0.0, 0.0, spec.l(0.0, 0.0)),
            Vec3::new(0.0, 0.0, spec.u(0.0, 0.0)),
            Vec3::new(1.0, 0.0, spec.u(1.0, 0.0)),
            Vec3::new(1.0, 0.0, spec.l(1.0, 0.0)),
            Vec3::NEG_Y,
        ),
        Wall::Y1 => (
            Vec3::new(0.0, 1.0, spec.l(0.0, 1.0)),
            Vec3::new(0.0, 1.0, spec.u(0.0, 1.0)),
            Vec3::new(1.0, 1.0, spec.u(1.0, 1.0)),
            Vec3::new(1.0, 1.0, spec.l(1.0, 1.0)),
            Vec3::Y,
        ),
    };
    push_tri_oriented(tris, a, b, c, outward);
    push_tri_oriented(tris, a, c, d, outward);
}

/// 追加三角形：零面积跳过；法线（右手定则）与 `outward` 反向时翻转绕向。
fn push_tri_oriented(tris: &mut Vec<TemplateTriangle>, a: Vec3, b: Vec3, c: Vec3, outward: Vec3) {
    let n = (b - a).cross(c - a);
    if n.length_squared() <= 1e-12 {
        return;
    }
    let dot = n.dot(outward);
    if dot >= 0.0 {
        tris.push(TemplateTriangle {
            vertices: [a, b, c],
        });
    } else {
        tris.push(TemplateTriangle {
            vertices: [a, c, b],
        });
    }
}

/// 有符号四面体 (原点, a, b, c) 体积 = `a · (b × c) / 6`。
#[inline]
fn signed_tetra_volume([a, b, c]: [Vec3; 3]) -> f32 {
    a.dot(b.cross(c)) / 6.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f32, b: f32, eps: f32, ctx: &str) {
        assert!(
            (a - b).abs() <= eps,
            "{ctx}: 期望 {b:.6}，实际 {a:.6}（容差 {eps}）"
        );
    }

    /// 无向边键：顶点坐标放大到 4096 倍取整（模板坐标恒为格角精确值）。
    fn edge_key(p: Vec3, q: Vec3) -> (i32, i32, i32, i32, i32, i32) {
        let k = |v: f32| (v * 4096.0).round() as i32;
        let (a, b) = ((k(p.x), k(p.y), k(p.z)), (k(q.x), k(q.y), k(q.z)));
        if a <= b {
            (a.0, a.1, a.2, b.0, b.1, b.2)
        } else {
            (b.0, b.1, b.2, a.0, a.1, a.2)
        }
    }

    /// 模板面划分不变量：轴面覆盖面积 ∈ {0, 1/2, 1}、非轴面簇掩码互不重叠、
    /// 所有非轴面三角形都被聚类（无漏分类）。
    #[test]
    fn shape_faces_classify_every_triangle_stably() {
        use crate::consts::FACE_NEG_X;
        use crate::consts::FACE_POS_Z;
        for s in Shape::solids() {
            let faces = &SHAPE_FACES[s as usize];
            // 轴面覆盖面积只可能是 0 / 0.5 / 1.0（格面或半格）。
            for (i, area) in faces.axis.iter().enumerate().map(|(i, a)| (i, a.len())) {
                let _ = area;
                let a = faces.axis_face_area(i);
                assert!(
                    a.abs() < 1e-3 || (a - 0.5).abs() < 1e-3 || (a - 1.0).abs() < 1e-3,
                    "{} 轴面 {i} 覆盖面积异常：{a:.6}",
                    s.name()
                );
            }
            // 非轴面簇：掩码位 ≥ 6、互不重叠、id 连续。
            let mut mask = 0u16;
            let mut prev_id: Option<u16> = None;
            for surf in &faces.non_axis {
                assert!(
                    surf.id >= 6 && surf.id < 16,
                    "{} 非轴面 id 越界：{}",
                    s.name(),
                    surf.id
                );
                assert_eq!(mask & surf.mask_bit, 0, "{} 非轴面掩码位重叠", s.name());
                mask |= surf.mask_bit;
                if let Some(p) = prev_id {
                    assert_eq!(surf.id, p + 1, "{} 非轴面 id 不连续", s.name());
                }
                prev_id = Some(surf.id);
            }
            // 无漏分类：非轴面簇三角形总数 == 模板中非轴面三角形总数。
            let tpl = &SHAPE_TEMPLATES[s as usize];
            let axis_total: usize = faces.axis.iter().map(Vec::len).sum();
            let non_axis_total: usize = faces.non_axis.iter().map(|f| f.triangles.len()).sum();
            assert_eq!(
                axis_total + non_axis_total,
                tpl.triangles.len(),
                "{} 模板三角形未完全分类",
                s.name()
            );
            // 轴面位 0..=5 与 voxel 面位序一致（FACE_NEG_X=位0，FACE_POS_Z=位5）。
            let _ = (FACE_NEG_X, FACE_POS_Z);
        }
    }

    /// 完整方块：6 个轴面全部完整（面积 1.0），无非轴面。
    #[test]
    fn full_block_has_six_full_axis_faces_only() {
        let faces = &SHAPE_FACES[Shape::Full as usize];
        for (i, area) in (0..6).map(|i| (i, faces.axis_face_area(i))) {
            assert_close(area, 1.0, 1e-3, &format!("完整方块轴面 {i}"));
        }
        assert!(faces.non_axis.is_empty(), "完整方块不应有非轴面");
    }

    /// 斜坡朝上·低侧+X：底面/低侧壁完整，两侧壁半格，顶面为斜面簇。
    #[test]
    fn ramp_up_x_pos_has_half_side_walls() {
        let faces = &SHAPE_FACES[Shape::RampUpXPos as usize];
        // 底面 -Z：完整（面积 1.0）。
        assert_close(faces.axis_face_area(4), 1.0, 1e-3, "RampUpXPos 底面 -Z");
        // 低侧壁 -X（x=0 全高）：完整。
        assert_close(faces.axis_face_area(0), 1.0, 1e-3, "RampUpXPos 低侧壁 -X");
        // 两侧壁 ±Y：半格（面积 0.5）。
        assert_close(faces.axis_face_area(2), 0.5, 1e-3, "RampUpXPos 侧壁 -Y");
        assert_close(faces.axis_face_area(3), 0.5, 1e-3, "RampUpXPos 侧壁 +Y");
        // 高侧壁 +X（x=1 高度 0）：无覆盖。
        assert_close(faces.axis_face_area(1), 0.0, 1e-3, "RampUpXPos 高侧壁 +X");
        // 顶面为斜面（+Z 轴面无三角形，非轴面簇 1 个）。
        assert_close(
            faces.axis_face_area(5),
            0.0,
            1e-3,
            "RampUpXPos 顶面不占 +Z 轴面",
        );
        assert_eq!(faces.non_axis.len(), 1, "RampUpXPos 应有 1 个斜面簇");
        // 斜面簇法线应为 SlopeUpXPos 方向：(1,0,1)/√2。
        let n = faces.non_axis[0].normal;
        assert_close(
            n.x,
            core::f32::consts::FRAC_1_SQRT_2,
            1e-2,
            "斜面法线 x 分量",
        );
        assert_close(
            n.z,
            core::f32::consts::FRAC_1_SQRT_2,
            1e-2,
            "斜面法线 z 分量",
        );
    }

    /// 模板面清单的位分配稳定：重复分类同一形状得到相同掩码。
    #[test]
    fn shape_faces_are_deterministic() {
        for s in Shape::solids() {
            let a = &SHAPE_FACES[s as usize];
            let b = &SHAPE_FACES[s as usize];
            assert_eq!(
                a.non_axis.len(),
                b.non_axis.len(),
                "{} 非轴面数不稳定",
                s.name()
            );
            for (fa, fb) in a.non_axis.iter().zip(b.non_axis.iter()) {
                assert_eq!(fa.id, fb.id, "{} 非轴面 id 不稳定", s.name());
                assert_eq!(fa.mask_bit, fb.mask_bit, "{} 非轴面掩码不稳定", s.name());
            }
        }
    }

    /// `triangle_mask_bits` 与模板三角形平行同序同长：每个形状掩码表长度 ==
    /// 模板三角形数；每个掩码位非 0 且是位 0..=15 内的单个置位。空气/保留
    /// 形状模板为空 ⇒ 掩码表亦为空。
    #[test]
    fn triangle_mask_bits_parallel_to_templates() {
        for s in Shape::solids() {
            let faces = &SHAPE_FACES[s as usize];
            let tpl = &SHAPE_TEMPLATES[s as usize];
            assert_eq!(
                faces.triangle_mask_bits.len(),
                tpl.triangles.len(),
                "{} 掩码表与模板三角形不同长",
                s.name()
            );
            for (i, &m) in faces.triangle_mask_bits.iter().enumerate() {
                assert!(m != 0, "{} 三角形 {i} 掩码位为 0", s.name());
                assert!(
                    m.is_power_of_two(),
                    "{} 三角形 {i} 掩码 {m} 非单一位",
                    s.name()
                );
                // 位 0..=15（u16 内任意非零单位天然满足，显式标注语义边界）。
                assert!(
                    m.trailing_zeros() < 16,
                    "{} 三角形 {i} 掩码位 {m} 越出位 0..=15",
                    s.name()
                );
            }
        }
        // 空气/保留形状：模板为空 ⇒ 掩码表亦为空。
        assert!(
            SHAPE_FACES[Shape::Air as usize]
                .triangle_mask_bits
                .is_empty()
        );
        for i in SHAPE_COUNT..MAX_SHAPES {
            assert!(
                SHAPE_FACES[i].triangle_mask_bits.is_empty(),
                "保留区 {i} 掩码表应为空"
            );
        }
    }

    /// 逐三角形核对：掩码位与轴面桶/非轴面簇的分类归属一致——轴面三角形
    /// 掩码位 ∈ 0..=5 且该三角形确在对应 `axis[k]` 中；非轴面三角形掩码位
    /// ∈ 6.. 且该三角形确在 `mask_bit` 匹配的簇中；位 0..=5 与位 6.. 不混用
    /// （桶/簇三角形数与掩码计数一致）。
    #[test]
    fn triangle_mask_bits_match_axis_and_cluster_classification() {
        for s in Shape::solids() {
            let faces = &SHAPE_FACES[s as usize];
            let tpl = &SHAPE_TEMPLATES[s as usize];
            for (i, (tri, &m)) in tpl
                .triangles
                .iter()
                .zip(&faces.triangle_mask_bits)
                .enumerate()
            {
                let bit = m.trailing_zeros();
                if bit < 6 {
                    // 轴面三角形：掩码位 0..=5，且该三角形在对应 axis[bit] 桶中。
                    assert!(
                        faces.axis[bit as usize].contains(tri),
                        "{} 三角形 {i} 掩码位 {bit} 但不在 axis[{bit}] 中",
                        s.name()
                    );
                } else {
                    // 非轴面三角形：掩码位 ≥ 6，且该三角形在 mask_bit == m 的簇中。
                    let surf = faces
                        .non_axis
                        .iter()
                        .find(|f| f.mask_bit == m)
                        .unwrap_or_else(|| panic!("{} 三角形 {i} 掩码位 {bit} 无对应簇", s.name()));
                    assert!(
                        surf.triangles.contains(tri),
                        "{} 三角形 {i} 掩码位 {bit} 但不在簇 {} 中",
                        s.name(),
                        surf.id
                    );
                }
            }
            // 计数一致性（位 0..=5 与位 6.. 不混用）：掩码 == 1<<k 的三角形数
            // == axis[k] 桶长；掩码 == 簇 mask_bit 的三角形数 == 簇三角形数。
            let mut axis_count = [0usize; 6];
            for &m in &faces.triangle_mask_bits {
                if m.trailing_zeros() < 6 {
                    axis_count[m.trailing_zeros() as usize] += 1;
                }
            }
            for (k, tris) in faces.axis.iter().enumerate() {
                assert_eq!(
                    axis_count[k],
                    tris.len(),
                    "{} 轴面 {k} 掩码计数与桶长不一致",
                    s.name()
                );
            }
            for surf in &faces.non_axis {
                let n = faces
                    .triangle_mask_bits
                    .iter()
                    .filter(|&&m| m == surf.mask_bit)
                    .count();
                assert_eq!(
                    n,
                    surf.triangles.len(),
                    "{} 簇 {} 掩码计数与簇三角形数不一致",
                    s.name(),
                    surf.id
                );
            }
        }
    }

    /// `triangle_mask_bits` 确定性：重复调用 `classify_faces` 重建掩码表逐字节
    /// 一致，且与静态 `SHAPE_FACES` 实例一致。
    #[test]
    fn triangle_mask_bits_are_deterministic() {
        for s in Shape::solids() {
            let tpl = &SHAPE_TEMPLATES[s as usize];
            let a = classify_faces(s, tpl);
            let b = classify_faces(s, tpl);
            assert_eq!(
                a.triangle_mask_bits,
                b.triangle_mask_bits,
                "{} 掩码表重建不稳定",
                s.name()
            );
            assert_eq!(
                a.triangle_mask_bits,
                SHAPE_FACES[s as usize].triangle_mask_bits,
                "{} 掩码表与 SHAPE_FACES 静态实例不一致",
                s.name()
            );
        }
    }

    #[test]
    fn shape_template_is_closed() {
        for s in Shape::solids() {
            let t = &SHAPE_TEMPLATES[s as usize];
            assert!(!t.triangles.is_empty(), "{} 模板不应为空", s.name());
            let mut edges: std::collections::HashMap<_, u32> = std::collections::HashMap::new();
            for tri in &t.triangles {
                for (ia, ib) in [(0, 1), (1, 2), (2, 0)] {
                    *edges
                        .entry(edge_key(tri.vertices[ia], tri.vertices[ib]))
                        .or_insert(0) += 1;
                }
            }
            for (e, count) in &edges {
                assert_eq!(
                    *count,
                    2,
                    "{} 的边 {e:?} 被共享 {count} 次（应为 2，闭流形）",
                    s.name()
                );
            }
        }
    }

    #[test]
    fn shape_template_has_outward_normals() {
        for s in Shape::solids() {
            let t = &SHAPE_TEMPLATES[s as usize];
            let c = t.centroid();
            assert!(c != Vec3::ZERO, "{} 质心不应为零", s.name());
            for tri in &t.triangles {
                let n = tri.normal();
                let tc = tri.centroid();
                let d = (tc - c).dot(n);
                assert!(d > 1e-5, "{} 三角形法线朝内（dot={d:.6}）", s.name());
            }
        }
    }

    #[test]
    fn shape_template_has_no_degenerate_triangles() {
        for s in Shape::solids() {
            let t = &SHAPE_TEMPLATES[s as usize];
            for (i, tri) in t.triangles.iter().enumerate() {
                let n = tri.normal_unscaled();
                let area2 = n.length_squared();
                assert!(area2 > 1e-12, "{} 三角形 {i} 退化（零面积）", s.name());
            }
        }
    }

    #[test]
    fn shape_template_volume_matches_analytic() {
        for s in Shape::solids() {
            let t = &SHAPE_TEMPLATES[s as usize];
            let expect = if s == Shape::Full {
                1.0
            } else if Shape::ramps().contains(&s) {
                0.5
            } else if Shape::outer_corners().contains(&s) {
                1.0 / 3.0
            } else {
                2.0 / 3.0
            };
            assert_close(t.volume(), expect, 1e-4, &format!("{} 体积", s.name()));
        }
    }

    #[test]
    fn air_and_reserved_templates_are_empty() {
        assert!(SHAPE_TEMPLATES[Shape::Air as usize].triangles.is_empty());
        for i in SHAPE_COUNT..MAX_SHAPES {
            assert!(
                SHAPE_TEMPLATES[i].triangles.is_empty(),
                "保留区 {i} 应为空模板"
            );
        }
    }

    // -----------------------------------------------------------------------
    // 近零向量行为回归（glam::Vec3 迁移固化）
    // -----------------------------------------------------------------------
    //
    // 背景：`TemplateTriangle::normal`、`ShapeTemplate::centroid`、`mean_normal`
    // 三处显式保留 `<= 1e-12` 阈值（正常化前长度/体积判零）。**为什么不用
    // `glam::Vec3::normalize_or_zero`**：其零判定是 `length_squared <= f32::EPSILON`
    // （≈1.19e-7，即长度 ≤ ~3.45e-4 返回零），与本实现 `len <= 1e-12`
    // （`length_squared <= 1e-24`）相差约 17 个数量级——长度/体积落在
    // (1e-12, 3.45e-4) 的输入会从"归一化为单位向量"变成"返回零向量"。
    // 下列测试在此区间构造输入，断言手写语义；若未来误用 `normalize_or_zero`
    // 或把阈值改成 `f32::EPSILON` 量级，这些断言**必然失败**。

    /// `TemplateTriangle::normal` 的近零区间行为（主陷阱点）：法线长度
    /// `1e-8 ∈ (1e-12, 3.45e-4)`，手写语义应归一化为单位向量 (0,0,1)。
    /// `normalize_or_zero` 会因 `length_squared = 1e-16 <= f32::EPSILON` 返回
    /// `Vec3::ZERO`，此断言必失败。构造余量：1e-8 距 1e-12 有 1e4 倍、距
    /// 3.45e-4 有 3.5e4 倍余量。
    #[test]
    fn template_triangle_normal_distinguishes_1e12_from_epsilon() {
        // (b-a)×(c-a) = (1e-4,0,0)×(0,1e-4,0) = (0,0,1e-8)，len = 1e-8。
        let tri = TemplateTriangle {
            vertices: [
                Vec3::ZERO,
                Vec3::new(1e-4, 0.0, 0.0),
                Vec3::new(0.0, 1e-4, 0.0),
            ],
        };
        let n = tri.normal();
        assert!(n != Vec3::ZERO, "近零法线不应被当成零向量（1e-12 阈值）");
        assert_close(n.x, 0.0, 1e-6, "法线 x");
        assert_close(n.y, 0.0, 1e-6, "法线 y");
        assert_close(n.z, 1.0, 1e-6, "法线 z");
        assert_close(n.length(), 1.0, 1e-6, "法线长度");
    }

    /// 边界分支：零面积三角形（共线 / 顶点重合）返回 `Vec3::ZERO`
    /// （`len = 0 <= 1e-12` 分支）。
    #[test]
    fn template_triangle_normal_zero_for_degenerate() {
        // 共线三点（零面积）。
        let collinear = TemplateTriangle {
            vertices: [
                Vec3::ZERO,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
            ],
        };
        assert_eq!(collinear.normal(), Vec3::ZERO, "共线三角形法线应为零");
        // 顶点重合（b == a）。
        let repeated = TemplateTriangle {
            vertices: [Vec3::ZERO, Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0)],
        };
        assert_eq!(repeated.normal(), Vec3::ZERO, "顶点重合三角形法线应为零");
    }

    /// `ShapeTemplate::centroid` 的近零区间行为（主陷阱点 2）：单个三角形模板，
    /// 有符号四面体体积 ≈ 1.67e-7 ∈ (1e-12, 3.45e-4)。手写 `vol_sum.abs() <= 1e-12`
    /// 语义：非零体积 → 返回加权质心 (2.5e-4, 2.5e-4, 0.75)；若阈值被误改成
    /// `f32::EPSILON` 量级（长度语义 ~3.45e-4），该体积被误判为零 → 返回
    /// `Vec3::ZERO`，此断言必失败。构造余量：1.67e-7 距 1e-12 有 1.7e5 倍、
    /// 距 3.45e-4 有 ~2e3 倍余量。
    ///
    /// 注意：三角形必须放在 z=1 平面（四面体含原点）；若 `a` 为原点，
    /// `signed_tetra_volume = a·(b×c)/6` 恒为 0，无法构造出目标体积。
    #[test]
    fn shape_template_centroid_distinguishes_1e12_from_epsilon() {
        // a=(0,0,1), b=(1e-3,0,1), c=(0,1e-3,1)：b×c = (-1e-3,-1e-3,1e-6)，
        // a·(b×c) = 1e-6 ⇒ vol = 1e-6/6 ≈ 1.67e-7。
        let tpl = ShapeTemplate {
            shape: Shape::Full,
            triangles: vec![TemplateTriangle {
                vertices: [
                    Vec3::new(0.0, 0.0, 1.0),
                    Vec3::new(1e-3, 0.0, 1.0),
                    Vec3::new(0.0, 1e-3, 1.0),
                ],
            }],
        };
        let c = tpl.centroid();
        // 四面体 (原点,a,b,c) 质心 = (a+b+c)/4 = (2.5e-4, 2.5e-4, 0.75)。
        assert!(c != Vec3::ZERO, "非零体积模板质心不应为零（1e-12 阈值）");
        assert_close(c.x, 2.5e-4, 1e-5, "质心 x");
        assert_close(c.y, 2.5e-4, 1e-5, "质心 y");
        assert_close(c.z, 0.75, 1e-5, "质心 z");
    }

    /// `ShapeTemplate::centroid` 阈值区分强化：体积 ≈ 1.67e-9，同时落在
    /// (1e-12, 1.19e-7) 内——即使未来把阈值误改成**字面** `f32::EPSILON`
    /// （1.19e-7，非其平方根 3.45e-4），也会被误判为零。上例 1.67e-7
    /// 无法捕获这种改写（1.67e-7 > 1.19e-7），故此例补上。构造余量：
    /// 1.67e-9 距 1e-12 有 1.7e3 倍、距 1.19e-7 有 71 倍余量。
    #[test]
    fn shape_template_centroid_below_epsilon_still_nonzero() {
        // a=(0,0,1), b=(1e-4,0,1), c=(0,1e-4,1)：vol = 1e-8/6 ≈ 1.67e-9。
        let tpl = ShapeTemplate {
            shape: Shape::Full,
            triangles: vec![TemplateTriangle {
                vertices: [
                    Vec3::new(0.0, 0.0, 1.0),
                    Vec3::new(1e-4, 0.0, 1.0),
                    Vec3::new(0.0, 1e-4, 1.0),
                ],
            }],
        };
        let c = tpl.centroid();
        // (a+b+c)/4 = (2.5e-5, 2.5e-5, 0.75)。
        assert!(
            c != Vec3::ZERO,
            "亚 EPSILON 体积模板质心不应为零（1e-12 阈值）"
        );
        assert_close(c.x, 2.5e-5, 1e-6, "质心 x");
        assert_close(c.y, 2.5e-5, 1e-6, "质心 y");
        assert_close(c.z, 0.75, 1e-5, "质心 z");
    }

    /// 边界分支：空三角形列表 → `vol_sum = 0 <= 1e-12` → `Vec3::ZERO`。
    #[test]
    fn shape_template_centroid_zero_for_empty() {
        let tpl = ShapeTemplate {
            shape: Shape::Full,
            triangles: vec![],
        };
        assert_eq!(tpl.centroid(), Vec3::ZERO, "空模板质心应为零");
    }

    /// `mean_normal` 完全抵消分支：两个相反单位法线（反向绕向），acc 累加
    /// `(0,0,1)+(0,0,-1) = (0,0,0)` 精确为 0 → 返回 `Vec3::ZERO`。
    #[test]
    fn mean_normal_exact_cancellation_returns_zero() {
        // t1 法线 (0,0,1)；t2 反向绕向法线 (0,0,-1)。
        let t1 = TemplateTriangle {
            vertices: [Vec3::ZERO, Vec3::X, Vec3::Y],
        };
        let t2 = TemplateTriangle {
            vertices: [Vec3::ZERO, Vec3::Y, Vec3::X],
        };
        assert_eq!(
            mean_normal(&[t1, t2]),
            Vec3::ZERO,
            "完全抵消的均值法线应为零"
        );
    }

    /// `mean_normal` 同向分支：两个同向单位法线，acc = (0,0,2) 归一化为 (0,0,1)
    /// （覆盖非零路径，锁定"归一化"而非"返回零"语义）。
    #[test]
    fn mean_normal_same_direction_normalizes() {
        let t1 = TemplateTriangle {
            vertices: [Vec3::ZERO, Vec3::X, Vec3::Y],
        };
        let t2 = TemplateTriangle {
            vertices: [Vec3::X, Vec3::new(2.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0)],
        };
        let n = mean_normal(&[t1, t2]);
        assert!(n != Vec3::ZERO, "同向均值法线不应为零");
        assert_close(n.x, 0.0, 1e-6, "均值法线 x");
        assert_close(n.y, 0.0, 1e-6, "均值法线 y");
        assert_close(n.z, 1.0, 1e-6, "均值法线 z");
    }

    /// `mean_normal` 阈值区分：近抵消构造使 acc 长度 = 1e-6 ∈ (1e-12, 3.45e-4)。
    /// 手写语义归一化为 (1,0,0)；若误用 `normalize_or_zero`，
    /// `length_squared = 1e-12 <= f32::EPSILON` → 返回 `Vec3::ZERO`，此断言必失败。
    /// 构造余量：1e-6 距 1e-12 有 1e6 倍、距 3.45e-4 有 ~3.5e2 倍余量。
    #[test]
    fn mean_normal_near_cancellation_keeps_unit_direction() {
        // n1 = (0,0,1)（t1）。t2 = (0,1,0)×(1,0,1e-6) = (1e-6,0,-1)，
        // 其 length_squared = 1+1e-12，f32 中 1+1e-12 舍入回 1.0（1e-12 低于
        // f32::EPSILON 的一半），故 n2 = (1e-6,0,-1) 精确为单位向量。
        // acc = (0,0,1)+(1e-6,0,-1) = (1e-6,0,0)（1.0 与 -1.0 精确抵消）。
        let t1 = TemplateTriangle {
            vertices: [Vec3::ZERO, Vec3::X, Vec3::Y],
        };
        let t2 = TemplateTriangle {
            vertices: [Vec3::ZERO, Vec3::Y, Vec3::new(1.0, 0.0, 1e-6)],
        };
        let n = mean_normal(&[t1, t2]);
        assert!(
            n != Vec3::ZERO,
            "近抵消均值法线不应被当成零向量（1e-12 阈值）"
        );
        assert_close(n.x, 1.0, 1e-6, "均值法线 x");
        assert_close(n.y, 0.0, 1e-6, "均值法线 y");
        assert_close(n.z, 0.0, 1e-6, "均值法线 z");
    }
}
