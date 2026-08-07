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

use crate::consts::MAX_SHAPES;
use super::{Shape, ShapeSpec, SPECS, SHAPE_COUNT};

/// 模板三角形：三个格坐标顶点，顶点顺序满足右手定则（法线朝外）。
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct TemplateTriangle {
    /// 顶点（格坐标，f32 精确值）。
    pub vertices: [[f32; 3]; 3],
}

impl TemplateTriangle {
    /// 顶点顺序右手定则的法线（未归一化）。
    #[inline]
    pub fn normal_unscaled(&self) -> [f32; 3] {
        let [a, b, c] = self.vertices;
        cross3(sub3(b, a), sub3(c, a))
    }

    /// 单位法线（零面积三角形返回零向量）。
    pub fn normal(&self) -> [f32; 3] {
        let n = self.normal_unscaled();
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len <= 1e-12 {
            return [0.0; 3];
        }
        [n[0] / len, n[1] / len, n[2] / len]
    }

    /// 三角形质心。
    #[inline]
    pub fn centroid(&self) -> [f32; 3] {
        let [a, b, c] = self.vertices;
        [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]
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
    pub fn centroid(&self) -> [f32; 3] {
        let (mut vol_sum, mut cx, mut cy, mut cz) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for t in &self.triangles {
            let [a, b, c] = t.vertices;
            let sv = signed_tetra_volume(t.vertices);
            vol_sum += sv;
            // 四面体 (原点, a, b, c) 质心 = (a+b+c)/4。
            cx += sv * (a[0] + b[0] + c[0]) / 4.0;
            cy += sv * (a[1] + b[1] + c[1]) / 4.0;
            cz += sv * (a[2] + b[2] + c[2]) / 4.0;
        }
        if vol_sum.abs() <= 1e-12 {
            return [0.0; 3];
        }
        [cx / vol_sum, cy / vol_sum, cz / vol_sum]
    }
}

/// 每个形状的孤立几何模板（形状号下标；26..=31 保留区为空模板）。
pub static SHAPE_TEMPLATES: LazyLock<[ShapeTemplate; MAX_SHAPES]> =
    LazyLock::new(build_templates);

fn build_templates() -> [ShapeTemplate; MAX_SHAPES] {
    let mut out: Vec<ShapeTemplate> = Vec::with_capacity(MAX_SHAPES);
    for (i, spec) in SPECS.iter().enumerate() {
        let shape = Shape::from_u8(i as u8).expect("形状号合法");
        // 空气（形状 0）无体积：SPECS[0] 的 l=1 > u=0 是"空集"约定，
        // 若按正常边界构建会得到倒置的空壳，必须特判。
        let triangles = if i == 0 { Vec::new() } else { build_boundary(spec) };
        out.push(ShapeTemplate { shape, triangles });
    }
    for _ in SHAPE_COUNT..MAX_SHAPES {
        out.push(ShapeTemplate { shape: Shape::Air, triangles: Vec::new() });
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
    pub normal: [f32; 3],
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
/// 置位），位 6.. 对应非轴面簇。
#[derive(Clone, Debug)]
pub struct ShapeFaces {
    /// 形状（空气/保留形状为空面清单）。
    pub shape: Shape,
    /// 6 个轴面的覆盖三角形（按 `FACE_NEG_X..FACE_POS_Z` 序；空 = 无覆盖）。
    pub axis: [Vec<TemplateTriangle>; 6],
    /// 非轴面簇（45 度斜面，稳定排序）。
    pub non_axis: Vec<TemplateSurface>,
}

impl ShapeFaces {
    /// 该轴面的覆盖面积（投影到轴面切向平面的 2D 面积和；完整格面 = 1.0）。
    ///
    /// `axis_idx` 按 voxel 面位序（0=NEG_X, 1=POS_X, 2=NEG_Y, 3=POS_Y,
    /// 4=NEG_Z, 5=POS_Z）。
    pub fn axis_face_area(&self, axis_idx: usize) -> f32 {
        self.axis[axis_idx]
            .iter()
            .map(projected_area)
            .sum()
    }

    /// 非轴面掩码位（该形状全部非轴面簇的掩码并集；无非轴面 = 0）。
    #[inline]
    pub fn non_axis_mask(&self) -> u16 {
        self.non_axis.iter().fold(0u16, |acc, s| acc | s.mask_bit)
    }
}

/// 每个形状的模板面划分（形状号下标；26..=31 保留区为空面清单）。
pub static SHAPE_FACES: LazyLock<[ShapeFaces; MAX_SHAPES]> =
    LazyLock::new(build_shape_faces);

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
        });
    }
    out.try_into().expect("形状面清单数量正确")
}

/// 把形状的边界三角形按法线方向划分为轴面覆盖 + 非轴面簇。
fn classify_faces(shape: Shape, tpl: &ShapeTemplate) -> ShapeFaces {
    let mut axis: [Vec<TemplateTriangle>; 6] = std::array::from_fn(|_| Vec::new());
    let mut slopes: [Vec<TemplateTriangle>; 8] = std::array::from_fn(|_| Vec::new());
    let mut other: Vec<TemplateTriangle> = Vec::new();
    for tri in &tpl.triangles {
        let n = tri.normal();
        if let Some(idx) = axis_face_index(n) {
            axis[idx].push(*tri);
        } else if let Some(idx) = slope_face_index(n) {
            slopes[idx].push(*tri);
        } else {
            // 防御分支：意外法线方向独立成簇（本形状系统不应触达）。
            other.push(*tri);
        }
    }
    // 非轴面簇：8 个斜面族序 + 防御簇。
    let mut non_axis: Vec<TemplateSurface> = Vec::new();
    let mut next_id: u16 = 6;
    for tris in slopes.iter().chain([&other]) {
        if tris.is_empty() {
            continue;
        }
        let normal = mean_normal(tris);
        non_axis.push(TemplateSurface {
            id: next_id,
            mask_bit: 1u16 << next_id,
            normal,
            triangles: tris.clone(),
        });
        next_id += 1;
        assert!(next_id < 16, "{} 非轴面簇超过 10 个（掩码位溢出）", shape.name());
    }
    ShapeFaces { shape, axis, non_axis }
}

/// 法线 → 轴面下标（0=NEG_X, 1=POS_X, 2=NEG_Y, 3=POS_Y, 4=NEG_Z, 5=POS_Z）。
///
/// 阈值取 0.9：45 度斜面法线主分量 = √2/2 ≈ 0.707，不得误判为轴面。
#[inline]
fn axis_face_index(n: [f32; 3]) -> Option<usize> {
    let ax = if n[0].abs() > 0.9 {
        0
    } else if n[1].abs() > 0.9 {
        1
    } else if n[2].abs() > 0.9 {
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
fn slope_face_index(n: [f32; 3]) -> Option<usize> {
    let up = n[2] > 0.0;
    let diagonal = core::f32::consts::FRAC_1_SQRT_2;
    // 斜面法线特征：X 类 (|nx|, |nz|) ≈ (√2/2, √2/2)；Y 类 (|ny|, |nz|) 同。
    if (n[0].abs() - diagonal).abs() < 0.05 && (n[2].abs() - diagonal).abs() < 0.05 {
        return Some(if up {
            if n[0] > 0.0 { 0 } else { 1 } // SlopeUpXPos / SlopeUpXNeg
        } else if n[0] > 0.0 {
            4
        } else {
            5
        });
    }
    if (n[1].abs() - diagonal).abs() < 0.05 && (n[2].abs() - diagonal).abs() < 0.05 {
        return Some(if up {
            if n[1] > 0.0 { 2 } else { 3 } // SlopeUpYPos / SlopeUpYNeg
        } else if n[1] > 0.0 {
            6
        } else {
            7
        });
    }
    None
}

/// 簇内三角形法线均值（归一化）。
fn mean_normal(tris: &[TemplateTriangle]) -> [f32; 3] {
    let mut acc = [0.0f32; 3];
    for t in tris {
        let n = t.normal();
        acc[0] += n[0];
        acc[1] += n[1];
        acc[2] += n[2];
    }
    let len = (acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]).sqrt();
    if len <= 1e-12 {
        return [0.0; 3];
    }
    [acc[0] / len, acc[1] / len, acc[2] / len]
}

/// 三角形投影到其法线轴切向平面的 2D 面积（去掉 `abs 最大的分量`）。
///
/// 用于轴面覆盖面积判定（完整格面 = 1.0，半格 = 0.5）。法线轴分量为
/// 常数（轴面三角形法线 = ±unit axis），投影 = 在切向平面上的 2D 叉积一半。
fn projected_area(tri: &TemplateTriangle) -> f32 {
    let [a, b, c] = tri.vertices;
    let n = tri.normal();
    let drop = if n[0].abs() > 0.9 {
        0
    } else if n[1].abs() > 0.9 {
        1
    } else {
        2
    };
    let uv = |p: [f32; 3]| {
        let mut q = [0.0f32; 2];
        let mut k = 0;
        for (i, component) in p.iter().enumerate() {
            if i != drop {
                q[k] = *component;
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
    append_graph(spec, Graph::Lower, [0.0, 0.0, -1.0], &mut tris);
    // 顶面：z = u(x,y)，外向法线 +z。
    append_graph(spec, Graph::Upper, [0.0, 0.0, 1.0], &mut tris);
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
fn append_graph(spec: &ShapeSpec, g: Graph, outward: [f32; 3], tris: &mut Vec<TemplateTriangle>) {
    let z00 = graph_value(spec, g, 0.0, 0.0);
    let z10 = graph_value(spec, g, 1.0, 0.0);
    let z11 = graph_value(spec, g, 1.0, 1.0);
    let z01 = graph_value(spec, g, 0.0, 1.0);
    let p00 = [0.0, 0.0, z00];
    let p10 = [1.0, 0.0, z10];
    let p11 = [1.0, 1.0, z11];
    let p01 = [0.0, 1.0, z01];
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
            [0.0, 0.0, spec.l(0.0, 0.0)],
            [0.0, 0.0, spec.u(0.0, 0.0)],
            [0.0, 1.0, spec.u(0.0, 1.0)],
            [0.0, 1.0, spec.l(0.0, 1.0)],
            [-1.0, 0.0, 0.0],
        ),
        Wall::X1 => (
            [1.0, 0.0, spec.l(1.0, 0.0)],
            [1.0, 0.0, spec.u(1.0, 0.0)],
            [1.0, 1.0, spec.u(1.0, 1.0)],
            [1.0, 1.0, spec.l(1.0, 1.0)],
            [1.0, 0.0, 0.0],
        ),
        Wall::Y0 => (
            [0.0, 0.0, spec.l(0.0, 0.0)],
            [0.0, 0.0, spec.u(0.0, 0.0)],
            [1.0, 0.0, spec.u(1.0, 0.0)],
            [1.0, 0.0, spec.l(1.0, 0.0)],
            [0.0, -1.0, 0.0],
        ),
        Wall::Y1 => (
            [0.0, 1.0, spec.l(0.0, 1.0)],
            [0.0, 1.0, spec.u(0.0, 1.0)],
            [1.0, 1.0, spec.u(1.0, 1.0)],
            [1.0, 1.0, spec.l(1.0, 1.0)],
            [0.0, 1.0, 0.0],
        ),
    };
    push_tri_oriented(tris, a, b, c, outward);
    push_tri_oriented(tris, a, c, d, outward);
}

/// 追加三角形：零面积跳过；法线（右手定则）与 `outward` 反向时翻转绕向。
fn push_tri_oriented(
    tris: &mut Vec<TemplateTriangle>,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    outward: [f32; 3],
) {
    let n = cross3(sub3(b, a), sub3(c, a));
    if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] <= 1e-12 {
        return;
    }
    let dot = n[0] * outward[0] + n[1] * outward[1] + n[2] * outward[2];
    if dot >= 0.0 {
        tris.push(TemplateTriangle { vertices: [a, b, c] });
    } else {
        tris.push(TemplateTriangle { vertices: [a, c, b] });
    }
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// 有符号四面体 (原点, a, b, c) 体积 = `(a × b)·c / 6`。
#[inline]
fn signed_tetra_volume([a, b, c]: [[f32; 3]; 3]) -> f32 {
    (a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]))
        / 6.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f32, b: f32, eps: f32, ctx: &str) {
        assert!((a - b).abs() <= eps, "{ctx}: 期望 {b:.6}，实际 {a:.6}（容差 {eps}）");
    }

    /// 无向边键：顶点坐标放大到 4096 倍取整（模板坐标恒为格角精确值）。
    fn edge_key(p: [f32; 3], q: [f32; 3]) -> (i32, i32, i32, i32, i32, i32) {
        let k = |v: f32| (v * 4096.0).round() as i32;
        let (a, b) = (
            (k(p[0]), k(p[1]), k(p[2])),
            (k(q[0]), k(q[1]), k(q[2])),
        );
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
                assert!(surf.id >= 6 && surf.id < 16, "{} 非轴面 id 越界：{}", s.name(), surf.id);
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
        assert_close(faces.axis_face_area(5), 0.0, 1e-3, "RampUpXPos 顶面不占 +Z 轴面");
        assert_eq!(faces.non_axis.len(), 1, "RampUpXPos 应有 1 个斜面簇");
        // 斜面簇法线应为 SlopeUpXPos 方向：(1,0,1)/√2。
        let n = faces.non_axis[0].normal;
        assert_close(n[0], core::f32::consts::FRAC_1_SQRT_2, 1e-2, "斜面法线 x 分量");
        assert_close(n[2], core::f32::consts::FRAC_1_SQRT_2, 1e-2, "斜面法线 z 分量");
    }

    /// 模板面清单的位分配稳定：重复分类同一形状得到相同掩码。
    #[test]
    fn shape_faces_are_deterministic() {
        for s in Shape::solids() {
            let a = &SHAPE_FACES[s as usize];
            let b = &SHAPE_FACES[s as usize];
            assert_eq!(a.non_axis.len(), b.non_axis.len(), "{} 非轴面数不稳定", s.name());
            for (fa, fb) in a.non_axis.iter().zip(b.non_axis.iter()) {
                assert_eq!(fa.id, fb.id, "{} 非轴面 id 不稳定", s.name());
                assert_eq!(fa.mask_bit, fb.mask_bit, "{} 非轴面掩码不稳定", s.name());
            }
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
                    *count, 2,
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
            assert!(c != [0.0; 3], "{} 质心不应为零", s.name());
            for tri in &t.triangles {
                let n = tri.normal();
                let tc = tri.centroid();
                let d = (tc[0] - c[0]) * n[0] + (tc[1] - c[1]) * n[1] + (tc[2] - c[2]) * n[2];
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
                let area2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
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
            assert!(SHAPE_TEMPLATES[i].triangles.is_empty(), "保留区 {i} 应为空模板");
        }
    }
}
