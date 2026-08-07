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
