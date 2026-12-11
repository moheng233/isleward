//! Chunk8 覆盖审计：只从生产模板的顶点及绕序重建期望，不生成贪婪矩形。

use std::collections::BTreeMap;
use voxel::{Symbol, shape::SHAPE_TEMPLATES};

const EDGE: usize = 8;
const HALO: usize = 10;
const DIRS: [&str; 6] = ["-X", "+X", "-Y", "+Y", "-Z", "+Z"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OracleStats {
    pub expected_axis_units: usize,
    pub actual_axis_units: usize,
    pub expected_slope_tris: usize,
    pub actual_slope_tris: usize,
    /// 期望且已匹配的半轴面三角形数（走 PackedSlopeTri 流）。
    pub partial_axis_tris: usize,
    /// 期望且已匹配的非轴三角形数。
    pub non_axis_tris: usize,
}

#[derive(Debug, Default)]
struct Geometry {
    full: [bool; 6],
    // 原模板顺序；None 表示非轴三角。
    tri_dirs: Vec<Option<usize>>,
}

fn geometry() -> crate::Result<Vec<Geometry>> {
    SHAPE_TEMPLATES
        .iter()
        .enumerate()
        .map(|(shape, template)| {
            let mut g = Geometry::default();
            let mut projections: [Vec<u8>; 6] = std::array::from_fn(|_| Vec::new());
            if template.triangles.len() > 16 {
                return Err(format!("oracle 模板 shape={shape} 超过 16 个可打包的三角形").into());
            }
            for (tri, triangle) in template.triangles.iter().enumerate() {
                let mut p = [[0i32; 3]; 3];
                for (dst, v) in p.iter_mut().zip(triangle.vertices) {
                    for (coord, value) in dst.iter_mut().zip(v.to_array()) {
                        *coord = match value {
                            0.0 => 0,
                            1.0 => 1,
                            _ => {
                                return Err(format!(
                                    "oracle 模板 shape={shape} tri={tri} 顶点 {v:?} 不在格角"
                                )
                                .into());
                            }
                        };
                    }
                }
                let a: [i32; 3] = std::array::from_fn(|i| p[1][i] - p[0][i]);
                let b: [i32; 3] = std::array::from_fn(|i| p[2][i] - p[0][i]);
                let n = [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ];
                let dir = match n.iter().filter(|&&c| c != 0).count() {
                    0 => {
                        return Err(format!("oracle 模板 shape={shape} tri={tri} 退化").into());
                    }
                    1 => {
                        let axis = n.iter().position(|&c| c != 0).unwrap();
                        let side = usize::from(n[axis] > 0);
                        if !p.iter().all(|v| v[axis] == side as i32) {
                            return Err(format!(
                                "oracle 模板 shape={shape} tri={tri} 轴面绕序不是朝外：{p:?} n={n:?}"
                            )
                            .into());
                        }
                        let dir = 2 * axis + side;
                        let mask = p.iter().fold(0, |mask, v| {
                            mask | (1 << (v[(axis + 1) % 3] + 2 * v[(axis + 2) % 3]))
                        });
                        projections[dir].push(mask);
                        Some(dir)
                    }
                    _ => None,
                };
                g.tri_dirs.push(dir);
            }
            for (dir, masks) in projections.iter().enumerate() {
                g.full[dir] = match masks.as_slice() {
                    [] | [_] => false,
                    // 两个非退化格角三角面积均为半格；只有共享对角线才能恰好铺满。
                    [a, b] if matches!(a & b, 0b1001 | 0b0110) => true,
                    _ => {
                        return Err(format!(
                            "oracle 模板 shape={shape} dir={} 投影不是空、半格或完整格面：{masks:?}",
                            DIRS[dir]
                        )
                        .into());
                    }
                };
            }
            Ok(g)
        })
        .collect()
}

type Cell = [usize; 3];

fn halo_symbol(raw: &[u16; 1000], [x, y, z]: Cell) -> Symbol {
    Symbol(raw[x + HALO * (y + HALO * z)])
}

fn neighbor(cell: Cell, dir: usize) -> Cell {
    let mut other = cell;
    if dir % 2 == 0 {
        other[dir / 2] -= 1;
    } else {
        other[dir / 2] += 1;
    }
    other
}

fn source(cell: Cell, offset: Cell) -> Cell {
    std::array::from_fn(|i| cell[i] - offset[i] + 1)
}

fn unpack_cell(word: u32) -> Cell {
    [0, 4, 8].map(|shift| ((word >> shift) & 15) as usize)
}

fn in_chunk(cell: Cell, offset: Cell) -> bool {
    (0..3).all(|i| (offset[i]..offset[i] + EDGE).contains(&cell[i]))
}

/// 对照源体素坐标和有向单位覆盖，接受同类任意无重叠划分和任意输出顺序。
/// 比较成功后返回计数；任何不合法编码、额外、重复或遗漏都返回首个定位诊断。
pub fn check(
    raw: &[u16; 1000],
    classes: &[u8; 256],
    node_offset: [u32; 3],
    quads: &[u32],
    slopes: &[u32],
) -> crate::Result<OracleStats> {
    if !node_offset.iter().all(|&v| matches!(v, 0 | 8)) {
        return Err(
            format!("oracle 非法 Chunk8 node_offset={node_offset:?}，各轴须为 0 或 8").into(),
        );
    }
    let offset = node_offset.map(|v| v as usize);
    let g = geometry()?;
    let mut stats = OracleStats::default();
    let mut axis = BTreeMap::new();
    let mut slope = BTreeMap::new();
    let class_of = |s: Symbol, halo: Cell| -> crate::Result<u8> {
        let class = classes[s.material() as usize];
        if class > 2 {
            return Err(format!(
                "oracle halo={halo:?} node_offset={node_offset:?} {s:?} 的类别 {class} 非法，应为 0..=2"
            )
            .into());
        }
        Ok(class)
    };

    for z in 1..=EDGE {
        for y in 1..=EDGE {
            for x in 1..=EDGE {
                let halo = [x, y, z];
                let sym = halo_symbol(raw, halo);
                let shape = sym.shape() as usize;
                let geom = &g[shape];
                if geom.tri_dirs.is_empty() {
                    continue;
                }
                let class = class_of(sym, halo)?;
                let cell = std::array::from_fn(|i| halo[i] + offset[i] - 1);
                let mut visible = [true; 6];
                for (dir, visible) in visible.iter_mut().enumerate() {
                    let other = neighbor(halo, dir);
                    let adjacent = halo_symbol(raw, other);
                    if g[adjacent.shape() as usize].full[dir ^ 1] && class_of(adjacent, other)? == 0
                    {
                        *visible = false;
                    }
                    if geom.full[dir] && *visible {
                        axis.insert((cell, dir), (class, None));
                    }
                }
                for (tri, dir) in geom.tri_dirs.iter().copied().enumerate() {
                    match dir {
                        Some(dir) if geom.full[dir] || !visible[dir] => continue,
                        Some(_) => stats.partial_axis_tris += 1,
                        None => stats.non_axis_tris += 1,
                    }
                    slope.insert((cell, shape, tri), None);
                }
            }
        }
    }
    stats.expected_axis_units = axis.len();
    stats.expected_slope_tris = slope.len();

    for (index, &word) in quads.iter().enumerate() {
        let origin = unpack_cell(word);
        let w = ((word >> 12) & 7) as usize + 1;
        let h = ((word >> 15) & 7) as usize + 1;
        let dir = ((word >> 18) & 7) as usize;
        let class = ((word >> 21) & 3) as u8;
        let id = || format!("quad[{index}]={word:#010x} node_offset={node_offset:?}");
        if word >> 23 != 0 || dir >= DIRS.len() || class > 2 {
            return Err(format!(
                "oracle {} 非法编码：reserved={:#x} dir={dir} class={class}",
                id(),
                word >> 23
            )
            .into());
        }
        let u = (dir / 2 + 1) % 3;
        let v = (dir / 2 + 2) % 3;
        let mut end = origin;
        end[u] += w - 1;
        end[v] += h - 1;
        if !in_chunk(origin, offset) || !in_chunk(end, offset) {
            return Err(format!(
                "oracle {} 源格范围越界：{origin:?}..={end:?} dir={} w={w} h={h}",
                id(),
                DIRS[dir]
            )
            .into());
        }
        for j in 0..h {
            for i in 0..w {
                let mut cell = origin;
                cell[u] += i;
                cell[v] += j;
                // 正向面的几何平面在 cell+1，键仍保留源格，不与反向面混淆。
                let Some((expected_class, seen)) = axis.get_mut(&(cell, dir)) else {
                    let halo = source(cell, offset);
                    return Err(format!(
                        "oracle {} 额外轴面：源格={cell:?} dir={} class={class}，本格={:?} 邻格={:?}",
                        id(), DIRS[dir], halo_symbol(raw, halo), halo_symbol(raw, neighbor(halo, dir))
                    )
                    .into());
                };
                if class != *expected_class {
                    return Err(format!(
                        "oracle {} 轴面类别错误：源格={cell:?} dir={} 实际={class} 期望={expected_class}",
                        id(), DIRS[dir]
                    )
                    .into());
                }
                if let Some(previous) = seen.replace(index) {
                    return Err(format!(
                        "oracle {} 轴面重复：源格={cell:?} dir={} class={class}，已由 quad[{previous}] 覆盖",
                        id(), DIRS[dir]
                    )
                    .into());
                }
                stats.actual_axis_units += 1;
            }
        }
    }

    for (index, &word) in slopes.iter().enumerate() {
        let cell = unpack_cell(word);
        let shape = ((word >> 12) & 31) as usize;
        let tri = ((word >> 17) & 15) as usize;
        let id = || format!("slope[{index}]={word:#010x} node_offset={node_offset:?}");
        if word >> 21 != 0 || !in_chunk(cell, offset) {
            return Err(format!(
                "oracle {} 保留位非零或源格越界：reserved={:#x} 源格={cell:?}",
                id(),
                word >> 21
            )
            .into());
        }
        let sym = halo_symbol(raw, source(cell, offset));
        if shape != sym.shape() as usize || tri >= g[shape].tri_dirs.len() {
            return Err(format!(
                "oracle {} 三角形 ID 非法：源格={cell:?} shape={shape} tri={tri} 本格={sym:?}，
                 编码形状有 {} 个模板三角形",
                id(),
                g[shape].tri_dirs.len()
            )
            .into());
        }
        let Some(seen) = slope.get_mut(&(cell, shape, tri)) else {
            return Err(format!(
                "oracle {} 额外三角形：源格={cell:?} shape={shape} tri={tri} dir={:?}",
                id(),
                g[shape].tri_dirs[tri].map(|dir| DIRS[dir])
            )
            .into());
        };
        if let Some(previous) = seen.replace(index) {
            return Err(format!(
                "oracle {} 三角形重复：源格={cell:?} shape={shape} tri={tri}，已由 slope[{previous}] 覆盖",
                id()
            )
            .into());
        }
        stats.actual_slope_tris += 1;
    }

    if let Some((&(cell, dir), &(class, _))) = axis.iter().find(|(_, (_, seen))| seen.is_none()) {
        return Err(format!(
            "oracle 遗漏轴面：node_offset={node_offset:?} 源格={cell:?} dir={} class={class}，期望/实际匹配单位数={}/{}",
            DIRS[dir], stats.expected_axis_units, stats.actual_axis_units
        )
        .into());
    }
    if let Some((&(cell, shape, tri), _)) = slope.iter().find(|(_, seen)| seen.is_none()) {
        return Err(format!(
            "oracle 遗漏三角形：node_offset={node_offset:?} 源格={cell:?} shape={shape} tri={tri} dir={:?}，期望/实际匹配三角数={}/{}",
            g[shape].tri_dirs[tri].map(|dir| DIRS[dir]), stats.expected_slope_tris, stats.actual_slope_tris
        )
        .into());
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel::Shape;

    fn put(raw: &mut [u16; 1000], [x, y, z]: Cell, shape: Shape, material: u8) {
        raw[x + 10 * y + 100 * z] = Symbol::new(shape as u8, material).0;
    }

    fn xyz([x, y, z]: [u32; 3]) -> u32 {
        x | (y << 4) | (z << 8)
    }

    fn quad(p: [u32; 3], dir: u32, w: u32, h: u32, class: u32) -> u32 {
        xyz(p) | ((w - 1) << 12) | ((h - 1) << 15) | (dir << 18) | (class << 21)
    }

    fn tri(p: [u32; 3], shape: Shape, tri: u32) -> u32 {
        xyz(p) | ((shape as u32) << 12) | (tri << 17)
    }

    #[test]
    fn six_halo_faces_and_eight_offsets_are_directional_and_class_sensitive() {
        for octant in 0..8 {
            let offset = [0, 1, 2].map(|i| (octant >> i & 1) * 8);
            for dir in 0..6 {
                let mut p = [2, 3, 4];
                p[dir / 2] = if dir % 2 == 0 { 1 } else { 8 };
                let mut outside = p;
                outside[dir / 2] = if dir % 2 == 0 { 0 } else { 9 };
                let cell = std::array::from_fn(|i| offset[i] + p[i] as u32 - 1);
                let mut raw = [0; 1000];
                let mut classes = [0; 256];
                classes[255] = 2;
                put(&mut raw, p, Shape::Full, 255);
                put(&mut raw, outside, Shape::Full, 19);
                let mut faces: Vec<_> = (0..6)
                    .filter(|&d| d != dir as u32)
                    .map(|d| quad(cell, d, 1, 1, 2))
                    .collect();
                let found = check(&raw, &classes, offset, &faces, &[]).unwrap();
                assert_eq!((found.expected_axis_units, found.actual_axis_units), (5, 5));
                faces.push(quad(cell, dir as u32, 1, 1, 2));
                for class in [1, 2] {
                    classes[19] = class;
                    let found = check(&raw, &classes, offset, &faces, &[]).unwrap();
                    assert_eq!((found.expected_axis_units, found.actual_axis_units), (6, 6));
                }
            }
        }
    }

    #[test]
    fn rectangles_ignore_material_but_not_render_class() {
        let mut raw = [0; 1000];
        for y in 1..=2 {
            for x in 1..=3 {
                put(&mut raw, [x, y, 1], Shape::Full, (x + 3 * y) as u8);
            }
        }
        // 3×2×1 不对称小块；三个法线轴的 w/h 置换由矩形尺寸区分。
        let faces = [
            quad([8, 8, 8], 0, 2, 1, 0),
            quad([10, 8, 8], 1, 2, 1, 0),
            quad([8, 8, 8], 2, 1, 3, 0),
            quad([8, 9, 8], 3, 1, 3, 0),
            quad([8, 8, 8], 4, 3, 2, 0),
            quad([8, 8, 8], 5, 3, 2, 0),
        ];
        let mut classes = [0; 256];
        let found = check(&raw, &classes, [8; 3], &faces, &[]).unwrap();
        assert_eq!(
            (found.expected_axis_units, found.actual_axis_units),
            (22, 22)
        );
        put(&mut raw, [3, 2, 1], Shape::Full, 100);
        classes[100] = 1;
        let err = check(&raw, &classes, [8; 3], &faces, &[]).unwrap_err();
        assert!(err.to_string().contains("轴面类别错误"), "{err}");
    }

    #[test]
    fn maximum_quad_stays_in_source_cells_at_node16_edge() {
        let mut raw = [Symbol::new(Shape::Full as u8, 1).0; 1000];
        raw[900..].fill(0); // 只有 +Z halo 平面为空。
        // (x,y,z)=(8,0,15)，w−1=h−1=7，dir=5；几何平面 z=16 不参与打包。
        let faces = [0x0017_ff08];
        let found = check(&raw, &[0; 256], [8, 0, 8], &faces, &[]).unwrap();
        assert_eq!(
            (found.expected_axis_units, found.actual_axis_units),
            (64, 64)
        );
    }

    #[test]
    fn ramp_partial_faces_and_original_triangle_ids() {
        let mut raw = [0; 1000];
        let r = Shape::RampUpXPos;
        // +Y 在 halo；RampUpXPos 模板顺序：底 0/1，斜 2/3，-X 4/5，±Y 6/7。
        let p = [8, 7, 3];
        put(&mut raw, [1, 8, 4], r, 12);
        let faces = [quad(p, 0, 1, 1, 0), quad(p, 4, 1, 1, 0)];
        let tris = [tri(p, r, 2), tri(p, r, 3), tri(p, r, 6), tri(p, r, 7)];
        let mut classes = [0; 256];
        for (neighbor_shape, class, count) in [
            (Shape::RampDownXNeg, 0, 4), // 互补半格依然不封堵。
            (r, 0, 4),                   // 相同半格也不封堵。
            (Shape::Full, 1, 4),
            (Shape::Full, 0, 3),
        ] {
            put(&mut raw, [1, 9, 4], neighbor_shape, 21);
            classes[21] = class;
            let found = check(&raw, &classes, [8, 0, 0], &faces, &tris[..count]).unwrap();
            assert_eq!(found.actual_axis_units, 2);
            assert_eq!(found.actual_slope_tris, count);
            assert_eq!(found.partial_axis_tris, count - 2);
            assert_eq!(found.non_axis_tris, 2);
        }
        let err = check(&raw, &classes, [8, 0, 0], &faces, &tris).unwrap_err();
        assert!(err.to_string().contains("额外三角形"), "{err}");
        let err = check(&raw, &classes, [8, 0, 0], &faces, &tris[..2]).unwrap_err();
        assert!(err.to_string().contains("tri=6"), "{err}");
    }

    #[test]
    fn opaque_ramp_occludes_only_with_the_opposing_full_face() {
        let mut raw = [0; 1000];
        put(&mut raw, [8, 3, 4], Shape::Full, 11);
        put(&mut raw, [9, 3, 4], Shape::RampUpXPos, 22);
        let cell = [15, 2, 3];
        let mut faces: Vec<_> = [0, 2, 3, 4, 5].map(|d| quad(cell, d, 1, 1, 0)).into();
        check(&raw, &[0; 256], [8, 0, 0], &faces, &[]).unwrap();
        put(&mut raw, [9, 3, 4], Shape::RampUpXNeg, 22);
        faces.push(quad(cell, 1, 1, 1, 0));
        check(&raw, &[0; 256], [8, 0, 0], &faces, &[]).unwrap();
    }

    #[test]
    fn rejects_quad_duplicates_missing_extra_bounds_and_bad_bits() {
        let mut raw = [0; 1000];
        put(&mut raw, [8, 8, 8], Shape::Full, 5);
        let valid = [0, 1, 2, 3, 4, 5].map(|dir| quad([15; 3], dir, 1, 1, 0));
        check(&raw, &[0; 256], [8; 3], &valid, &[]).unwrap();
        let base = valid[0];
        for (word, diagnostic) in [
            (base, "轴面重复"),
            (base | (1 << 12), "源格范围越界"),
            (base - 1, "额外轴面"),
            (base | (1 << 23), "reserved=0x1"),
            (base | (7 << 18), "dir=7"),
            (base | (3 << 21), "class=3"),
        ] {
            let mut words = valid.to_vec();
            words.push(word);
            let err = check(&raw, &[0; 256], [8; 3], &words, &[]).unwrap_err();
            assert!(err.to_string().contains(diagnostic), "{err}");
        }
        let err = check(&raw, &[0; 256], [8; 3], &valid[1..], &[]).unwrap_err();
        assert!(err.to_string().contains("遗漏轴面"), "{err}");
        let err = check(&raw, &[0; 256], [1, 8, 8], &[], &[]).unwrap_err();
        assert!(err.to_string().contains("非法 Chunk8 node_offset"), "{err}");
    }

    #[test]
    fn rejects_slope_duplicates_bad_ids_and_bad_bits() {
        let mut raw = [0; 1000];
        let r = Shape::RampUpXPos;
        put(&mut raw, [1; 3], r, 12);
        let faces = [quad([0; 3], 0, 1, 1, 0), quad([0; 3], 4, 1, 1, 0)];
        let valid = [2, 3, 6, 7].map(|i| tri([0; 3], r, i));
        for (word, diagnostic) in [
            (valid[0], "三角形重复"),
            (tri([0; 3], Shape::RampUpYPos, 2), "三角形 ID 非法"),
            (tri([0; 3], r, 15), "三角形 ID 非法"),
            (tri([0; 3], r, 0), "额外三角形"),
            (tri([8, 0, 0], r, 2), "源格越界"),
            (valid[0] | (1 << 21), "reserved=0x1"),
        ] {
            let mut words = valid.to_vec();
            words.push(word);
            let err = check(&raw, &[0; 256], [0; 3], &faces, &words).unwrap_err();
            assert!(err.to_string().contains(diagnostic), "{err}");
        }
    }
}
