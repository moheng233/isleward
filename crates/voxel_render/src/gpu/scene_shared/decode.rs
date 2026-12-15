//! 将通过批次检查的几何流交给同级拓扑 CPU 对照。运行时不要求 GPU 读回。
//! 仅解码几何；材质摘要使用 [`super::material::summary`]，不进入切点身份。

use super::{
    edges::{EdgeMasks, Primitive, Shape},
    material,
    mesh::{
        TEMPLATE_CELL_BITS, TEMPLATE_INDEX_MASK, TEMPLATE_SHAPE_BITS, TEMPLATE_SHAPES, octant_word,
    },
};
use voxel::{SHAPE_COUNT, SHAPE_TEMPLATES};

fn checked(chunk: [i32; 3], word: u32, shape: Shape) -> Option<Primitive> {
    if word & 0x888 != octant_word(chunk) {
        return None;
    }
    let mut source = [0; 3];
    for (i, c) in chunk.into_iter().enumerate() {
        source[i] = c
            .checked_mul(8)?
            .checked_add(((word >> (4 * i)) & 7) as i32)?;
    }
    let primitive = Primitive { source, shape };
    primitive.triangulate(EdgeMasks::NONE).ok()?;
    Some(primitive)
}

/// `chunk` 是带符号的资产局部 Chunk8 索引，而非 Node16 索引。
pub fn quad(chunk: [i32; 3], word: u32) -> Option<Primitive> {
    let g = material::geometry(word);
    if g >> 21 == 3 {
        return None;
    }
    checked(
        chunk,
        g,
        Shape::Quad {
            dir: ((g >> 18) & 7) as u8,
            width: ((g >> 12) & 7) as u8 + 1,
            height: ((g >> 15) & 7) as u8 + 1,
        },
    )
}

/// 模板流包括部分轴面，保留原始模板绕序，不按轴面重新生成顶点。
pub fn template(chunk: [i32; 3], word: u32) -> Option<Primitive> {
    let g = material::geometry(word);
    let index = g >> TEMPLATE_CELL_BITS;
    let shape = index as usize & (TEMPLATE_SHAPES - 1);
    if !(2..SHAPE_COUNT).contains(&shape) || index & !TEMPLATE_INDEX_MASK != 0 {
        return None;
    }
    let tri = SHAPE_TEMPLATES[shape]
        .triangles
        .get((index >> TEMPLATE_SHAPE_BITS) as usize)?;
    let mut points = [[0; 3]; 3];
    for (p, v) in points.iter_mut().zip(tri.vertices) {
        for (dst, x) in p.iter_mut().zip(v.to_array()) {
            *dst = match x {
                0.0 => 0,
                1.0 => 1,
                _ => return None,
            };
        }
    }
    checked(chunk, g, Shape::Template(points))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_accepts_high_indices_but_not_reserved_geometry_or_bits() {
        let chunk = [-1, 0, 0];
        let position = 11 | (2 << 4) | (7 << 8);
        let tri = (SHAPE_TEMPLATES[61].triangles.len() - 1) as u32;
        assert!(tri >= 8);
        let word = position | (61 << 12) | (tri << 18) | 0xff80_0000;
        assert_eq!(template(chunk, word).unwrap().source, [-5, 2, 7]);
        assert!(template(chunk, word | (1 << 22)).is_none());
        assert!(template([0; 3], word).is_none());
        for unused in [62, 63] {
            assert!(template(chunk, position | (unused << 12)).is_none());
        }
    }
}
