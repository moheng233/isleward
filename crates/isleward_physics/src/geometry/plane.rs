use glam::{DVec3, IVec3};
use voxel::TemplateTriangle;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct GridPlane {
    direction: IVec3,
    offset: i64,
}

impl GridPlane {
    pub(super) fn of(cell: IVec3, triangle: &TemplateTriangle) -> Self {
        let [a, b, c] = triangle.vertices.map(|p| {
            let corner = p.as_ivec3();
            assert_eq!(corner.as_vec3(), p);
            corner
        });
        let direction = (b - a).cross(c - a);
        assert_eq!(direction.abs().max_element(), 1);
        let offset = direction
            .as_i64vec3()
            .dot(cell.as_i64vec3() + a.as_i64vec3());
        Self { direction, offset }
    }

    pub(super) fn normal(self) -> DVec3 {
        self.direction.as_dvec3().normalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CELL, geometry::cell_colliders};
    use voxel::{SHAPE_TEMPLATES, Shape, Symbol};

    #[test]
    fn plane_crosses_negative_block_boundary_without_merging_opposing_faces() {
        let ramp = &SHAPE_TEMPLATES[Shape::RampUpXPos as usize];
        let slope = ramp.triangles.iter().find(|t| t.normal().x > 0.).unwrap();
        let cell = IVec3::new(-1, -33, 32);
        let p = GridPlane::of(cell, slope);
        assert_eq!(p, GridPlane::of(cell + IVec3::new(1, 1, -1), slope));
        assert_ne!(p, GridPlane::of(cell + IVec3::Z, slope));
        let mut back = *slope;
        back.vertices.swap(1, 2);
        assert_ne!(p, GridPlane::of(cell, &back));
        assert_eq!(
            GridPlane::of(IVec3::splat(i32::MAX), slope).offset,
            4294967295
        );
    }

    #[test]
    fn every_convex_piece_has_only_exterior_edges_and_translates_exactly() {
        let cell = IVec3::new(-32, 31, -65);
        let offset = cell.as_dvec3() * CELL;
        for shape in Shape::solids() {
            let symbol = Symbol::from_geometry(shape as u8, 1);
            let mut pieces = cell_colliders(IVec3::ZERO, symbol);
            for c in &mut pieces {
                c.min += offset;
                c.max += offset;
                let Some(h) = &mut c.hull else { continue };
                let h = std::sync::Arc::make_mut(h);
                let faces: Vec<_> = h
                    .normals
                    .iter()
                    .map(|&n| {
                        let support = h
                            .vertices
                            .iter()
                            .map(|p| p.dot(n))
                            .fold(f64::NEG_INFINITY, f64::max);
                        let face: Vec<_> = h
                            .vertices
                            .iter()
                            .enumerate()
                            .filter_map(|(i, p)| (p.dot(n) == support).then_some(i))
                            .collect();
                        assert!(face.len() >= 3, "{shape:?}: {n}");
                        face
                    })
                    .collect();
                for &(a, b) in &h.edges {
                    assert_eq!(
                        faces
                            .iter()
                            .filter(|f| f.contains(&a) && f.contains(&b))
                            .count(),
                        2,
                        "{shape:?} {a} {b}"
                    );
                }
                assert_eq!(
                    h.vertices.len() + faces.len(),
                    h.edges.len() + 2,
                    "{shape:?}"
                );
                for p in &mut h.vertices {
                    *p += offset;
                }
            }
            assert_eq!(pieces, cell_colliders(cell, symbol));
        }
    }
}
