//! f64 oracle: no Arena lookup, DDA, MeshCell geometry, SHAPE_FACES or shader
//! planes. Build the four canonical closed polyhedra from lattice corners, then
//! reflect/swap axes. Cancellation of opposing contact triangles gives the
//! boundary of the opaque union, even if the eye or near plane is inside it.

use glam::{DVec3, IVec3};
use voxel::{ModelVersion, Symbol};

use super::super::draw::{FAR, NEAR};
use crate::scene::METERS_PER_VOXEL;

pub(super) const NORMALS: [[i32; 3]; 14] = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
    [1, 0, 1],
    [-1, 0, 1],
    [0, 1, 1],
    [0, -1, 1],
    [1, 0, -1],
    [-1, 0, -1],
    [0, 1, -1],
    [0, -1, -1],
];

pub(super) fn classify(n: DVec3) -> u8 {
    NORMALS
        .iter()
        .map(|&v| n.dot(IVec3::from_array(v).as_dvec3().normalize()))
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
        .0 as u8
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Sample {
    pub depth: f64,
    pub material: u8,
    pub face: u8,
    pub normal: DVec3,
    // A has no native voxel field. B vs oracle verifies this additional field.
    pub voxel: Option<IVec3>,
}

pub(super) struct Ray {
    pub eye: DVec3,
    pub dir: DVec3,
    pub right: DVec3,
    pub down: DVec3,
}

struct Triangle {
    p: [DVec3; 3],
    normal: DVec3,
    edge_in: [DVec3; 3],
    unit: DVec3,
    face: u8,
    voxel: IVec3,
    material: u8,
}

pub(super) struct Oracle(Vec<Triangle>);

impl Oracle {
    pub fn new(model: &ModelVersion) -> Self {
        let mut out = Self(Vec::new());
        model.for_each_block(|block, slot| {
            let bounds = slot.block_aabb(block);
            for z in bounds.min.z..=bounds.max.z {
                for y in bounds.min.y..=bounds.max.y {
                    for x in bounds.min.x..=bounds.max.x {
                        let p = IVec3::new(x, y, z);
                        let s = model.symbol_at(p);
                        if !s.is_air() {
                            out.voxel(p, s);
                        }
                    }
                }
            }
        });
        out
    }

    fn voxel(&mut self, cell: IVec3, symbol: Symbol) {
        let s = symbol.shape();
        let ceiling = match s {
            1 => [1, 1, 1, 1],
            2..=9 => [1, 0, 0, 1],
            10..=17 => [1, 0, 0, 0],
            18..=25 => [1, 1, 0, 1],
            _ => panic!("shape {s}"),
        };
        let mut vertices = [DVec3::ZERO; 8];
        let variant = s.saturating_sub(2) % 8;
        let swap = (2..=9).contains(&s) && variant % 4 >= 2;
        let flip_x = s != 1 && variant % 2 != 0;
        let flip_y = s >= 10 && variant % 4 >= 2;
        let flip_z = s != 1 && variant >= 4;
        for (i, [x, y]) in [[0, 0], [1, 0], [1, 1], [0, 1]].into_iter().enumerate() {
            for (j, z) in [(i, 0), (i + 4, ceiling[i])] {
                let mut p = IVec3::new(
                    if flip_x { 1 - x } else { x },
                    if flip_y { 1 - y } else { y },
                    if flip_z { 1 - z } else { z },
                );
                if swap {
                    p = IVec3::new(p.y, p.x, p.z);
                }
                vertices[j] = (cell + p).as_dvec3();
            }
        }
        let mut add = |a: usize, mut b: usize, mut c: usize| {
            if swap ^ flip_x ^ flip_y ^ flip_z {
                std::mem::swap(&mut b, &mut c);
            }
            let p = [vertices[a], vertices[b], vertices[c]];
            let normal = (p[1] - p[0]).cross(p[2] - p[0]);
            let Some(unit) = normal.try_normalize() else {
                return;
            };
            let edge_in = std::array::from_fn(|i| normal.cross(p[(i + 1) % 3] - p[i]));
            self.0.push(Triangle {
                p,
                normal,
                edge_in,
                unit,
                face: classify(unit),
                voxel: cell,
                material: symbol.material(),
            });
        };
        add(0, 2, 1);
        add(0, 3, 2);
        add(4, 5, 6);
        add(4, 6, 7);
        for i in 0..4 {
            let j = (i + 1) % 4;
            add(i, j, j + 4);
            add(i, j + 4, i + 4);
        }
    }

    pub fn trace(&self, ray: &Ray) -> Option<Sample> {
        let mut crossings = Vec::new();
        for tri in &self.0 {
            let den = tri.normal.dot(ray.dir);
            if den == 0. {
                continue;
            }
            let t = tri.normal.dot(tri.p[0] - ray.eye) / den;
            let meters = t * METERS_PER_VOXEL;
            if !(NEAR..FAR).contains(&meters) {
                continue;
            }
            let p = ray.eye + ray.dir * t;
            let dx = ray.right - ray.dir * (tri.normal.dot(ray.right) / den);
            let dy = ray.down - ray.dir * (tri.normal.dot(ray.down) / den);
            // Only f64 evaluation roundoff at an exact shared edge uses this
            // symbolic tie. No pixel is excluded, including silhouettes.
            let roundoff = 32. * f64::EPSILON * (1. + ray.eye.abs().max_element() + t.abs());
            if !(0..3).all(|i| {
                let e = tri.edge_in[i];
                let side = e.dot(p - tri.p[i]);
                if side.abs() > roundoff {
                    return side > 0.;
                }
                let dx = e.dot(dx);
                if dx.abs() > 32. * f64::EPSILON {
                    return dx > 0.;
                }
                e.dot(dy) >= 0.
            }) {
                continue;
            }
            crossings.push((t, den < 0., tri));
        }
        crossings.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.2.voxel.to_array().cmp(&b.2.voxel.to_array()))
                .then(a.2.face.cmp(&b.2.face))
        });
        for &(t, front, tri) in &crossings {
            if !front {
                continue;
            }
            if tri.face < 6
                && crossings.iter().any(|&(other, front, b)| {
                    !front
                        && b.face == (tri.face ^ 1)
                        && b.voxel == tri.voxel + IVec3::from_array(NORMALS[usize::from(tri.face)])
                        && (t - other).abs() <= 32. * f64::EPSILON * t.abs().max(1.)
                })
            {
                continue;
            }
            let meters = t * METERS_PER_VOXEL;
            return Some(Sample {
                depth: NEAR * (FAR - meters) / (meters * (FAR - NEAR)),
                material: tri.material,
                face: tri.face,
                normal: tri.unit,
                voxel: Some(tri.voxel),
            });
        }
        None
    }
}
