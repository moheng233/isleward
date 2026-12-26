use glam::{DVec3, Mat3, Vec3};
use isleward_flora::{CROWNS, STEMS, TRUNK, TreeConfig};
use part_render::{PieceTransform, PieceVertex, Vertex};
use std::f32::consts::TAU;

pub(super) const PIECES: usize = STEMS + CROWNS;

#[derive(Default)]
struct Topology {
    vertices: Vec<PieceVertex>,
    indices: Vec<u32>,
}

impl Topology {
    fn face(&mut self, piece: usize, points: &[Vec3], color: Vec3) {
        let normal = (points[1] - points[0])
            .cross(points[2] - points[0])
            .normalize();
        let start = self.vertices.len() as u32;
        self.vertices.extend(points.iter().map(|p| PieceVertex {
            piece: piece as u32,
            vertex: Vertex {
                position: p.to_array(),
                normal: normal.to_array(),
                color: color.to_array(),
            },
        }));
        for i in 2..points.len() as u32 {
            self.indices.extend([start, start + i - 1, start + i]);
        }
    }

    fn stem(&mut self, piece: usize) {
        let sides = if piece < TRUNK { 7 } else { 5 };
        let taper = match piece {
            0 => 0.77,
            1 => 0.71,
            2 => 0.46,
            _ if (piece - TRUNK).is_multiple_of(2) => 0.70,
            _ => 0.40,
        };
        let spoke = |i: usize| {
            let angle = TAU * i as f32 / sides as f32;
            Vec3::new(angle.cos(), angle.sin(), 0.)
        };
        let foot = |i| {
            let shape = [1., 0.84, 0.94, 0.80, 0.98, 0.82, 0.89];
            if piece == 0 {
                spoke(i) * shape[i % sides]
            } else {
                spoke(i)
            }
        };
        let mut base = Vec::new();
        let mut cap = Vec::new();
        for i in 0..sides {
            let next = (i + 1) % sides;
            let a = foot(i);
            let b = foot(next);
            let c = Vec3::Z + b * taper;
            let d = Vec3::Z + a * taper;
            let shade = [0.84, 0.97, 0.80, 0.92, 0.88, 1., 0.86][i];
            self.face(piece, &[a, b, c, d], Vec3::new(0.92, 1., 0.98) * shade);
            base.push(a);
            cap.push(d);
        }
        base.reverse();
        self.face(piece, &base, Vec3::splat(0.65));
        self.face(piece, &cap, Vec3::ONE);
    }

    fn crown(&mut self, piece: usize) {
        let crown = piece - STEMS;
        let sides = if matches!(crown, 0 | 3 | 5) { 6 } else { 7 };
        let shelf = [0.10, -0.07, -0.13, 0.07, 0.12, -0.11, 0.04, 0.02][crown];
        let ring = |i: usize, level: usize| {
            let i = i % sides;
            let waviness = [0.09, -0.06, 0.11, -0.16, 0.02, -0.10, 0.07];
            let lobes = waviness[(i * 3 + crown + level) % 7];
            let ribs = waviness[(i + crown * 2 + level * 3) % 7];
            let (r, z, turn, drift) = [
                (0.58, -0.61, -0.22, -0.06),
                (0.83, 0.02 + shelf, 0.03, 0.04),
                (0.62 + shelf, 0.51, 0.25, 0.12),
            ][level];
            let angle = TAU * i as f32 / sides as f32 + turn + ribs;
            let radius = r + lobes;
            Vec3::new(angle.cos() * radius + drift, angle.sin() * radius, z + ribs)
        };
        let bottom = Vec3::new(-0.21, shelf, -0.90);
        let peak = Vec3::new(0.27 + shelf, -0.18 - shelf, 1.);
        for i in 0..sides {
            let shade = [0.93, 0.87, 0.98, 0.91, 1.0, 0.88, 0.96][(i * 3 + crown) % 7];
            self.face(
                piece,
                &[bottom, ring(i + 1, 0), ring(i, 0)],
                Vec3::new(0.53, 0.67, 0.82) * shade,
            );
            for level in 0..2 {
                let a = ring(i, level);
                let b = ring(i + 1, level);
                let c = ring(i + 1, level + 1);
                let d = ring(i, level + 1);
                let color =
                    [Vec3::new(0.68, 0.79, 0.87), Vec3::new(0.9, 0.95, 0.90)][level] * shade;
                if (i + crown + level).is_multiple_of(2) {
                    self.face(piece, &[a, b, c], color);
                    self.face(piece, &[a, c, d], color * 0.95);
                } else {
                    self.face(piece, &[a, b, d], color * 0.95);
                    self.face(piece, &[d, b, c], color);
                }
            }
            self.face(
                piece,
                &[peak, ring(i, 2), ring(i + 1, 2)],
                Vec3::new(1., 0.98, 0.81) * shade,
            );
        }
    }
}

pub(super) fn topology() -> (Vec<PieceVertex>, Vec<u32>) {
    let mut mesh = Topology::default();
    for piece in 0..STEMS {
        mesh.stem(piece);
    }
    for piece in STEMS..PIECES {
        mesh.crown(piece);
    }
    (mesh.vertices, mesh.indices)
}

pub(super) fn simplified(level: usize) -> (Vec<PieceVertex>, Vec<u32>) {
    let (trunk_sides, crown_sides, crown_rings) = match level {
        1 => (5, 5, 2),
        2 => (4, 6, 1),
        3 => (3, 4, 1),
        _ => panic!("invalid tree LOD {level}"),
    };
    let mut mesh = Topology::default();
    for piece in 0..STEMS {
        if piece < TRUNK {
            mesh.coarse_stem(piece, trunk_sides);
        } else if level == 1 {
            mesh.coarse_stem(piece, 3);
        } else {
            mesh.coarse_branch(piece);
        }
    }
    for piece in STEMS..PIECES {
        let rings = if level == 2 && piece == PIECES - 1 {
            2
        } else {
            crown_rings
        };
        mesh.coarse_crown(piece, crown_sides, rings);
    }
    (mesh.vertices, mesh.indices)
}

impl Topology {
    fn coarse_stem(&mut self, piece: usize, sides: usize) {
        let taper = match piece {
            0 => 0.79,
            1 => 0.73,
            2 => 0.49,
            _ if (piece - TRUNK).is_multiple_of(2) => 0.73,
            _ => 0.44,
        };
        let mut base = Vec::with_capacity(sides);
        let mut cap = Vec::with_capacity(sides);
        for i in 0..sides {
            let angle = TAU * i as f32 / sides as f32;
            let foot = Vec3::new(angle.cos(), angle.sin(), 0.);
            let radius = if piece == 0 { 0.95 } else { 1. };
            base.push(foot * radius);
            cap.push(Vec3::Z + foot * (radius * taper));
        }
        for i in 0..sides {
            let j = (i + 1) % sides;
            let shade = [0.90, 0.95, 0.86, 0.92, 0.87][i];
            self.face(
                piece,
                &[base[i], base[j], cap[j], cap[i]],
                Vec3::new(0.92, 1., 0.98) * shade,
            );
        }
        base.reverse();
        self.face(piece, &base, Vec3::splat(0.65));
        self.face(piece, &cap, Vec3::ONE);
    }

    fn coarse_branch(&mut self, piece: usize) {
        let taper = if (piece - TRUNK).is_multiple_of(2) {
            0.78
        } else {
            0.52
        };
        let points = [
            Vec3::X,
            -Vec3::X,
            Vec3::Z + Vec3::Y * taper,
            Vec3::Z - Vec3::Y * taper,
        ];
        // Opposed end edges keep the overlapped stem endpoints inside a closed four-face branch.
        for (i, triangle) in [[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2]]
            .into_iter()
            .enumerate()
        {
            let shade = [0.91, 0.87, 0.94, 0.89][i];
            self.face(
                piece,
                &triangle.map(|j| points[j]),
                Vec3::new(0.92, 1., 0.98) * shade,
            );
        }
    }

    fn coarse_crown(&mut self, piece: usize, sides: usize, rings: usize) {
        let crown = piece - STEMS;
        let shelf = [0.10, -0.07, -0.13, 0.07, 0.12, -0.11, 0.04, 0.02][crown];
        let bottom = Vec3::new(-0.21, shelf, -0.90);
        let peak = Vec3::new(0.27 + shelf, -0.18 - shelf, 1.);
        let ring = |i: usize, upper: bool| {
            let i = i % sides;
            let lobes = [0.015, -0.023, 0.035, -0.038, 0.010, -0.017, 0.026];
            let lobe = lobes[(i * 3 + crown + usize::from(upper)) % lobes.len()];
            let (r, z, drift, twist) = match (rings, upper) {
                (1, _) => (0.94, 0.10 + shelf, 0.025, 0.),
                (_, false) => (0.77, -0.43 + 0.3 * shelf, -0.02, -0.13),
                (_, true) => (0.90, 0.33 + 0.5 * shelf, 0.055, 0.10),
            };
            let angle = TAU * i as f32 / sides as f32 + crown as f32 * 0.31 + twist;
            let r = r + lobe;
            Vec3::new(angle.cos() * r + drift, angle.sin() * r, z + lobe)
        };
        let lower = Vec3::new(0.52, 0.65, 0.79);
        let upper = Vec3::new(0.96, 0.94, 0.79);
        let (lower_ring, upper_ring) = if rings == 1 {
            let mid = Vec3::new(0.75, 0.83, 0.88);
            (mid, mid)
        } else {
            (Vec3::new(0.65, 0.77, 0.84), Vec3::new(0.86, 0.91, 0.87))
        };
        for i in 0..sides {
            let a = ring(i, false);
            let b = ring(i + 1, false);
            let c = ring(i + 1, rings == 2);
            let d = ring(i, rings == 2);
            let shade = [0.97, 0.93, 1., 0.95, 0.98][(i + crown) % 5];
            let mut triangle = |points: [Vec3; 3], colors: [Vec3; 3]| {
                self.face(piece, &points, colors[0] * shade);
                let n = self.vertices.len();
                for (v, color) in self.vertices[n - 3..].iter_mut().zip(colors) {
                    v.vertex.color = (color * shade).to_array();
                }
            };
            triangle([bottom, b, a], [lower, lower_ring, lower_ring]);
            if rings == 2 {
                triangle([a, b, c], [lower_ring, lower_ring, upper_ring]);
                triangle([a, c, d], [lower_ring, upper_ring, upper_ring]);
            }
            triangle([peak, d, c], [upper, upper_ring, upper_ring]);
        }
    }
}

fn linear(rgb: [u8; 3]) -> Vec3 {
    Vec3::from_array(rgb.map(|c| {
        let s = f32::from(c) / 255.;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }))
}

pub(super) fn append(
    config: TreeConfig,
    pieces: &mut Vec<PieceTransform>,
) -> Result<(DVec3, DVec3), String> {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = -min;
    append_bounded(config, pieces, |lo, hi| {
        min = min.min(lo);
        max = max.max(hi);
    })?;
    let margin = DVec3::splat(0.001);
    Ok((min.as_dvec3() - margin, max.as_dvec3() + margin))
}

pub(super) fn append_bounded(
    config: TreeConfig,
    pieces: &mut Vec<PieceTransform>,
    mut bounds: impl FnMut(Vec3, Vec3),
) -> Result<(), String> {
    let shape = config.shape()?;
    let bark = linear(config.bark);
    let foliage = linear(config.foliage);
    let mut add = |origin: Vec3, basis: Mat3, tint: Vec3, stem: bool| {
        let z = if stem {
            basis.z_axis * 0.5
        } else {
            basis.z_axis
        };
        let center = if stem { origin + z } else { origin };
        let extent = (basis.x_axis * basis.x_axis + basis.y_axis * basis.y_axis).sqrt() + z.abs();
        bounds(center - extent, center + extent);
        pieces.push(PieceTransform {
            origin: origin.to_array(),
            axes: basis.to_cols_array_2d(),
            tint: tint.to_array(),
        });
    };
    for stem in shape.stems {
        let length = (stem.end - stem.start).as_vec3() * 0.001;
        let axis = length.normalize();
        let radius = stem.radius as f32 * 0.001;
        let x = axis.any_orthonormal_vector();
        // Overlap the two end caps at each bend, including the foot against the ground.
        let overlap = axis * radius * 0.34;
        let origin = stem.start.as_vec3() * 0.001 - overlap;
        let basis = Mat3::from_cols(x * radius, axis.cross(x) * radius, length + 2. * overlap);
        add(origin, basis, bark, true);
    }
    for (i, crown) in shape.crowns.into_iter().enumerate() {
        let tone = f32::from(crown.tone) / 255.;
        let turn = (crown.yaw_deg as f32).to_radians();
        let radii = crown.radii.as_vec3() * 0.001;
        let basis = Mat3::from_rotation_z(turn) * Mat3::from_diagonal(radii);
        let light = [1.00, 0.88, 0.83, 0.94, 1.05, 0.95, 1.07, 1.09][i];
        let color =
            foliage * Vec3::new(0.78 + 0.34 * tone, 0.84 + 0.20 * tone, 1.02 - 0.24 * tone) * light;
        add(
            crown.center.as_vec3() * 0.001,
            basis,
            color.min(Vec3::ONE),
            false,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;
    use std::collections::BTreeMap;

    const OAK: TreeConfig = TreeConfig {
        seed: 73,
        height_mm: 6000,
        crown_width_mm: 4300,
        trunk_diameter_mm: 350,
        yaw_deg: -106,
        foliage: [30, 255, 85],
        bark: [111, 62, 0],
    };

    fn position(p: PieceTransform, v: Vec3) -> Vec3 {
        Mat3::from_cols_array_2d(&p.axes) * v + Vec3::from_array(p.origin)
    }

    #[test]
    fn simplified_shells_keep_all_pieces_closed_and_in_bounds() {
        for (level, triangles) in [(1, 320), (2, 200), (3, 144)] {
            let (vertices, indices) = simplified(level);
            let (faces, remainder) = indices.as_chunks::<3>();
            assert!(remainder.is_empty());
            assert_eq!(faces.len(), triangles);
            let mut counts = [0; PIECES];
            let mut edges = BTreeMap::<_, (u32, i32)>::new();
            for v in &vertices {
                let piece = v.piece as usize;
                assert!(piece < PIECES);
                assert!(v.vertex.color.into_iter().all(|c| (0. ..=1.).contains(&c)));
                let p = Vec3::from_array(v.vertex.position);
                assert!(p.abs().cmple(Vec3::ONE).all());
                assert!(p.truncate().length_squared() <= 1. + 4. * f32::EPSILON);
                assert!(piece >= STEMS || p.z >= 0.);
            }
            for face in faces {
                let vs = face.map(|i| vertices[i as usize]);
                let piece = vs[0].piece;
                assert!(vs.iter().all(|v| v.piece == piece));
                counts[piece as usize] += 1;
                let [a, b, c] = vs.map(|v| Vec3::from_array(v.vertex.position));
                let n = (b - a).cross(c - a);
                assert!(n.length_squared() > 1e-6);
                for v in vs {
                    assert!(n.normalize().dot(Vec3::from_array(v.vertex.normal)) > 0.999);
                }
                let [a, b, c] = [a, b, c].map(|v| v.to_array().map(f32::to_bits));
                for (from, to) in [(a, b), (b, c), (c, a)] {
                    let (edge, direction) = if from < to {
                        ([from, to], 1)
                    } else {
                        ([to, from], -1)
                    };
                    let (count, winding) = edges.entry((piece, edge)).or_default();
                    *count += 1;
                    *winding += direction;
                }
            }
            assert!(counts.into_iter().all(|n| n >= 4));
            assert!(edges.values().all(|&pair| pair == (2, 0)));

            for (height_mm, crown_width_mm, trunk_diameter_mm) in [
                (6000, 4300, 350),
                (5400, 4800, 460),
                (1500, 16000, 100),
                (18000, 1000, 100),
                (18000, 16000, 2000),
            ] {
                for seed in (0..32).chain([73, 198, 244, 24301, u32::MAX]) {
                    let config = TreeConfig {
                        height_mm,
                        crown_width_mm,
                        trunk_diameter_mm,
                        seed,
                        ..OAK
                    };
                    let shape = config.shape().unwrap();
                    let mut pieces = Vec::new();
                    let (min, max) = append(config, &mut pieces).unwrap();
                    let ceiling =
                        (shape.size_cells.as_vec3() * 0.125).with_z(height_mm as f32 * 0.001);
                    let positions: Vec<_> = vertices
                        .iter()
                        .map(|v| {
                            let p = position(
                                pieces[v.piece as usize],
                                Vec3::from_array(v.vertex.position),
                            );
                            assert!(p.as_dvec3().cmpge(min).all() && p.as_dvec3().cmple(max).all());
                            assert!(
                                p.truncate().cmpge(Vec2::ZERO).all()
                                    && p.cmple(ceiling + Vec3::splat(0.0001)).all()
                            );
                            assert!(v.piece == 0 || p.z >= 0.);
                            p
                        })
                        .collect();
                    for face in faces {
                        let piece = vertices[face[0] as usize].piece as usize;
                        let [a, b, c] = face.map(|i| positions[i as usize]);
                        let n = (b - a).cross(c - a);
                        let inside = |p: Vec3| n.dot(p * 0.001 - a) < 0.;
                        let correct = if piece < STEMS {
                            let stem = shape.stems[piece];
                            inside(stem.start.as_vec3()) && inside(stem.end.as_vec3())
                        } else {
                            inside(shape.crowns[piece - STEMS].center.as_vec3())
                        };
                        assert!(correct, "LOD {level}, {seed}, piece {piece}");
                    }
                }
            }
        }
    }

    fn canopy_pixels(
        mesh: &(Vec<PieceVertex>, Vec<u32>),
        pieces: &[PieceTransform],
        center: Vec3,
        extent: f32,
        right: Vec3,
        eye: Vec3,
    ) -> Vec<Option<Vec3>> {
        const SIDE: usize = 96;
        let (vertices, indices) = mesh;
        let up = eye.cross(right);
        let projected: Vec<_> = vertices
            .iter()
            .map(|v| {
                let p = pieces[v.piece as usize];
                let world = position(p, Vec3::from_array(v.vertex.position)) - center;
                let uv = Vec2::new(world.dot(right), world.dot(up)) * (SIDE as f32 / extent)
                    + Vec2::splat(SIDE as f32 / 2.);
                let color = Vec3::from_array(v.vertex.color) * Vec3::from_array(p.tint);
                (uv, world.dot(eye), color)
            })
            .collect();
        let mut pixels = vec![(f32::NEG_INFINITY, None); SIDE * SIDE];
        for face in indices.as_chunks::<3>().0 {
            if (vertices[face[0] as usize].piece as usize) < STEMS {
                continue;
            }
            let [(a, za, ca), (b, zb, cb), (c, zc, cc)] = face.map(|i| projected[i as usize]);
            let area = (b - a).perp_dot(c - a);
            if area <= 0. {
                continue;
            }
            let lo = a.min(b).min(c).floor().max(Vec2::ZERO).as_usizevec2();
            let hi = a
                .max(b)
                .max(c)
                .ceil()
                .min(Vec2::splat((SIDE - 1) as f32))
                .as_usizevec2();
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                    let wa = (c - b).perp_dot(p - b) / area;
                    let wb = (a - c).perp_dot(p - c) / area;
                    let wc = (b - a).perp_dot(p - a) / area;
                    if wa.min(wb).min(wc) < 0. {
                        continue;
                    }
                    let z = wa * za + wb * zb + wc * zc;
                    let pixel = &mut pixels[y * SIDE + x];
                    if z > pixel.0 {
                        *pixel = (z, Some(wa * ca + wb * cb + wc * cc));
                    }
                }
            }
        }
        pixels.into_iter().map(|(_, color)| color).collect()
    }

    #[test]
    fn simplified_canopies_retain_coverage_and_albedo() {
        let reference = topology();
        let candidates = [simplified(1), simplified(2), simplified(3)];
        for (seed, yaw_deg) in [
            (0, 0),
            (1, 62),
            (73, -106),
            (198, 130),
            (244, 180),
            (24301, 214),
        ] {
            let mut pieces = Vec::new();
            let (min, max) = append(
                TreeConfig {
                    seed,
                    yaw_deg,
                    ..OAK
                },
                &mut pieces,
            )
            .unwrap();
            let center = ((min + max) * 0.5).as_vec3();
            let extent = (max - min).length() as f32;
            for (turn, elevation) in (0..8)
                .flat_map(|turn| [0., 0.45].map(|e| (turn, e)))
                .chain([(0, 1.)])
            {
                let angle = turn as f32 * TAU / 8.;
                let right = Vec3::new(angle.cos(), angle.sin(), 0.);
                let eye =
                    (right.cross(Vec3::Z) * (1. - elevation) + Vec3::Z * elevation).normalize();
                let expected = canopy_pixels(&reference, &pieces, center, extent, right, eye);
                for (i, candidate) in candidates.iter().enumerate() {
                    let actual = canopy_pixels(candidate, &pieces, center, extent, right, eye);
                    let mut union = 0;
                    let mut intersection = 0;
                    let mut ref_color = Vec3::ZERO;
                    let mut color = Vec3::ZERO;
                    for (&a, b) in expected.iter().zip(actual) {
                        union += usize::from(a.is_some() || b.is_some());
                        if let (Some(a), Some(b)) = (a, b) {
                            intersection += 1;
                            ref_color += a;
                            color += b;
                        }
                    }
                    let overlap = intersection as f32 / union as f32;
                    let albedo = color / ref_color;
                    assert!(
                        overlap >= [0.76, 0.70, 0.62][i],
                        "LOD {}, {seed}, view {turn}/{elevation}: overlap {overlap}",
                        i + 1
                    );
                    assert!(
                        albedo.cmpge(Vec3::splat(0.85)).all()
                            && albedo.cmple(Vec3::splat(1.15)).all(),
                        "LOD {}, {seed}, view {turn}/{elevation}: albedo {albedo:?}",
                        i + 1
                    );
                }
            }
        }
    }

    #[test]
    fn deformed_vertices_stay_inside_the_reported_bounds() {
        let (vertices, indices) = topology();
        assert_eq!((vertices.len(), indices.len() / 3), (1500, 614));
        for v in &vertices {
            assert!(v.vertex.color.into_iter().all(|c| (0. ..=1.).contains(&c)));
            let p = Vec3::from_array(v.vertex.position);
            assert!(p.truncate().length_squared() <= 1. + 4. * f32::EPSILON);
            if v.piece < STEMS as u32 {
                assert!((0. ..=1.).contains(&p.z));
            } else {
                assert!(p.z.abs() <= 1.);
            }
        }
        let (faces, remainder) = indices.as_chunks::<3>();
        assert!(remainder.is_empty());
        for face in faces {
            let [a, b, c] = face.map(|i| Vec3::from_array(vertices[i as usize].vertex.position));
            let v = vertices[face[0] as usize];
            let n = (b - a).cross(c - a).normalize();
            assert!(n.dot(Vec3::from_array(v.vertex.normal)) > 0.999);
            let center = if v.piece < STEMS as u32 {
                Vec3::Z * 0.5
            } else {
                Vec3::ZERO
            };
            assert!(n.dot(a - center) > 0.);
        }
        for (height_mm, crown_width_mm, trunk_diameter_mm) in [
            (6000, 4300, 350),
            (1500, 1000, 250),
            (18000, 16000, 2000),
            (1500, 16000, 100),
            (18000, 1000, 100),
        ] {
            for seed in (0..32).chain([73, u32::MAX]) {
                let params = TreeConfig {
                    seed,
                    height_mm,
                    crown_width_mm,
                    trunk_diameter_mm,
                    ..OAK
                };
                let shape = params.shape().unwrap();
                let mut pieces = Vec::new();
                let (min, max) = append(params, &mut pieces).unwrap();
                assert_eq!(pieces.len(), PIECES);
                for p in &pieces {
                    assert!(p.tint.into_iter().all(|c| (0. ..=1.).contains(&c)));
                }
                let ceiling = (shape.size_cells.as_vec3() * 0.125).with_z(height_mm as f32 * 0.001);
                for v in &vertices {
                    let p = pieces[v.piece as usize];
                    let pos = position(p, Vec3::from_array(v.vertex.position));
                    assert!(pos.as_dvec3().cmpge(min).all() && pos.as_dvec3().cmple(max).all());
                    assert!(
                        pos.truncate().cmpge(Vec2::ZERO).all()
                            && pos.cmple(ceiling + Vec3::splat(0.0001)).all()
                    );
                    if v.piece > 0 {
                        assert!(pos.z >= 0.);
                    }
                }
                for face in faces {
                    let [a, b, c] = face.map(|i| vertices[i as usize]);
                    let idx = a.piece as usize;
                    let to_world =
                        |v: PieceVertex| position(pieces[idx], Vec3::from_array(v.vertex.position));
                    let [a, b, c] = [a, b, c].map(to_world);
                    let n = (b - a).cross(c - a);
                    let inside = |p: Vec3| n.dot(p - a) < 0.;
                    if idx < STEMS {
                        let stem = shape.stems[idx];
                        assert!(inside(stem.start.as_vec3() * 0.001));
                        assert!(inside(stem.end.as_vec3() * 0.001));
                    } else {
                        let crown = shape.crowns[idx - STEMS];
                        assert!(inside(crown.center.as_vec3() * 0.001));
                    }
                }
            }
        }
    }

    #[test]
    fn canopy_keeps_visible_windows_in_multiple_views() {
        let (vertices, indices) = topology();
        for seed in [0, 1, 73, 244, u32::MAX] {
            let mut pieces = Vec::new();
            let (min, max) = append(TreeConfig { seed, ..OAK }, &mut pieces).unwrap();
            let center = ((min + max) * 0.5).as_vec3();
            let mut counts = [0; 4];
            for (i, count) in counts.iter_mut().enumerate() {
                let turn = i as f32 * TAU / 8.;
                let horizontal = Vec3::new(turn.cos(), turn.sin(), 0.);
                let points: Vec<_> = vertices
                    .iter()
                    .map(|v| {
                        let p = position(
                            pieces[v.piece as usize],
                            Vec3::from_array(v.vertex.position),
                        );
                        Vec2::new((p - center).dot(horizontal) + 3., p.z - 2.) * 8.
                    })
                    .collect();
                let mut rows = [0_u64; 32];
                for face in indices.as_chunks::<3>().0 {
                    let [a, b, c] = face.map(|i| points[i as usize]);
                    let lo = a.min(b).min(c).floor().max(Vec2::ZERO).as_usizevec2();
                    let hi = a
                        .max(b)
                        .max(c)
                        .ceil()
                        .min(Vec2::new(47., 31.))
                        .as_usizevec2();
                    for (y, row) in rows.iter_mut().enumerate().take(hi.y + 1).skip(lo.y) {
                        for x in lo.x..=hi.x {
                            let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                            let edges = [
                                (b - a).perp_dot(p - a),
                                (c - b).perp_dot(p - b),
                                (a - c).perp_dot(p - c),
                            ];
                            if edges.iter().all(|&v| v >= 0.) || edges.iter().all(|&v| v <= 0.) {
                                *row |= 1 << x;
                            }
                        }
                    }
                }
                *count = rows
                    .into_iter()
                    .filter(|&r| r != 0)
                    .map(|r| (64 - r.leading_zeros() - r.trailing_zeros()) - r.count_ones())
                    .sum::<u32>();
            }
            assert!(
                counts.into_iter().filter(|&n| n >= 5).count() >= 2,
                "{seed}: {counts:?}"
            );
        }
    }
}
