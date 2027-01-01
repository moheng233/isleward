use super::{BRASS, IRON, Mesh};
use glam::{DMat3, DVec3, dvec3};
use std::f64::consts::{PI, TAU};

type Paint = [f32; 3];
const INK: Paint = [0.016, 0.032, 0.06];
const STEEL: Paint = [0.28, 0.42, 0.52];
const PORCELAIN: Paint = [0.8, 0.89, 0.92];
const SEA: Paint = [0.017, 0.39, 0.48];
const GLOW: Paint = [0.12, 0.95, 0.96];
const RUBBER: Paint = [0.03, 0.095, 0.14];
const RED: Paint = [0.93, 0.15, 0.04];
const WOOD: Paint = [0.56, 0.28, 0.105];

fn silhouette<const N: usize>(blocks: [([f64; 3], [f64; 3], Paint); N]) -> Mesh {
    let mut mesh = Mesh::default();
    for (lo, hi, color) in blocks {
        mesh.block(lo, hi, color);
    }
    mesh
}

impl Mesh {
    fn join<const N: usize>(&mut self, low: [DVec3; N], high: [DVec3; N], color: Paint) {
        for i in 0..N {
            let j = (i + 1) % N;
            let normal = (low[j] - low[i]).cross(high[i] - low[i]).normalize();
            self.face([low[i], low[j], high[j], high[i]], normal, color);
        }
    }

    fn panel(&mut self, lo: [f64; 3], hi: [f64; 3], cut: f64, color: Paint) {
        let [x, y, z] = lo;
        let [u, v, w] = hi;
        let bevel = cut.min((w - z) * 0.4) * 0.45;
        let ring = |h, d| {
            [
                [x + cut, y + d],
                [u - cut, y + d],
                [u - d, y + cut],
                [u - d, v - cut],
                [u - cut, v - d],
                [x + cut, v - d],
                [x + d, v - cut],
                [x + d, y + cut],
            ]
            .map(|[a, b]| dvec3(a, b, h))
        };
        let mut low = ring(z, bevel);
        let a = ring(z + bevel, 0.);
        let b = ring(w - bevel, 0.);
        let high = ring(w, bevel);
        self.join(low, a, color);
        self.join(a, b, color);
        self.join(b, high, color);
        low.reverse();
        self.face(low, DVec3::NEG_Z, color);
        self.face(high, DVec3::Z, color);
    }

    fn rod(&mut self, from: DVec3, to: DVec3, radius: f64, color: Paint) {
        let n = (to - from).normalize();
        let u = n.any_orthonormal_vector();
        let v = n.cross(u);
        let rim: [_; 12] = std::array::from_fn(|i| {
            let (s, c) = (i as f64 * TAU / 12.).sin_cos();
            (u * c + v * s) * radius
        });
        let mut low = rim.map(|p| from + p);
        let high = rim.map(|p| to + p);
        self.join(low, high, color);
        low.reverse();
        self.face(low, -n, color);
        self.face(high, n, color);
    }

    fn fascia(&mut self, origin: DVec3, up: DVec3, draw: impl FnOnce(&mut Self)) {
        let start = self.vertices.len();
        draw(self);
        let right = DVec3::NEG_Y;
        let frame = DMat3::from_cols(right, up, right.cross(up));
        for v in &mut self.vertices[start..] {
            let p = DVec3::from(v.position.map(f64::from));
            let n = DVec3::from(v.normal.map(f64::from));
            v.position = (origin / 8. + frame * p).as_vec3().to_array();
            v.normal = (frame * n).as_vec3().to_array();
        }
    }

    fn dial(&mut self, center: DVec3, radius: f64, angle: f64) {
        let at = |h| center + DVec3::Z * h;
        self.rod(at(-0.02), at(0.11), radius, STEEL);
        self.rod(at(0.11), at(0.13), radius * 0.87, INK);
        let point = |t: f64, r, h| at(h) + dvec3(t.cos(), t.sin(), 0.) * (r * radius);
        for i in 0..=10 {
            let t = PI * (1.22 - 0.144 * i as f64);
            let color = if i > 8 { RED } else { PORCELAIN };
            self.rod(point(t, 0.64, 0.14), point(t, 0.78, 0.14), 0.026, color);
        }
        self.rod(at(0.16), point(angle, 0.7, 0.16), 0.04, BRASS);
        self.rod(at(0.14), at(0.21), 0.1, PORCELAIN);
    }

    fn drawer(&mut self, width: f64, height: f64, color: Paint) {
        self.panel([0., 0., 0.], [width, height, 0.18], 0.12, color);
        let x = width / 2.;
        let y = height - 0.43;
        self.panel(
            [x - 0.93, y - 0.19, 0.17],
            [x + 0.93, y + 0.19, 0.22],
            0.08,
            INK,
        );
        self.block([x - 0.77, y, 0.21], [x + 0.77, y + 0.11, 0.4], STEEL);
    }
}

pub fn helm() -> [Mesh; 2] {
    let mut m = Mesh::default();
    m.panel([3., 1., 0.], [8., 9., 0.6], 0.43, IRON);
    m.panel([3.3, 1.4, 0.6], [7.7, 8.6, 6.1], 0.61, PORCELAIN);
    m.panel([3.2, 1.32, 4.6], [7.8, 8.68, 5.14], 0.6, SEA);
    m.panel([1., 0., 6.], [8., 10., 6.94], 0.6, IRON);
    m.panel([1.1, 0.1, 6.94], [7.9, 9.9, 7.28], 0.57, PORCELAIN);
    m.panel([5.8, 0.55, 7.22], [7.6, 9.45, 9.37], 0.34, IRON);
    m.fascia(dvec3(3.37, 5., 7.07), dvec3(0.8, 0., 0.6), |m| {
        m.panel([-4.46, 0., -0.69], [4.46, 4., 0.1], 0.41, IRON);
        m.panel([-4.2, 0.57, 0.08], [4.2, 3.78, 0.16], 0.33, RUBBER);
        for side in [-1., 1.] {
            m.dial(dvec3(side * 2.86, 2.27, 0.16), 1., 1.73 + side * 0.74);
            for i in 0..3 {
                let x = side * 2.86 + (i - 1) as f64 * 0.53;
                m.block(
                    [x - 0.19, 0.72, 0.16],
                    [x + 0.19, 0.91, 0.2],
                    if i == 0 { BRASS } else { GLOW },
                );
            }
        }
        m.panel([-1.6, 0.85, 0.16], [1.6, 3.48, 0.27], 0.21, STEEL);
        m.panel([-1.43, 1., 0.27], [1.43, 3.33, 0.31], 0.12, INK);
        m.block([-1.28, 2.07, 0.31], [1.28, 3.16, 0.32], SEA);
        for side in [-1., 1.] {
            for i in -2..=2 {
                let y = 2.08 + i as f64 * 0.31;
                let length = if i == 0 { 1.31 } else { 0.64 };
                m.rod(
                    dvec3(side * 0.31, y, 0.35),
                    dvec3(side * length, y, 0.35),
                    0.026,
                    GLOW,
                );
            }
            m.rod(
                dvec3(0., 2.17, 0.39),
                dvec3(side * 0.27, 1.96, 0.39),
                0.061,
                BRASS,
            );
        }
    });
    m.rod(dvec3(3.9, 5., 7.06), dvec3(0.62, 5., 7.77), 0.32, STEEL);
    m.rod(dvec3(0.6, 2.95, 7.7), dvec3(0.6, 7.05, 7.7), 0.24, IRON);
    m.rod(dvec3(1.1, 5., 7.7), dvec3(0.19, 5., 7.7), 0.61, INK);
    m.rod(dvec3(0.19, 5., 7.7), dvec3(0.09, 5., 7.7), 0.44, BRASS);
    for s in [-1., 1.] {
        let y = 5. + s * 2.22;
        m.rod(
            dvec3(0.6, y - 0.26 * s, 7.7),
            dvec3(0.6, y, 8.22),
            0.23,
            IRON,
        );
        m.rod(dvec3(0.6, y, 8.1), dvec3(0.49, y, 9.42), 0.31, RUBBER);
        m.rod(dvec3(0.49, y, 9.37), dvec3(0.475, y, 9.56), 0.27, BRASS);
        for i in 0..3 {
            let p = dvec3(1.98 + i as f64 * 0.66, 5. + 3.85 * s, 7.28);
            m.rod(
                p,
                p + 0.2 * DVec3::Z,
                0.23,
                if i == 2 { BRASS } else { SEA },
            );
        }
    }
    let far = silhouette([
        ([3., 1., 0.], [8., 9., 6.], PORCELAIN),
        ([1., 0., 6.], [8., 10., 7.2], IRON),
        ([4.4, 0.55, 7.2], [7.6, 9.45, 9.41], RUBBER),
        ([4.3, 3.4, 7.58], [4.4, 6.6, 9.], SEA),
        ([0.25, 2.58, 7.5], [0.86, 7.42, 7.98], IRON),
        ([0.25, 2.52, 7.98], [0.86, 3.06, 9.51], RUBBER),
        ([0.25, 6.94, 7.98], [0.86, 7.48, 9.51], RUBBER),
        ([0.86, 4.72, 7.2], [4.4, 5.28, 7.98], STEEL),
    ]);
    [m, far]
}

pub fn console() -> [Mesh; 2] {
    let mut m = Mesh::default();
    m.panel([1., 0.1, 0.], [4., 12.9, 0.55], 0.35, IRON);
    m.panel([1.2, 0.25, 0.55], [3.87, 12.75, 6.04], 0.46, PORCELAIN);
    m.panel([0., 0., 6.], [4., 13., 6.72], 0.47, IRON);
    m.panel([0.14, 0.18, 6.72], [3.86, 12.82, 6.88], 0.39, SEA);
    m.panel([0.36, 0.45, 6.88], [3.64, 12.55, 7.02], 0.24, INK);
    for y in [5.6, 7.4] {
        m.panel([0.55, y - 0.57, 7.02], [3.4, y + 0.57, 7.29], 0.21, STEEL);
        m.block([0.74, y - 0.15, 7.29], [3.2, y + 0.15, 7.33], INK);
        let p = dvec3(2.1, y, 7.32);
        let h = dvec3(1.43, y, 9.42);
        m.rod(p, h, 0.14, PORCELAIN);
        m.rod(h - DVec3::Y * 0.71, h + DVec3::Y * 0.71, 0.39, BRASS);
    }
    for i in 0..4 {
        let y = 0.84 + i as f64 * 0.92;
        m.panel(
            [0.88, y, 7.02],
            [1.97, y + 0.66, 7.23],
            0.1,
            [RED, BRASS, SEA, SEA][i],
        );
        m.block([2.38, y + 0.21, 7.02], [3.16, y + 0.38, 7.08], GLOW);
    }
    m.dial(dvec3(2., 10.77, 7.03), 1.25, 0.87);
    for y in [2., 11.] {
        m.fascia(dvec3(1.2, y, 0.99), DVec3::Z, |m| {
            for z in [0., 0.39, 0.78, 1.17] {
                m.block([-0.93, z, 0.], [0.93, z + 0.14, 0.055], IRON);
            }
        });
    }
    let far = silhouette([
        ([1.2, 0.22, 0.], [4., 12.78, 6.], PORCELAIN),
        ([0., 0., 6.], [4., 13., 7.02], IRON),
        ([0.84, 0.8, 7.02], [2., 4.4, 7.25], SEA),
        ([1.5, 5.31, 7.02], [2., 5.88, 9.1], STEEL),
        ([1.5, 7.12, 7.02], [2., 7.69, 9.1], STEEL),
        ([1.22, 4.88, 9.1], [2., 8.12, 9.77], BRASS),
    ]);
    [m, far]
}

pub fn seat() -> [Mesh; 2] {
    let mut m = Mesh::default();
    m.panel([1., 1., 0.], [5., 6., 0.47], 0.42, IRON);
    m.rod(dvec3(2.87, 3.5, 0.47), dvec3(2.87, 3.5, 2.31), 1.11, STEEL);
    m.rod(dvec3(2.87, 3.5, 2.31), dvec3(2.87, 3.5, 3.1), 1.37, IRON);
    m.panel([0., 0.33, 3.], [5., 6.67, 3.68], 0.5, PORCELAIN);
    m.panel([0.08, 0.95, 3.68], [4.3, 6.05, 4.38], 0.52, RUBBER);
    m.panel([0.12, 1., 4.38], [4.19, 6., 4.63], 0.49, SEA);
    m.panel([3.54, 0.7, 3.53], [4.99, 6.3, 8.94], 0.4, PORCELAIN);
    m.fascia(dvec3(3.83, 3.5, 4.63), DVec3::Z, |m| {
        m.panel([-2.47, 0., 0.17], [2.47, 4.08, 0.51], 0.38, RUBBER);
        for i in 0..3 {
            let z = 0.14 + i as f64 * 1.3;
            m.panel([-1.64, z, 0.51], [1.64, z + 1.2, 0.74], 0.22, SEA);
        }
        m.panel([-1.88, 4.09, -0.85], [1.88, 5.37, 0.54], 0.39, IRON);
        m.panel([-1.6, 4.21, 0.54], [1.6, 5.25, 0.81], 0.28, RUBBER);
        m.block([-0.67, 4.93, 0.81], [0.67, 5.07, 0.83], BRASS);
    });
    for s in [-1., 1.] {
        let y = 3.5 + s * 3.;
        m.rod(dvec3(2.81, y, 3.3), dvec3(2.14, y, 5.52), 0.18, IRON);
        m.panel([0.46, y - 0.45, 5.21], [3.55, y + 0.45, 5.85], 0.24, RUBBER);
        m.panel([0.58, y - 0.34, 5.85], [1.15, y + 0.34, 5.92], 0.09, BRASS);
        m.rod(
            dvec3(4.21, y - s * 0.54, 4.7),
            dvec3(4.21, y + s * 0.34, 4.7),
            0.48,
            IRON,
        );
        m.rod(
            dvec3(4.21, y + s * 0.34, 4.7),
            dvec3(4.21, y + s * 0.46, 4.7),
            0.28,
            BRASS,
        );
    }
    let far = silhouette([
        ([1., 1., 0.], [5., 6., 0.47], IRON),
        ([1.8, 2.42, 0.47], [4., 4.58, 3.], STEEL),
        ([0., 0.33, 3.], [5., 6.67, 3.68], PORCELAIN),
        ([0.12, 1., 3.68], [3.6, 6., 4.63], SEA),
        ([3.6, 0.7, 3.68], [5., 6.3, 8.94], PORCELAIN),
        ([3.1, 1., 4.63], [3.6, 6., 8.69], SEA),
        ([3.1, 1.65, 8.94], [4.7, 5.35, 10.], RUBBER),
    ]);
    [m, far]
}

pub fn locker() -> [Mesh; 2] {
    let mut m = Mesh::default();
    m.panel([0.61, 0., 0.], [4., 5., 14.], 0.28, IRON);
    m.fascia(dvec3(0.61, 2.5, 0.), DVec3::Z, |m| {
        m.panel([-2.31, 0.42, 0.], [2.31, 13.72, 0.24], 0.28, PORCELAIN);
        m.panel([-2.16, 10.57, 0.24], [2.16, 13.49, 0.29], 0.19, SEA);
        for i in 0..4 {
            let z = 1.28 + i as f64 * 0.4;
            m.block([-1.37, z, 0.24], [1.37, z + 0.15, 0.3], IRON);
        }
        m.panel([-1.36, 11.45, 0.29], [1.36, 12.62, 0.36], 0.19, IRON);
        m.block([-0.96, 11.8, 0.36], [0.49, 12.27, 0.39], PORCELAIN);
        m.block([0.67, 11.8, 0.36], [0.96, 12.27, 0.39], BRASS);
        m.panel([1.03, 5.2, 0.24], [1.89, 8.25, 0.28], 0.17, INK);
        for z in [5.6, 7.84] {
            m.rod(dvec3(1.46, z, 0.28), dvec3(1.46, z, 0.5), 0.17, STEEL);
        }
        m.rod(dvec3(1.46, 5.6, 0.5), dvec3(1.46, 7.84, 0.5), 0.1, BRASS);
        for z in [2.2, 8.98] {
            m.rod(
                dvec3(-2.29, z, 0.17),
                dvec3(-2.29, z + 1.34, 0.17),
                0.17,
                STEEL,
            );
        }
    });
    let far = silhouette([
        ([0.61, 0., 0.], [4., 5., 14.], IRON),
        ([0.37, 0.2, 0.4], [0.61, 4.8, 13.72], PORCELAIN),
        ([0.28, 0.34, 10.58], [0.37, 4.66, 13.49], SEA),
        ([0.1, 0.83, 5.5], [0.37, 1.22, 7.87], BRASS),
    ]);
    [m, far]
}

pub fn workbench() -> [Mesh; 2] {
    let mut m = Mesh::default();
    m.panel([1.5, 0.08, 0.], [5., 10.92, 6.1], 0.28, IRON);
    for y in [5.34, 10.57] {
        for z in [0.45, 2.27, 4.09] {
            m.fascia(dvec3(1.51, y, z), DVec3::Z, |m| {
                m.drawer(4.9, 1.69, if z > 4. { SEA } else { PORCELAIN });
            });
        }
    }
    m.panel([0., 0., 6.], [5., 11., 7.], 0.34, WOOD);
    m.panel([4.17, 0.1, 7.], [5., 10.9, 14.], 0.23, IRON);
    m.fascia(dvec3(4.17, 5.5, 7.), DVec3::Z, |m| {
        m.panel([-5.09, 0.31, 0.], [5.09, 6.65, 0.14], 0.27, STEEL);
        m.panel([-4.92, 4.13, 0.14], [4.92, 4.67, 0.35], 0.11, IRON);
        m.panel([-5.1, 6.04, 0.14], [5.1, 6.52, 1.15], 0.18, PORCELAIN);
        m.block([-4.52, 5.9, 0.35], [4.52, 6.04, 0.99], GLOW);
        for i in 0..4 {
            let x = -3.91 + i as f64 * 1.29;
            let h = 0.83 + i as f64 * 0.31;
            let p = |dx, y| dvec3(x + dx, y, 0.53);
            m.rod(p(0., h), p(0., 4.69), 0.14, PORCELAIN);
            m.rod(
                p(0., h),
                p(0., h + 1.13),
                0.19,
                if i % 2 == 0 { RED } else { BRASS },
            );
            for sign in [-1., 1.] {
                m.rod(p(0., 4.66), p(0.34 * sign, 4.93), 0.14, PORCELAIN);
                m.rod(p(0.34 * sign, 4.9), p(0.34 * sign, 5.27), 0.14, PORCELAIN);
            }
        }
        for i in 0..4 {
            let x = 1.28 + i as f64 * 0.94;
            m.rod(dvec3(x, 2.55, 0.5), dvec3(x, 4.96, 0.5), 0.095, PORCELAIN);
            m.rod(
                dvec3(x, 1.2, 0.5),
                dvec3(x, 2.62, 0.5),
                0.25,
                if i < 2 { SEA } else { BRASS },
            );
        }
    });
    let far = silhouette([
        ([1.5, 0.08, 0.], [5., 10.92, 6.], IRON),
        ([1.23, 0.45, 0.45], [1.5, 10.55, 4.], PORCELAIN),
        ([1.23, 0.45, 4.08], [1.5, 10.55, 5.78], SEA),
        ([0., 0., 6.], [5., 11., 7.], WOOD),
        ([4., 0.1, 7.], [5., 10.9, 14.], STEEL),
        ([3.1, 0.4, 13.], [4., 10.6, 13.54], PORCELAIN),
        ([3.65, 0.57, 11.13], [4., 10.43, 11.67], IRON),
    ]);
    [m, far]
}

#[test]
fn cabin_meshes_have_outward_faces_and_fit_their_pick_volumes() {
    use glam::IVec3;
    use isleward_logic::part::{PartId, PartType, Placement};
    use voxel::Orientation;

    for (id, levels) in [
        (PartId::Helm, helm()),
        (PartId::Console, console()),
        (PartId::Seat, seat()),
        (PartId::Locker, locker()),
        (PartId::Workbench, workbench()),
    ] {
        let part = Placement::new(PartType::native(id), IVec3::ZERO, Orientation::default())
            .resolve()
            .unwrap();
        let offset = part.origin_vertex().as_dvec3() / 8.;
        assert!(levels[1].indices.len() < levels[0].indices.len());
        for mesh in levels {
            let points: Vec<_> = mesh
                .vertices
                .iter()
                .map(|v| {
                    let p = DVec3::from(v.position.map(f64::from)) + offset;
                    assert!(
                        part.collision()
                            .any(|b| p.cmpge(b.min).all() && p.cmple(b.max).all()),
                        "{id:?} outside collision: {:?}",
                        (p - offset) * 8.
                    );
                    p
                })
                .collect();
            let (faces, tail) = mesh.indices.as_chunks::<3>();
            assert!(!faces.is_empty() && tail.is_empty());
            for face in faces {
                let [a, b, c] = face.map(|i| points[i as usize]);
                let normal = DVec3::from(mesh.vertices[face[0] as usize].normal.map(f64::from));
                assert!(
                    ((b - a).cross(c - a).normalize().dot(normal) - 1.).abs() < 1e-5,
                    "{id:?} {a:?} {b:?} {c:?}"
                );
            }
        }
    }
}
