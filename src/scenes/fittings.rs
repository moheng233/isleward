use glam::DVec3;
use isleward_render::Vertex;

mod cabin;
mod rotor;
pub use cabin::{console, helm, locker, seat, workbench};
pub use rotor::{rotor, rotor_dial, rotor_preview};

#[derive(Default, Clone)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl Mesh {
    fn face<const N: usize>(&mut self, points: [DVec3; N], normal: DVec3, color: [f32; 3]) {
        let i = self.vertices.len() as u32;
        self.vertices.extend(points.map(|pos| Vertex {
            position: (pos / 8.).as_vec3().to_array(),
            normal: normal.as_vec3().to_array(),
            color,
        }));
        for j in 2..N as u32 {
            self.indices.extend([i, i + j - 1, i + j]);
        }
    }

    fn block(&mut self, lo: [f64; 3], hi: [f64; 3], color: [f32; 3]) {
        for (points, normal) in faces(lo, hi) {
            self.face(points, normal, color);
        }
    }
}

fn faces(lo: [f64; 3], hi: [f64; 3]) -> impl Iterator<Item = ([DVec3; 4], DVec3)> {
    let min = DVec3::from_array(lo);
    let max = DVec3::from_array(hi);
    (0..3).flat_map(move |axis| {
        let a = (axis + 1) % 3;
        let b = (axis + 2) % 3;
        let u = DVec3::AXES[a] * (max[a] - min[a]);
        let v = DVec3::AXES[b] * (max[b] - min[b]);
        let n = DVec3::AXES[axis];
        [(min, v, u, -n), (max, -u, -v, n)]
            .map(|(p, x, y, normal)| ([p, p + x, p + x + y, p + y], normal))
    })
}

const IRON: [f32; 3] = [0.085, 0.137, 0.185];
const BRASS: [f32; 3] = [1., 0.56, 0.065];

pub fn cargo() -> Mesh {
    let mut mesh = Mesh::default();
    mesh.block([0.08, 0.1, 0.25], [6.92, 4.90, 4.7], [0.68, 0.26, 0.06]);
    mesh.block([0., 0.04, 0.], [7., 4.96, 0.45], IRON);
    for (outer, normal) in faces([0., 0.04, 4.55], [7., 4.96, 5.]) {
        if normal != DVec3::Z {
            mesh.face(outer, normal, IRON);
            continue;
        }
        let inset = outer.map(|p| p.clamp(DVec3::new(0.3, 0.2, 5.), DVec3::new(6.7, 4.8, 5.)));
        mesh.face(inset, normal, [0.82, 0.37, 0.1]);
        for i in 0..4 {
            let j = (i + 1) % 4;
            mesh.face([outer[i], outer[j], inset[j], inset[i]], normal, IRON);
        }
    }
    for x in [0.5, 5.9] {
        mesh.block([x, 0., 0.1], [x + 0.6, 5., 4.90], [0.31, 0.43, 0.50]);
    }
    mesh.block([2.9, 0., 3.7], [4.1, 0.2, 4.8], BRASS);
    mesh
}

pub fn beacon() -> Mesh {
    let mut mesh = Mesh::default();
    mesh.block([0.; 3], [5., 5., 1.4], IRON);
    mesh.block([0.6, 0.6, 1.4], [4.4, 4.4, 2.], BRASS);
    mesh.block([2., 2., 2.], [3., 3., 8.], [0.48, 0.65, 0.68]);
    mesh.block([1., 1., 8.], [4., 4., 8.6], IRON);
    mesh.block([1.25, 1.25, 8.6], [3.75, 3.75, 11.5], [0.07, 0.95, 1.]);
    mesh.block([1., 1., 11.5], [4., 4., 12.], BRASS);
    mesh
}

#[test]
fn cargo_lid_and_rim_cover_the_top_once() {
    let mesh = cargo();
    let mut area = 0.;
    let mut wood = 0.;
    let (faces, tail) = mesh.indices.as_chunks::<3>();
    assert!(tail.is_empty());
    for face in faces {
        let [a, b, c] =
            face.map(|i| DVec3::from(mesh.vertices[i as usize].position.map(f64::from)) * 8.);
        if [a, b, c].iter().all(|p| p.z == 5.) {
            let surface = (b - a).cross(c - a).z * 0.5;
            assert!(surface > 0.);
            area += surface;
            if mesh.vertices[face[0] as usize].color != IRON {
                wood += surface;
            }
        }
    }
    assert!((area - 7. * 4.92).abs() < 1e-5, "top area: {area}");
    assert!((wood - 6.4 * 4.6).abs() < 1e-5, "lid area: {wood}");
}

#[test]
fn rotor_preview_adds_the_disk_and_its_index_to_the_fixed_seat() {
    let seat = rotor();
    let dial = rotor_dial();
    let assembled = rotor_preview(&seat, &dial);
    assert!(assembled.indices.starts_with(&seat.indices));
    let positions = |m: &Mesh| {
        m.vertices
            .iter()
            .map(|v| DVec3::from(v.position.map(f64::from)) * 8.)
            .collect::<Vec<_>>()
    };
    let p = positions(&assembled);
    assert!(p.iter().any(|v| v.z == 2. && v.x == 0. && v.y == 1.));
    let d = positions(&dial);
    assert!(!d.is_empty());
    for (p, q) in p[p.len() - d.len()..].iter().zip(&d) {
        assert!((*p - *q - DVec3::Z).length() < 1e-6);
        assert!(q.z > 0. && q.z < 1.01);
    }
    let (faces, tail) = assembled.indices.as_chunks::<3>();
    assert!(!faces.is_empty() && tail.is_empty());
    for face in faces {
        let [i, j, k] = face.map(|x| x as usize);
        let n = DVec3::from(assembled.vertices[i].normal.map(f64::from));
        assert!((p[j] - p[i]).cross(p[k] - p[i]).dot(n) > 0.);
    }
}

#[test]
fn rotor_seat_faces_are_outward_and_stay_in_the_fixed_layer() {
    let mesh = rotor();
    let (faces, tail) = mesh.indices.as_chunks::<3>();
    assert!(!faces.is_empty() && tail.is_empty());
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    for face in faces {
        let [a, b, c] = face.map(|i| {
            let v = &mesh.vertices[i as usize];
            let p = DVec3::from(v.position.map(f64::from)) * 8.;
            assert!(p.is_finite());
            min = min.min(p);
            max = max.max(p);
            p
        });
        let n = (b - a).cross(c - a).normalize();
        for &i in face {
            let normal = DVec3::from(mesh.vertices[i as usize].normal.map(f64::from));
            assert!(n.distance(normal) < 1e-5, "{a} {b} {c} {normal}");
        }
    }
    assert_eq!(min, DVec3::ZERO);
    assert_eq!(max, DVec3::new(4., 4., 1.));
}
