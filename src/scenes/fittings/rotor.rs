use super::{BRASS, DVec3, IRON, Mesh};
use std::f64::consts::TAU;

const STEEL: [f32; 3] = [0.44, 0.60, 0.68];
const ENAMEL: [f32; 3] = [0.035, 0.37, 0.45];
const RECESS: [f32; 3] = [0.025, 0.048, 0.070];

fn band<const N: usize>(mesh: &mut Mesh, a: [DVec3; N], b: [DVec3; N], color: [f32; 3]) {
    for i in 0..N {
        let j = (i + 1) % N;
        let normal = (a[j] - a[i]).cross(b[i] - a[i]).normalize();
        mesh.face([a[i], a[j], b[j], b[i]], normal, color);
    }
}

fn flange(inset: f64, z: f64) -> [DVec3; 8] {
    let a = inset;
    let b = inset + 0.28;
    [
        [b, a],
        [4. - b, a],
        [4. - a, b],
        [4. - a, 4. - b],
        [4. - b, 4. - a],
        [b, 4. - a],
        [a, 4. - b],
        [a, b],
    ]
    .map(|[x, y]| DVec3::new(x, y, z))
}

fn ring<const N: usize>(center: DVec3, radius: f64, z: f64) -> [DVec3; N] {
    std::array::from_fn(|i| {
        let (s, c) = (TAU * i as f64 / N as f64).sin_cos();
        center + DVec3::new(c * radius, s * radius, z)
    })
}

pub fn rotor() -> Mesh {
    let mut mesh = Mesh::default();
    let mut foot = flange(0.06, 0.);
    let mut bottom = foot;
    bottom.reverse();
    mesh.face(bottom, -DVec3::Z, IRON);
    for (inset, z, color) in [(0., 0.08, IRON), (0., 0.23, ENAMEL), (0.08, 0.31, STEEL)] {
        let next = flange(inset, z);
        band(&mut mesh, foot, next, color);
        foot = next;
    }
    mesh.face(foot, DVec3::Z, IRON);

    for x in [0.48, 3.52] {
        for y in [0.48, 3.52] {
            let bolt = |r, z| ring::<6>(DVec3::new(x, y, 0.), r, z);
            band(&mut mesh, bolt(0.24, 0.31), bolt(0.24, 0.47), STEEL);
            band(
                &mut mesh,
                bolt(0.24, 0.47),
                bolt(0.18, 0.52),
                [0.68, 0.81, 0.84],
            );
            band(&mut mesh, bolt(0.18, 0.52), bolt(0.09, 0.52), STEEL);
            mesh.face(bolt(0.09, 0.52), DVec3::Z, RECESS);
        }
    }

    let race = |r, z| ring::<16>(DVec3::new(2., 2., 0.), r, z);
    let mut previous = race(1.81, 0.31);
    for (radius, z, color) in [
        (1.81, 0.46, RECESS),
        (1.75, 0.52, STEEL),
        (1.75, 0.73, BRASS),
        (1.65, 0.83, [1., 0.72, 0.21]),
        (1.32, 0.83, IRON),
        (1.20, 0.74, RECESS),
        (1.08, 0.74, RECESS),
        (1.08, 0.93, ENAMEL),
        (1.01, 1., STEEL),
        (0.76, 1., ENAMEL),
        (0.70, 0.91, IRON),
    ] {
        let next = race(radius, z);
        band(&mut mesh, previous, next, color);
        previous = next;
    }
    mesh.face(previous, DVec3::Z, RECESS);
    mesh.face(
        [[1.71, 1.79], [2.29, 1.79], [2., 2.40]].map(|[x, y]| DVec3::new(x, y, 0.92)),
        DVec3::Z,
        BRASS,
    );
    mesh
}

fn octagon(z: f64) -> [DVec3; 8] {
    [
        [1., 0.],
        [3., 0.],
        [4., 1.],
        [4., 3.],
        [3., 4.],
        [1., 4.],
        [0., 3.],
        [0., 1.],
    ]
    .map(|[x, y]| DVec3::new(x, y, z))
}

pub fn rotor_preview(seat: &Mesh, dial: &Mesh) -> Mesh {
    let mut mesh = seat.clone();
    let mut bottom = octagon(1.);
    let top = octagon(2.);
    band(&mut mesh, bottom, top, IRON);
    bottom.reverse();
    mesh.face(bottom, -DVec3::Z, IRON);
    mesh.face(top, DVec3::Z, STEEL);
    let start = mesh.vertices.len() as u32;
    mesh.vertices.extend(dial.vertices.iter().map(|v| {
        let mut vertex = *v;
        vertex.position[2] += 0.125;
        vertex
    }));
    mesh.indices.extend(dial.indices.iter().map(|i| i + start));
    mesh
}

pub fn rotor_dial() -> Mesh {
    let mut mesh = Mesh::default();
    let origin = DVec3::new(2., 2., 0.);
    let stripe = |z| octagon(z).map(|p| p + (p - origin).with_z(0.) * 0.002);
    band(&mut mesh, stripe(0.19), stripe(0.38), ENAMEL);
    band(&mut mesh, stripe(0.79), stripe(0.87), IRON);
    let front = -DVec3::Y;
    mesh.face(
        [[1.84, 0.14], [2.16, 0.14], [2.16, 0.92], [1.84, 0.92]]
            .map(|[x, z]| DVec3::new(x, -0.008, z)),
        front,
        BRASS,
    );
    let z = 1.004;
    let race = |r| ring::<32>(origin, r, z);
    for (outer, inner, tone) in [
        (1.9, 1.8, IRON),
        (1.8, 1.66, ENAMEL),
        (0.64, 0.49, IRON),
        (0.49, 0.39, BRASS),
    ] {
        band(&mut mesh, race(outer), race(inner), tone);
    }
    for i in 1..16 {
        let (s, c) = (TAU * f64::from(i) / 16.).sin_cos();
        let radial = DVec3::new(s, -c, 0.);
        let tangent = DVec3::new(c, s, 0.);
        let (inner, half, color) = if i % 4 == 0 {
            (1.12, 0.085, IRON)
        } else {
            (1.35, 0.045, STEEL)
        };
        mesh.face(
            [[inner, -half], [1.59, -half], [1.59, half], [inner, half]]
                .map(|[r, t]| origin + radial * r + tangent * t + DVec3::Z * z),
            DVec3::Z,
            color,
        );
    }
    mesh.face(
        [[1.64, 1.17], [2., 0.42], [2.36, 1.17]].map(|[x, y]| DVec3::new(x, y, z)),
        DVec3::Z,
        BRASS,
    );
    mesh
}
