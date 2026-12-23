use glam::{DMat3, DQuat, DVec3, IVec3};
use isleward_physics::{
    Body, CELL, Collider, DT, Hull, Mass, Pose,
    broad_phase::BroadPhase,
    geometry::{Geometry, cell_colliders},
    topology::Topology,
};
use std::{
    f64::consts::{FRAC_PI_4, SQRT_2},
    sync::Arc,
};
use voxel::{Shape, Symbol, VoxelModel};

const LENGTH: i32 = 24;
const WIDTH: i32 = 12;
const TOE: f64 = LENGTH as f64 * CELL;
const SPAN: f64 = WIDTH as f64 * CELL;
const G: f64 = 9.81;
const DENSITY: f64 = 1000.;
const RING: [(i32, i32); 8] = [
    (2, 0),
    (5, 0),
    (7, 2),
    (7, 5),
    (5, 7),
    (2, 7),
    (0, 5),
    (0, 2),
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Ramp {
    Wedge,
    Solid,
    Cross,
    Thin,
    Reversed,
}

#[derive(Clone, Copy, Debug)]
enum Load {
    Slider,
    Prism,
    Drum,
    ReversedDrum,
}

fn compile(model: VoxelModel) -> Geometry {
    let snapshot = model.snapshot();
    assert_eq!(Topology::compile(&snapshot, None).len(), 1);
    Geometry::compile(&snapshot, None, |_| DENSITY)
}

fn vertices(colliders: &[Collider]) -> Vec<DVec3> {
    let mut points = Vec::new();
    for c in colliders {
        if let Some(hull) = &c.hull {
            points.extend_from_slice(&hull.vertices);
            continue;
        }
        for x in [c.min.x, c.max.x] {
            for y in [c.min.y, c.max.y] {
                for z in [c.min.z, c.max.z] {
                    points.push(DVec3::new(x, y, z));
                }
            }
        }
    }
    points
}

fn wedge(slope: Symbol) -> Collider {
    let mut c = cell_colliders(IVec3::ZERO, slope).pop().unwrap();
    let scale = DVec3::new(TOE, SPAN, TOE) / CELL;
    let hull = Arc::make_mut(c.hull.as_mut().unwrap());
    for p in &mut hull.vertices {
        *p *= scale;
    }
    for n in &mut hull.normals {
        *n = (*n / scale).normalize();
    }
    c.max *= scale;
    c
}

fn ramp(kind: Ramp) -> Body {
    let offset = match kind {
        Ramp::Wedge | Ramp::Solid => IVec3::ZERO,
        _ => IVec3::new(-12, -6, -12),
    };
    let shift = offset.as_dvec3() * CELL;
    let slope = Symbol::from_geometry(Shape::RampUpXPos as u8, 1);
    let mut colliders = if kind == Ramp::Wedge {
        vec![wedge(slope)]
    } else {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for x in 0..LENGTH {
            let top = LENGTH - x - 1;
            let bottom = if kind == Ramp::Thin {
                (top - 1).max(0)
            } else {
                0
            };
            for y in 0..WIDTH {
                for z in bottom..=top {
                    let cell = if z == top { slope } else { Symbol::cube(1) };
                    edit.set(IVec3::new(x, y, z) + offset, cell).unwrap();
                }
            }
        }
        edit.publish();
        let geometry = compile(model);
        let volume = if kind == Ramp::Thin {
            (1.5 * LENGTH as f64 - 1.) * SPAN * CELL.powi(2)
        } else {
            TOE * TOE * SPAN / 2.
        };
        assert!((geometry.mass().kg - volume * DENSITY).abs() < 1e-8);
        geometry.colliders()
    };
    colliders.push(Collider::cuboid(
        shift - CELL * DVec3::Z,
        shift + DVec3::new(14., SPAN, 0.),
    ));
    if kind == Ramp::Reversed {
        colliders.reverse();
    }
    Body {
        id: 1,
        pose: Pose {
            translation: -shift,
            ..Pose::IDENTITY
        },
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        gravity: DVec3::ZERO,
        mass: Mass::default(),
        colliders: colliders.into(),
        prescribed: true,
        sleeping: false,
    }
}

fn prism() -> Collider {
    let mut vertices = Vec::new();
    let mut edges = Vec::new();
    let mut normals = vec![DVec3::Y, -DVec3::Y];
    for y in [0, 4] {
        let base = vertices.len();
        for (i, (x, z)) in RING.into_iter().enumerate() {
            let next = (i + 1) % RING.len();
            vertices.push(IVec3::new(x, y, z).as_dvec3() * CELL);
            edges.push((base + i, base + next));
            if y == 0 {
                edges.push((i, i + RING.len()));
                let (xx, zz) = RING[next];
                normals.push(IVec3::new(zz - z, 0, x - xx).as_dvec3().normalize());
            }
        }
    }
    Collider {
        min: DVec3::ZERO,
        max: DVec3::new(7., 4., 7.) * CELL,
        hull: Some(Arc::new(Hull {
            vertices: vertices.into(),
            edges: edges.into(),
            normals: normals.into(),
        })),
    }
}

fn drum() -> Geometry {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in 0..7 {
        for z in 0..7 {
            let shape = match x.min(6 - x) + z.min(6 - z) {
                0 => continue,
                1 => match (x < 3, z < 3) {
                    (true, true) => Shape::RampDownXNeg,
                    (false, true) => Shape::RampDownXPos,
                    (true, false) => Shape::RampUpXNeg,
                    (false, false) => Shape::RampUpXPos,
                },
                _ => Shape::Full,
            };
            for y in 0..4 {
                edit.set(IVec3::new(x, y, z), Symbol::from_geometry(shape as u8, 1))
                    .unwrap();
            }
        }
    }
    edit.publish();
    compile(model)
}

fn dynamic(mass: Mass, colliders: Vec<Collider>) -> Body {
    Body {
        id: 2,
        pose: Pose::IDENTITY,
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        gravity: -G * DVec3::Z,
        mass,
        colliders: colliders.into(),
        prescribed: false,
        sleeping: false,
    }
}

fn load(kind: Load, lateral: f64) -> Body {
    let mut body = match kind {
        Load::Slider => {
            let h = DVec3::new(3., 2., 1.) * CELL;
            dynamic(Mass::cuboid(-h, h, 125.), vec![Collider::cuboid(-h, h)])
        }
        _ => {
            let geometry = drum();
            let mut parts = if matches!(kind, Load::Prism) {
                vec![prism()]
            } else {
                geometry.colliders()
            };
            if matches!(kind, Load::ReversedDrum) {
                parts.reverse();
            }
            dynamic(geometry.mass(), parts)
        }
    };
    let origin = DVec3::new(3. * CELL, SPAN / 2. + lateral, TOE - 3. * CELL);
    let normal = (DVec3::X + DVec3::Z).normalize();
    let rotation = DQuat::from_rotation_y(FRAC_PI_4);
    let center = body.mass.center;
    let radius = vertices(&body.colliders)
        .iter()
        .map(|&p| normal.dot(rotation * (center - p)))
        .fold(0., f64::max);
    body.pose = Pose {
        translation: origin + normal * radius - rotation * center,
        rotation,
    };
    body
}

#[test]
fn voxel_drum_matches_clipped_prism() {
    assert_eq!(CELL, 1. / 8.);
    let kg = 41. * 4. * CELL.powi(3) * DENSITY;
    let axial = kg * CELL.powi(2) * 1609. / (6. * 41.);
    let transverse = axial / 2. + kg * (4. * CELL).powi(2) / 12.;
    let inertia = DMat3::from_diagonal(DVec3::new(transverse, axial, transverse));
    let reference = load(Load::Prism, 0.);
    let center = reference.colliders[0].max / 2.;
    for kind in [Load::Drum, Load::ReversedDrum] {
        let body = load(kind, 0.);
        assert!((body.mass.kg - kg).abs() < 1e-9);
        assert!(body.mass.center.distance(center) < 1e-12);
        assert!(body.mass.inertia.abs_diff_eq(inertia, 1e-9));
        assert!(body.center().distance(reference.center()) < 1e-12);
        let points = vertices(&body.colliders);
        assert!(
            vertices(&reference.colliders)
                .iter()
                .all(|p| points.contains(p))
        );
        for p in points {
            let r = (p - center).abs() / CELL;
            assert!(r.x <= 3.5 && r.z <= 3.5 && r.y <= 2. && r.x + r.z <= 5.);
        }
    }
}

#[test]
fn ramps_share_surface_but_only_thin_allows_passage() {
    assert_eq!((TOE, SPAN), (3., 1.5));
    for kind in [
        Ramp::Wedge,
        Ramp::Solid,
        Ramp::Cross,
        Ramp::Thin,
        Ramp::Reversed,
    ] {
        let track = ramp(kind);
        let points: Vec<_> = vertices(&track.colliders)
            .into_iter()
            .map(|p| track.pose.point(p))
            .collect();
        for p in &points {
            assert!(p.y >= 0. && p.y <= SPAN && p.x >= 0.);
            assert!(p.z <= 0. || p.x + p.z <= TOE);
        }
        for y in [0., SPAN] {
            assert!(points.contains(&DVec3::new(0., y, TOE)));
            assert!(points.contains(&DVec3::new(TOE, y, 0.)));
        }
        let h = DVec3::splat(CELL);
        let mut probe = dynamic(Mass::cuboid(-h, h, 10.), vec![Collider::cuboid(-h, h)]);
        let start = DVec3::new(0.75, -0.25, 0.9);
        let velocity = 6. * DVec3::Y;
        probe.pose.translation = start;
        probe.linear = velocity;
        let mut bodies = [track, probe];
        let mut broad = BroadPhase::default();
        let mut blocked = false;
        for tick in 1..=20 {
            blocked |= !broad
                .step_with_diagnostics(&mut bodies, DT)
                .unwrap()
                .is_empty();
            if kind == Ramp::Thin {
                let t = tick as f64 * DT;
                let free = start + velocity * t + bodies[1].gravity * t * (t + DT) / 2.;
                assert!(bodies[1].center().distance(free) < 1e-12);
            }
        }
        assert_eq!(blocked, kind != Ramp::Thin, "{kind:?}");
        assert_eq!(
            bodies[1].center().y - h.y > SPAN,
            kind == Ramp::Thin,
            "{kind:?}"
        );
    }
}

struct Frame {
    center: DVec3,
    rotation: DQuat,
    velocity: DVec3,
    on_slope: bool,
    floor: bool,
    clear: bool,
}

fn trajectory(track: Ramp, kind: Load, lateral: f64) -> Vec<Frame> {
    let mut bodies = [ramp(track), load(kind, lateral)];
    let points = vertices(&bodies[1].colliders);
    let mut broad = BroadPhase::default();
    (1..=210)
        .map(|_| {
            let contacts = broad.step_with_diagnostics(&mut bodies, DT).unwrap();
            let b = &bodies[1];
            Frame {
                center: b.center(),
                rotation: b.pose.rotation,
                velocity: b.linear,
                on_slope: contacts.iter().any(|c| {
                    c.normal.distance((DVec3::X + DVec3::Z).normalize()) < 1e-7
                        && c.normal_impulse > 0.
                }),
                floor: contacts.iter().any(|c| {
                    c.normal.distance(DVec3::Z) < 1e-7
                        && c.point.x >= TOE - 1e-6
                        && c.point.z.abs() < 1e-5
                        && c.normal_impulse > 0.
                }),
                clear: points.iter().all(|&p| b.pose.point(p).x > TOE),
            }
        })
        .collect()
}

fn events(frames: &[Frame]) -> (usize, usize) {
    (
        frames.iter().position(|f| f.floor).expect("未触地") + 1,
        frames.iter().position(|f| f.clear).expect("未越坡") + 1,
    )
}

#[test]
fn slider_follows_coulomb_acceleration_then_clears_toe() {
    let frames = trajectory(Ramp::Wedge, Load::Slider, 0.);
    let downhill = (DVec3::X - DVec3::Z).normalize();
    for (i, f) in frames[..90].iter().enumerate() {
        let speed = G * (1. - 0.65) / SQRT_2 * (i + 1) as f64 * DT;
        assert!(
            f.velocity.distance(downhill * speed) < 1e-9,
            "tick {}: {:?}",
            i + 1,
            f.velocity
        );
    }
    assert_eq!(events(&frames), (99, 131));
}

#[test]
fn prism_rolls_over_successive_edges_then_clears_toe() {
    let frames = trajectory(Ramp::Wedge, Load::Prism, 0.);
    assert_eq!(events(&frames), (86, 94));
    let normal = (DVec3::X + DVec3::Z).normalize();
    let mut supported = [false; RING.len()];
    let mut previous = DQuat::from_rotation_y(FRAC_PI_4);
    let mut angle = 0.;
    for f in &frames[..85] {
        angle += (f.rotation * previous.conjugate()).to_scaled_axis().y;
        previous = f.rotation;
        if f.on_slope {
            let distances =
                RING.map(|(x, z)| (f.rotation * DVec3::new(x as f64, 0., z as f64)).dot(normal));
            let nearest = (0..RING.len())
                .min_by(|&a, &b| distances[a].total_cmp(&distances[b]))
                .unwrap();
            supported[nearest] = true;
        }
    }
    assert!((360.0..361.0).contains(&angle.to_degrees()), "{angle}");
    assert!(
        frames[..85]
            .iter()
            .all(|f| (f.center.y - SPAN / 2.).abs() < 1e-9)
    );
    assert!(
        supported.iter().filter(|&&b| b).count() >= 4,
        "{supported:?}"
    );
}
