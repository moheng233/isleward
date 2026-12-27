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
const H: f64 = DT / 4.;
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

fn load(kind: Load, vy: f64) -> Body {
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
    body.linear.y = vy;
    let origin = DVec3::new(3. * CELL, SPAN / 2., TOE - 3. * CELL);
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
                let free = start + velocity * t + bodies[1].gravity * t * (t + H) / 2.;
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

#[derive(Clone, Copy)]
struct Frame {
    center: DVec3,
    rotation: DQuat,
    velocity: DVec3,
    angular: DVec3,
    on_slope: bool,
    floor: Option<f64>,
    clear: bool,
}

fn trajectory(track: Ramp, kind: Load, vy: f64) -> Vec<Frame> {
    relative_trajectory(track, kind, vy, DVec3::ZERO)
}

fn relative_trajectory(track: Ramp, kind: Load, vy: f64, base: DVec3) -> Vec<Frame> {
    let mut bodies = [ramp(track), load(kind, vy)];
    for body in &mut bodies {
        body.linear += base;
    }
    let points = vertices(&bodies[1].colliders);
    let mut broad = BroadPhase::default();
    (1..=210)
        .map(|tick| {
            let contacts = broad.step_with_diagnostics(&mut bodies, DT).unwrap();
            let b = &bodies[1];
            let offset = base * (tick as f64 * DT);
            Frame {
                center: b.center() - offset,
                rotation: b.pose.rotation,
                velocity: b.linear - base,
                angular: b.angular,
                on_slope: contacts.iter().any(|c| {
                    c.normal.distance((DVec3::X + DVec3::Z).normalize()) < 1e-7
                        && c.normal_impulse > 0.
                }),
                floor: contacts.iter().find_map(|c| {
                    let time = (tick - 1) as f64 * DT + c.time;
                    let point = c.point - base * time;
                    (c.normal.distance(DVec3::Z) < 1e-7
                        && point.x >= TOE - 1e-6
                        && point.z.abs() < 1e-5
                        && c.normal_impulse > 0.)
                        .then_some(time)
                }),
                clear: points.iter().all(|&p| b.pose.point(p).x > TOE + offset.x),
            }
        })
        .collect()
}

fn events(frames: &[Frame]) -> (usize, usize) {
    (
        frames
            .iter()
            .position(|f| f.floor.is_some())
            .expect("未触地")
            + 1,
        frames.iter().position(|f| f.clear).expect("未越坡") + 1,
    )
}

fn assert_motion(expected: &[Frame], actual: &[Frame], case: &str) {
    assert_eq!(expected.len(), actual.len());
    for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
        let position = a.center.distance(b.center);
        let angle = a.rotation.angle_between(b.rotation);
        let speed = a.velocity.distance(b.velocity);
        let spin = a.angular.distance(b.angular);
        assert!(
            position <= 1e-5 && angle <= 1e-5 && speed <= 1e-4 && spin <= 1e-4,
            "{case} tick {}: Δx={position:e} m Δθ={angle:e} rad Δv={speed:e} m/s Δω={spin:e} rad/s",
            i + 1
        );
    }
}

const ROLL_CASES: &[(Ramp, Load)] = &[
    (Ramp::Wedge, Load::Drum),
    (Ramp::Cross, Load::Prism),
    (Ramp::Solid, Load::Drum),
    (Ramp::Cross, Load::Drum),
    (Ramp::Thin, Load::Drum),
    (Ramp::Reversed, Load::Drum),
    (Ramp::Cross, Load::ReversedDrum),
];

fn assert_partition(reference: &[Frame], track: Ramp, kind: Load, vy: f64) {
    let frames = trajectory(track, kind, vy);
    let case = format!("{track:?}/{kind:?} vy={vy}");
    assert_motion(reference, &frames, &case);
    assert_eq!(events(&frames), events(reference), "{case}");
    if vy == 0. {
        for (i, f) in frames.iter().enumerate() {
            let drift = f.center.y - SPAN / 2.;
            assert!(drift.abs() <= 1e-5, "{case} tick {}: Δy={drift:e}", i + 1);
        }
    }
}

#[test]
fn slide_is_independent_of_ramp_partition() {
    let reference = trajectory(Ramp::Wedge, Load::Slider, 0.);
    for track in [Ramp::Solid, Ramp::Cross, Ramp::Thin, Ramp::Reversed] {
        assert_partition(&reference, track, Load::Slider, 0.);
    }
}

#[test]
fn roll_is_independent_of_both_partitions() {
    let reference = trajectory(Ramp::Wedge, Load::Prism, 0.);
    for &(track, kind) in ROLL_CASES {
        assert_partition(&reference, track, kind, 0.);
    }
}

#[test]
fn moving_deck_preserves_relative_slide_and_roll() {
    let base = DVec3::new(0.75, 0.25, 0.);
    for (solid, split) in [(Load::Slider, Load::Slider), (Load::Prism, Load::Drum)] {
        let stationary = trajectory(Ramp::Wedge, solid, 0.);
        for (track, kind) in [
            (Ramp::Wedge, solid),
            (Ramp::Cross, split),
            (Ramp::Thin, split),
        ] {
            let frames = relative_trajectory(track, kind, 0., base);
            let case = format!("{track:?}/{kind:?} base={base}");
            assert_motion(&stationary, &frames, &case);
            assert_eq!(events(&stationary), events(&frames), "{case}");
        }
    }
}

#[test]
fn lateral_roll_is_independent_of_both_partitions() {
    for vy in [0.25, -0.25] {
        let reference = trajectory(Ramp::Wedge, Load::Prism, vy);
        for &(track, kind) in ROLL_CASES {
            assert_partition(&reference, track, kind, vy);
        }
    }
}

fn assert_mirror(track: Ramp, kind: Load) {
    let plus = trajectory(track, kind, 0.25);
    let minus = trajectory(track, kind, -0.25);
    let case = format!("{track:?}/{kind:?} ±0.25");
    let reflect = DVec3::new(1., -1., 1.);
    let mirrored: Vec<_> = plus[..85]
        .iter()
        .map(|&f| {
            let q = f.rotation;
            Frame {
                center: reflect * f.center + SPAN * DVec3::Y,
                rotation: DQuat::from_xyzw(-q.x, q.y, -q.z, q.w),
                velocity: reflect * f.velocity,
                angular: -reflect * f.angular,
                ..f
            }
        })
        .collect();
    assert_motion(&mirrored, &minus[..85], &case);
    for i in [0, 84] {
        assert!(
            plus[i].center.y > SPAN / 2. && minus[i].center.y < SPAN / 2.,
            "{case} tick {}",
            i + 1
        );
    }
}

#[test]
fn prism_mirrors_lateral_push_on_wedge() {
    assert_mirror(Ramp::Wedge, Load::Prism);
}

#[test]
fn partitioned_roll_mirrors_lateral_push() {
    for &(track, kind) in ROLL_CASES {
        assert_mirror(track, kind);
    }
}

#[test]
fn slider_follows_coulomb_acceleration_then_clears_toe() {
    let frames = trajectory(Ramp::Wedge, Load::Slider, 0.);
    let downhill = (DVec3::X - DVec3::Z).normalize();
    let start = load(Load::Slider, 0.).center();
    let acceleration = G * (1. - 0.65) / SQRT_2;
    let distance = (TOE - 3. * CELL) * SQRT_2 - 3. * CELL;
    let n = ((0.25 + 2. * distance / (acceleration * H * H)).sqrt() - 0.5).floor();
    let covered = 0.5 * acceleration * H * H * n * (n + 1.);
    let impact = n * H + (distance - covered) / (acceleration * (n + 1.) * H);
    let (touch, clear) = events(&frames);
    assert_eq!(touch, (impact / DT).ceil() as usize);
    let actual = frames[touch - 1].floor.unwrap();
    assert!((actual - impact).abs() < 1e-8, "{actual} vs {impact}");
    for (i, f) in frames[..touch - 1].iter().enumerate() {
        let t = (i + 1) as f64 * DT;
        let speed = acceleration * t;
        let center = start + downhill * speed * (t + H) / 2.;
        assert!(
            f.center.distance(center) < 1e-9,
            "tick {}: {:?}",
            i + 1,
            f.center
        );
        assert!(
            f.velocity.distance(downhill * speed) < 1e-9,
            "tick {}: {:?}",
            i + 1,
            f.velocity
        );
    }
    assert_eq!(clear, 128);
}

#[test]
fn prism_rolls_over_successive_edges_then_clears_toe() {
    let frames = trajectory(Ramp::Wedge, Load::Prism, 0.);
    let (touch, clear) = events(&frames);
    assert_eq!((touch, clear), (86, 92));
    let airborne = frames[touch - 2];
    let flight = frames[touch - 1].floor.unwrap() - (touch - 1) as f64 * DT;
    let n = (flight / H).floor();
    let drop = G * (0.5 * n * (n + 1.) * H * H + (n + 1.) * H * (flight - n * H));
    let height = airborne.center.z + airborne.velocity.z * flight - drop;
    let rotation = DQuat::from_scaled_axis(airborne.angular * flight) * airborne.rotation;
    let body = load(Load::Prism, 0.);
    let gap = vertices(&body.colliders)
        .iter()
        .map(|&p| height + (rotation * (p - body.mass.center)).z)
        .fold(f64::INFINITY, f64::min);
    assert!(gap.abs() < 1e-8, "gap={gap}");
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
    assert!((358.0..359.0).contains(&angle.to_degrees()), "{angle}");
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

fn practice_box() -> Body {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in -4..4 {
        for y in -3..3 {
            for z in 0..6 {
                let material = match (x, y, z) {
                    (-1 | 0, -3, 3) => 30,
                    (-1 | 0, -3, 2 | 4) => 23,
                    (-3 | 2, _, _) => 27,
                    _ if x == -4 || x == 3 || z == 0 || z == 5 => 23,
                    _ => 31,
                };
                edit.set(IVec3::new(x, y, z), Symbol::cube(material))
                    .unwrap();
            }
        }
    }
    edit.publish();
    let geometry = Geometry::compile(&model.snapshot(), None, |m| {
        if m.0 == 23 { 2700. } else { DENSITY }
    });
    let mut b = dynamic(geometry.mass(), geometry.colliders());
    b.pose.translation = DVec3::Z * b.mass.center.z - b.mass.center;
    assert_eq!(b.mass.kg, 974.21875);
    b
}

fn flat_island() -> Body {
    let h = DVec3::new(32., 32., 0.25);
    Body {
        id: 1,
        pose: Pose {
            translation: -h.z * DVec3::Z,
            ..Pose::IDENTITY
        },
        prescribed: true,
        gravity: DVec3::ZERO,
        ..dynamic(Mass::default(), vec![Collider::cuboid(-h, h)])
    }
}

#[test]
fn rolling_off_unloads_the_box_without_hiding_the_landing_on_the_same_deck() {
    let island = flat_island();
    let b = practice_box();
    let geometry = drum();
    let mut a = dynamic(geometry.mass(), geometry.colliders());
    a.id = 3;
    a.pose.translation = DVec3::new(0.21, 0.03, 0.75 + 3.5 * CELL) - a.mass.center;
    for remove in [false, true] {
        let mut bodies = vec![island.clone(), b.clone(), a.clone()];
        let mut ordinary = bodies.clone();
        let mut observed = BroadPhase::default();
        let mut reference = BroadPhase::default();
        let mut peak = None;
        let mut last_ab = 0;
        let mut landed = false;
        for tick in 1..=720 {
            for scene in [&mut bodies, &mut ordinary] {
                if tick == 31 {
                    scene[2].linear.x += 2.5;
                    scene[2].angular.y += 5.;
                }
                if remove && tick == 151 {
                    scene.truncate(2);
                }
            }
            let f = observed.step_with_contact_debug(&mut bodies, DT).unwrap();
            reference.step(&mut ordinary, DT).unwrap();
            assert!(!f.truncated);
            for (x, y) in bodies.iter().zip(&ordinary) {
                assert_eq!(x.pose, y.pose);
                assert_eq!(
                    (x.linear, x.angular, x.sleeping),
                    (y.linear, y.angular, y.sleeping)
                );
            }
            let mut max_normal = 0_f64;
            let mut max_friction = 0_f64;
            let mut support = 0;
            let mut force = DVec3::ZERO;
            let mut torque = DVec3::ZERO;
            let mut drum_load = 0.;
            for c in f.events.iter().chain(&f.final_contacts) {
                match (c.first, c.second) {
                    (2, 3) => last_ab = tick,
                    (1, 3) => {
                        drum_load += c.normal_impulse;
                        if !landed && c.normal_impulse > 0. {
                            assert!((31..tick).contains(&last_ab));
                            assert!(c.normal_impulse > 4. * a.mass.kg * G * DT);
                            assert!(bodies[2].angular.length() > 1.);
                            landed = true;
                        }
                    }
                    (1, 2) => {
                        support += usize::from(c.supporting);
                        let j = c.normal_impulse * c.normal + c.friction_impulse;
                        force += j;
                        torque += (c.point - bodies[1].center()).cross(j);
                        max_normal = max_normal.max(c.normal_impulse);
                        max_friction = max_friction.max(c.friction_impulse.length());
                    }
                    _ => unreachable!(),
                }
            }
            if landed {
                assert!(last_ab < tick && support == 4, "tick {tick}: {support}");
                assert!((force + b.gravity * b.mass.kg * DT).length() < 1e-7);
                assert!(torque.length() < 1e-7);
                assert!(max_friction < 1e-7 && bodies[1].angular.length() < 1e-8);
                assert!((max_normal - *peak.get_or_insert(max_normal)).abs() < 1e-7);
            }
            if !remove && tick > 600 {
                assert!(bodies[2].angular.length() < 1e-8);
                assert!((drum_load - a.mass.kg * G * DT).abs() < 1e-7);
            }
        }
        assert!(landed);
    }
}

#[test]
fn a_bridge_on_two_rotated_boxes_sleeps_as_one_and_wakes_on_release() {
    let mut left = practice_box();
    let mut right = left.clone();
    right.id = 3;
    left.pose.translation = DVec3::new(-0.72, -0.05, 0.);
    right.pose.translation = -left.pose.translation;
    left.pose.rotation = DQuat::from_rotation_z(31_f64.to_radians());
    right.pose.rotation = DQuat::from_rotation_z(-7_f64.to_radians());
    let h = DVec3::new(0.625, 0.3125, 0.375);
    let mut top = dynamic(
        Mass::cuboid(-h, h, 8. * h.element_product() * DENSITY),
        vec![Collider::cuboid(-h, h)],
    );
    top.id = 4;
    let tilt = 1_f64.to_radians();
    let q = DQuat::from_rotation_z(3_f64.to_radians())
        * DQuat::from_rotation_y(tilt)
        * DQuat::from_rotation_x(0.31 * tilt);
    top.pose = Pose {
        rotation: q,
        translation: DVec3::new(
            0.04,
            0.,
            0.75 + 0.04 + h.dot((q.inverse() * DVec3::Z).abs()),
        ),
    };
    let moving = DVec3::new(0.75, -0.25, 0.);
    for (velocity, lift) in [
        (DVec3::ZERO, false),
        (DVec3::ZERO, true),
        (moving, false),
        (moving, true),
    ] {
        let mut bodies = vec![flat_island(), left.clone(), right.clone(), top.clone()];
        for b in &mut bodies {
            b.linear = velocity;
        }
        let mut broad = BroadPhase::default();
        for tick in 1..=600 {
            let f = broad.step_with_contact_debug(&mut bodies, DT).unwrap();
            if tick <= 120 {
                continue;
            }
            let load = [left.id, right.id].map(|id| {
                f.final_contacts
                    .iter()
                    .filter(|c| {
                        c.supporting
                            && ((c.first, c.second) == (id, top.id)
                                || (c.second, c.first) == (id, top.id))
                    })
                    .map(|c| c.normal_impulse)
                    .sum::<f64>()
            });
            assert!(load.iter().all(|&j| j > 0.), "tick {tick}: {load:?}");
            assert!((load[0] + load[1] - top.mass.kg * G * DT).abs() < 1e-7);
            for b in &bodies[1..] {
                assert!(b.sleeping, "tick {tick}: body {}", b.id);
                assert_eq!((b.linear, b.angular), (velocity, DVec3::ZERO));
            }
        }
        if lift {
            bodies[3].linear.z += 1.;
        } else {
            bodies.remove(2);
        }
        broad.step(&mut bodies, DT).unwrap();
        let released = bodies.last().unwrap();
        assert!(!released.sleeping);
        if lift {
            assert!((released.linear.z - (1. - G * DT)).abs() < 1e-12);
        } else {
            assert!(released.linear.z < 0. && released.angular.y > 0.);
        }
    }
}
