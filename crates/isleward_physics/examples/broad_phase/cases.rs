use glam::{DMat3, DQuat, DVec3};
use isleward_physics::{Body, Collider, DT, Mass, Pose, solver::ContactDiagnostic};
use std::sync::Arc;

pub const NAMES: [&str; 15] = [
    "ship",
    "fleet100",
    "fleet300",
    "islands",
    "sparse",
    "convoy",
    "burst",
    "dense",
    "wake",
    "chain",
    "remote",
    "packed",
    "crossing",
    "rotors",
    "interleaved",
];

pub struct Scene {
    pub bodies: Vec<Body>,
    pub expected: usize,
    pub name: &'static str,
    origins: Vec<DVec3>,
}

fn body(id: usize, origin: DVec3, speed: f64, colliders: Arc<[Collider]>) -> Body {
    Body {
        id: id as u64 + 1,
        pose: Pose {
            translation: origin,
            ..Pose::IDENTITY
        },
        linear: DVec3::X * speed,
        angular: DVec3::ZERO,
        mass: Mass {
            kg: 1.,
            center: DVec3::ZERO,
            inertia: DMat3::IDENTITY,
        },
        colliders,
        prescribed: false,
        sleeping: false,
        gravity: DVec3::ZERO,
    }
}

fn grid(i: usize, width: usize) -> DVec3 {
    DVec3::new((i % width) as f64, (i / width) as f64, 0.)
}

fn hull(width: usize, height: usize) -> Arc<[Collider]> {
    (0..width * height)
        .map(|i| {
            let center = grid(i, width);
            Collider::cuboid(center - 0.375, center + 0.375)
        })
        .collect()
}

fn decks() -> Vec<Body> {
    let mut bodies = Vec::new();
    for i in 0..20 {
        let slabs = (0..128 * 96)
            .map(|j| {
                let p = grid(j, 128) * 4.;
                Collider::cuboid(p - DVec3::Z, p + DVec3::new(4., 4., 0.))
            })
            .collect();
        let position = grid(i, 5) * 600.;
        let mut floor = body(2 * i, position, 0.75, slabs);
        floor.prescribed = true;
        floor.mass = Mass::default();
        let mut freight = body(
            2 * i + 1,
            position + DVec3::new(258., 194., 0.375),
            0.75,
            hull(1, 1),
        );
        freight.gravity = -9.81 * DVec3::Z;
        bodies.extend([floor, freight]);
    }
    bodies
}

fn strike(name: &str) -> Vec<Body> {
    let mut target = body(1, DVec3::ZERO, 0., hull(1, 1));
    target.sleeping = true;
    let mut group = vec![body(0, -1.1 * DVec3::X, 80., hull(1, 1)), target];
    if name == "wake" {
        return group;
    }
    let mut wall = body(2, 1.1 * DVec3::X, 0., hull(1, 1));
    wall.mass = Mass::default();
    wall.prescribed = true;
    group.push(wall);
    if name == "remote" {
        group.extend(
            (0..1024).map(|i| body(i + 3, grid(i, 32) * 2. + 200. * DVec3::Y, 0., hull(1, 1))),
        );
    }
    group
}

fn flybys(rotate: bool) -> Vec<Body> {
    let mut out = Vec::with_capacity(2048);
    for i in 0..1024 {
        let origin = grid(i, 32) * 16.;
        if rotate {
            let half = DVec3::new(4., 0.01, 0.01);
            let mut rod = body(2 * i, origin, 0., [Collider::cuboid(-half, half)].into());
            rod.pose.rotation = DQuat::from_rotation_z(-15_f64.to_radians());
            rod.angular = std::f64::consts::TAU * 5. * DVec3::Z;
            let target = body(2 * i + 1, origin + 4.5 * DVec3::X, 0., hull(1, 1));
            out.extend([rod, target]);
        } else {
            let h = DVec3::splat(1. / 16.);
            let shapes: Arc<[_]> = [Collider::cuboid(-h, h)].into();
            let left = body(2 * i, origin - 0.25 * DVec3::X, 60., shapes.clone());
            let mut right = body(2 * i + 1, origin - 0.75 * DVec3::Y, 0., shapes);
            right.linear = 60. * DVec3::Y;
            out.extend([left, right]);
        }
    }
    out
}

impl Scene {
    pub fn new(name: &str) -> Result<Self, String> {
        let name = NAMES
            .into_iter()
            .find(|&n| n == name)
            .ok_or_else(|| format!("未知负载 {name}，支持 {NAMES:?}"))?;
        let (bodies, expected) = match name {
            "ship" => (vec![body(0, DVec3::ZERO, 80., hull(100, 100))], 0),
            "fleet100" | "fleet300" => {
                let n = if name == "fleet100" { 100 } else { 300 };
                let fleet = (0..n)
                    .map(|i| {
                        body(
                            i,
                            grid(i, 10) * DVec3::new(20.5, 11.75, 0.),
                            80.,
                            hull(20, 10),
                        )
                    })
                    .collect();
                // BP2 的扫掠盒覆盖相邻船首尾各 10 对。
                (fleet, n / 10 * 9 * 10)
            }
            "packed" => (
                (0..10_000)
                    .map(|i| body(i, grid(i, 100) * 1.5, 80., hull(1, 1)))
                    .collect(),
                9900,
            ),
            "crossing" | "rotors" => (flybys(name == "rotors"), 1024),
            "interleaved" => {
                let leaves: Arc<[_]> = (0..1024)
                    .map(|i| {
                        let p = 3. * grid(i, 32);
                        Collider::cuboid(p - 0.375, p + 0.375)
                    })
                    .collect();
                (
                    vec![
                        body(0, DVec3::ZERO, 80., leaves.clone()),
                        body(1, 1.5 * DVec3::X, 80., leaves),
                    ],
                    32 * 63,
                )
            }
            "islands" => (decks(), 20),
            "sparse" | "convoy" | "burst" => {
                let n = if name == "burst" { 1024 } else { 10_000 };
                let speed = if name == "convoy" { 80. } else { 0. };
                (
                    (0..n)
                        .map(|i| body(i, grid(i, 100) * 4., speed, hull(1, 1)))
                        .collect(),
                    0,
                )
            }
            "dense" => (
                (0..256)
                    .map(|i| body(i, DVec3::ZERO, 0., hull(1, 1)))
                    .collect(),
                256 * 255 / 2,
            ),
            "wake" | "chain" | "remote" => (strike(name), 1),
            _ => unreachable!(),
        };
        let origins = bodies.iter().map(|b| b.pose.translation).collect();
        Ok(Self {
            bodies,
            origins,
            expected,
            name,
        })
    }

    pub fn set_tick(&mut self, tick: usize) {
        if matches!(
            self.name,
            "chain" | "remote" | "wake" | "crossing" | "rotors"
        ) {
            return;
        }
        if self.name == "burst" {
            match tick % 4 {
                1 => self.bodies.extend((0..4096).map(|i| {
                    body(
                        tick * 4096 + i,
                        grid(i, 64) * 2. + DVec3::Z * 16.,
                        0.,
                        hull(1, 1),
                    )
                })),
                3 => self.bodies.truncate(1024),
                _ => {}
            }
        }
        for (body, origin) in self.bodies.iter_mut().zip(&self.origins) {
            body.pose.translation = origin + body.linear * (DT * tick as f64);
        }
    }

    pub fn timed_candidates(&self) -> usize {
        match self.name {
            "fleet100" | "fleet300" | "packed" | "crossing" | "rotors" | "interleaved" => 0,
            _ => self.expected,
        }
    }

    pub fn verify_step(&self, after: &[Body], hits: &[ContactDiagnostic]) {
        let check_hit = |id: u64, time: f64| {
            let found = hits
                .iter()
                .find(|c| c.first == id && c.second == id + 1)
                .unwrap();
            assert!((found.time - time).abs() < 1e-7);
        };
        match self.name {
            "islands" => assert!((0..20).all(|i| {
                hits.iter()
                    .any(|c| c.first == i * 2 + 1 && c.second == i * 2 + 2)
            })),
            "wake" => {
                check_hit(1, 0.35 / 80.);
                assert!(!after[1].sleeping && (after[1].linear.x - 40.).abs() < 1e-6);
            }
            "chain" | "remote" => {
                check_hit(1, 0.35 / 80.);
                check_hit(2, 0.35 / 80. + 0.35 / 40.);
                assert!(hits.iter().all(|c| c.second <= 3));
                for (before, after) in self.bodies.iter().zip(after).skip(3) {
                    assert_eq!(before.pose, after.pose);
                    assert_eq!(before.linear, after.linear);
                }
            }
            _ => assert!(hits.is_empty()),
        }
    }
}
