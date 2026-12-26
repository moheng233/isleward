use glam::{DMat3, DQuat, DVec3};
use isleward_physics::{
    Body, Collider, DT, Mass, Pose,
    broad_phase::{BroadPhase, Pair},
};
use std::sync::Arc;

#[path = "broad_phase/windows.rs"]
mod windows;

fn body(id: u64, translation: DVec3, colliders: Arc<[Collider]>) -> Body {
    Body {
        id,
        pose: Pose {
            translation,
            ..Pose::IDENTITY
        },
        linear: DVec3::ZERO,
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

fn cube(center: DVec3) -> Collider {
    Collider::cuboid(center - 0.5, center + 0.5)
}

// 冻结 5c457cc 的叶界；不能用待测索引计算参考答案。
fn swept(b: &Body, c: &Collider, dt: f64) -> (DVec3, DVec3) {
    let center = b.pose.point((c.min + c.max) * 0.5);
    let r = (c.min - b.mass.center)
        .abs()
        .max((c.max - b.mass.center).abs())
        .length();
    let spin = if b.prescribed {
        0.
    } else {
        b.angular.length() * r
    };
    let extent = DMat3::from_quat(b.pose.rotation).abs() * ((c.max - c.min) * 0.5)
        + DVec3::splat(1e-8 + spin * dt);
    let end = center + b.linear * dt;
    (center.min(end) - extent, center.max(end) + extent)
}

fn exhaustive(bodies: &[Body], dt: f64) -> Vec<Pair> {
    let leaves: Vec<Vec<_>> = bodies
        .iter()
        .map(|b| b.colliders.iter().map(|c| swept(b, c, dt)).collect())
        .collect();
    let mut pairs = Vec::new();
    for (a, left) in leaves.iter().enumerate() {
        for (b, right) in leaves.iter().enumerate().skip(a + 1) {
            if bodies[a].prescribed && bodies[b].prescribed {
                continue;
            }
            for (ca, &(lo, hi)) in left.iter().enumerate() {
                for (cb, &(min, max)) in right.iter().enumerate() {
                    if lo.cmple(max).all() && hi.cmpge(min).all() {
                        pairs.push(Pair { a, b, ca, cb });
                    }
                }
            }
        }
    }
    pairs
}

struct Check {
    linear: BroadPhase,
    tree: BroadPhase,
    timed: BroadPhase,
}

impl Default for Check {
    fn default() -> Self {
        Self {
            linear: BroadPhase::default(),
            tree: BroadPhase::bp2(),
            timed: BroadPhase::default(),
        }
    }
}

impl Check {
    fn verify(&mut self, bodies: &[Body], dt: f64) -> usize {
        let expected = exhaustive(bodies, dt);
        assert_eq!(
            self.linear.pairs_linear(bodies, dt),
            expected,
            "BP1 dt={dt}"
        );
        assert_eq!(self.tree.pairs(bodies, dt), expected, "BP2 dt={dt}");
        assert_eq!(
            self.linear.root_pairs(),
            self.tree.root_pairs(),
            "roots dt={dt}"
        );
        assert!(self.tree.root_pairs().windows(2).all(|p| p[0] < p[1]));
        assert_eq!(self.tree.stats().candidates, expected.len());
        let timed = self.timed.pairs(bodies, dt);
        assert!(timed.windows(2).all(|p| p[0] < p[1]));
        assert!(timed.iter().all(|p| expected.binary_search(p).is_ok()));
        if dt == 0. {
            assert_eq!(timed, expected);
        }
        expected.len()
    }
}

struct Random(u64);

impl Random {
    fn scalar(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 * (1. / (1_u64 << 52) as f64) - 1.
    }

    fn vector(&mut self) -> DVec3 {
        DVec3::new(self.scalar(), self.scalar(), self.scalar())
    }

    fn compound(&mut self, len: usize) -> Arc<[Collider]> {
        (0..len)
            .map(|_| {
                let center = self.vector() * 6.;
                let radius = 0.01 + self.vector().abs() * 0.7;
                Collider::cuboid(center - radius, center + radius)
            })
            .collect()
    }
}

#[test]
fn reorders_recuts_and_motion_changes_match_the_frozen_leaf_formula() {
    let mut check = Check::default();
    let mut rng = Random(916);
    let mut bodies: Vec<_> = (0..28)
        .map(|i| {
            body(
                i + 1,
                rng.vector() * 10.,
                rng.compound((i * 17 % 23) as usize),
            )
        })
        .collect();
    let mut old = bodies.clone();
    let mut total = 0;
    for frame in 0..100 {
        bodies.rotate_left(3);
        let fresh = body(1000 + frame, rng.vector() * 9., rng.compound(4));
        bodies[0] = fresh;
        bodies[1].colliders = rng.compound((frame % 19) as usize);
        bodies[2].colliders = bodies[3].colliders.clone();
        for (i, b) in bodies.iter_mut().enumerate() {
            b.prescribed = i % 5 == 0;
            b.sleeping = !b.prescribed && i % 3 == 0;
            b.mass.center = rng.vector() * 5.;
            b.pose.translation += rng.vector() * 0.5;
            b.pose.rotation = DQuat::from_scaled_axis(rng.vector() * 2.);
            b.linear = rng.vector() * 80.;
            b.angular = if b.prescribed {
                DVec3::ZERO
            } else {
                rng.vector() * 12.
            };
        }
        for dt in [0., DT, DT * rng.scalar().abs(), 0.] {
            total += check.verify(&bodies, dt);
        }
        if frame % 9 == 0 {
            old.reverse();
            check.verify(&old, DT);
            check.verify(&[], 0.);
            old.clone_from(&bodies);
        }
    }
    assert!(total > 10_000);
}

#[test]
fn closed_contact_and_off_center_sweeps_keep_the_prescribed_leaf_index() {
    let mut check = Check::default();
    let mut floor = body(
        7,
        DVec3::ZERO,
        Arc::from([cube(-20. * DVec3::Y), cube(DVec3::ZERO)]),
    );
    floor.prescribed = true;
    let mover = body(1, DVec3::X * (1. + 2e-8), Arc::from([cube(DVec3::ZERO)]));
    let mut bodies = [floor, mover];
    assert_eq!(check.verify(&bodies, 0.), 1);
    bodies[1].pose.translation.x += 1e-10;
    assert_eq!(check.verify(&bodies, 0.), 0);
    bodies[1].pose.translation.x = 3.;
    bodies[0].linear = DVec3::X * 80.;
    bodies[1].linear = -bodies[0].linear;
    assert_eq!(check.verify(&bodies, DT), 1);
    assert_eq!(check.verify(&bodies, DT / 2.), 0);
    bodies[1].linear = DVec3::ZERO;
    bodies[0].linear = DVec3::ZERO;
    bodies[1].angular = DVec3::Z * std::f64::consts::TAU * 5.;
    assert_eq!(check.verify(&bodies, DT), 0);
    bodies[1].mass.center = 4. * DVec3::X;
    assert_eq!(check.verify(&bodies, DT), 1);
    bodies.reverse();
    assert_eq!(check.verify(&bodies, DT), 1);
    bodies[0].colliders = Arc::from([]);
    assert_eq!(check.verify(&bodies, DT), 0);
    assert_eq!(check.tree.stats().proxies, 1);
}

#[test]
fn single_leaf_roots_reuse_only_exact_sweeps_and_restore_compound_order() {
    let mut check = Check::default();
    let shape: Arc<[Collider]> = Arc::from([cube(DVec3::ZERO)]);
    let mut bodies = [
        body(9, DVec3::ZERO, shape.clone()),
        body(1, DVec3::X * (1. + 2e-8), shape.clone()),
        body(8, DVec3::ZERO, shape.clone()),
    ];
    assert_eq!(check.verify(&bodies, DT), 3);
    assert_eq!(check.tree.stats().leaf_tests, 0);
    bodies[1].pose.translation.x = bodies[1].pose.translation.x.next_up();
    assert_eq!(check.verify(&bodies, DT), 1);
    bodies[1].colliders = (0..12)
        .rev()
        .map(|i| cube(-DVec3::X * (i as f64 / 8.)))
        .collect();
    assert_eq!(check.verify(&bodies, DT), 23);
    assert!(check.tree.stats().leaf_tests > 0);
    bodies[1].colliders = shape;
    assert_eq!(check.verify(&bodies, 0.), 1);
    assert_eq!(check.tree.stats().leaf_tests, 0);
}

#[test]
fn dense_output_is_complete_even_when_the_input_order_changes() {
    let mut check = Check::default();
    let shape: Arc<[Collider]> = Arc::from([cube(DVec3::ZERO)]);
    let mut bodies: Vec<_> = (1..=256)
        .map(|id| body(id, DVec3::ZERO, shape.clone()))
        .collect();
    assert_eq!(check.verify(&bodies, DT), 256 * 255 / 2);
    bodies.reverse();
    for b in &mut bodies {
        b.prescribed = b.id % 2 == 0;
    }
    assert_eq!(check.verify(&bodies, DT), 256 * 255 / 2 - 128 * 127 / 2);
    for b in &mut bodies {
        b.prescribed = true;
    }
    assert_eq!(check.verify(&bodies, DT), 0);
}

#[test]
fn sparse_ten_thousand_co_moving_boxes_prune_without_rebuilding() {
    let mut phase = BroadPhase::default();
    let shape: Arc<[Collider]> = Arc::from([cube(DVec3::ZERO)]);
    let mut bodies: Vec<_> = (0..10_000)
        .map(|i| {
            let center = DVec3::new((i % 100) as f64, (i / 100) as f64, 0.) * 4.;
            let mut b = body(i + 1, center, shape.clone());
            b.linear = DVec3::X * 80.;
            b
        })
        .collect();
    for tick in 0..4 {
        assert!(phase.pairs(&bodies, DT).is_empty());
        let stats = phase.stats();
        assert_eq!(stats.proxies, bodies.len());
        assert_eq!(stats.leaf_tests, 0);
        assert!(
            stats.world_node_tests > 0 && stats.world_node_tests + stats.root_tests < 5_000_000,
            "{stats:?}"
        );
        if tick > 0 {
            assert_eq!(
                (stats.local_builds, stats.inserts, stats.removals),
                (0, 0, 0)
            );
        }
        phase.sync(&bodies, DT);
        assert!(phase.query_pairs().is_empty());
        assert_eq!(phase.stats().reinserts, 0);
        for b in &mut bodies {
            b.pose.translation += b.linear * DT;
        }
    }
}

#[test]
fn cancelled_sweeps_do_not_permanently_destroy_sparse_pruning() {
    let shape: Arc<[Collider]> = Arc::from([cube(DVec3::ZERO)]);
    let mut bodies: Vec<_> = (0..1024)
        .map(|i| {
            let p = DVec3::new((i % 32) as f64 - 15.5, (i / 32) as f64 - 15.5, 0.) * 2.;
            let mut b = body(i + 1, p, shape.clone());
            b.linear = -p / DT;
            b
        })
        .collect();
    let mut phase = BroadPhase::default();
    phase.sync(&bodies, DT);
    for b in &mut bodies {
        b.linear = DVec3::ZERO;
    }
    for _ in 0..64 {
        assert!(phase.pairs(&bodies, DT).is_empty());
        assert_eq!(phase.stats().local_builds, 0);
    }
    let stats = phase.stats();
    assert!(
        stats.world_node_tests + stats.root_tests < bodies.len() * 32,
        "{stats:?}"
    );
    bodies[0].linear = (bodies[1].pose.translation - bodies[0].pose.translation) / DT;
    assert_eq!(
        phase.pairs(&bodies, DT),
        [Pair {
            a: 0,
            b: 1,
            ca: 0,
            cb: 0
        }]
    );
}

#[test]
fn instant_and_swept_queries_do_not_oscillate_between_two_proxy_sizes() {
    let shape: Arc<[Collider]> = Arc::from([cube(DVec3::ZERO)]);
    let mut moving = body(1, DVec3::ZERO, shape.clone());
    moving.linear = 20. * DVec3::Y / DT;
    let bodies = [moving, body(2, 15. * DVec3::Y, shape)];
    let mut phase = BroadPhase::default();
    assert_eq!(phase.pairs(&bodies, DT).len(), 1);
    let mut reinserts = 0;
    for _ in 0..32 {
        for dt in [0., DT, 0., DT / 4.] {
            assert_eq!(phase.pairs(&bodies, dt).len(), usize::from(dt == DT));
            reinserts += phase.stats().reinserts;
        }
    }
    assert_eq!(reinserts, 0);
}
