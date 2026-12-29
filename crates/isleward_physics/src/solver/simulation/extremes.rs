use super::*;
use crate::{Body, solver::audit::StepAudit};

const H: f64 = 1. / 240.;
const YAW: f64 = 0.37;

#[derive(Clone, Copy, Debug)]
enum Domain {
    Whole,
    Halves,
    Distant,
}

fn bodies(domain: Domain, offset: DVec3) -> [Body; 2] {
    let half = DVec3::splat(0.5);
    let floor = Collider::cuboid(-half, half);
    let shapes = match domain {
        Domain::Whole => vec![floor],
        Domain::Halves => vec![
            Collider::cuboid(-half, half.with_x(0.)),
            Collider::cuboid((-half).with_x(0.), half),
        ],
        Domain::Distant => vec![
            floor,
            Collider::cuboid(10. * DVec3::X - half, 10. * DVec3::X + half),
        ],
    };
    let base = Body {
        id: 1,
        pose: Pose::IDENTITY,
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: Mass::cuboid(-half, half, 10.),
        colliders: shapes.into(),
        prescribed: true,
        sleeping: false,
        gravity: DVec3::ZERO,
    };
    let rotation = DQuat::from_rotation_z(YAW);
    let ballast = rotation.inverse() * offset;
    let cargo = Body {
        id: 2,
        pose: Pose {
            translation: DVec3::Z,
            rotation,
        },
        mass: Mass::cuboid(ballast - half * 0.5, ballast + half * 0.5, 10.),
        colliders: [Collider::cuboid(-half, half)].into(),
        prescribed: false,
        gravity: -9.81 * DVec3::Z,
        ..base.clone()
    };
    [base, cargo]
}

fn footprint() -> [DVec3; 8] {
    let (s, c) = YAW.sin_cos();
    std::array::from_fn(|i| {
        let y = if i % 2 == 0 {
            (1. - c) / s
        } else {
            (s - 1.) / c
        };
        DQuat::from_rotation_z((i / 2) as f64 * std::f64::consts::FRAC_PI_2)
            * DVec3::new(0.5, y * 0.5, 0.5)
    })
}

#[test]
fn edge_contact_uses_the_same_motion_cone_after_a_cached_face() {
    let mut failures = Vec::new();
    let at = DVec3::new(1., 1., 0.25);
    let dt = 1e-6;
    for reverse in [false, true] {
        for domain in [Domain::Whole, Domain::Distant] {
            for warm in [0., 1e-12, -1e-12] {
                for velocity in [
                    DVec3::new(-1., 2., 0.),
                    DVec3::new(-2., 1., 0.),
                    DVec3::new(-2., -1., 0.),
                ] {
                    let mut scene = bodies(domain, DVec3::ZERO);
                    scene[1].pose = Pose {
                        translation: at,
                        ..Pose::IDENTITY
                    };
                    scene[1].gravity = DVec3::ZERO;
                    if reverse {
                        scene.reverse();
                    }
                    let index = usize::from(!reverse);
                    let mut sim = Simulation::new(SmallStepConfig {
                        substeps: 1,
                        ..Default::default()
                    });
                    if warm != 0. {
                        scene[index].pose.translation.x += warm;
                        sim.advance(&mut scene, dt, &mut (), &mut Report::Off)
                            .unwrap();
                        scene[index].pose = Pose {
                            translation: at,
                            ..Pose::IDENTITY
                        };
                        scene[index].angular = DVec3::ZERO;
                    }
                    scene[index].linear = velocity;
                    let mut audit = StepAudit::default();
                    sim.advance(&mut scene, dt, &mut (), &mut Report::Audit(&mut audit))
                        .unwrap();
                    let rows = &audit.substeps[0].rows;
                    let impulse: f64 = rows.iter().map(|r| r.net.normal_impulse).sum();
                    let raw = sim
                        .world
                        .narrow_phase
                        .contact_pairs()
                        .next()
                        .and_then(|p| p.candidates().first())
                        .map(|m| m.local_n1);
                    let derivative = velocity.x.max(velocity.y);
                    let normal_speed = rows
                        .iter()
                        .map(|r| {
                            r.net.normal.dot(velocity) * if r.net.second == 2 { 1. } else { -1. }
                        })
                        .collect::<Vec<_>>();
                    eprintln!(
                        "edge reverse={reverse} {domain:?} warm={warm:e} v={velocity:?} raw={raw:?} vn={normal_speed:?} J={impulse:e}"
                    );
                    let changed =
                        scene[index].linear.distance(velocity) + scene[index].angular.length();
                    if normal_speed.iter().any(|v| (*v - derivative).abs() > 1e-10)
                        || if derivative > 0. {
                            impulse != 0. || changed > 1e-12
                        } else {
                            impulse <= 0.
                        }
                    {
                        failures.push((reverse, domain, warm, velocity, impulse));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn yawed_square_keeps_all_extremes_across_equivalent_representations() {
    let mut failures = Vec::new();
    for reverse in [false, true] {
        for offset in [
            DVec3::ZERO,
            DVec3::new(0.465, 0.072, 0.),
            DVec3::new(0.465, -0.3, 0.),
        ] {
            let mut reference: Option<[DVec3; 4]> = None;
            for domain in [Domain::Whole, Domain::Halves, Domain::Distant] {
                let mut scene = bodies(domain, offset);
                let merged = BoundGeometry::new(&scene[0].colliders).surface_len();
                assert_eq!(
                    merged,
                    if matches!(domain, Domain::Distant) {
                        2
                    } else {
                        1
                    }
                );
                let center = scene[1].center();
                if reverse {
                    scene.reverse();
                }
                let mut sim = Simulation::new(SmallStepConfig {
                    substeps: 1,
                    ..Default::default()
                });
                let mut audit = StepAudit::default();
                sim.advance(&mut scene, H, &mut (), &mut Report::Audit(&mut audit))
                    .unwrap();
                let pair = sim.world.narrow_phase.contact_pairs().next().unwrap();
                let raw = pair.candidates().iter().flat_map(|m| &m.points);
                let eligible = raw
                    .clone()
                    .filter(|p| p.dist.abs() <= crate::precision::RIGID_CONTACT_M)
                    .count();
                let raw = raw.count();
                let grouped: Vec<_> = pair
                    .solver_manifolds()
                    .iter()
                    .map(|m| m.data.solver_contacts.len())
                    .collect();
                let rows = &audit.substeps[0].rows;
                let (mut linear, mut angular) = (DVec3::ZERO, DVec3::ZERO);
                for row in rows {
                    let c = row.net;
                    let j = (c.normal * c.normal_impulse + c.friction_impulse)
                        * if c.second == 2 { 1. } else { -1. };
                    linear += j;
                    angular += (c.point - center).cross(j);
                }
                let b = &scene[usize::from(!reverse)];
                let result = [linear, angular, b.linear, b.angular];
                let expected = reference.get_or_insert(result);
                let delta = result
                    .iter()
                    .zip(expected)
                    .map(|(v, e)| v.distance(*e))
                    .fold(0., f64::max);
                let missing = footprint()
                    .into_iter()
                    .filter(|p| !rows.iter().any(|r| r.net.point.distance(*p) < 1e-12))
                    .count();
                eprintln!(
                    "{domain:?} reverse={reverse} com={offset:?} merged={merged} raw={raw} eligible={eligible} grouped={grouped:?} solved={} missing={missing} J={linear:?} L={angular:?} v={:?} w={:?} delta={delta:e}",
                    rows.len(),
                    b.linear,
                    b.angular
                );
                assert!((linear / b.mass.kg + b.gravity * H).distance(b.linear) < 1e-12);
                let q = audit.substeps[0].before[usize::from(!reverse)]
                    .pose
                    .rotation;
                assert!(angular.distance(q * (b.mass.inertia * (q.inverse() * b.angular))) < 1e-12);
                if missing != 0 || rows.len() != 8 || delta > 1e-12 {
                    failures.push((reverse, domain, offset, missing, delta));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
