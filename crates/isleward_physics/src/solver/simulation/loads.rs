use super::*;
use crate::{
    Body,
    geometry::{boundary::Raw, contact::Exclusion},
    solver::kernel::pipeline::toi::{Clock, Phase, SolveSelection, SolvedPass},
};

const H: f64 = 1. / 240.;

struct Strip {
    parent: usize,
    mask: MountFilter,
}

impl r::PhysicsHooks for Strip {
    fn exclusion(&self, slots: [usize; 2]) -> Option<Exclusion> {
        Some(Exclusion {
            parent: usize::from(slots[0] != self.parent),
            housing: self.mask.housing,
            head_local: self.mask.head,
        })
    }
}

impl JointDriver for Strip {
    fn mount_filter(&self, slot: usize) -> Option<MountFilter> {
        (slot != self.parent).then_some(self.mask)
    }

    fn prepare(&mut self, _: &mut r::State, _: &[r::RigidBodyHandle]) -> Result<(), String> {
        Ok(())
    }

    fn before_step(&mut self, _: &mut r::State, _: f64) {}
    fn before_impact(&mut self, _: &r::State, _: f64) {}
    fn after_pass(&mut self, _: &r::State, _: &SolvedPass, _: &[ContactDiagnostic]) {}
}

#[test]
fn one_raw_pair_cannot_carry_a_final_load_through_an_excluded_strip() {
    let mut failures = Vec::new();
    for parent in 0..=1 {
        for blocked in [false, true] {
            let x = if blocked { 0.04 } else { 0.4 };
            let hooks = Strip {
                parent,
                mask: MountFilter {
                    parent: 1,
                    housing: Housing::Raw(Raw(0)),
                    head: Aabb {
                        min: DVec3::new(x - 0.005, -1., -1.),
                        max: DVec3::new(x + 0.005, 1., 0.),
                    },
                },
            };
            let bodies = [0, 1].map(|i| {
                let fixed = i == parent;
                let half = if fixed {
                    DVec3::new(0.02, 0.3, 0.5)
                } else {
                    DVec3::splat(0.5)
                };
                Body {
                    id: if fixed { 1 } else { 2 },
                    pose: Pose {
                        translation: if fixed { DVec3::ZERO } else { DVec3::Z },
                        ..Pose::IDENTITY
                    },
                    linear: DVec3::ZERO,
                    angular: DVec3::ZERO,
                    mass: Mass::cuboid(-half, half, 1.),
                    colliders: [Collider::cuboid(-half, half)].into(),
                    prescribed: fixed,
                    sleeping: false,
                    gravity: -9.81 * DVec3::Z,
                }
            });
            let mut s = Simulation::new(SmallStepConfig::default());
            s.bind(&bodies, &hooks).unwrap();
            s.world.integration_parameters.dt = H;
            let mut clock = Clock::default();
            let mut load = [0.; 2];
            for (i, j) in load.iter_mut().enumerate() {
                let time = i as f64 * H;
                // 固定采样两个交片，隔离扫掠何时抵达裁口与采集如何归属载荷。
                let offset = 0.08 * i as f64;
                s.world.bodies[s.order[parent]]
                    .set_position(r::Pose::from_translation(r::Vector::X * offset), true);
                clock.begin(&s.world, &s.order, time, time);
                s.contacts.begin(&s.world);
                let mut pass = SolvedPass::new(Phase::Kick, clock.window(H));
                s.pipeline
                    .step_pass(
                        &mut s.world,
                        &hooks,
                        &mut clock,
                        &SolveSelection::kick(),
                        &mut pass,
                    )
                    .unwrap();
                assert_eq!(pass.rows.len(), 4);
                let start = s.impulses().len();
                s.contacts
                    .collect_pass(&s.world, &s.pipeline, &pass, &mut s.stats, &mut Report::Off)
                    .unwrap();
                for c in &s.impulses()[start..] {
                    assert!(c.time == time && (c.point.x - offset).abs() <= 0.020000000001);
                    *j += c.normal_impulse;
                }
                assert!(*j > 0.);
            }
            let frame = s.frame(2. * H);
            assert!(!frame.truncated);
            assert_eq!(frame.final_contacts.len(), 4);
            let support: f64 = frame.final_contacts.iter().map(|c| c.normal_impulse).sum();
            let events: f64 = frame.events.iter().map(|c| c.normal_impulse).sum();
            let total = load[0] + load[1];
            eprintln!(
                "strip parent={parent} blocked={blocked} J={load:?} support={support:e} events={events:e}"
            );
            assert!((support + events - total).abs() < 1e-12);
            let retired = if blocked { load[0] } else { 0. };
            if (events - retired).abs() > 1e-12
                || frame
                    .events
                    .iter()
                    .any(|c| c.time != 0. || c.point.x >= 0.035)
            {
                failures.push((parent, blocked, events, retired));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
