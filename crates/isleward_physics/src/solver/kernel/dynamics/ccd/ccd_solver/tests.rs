use super::*;
use crate::{
    Collider as Leaf,
    geometry::{
        boundary::Raw,
        contact::{BoundGeometry, Exclusion, Housing},
    },
    solver::{
        kernel::{ColliderBuilder, RigidBodyBuilder, RigidBodyType, SharedShape, State},
        simulation::{leaf, vector},
    },
};
use std::{f64::consts::PI, sync::Arc};

const H: f64 = 1. / 240.;

fn block(min: [f64; 3], max: [f64; 3]) -> Leaf {
    Leaf::cuboid(min.into(), max.into())
}

fn centered(half: [f64; 3]) -> Leaf {
    Leaf::cuboid(-DVec3::from_array(half), half.into())
}

fn mover(position: Vector, speed: Vector) -> RigidBodyBuilder {
    let mut builder = RigidBodyBuilder::dynamic()
        .translation(position)
        .linvel(speed);
    builder.ccd_enabled = true;
    builder
}

#[derive(Default)]
struct Fixture {
    world: State,
    paths: Vec<Drift>,
    result: SweepBatch,
}

impl Fixture {
    fn solve_support(&mut self, gravity: f64) -> crate::solver::kernel::pipeline::toi::SolvedPass {
        use crate::solver::kernel::{
            PhysicsPipeline,
            pipeline::toi::{Phase, SolvedPass},
        };
        self.world.integration_parameters.dt = H;
        self.world.gravity = -gravity * Vector::Z;
        PhysicsPipeline::new().step(&mut self.world, &());
        let mut pass = SolvedPass::new(
            Phase::Kick,
            Window {
                time: 0.,
                external_dt: H,
                drift_dt: H,
            },
        );
        pass.contact_tolerance = 0.0005;
        let (graph, store, _) = self.world.narrow_phase.solver_data();
        pass.freeze(graph, &store, &[], &[]);
        pass
    }

    fn add(&mut self, builder: RigidBodyBuilder, raw: impl Into<Arc<[Leaf]>>) -> ColliderHandle {
        let slot = self.paths.len();
        let raw: Arc<[Leaf]> = raw.into();
        let geometry = BoundGeometry::new(&raw);
        let shapes: Vec<_> = raw.iter().map(|c| leaf(c).unwrap()).collect();
        let collider = if let [(pose, shape)] = shapes.as_slice() {
            ColliderBuilder::new(shape.clone()).position(*pose)
        } else {
            ColliderBuilder::new(SharedShape::compound(shapes))
        };
        let (body, handle) = self
            .world
            .insert(builder.binding(1 + slot as u64, slot), collider.density(1.));
        self.world.colliders.index_mut_internal(handle).geometry = Some(geometry);
        let rb = &self.world.bodies[body];
        self.paths.push(Drift {
            body,
            time: 0.,
            pose: *rb.position(),
            local_com: rb.local_center_of_mass(),
            linear: rb.linvel(),
            angular: rb.angvel(),
        });
        handle
    }

    fn query(&mut self, time: f64, end: f64, hooks: &dyn PhysicsHooks) -> Frontier {
        self.query_after(time, end, hooks, None)
    }

    fn query_after(
        &mut self,
        time: f64,
        end: f64,
        hooks: &dyn PhysicsHooks,
        solved: Option<&crate::solver::kernel::pipeline::toi::SolvedPass>,
    ) -> Frontier {
        let scene = SweepScene {
            bodies: &self.world.bodies,
            colliders: &self.world.colliders,
            joints: &self.world.impulse_joints,
            narrow_phase: &self.world.narrow_phase,
            solved,
            hooks,
        };
        let window = Window {
            time,
            external_dt: 0.,
            drift_dt: end - time,
        };
        self.world
            .ccd_solver
            .query_continuous(scene, window, &self.paths, &mut self.result)
    }

    fn hit(&mut self, start: f64, end: f64, hooks: &dyn PhysicsHooks, expected: f64) {
        let state = self.query(start, end, hooks);
        let Frontier::Hit { at } = state else {
            panic!("expected {expected}, found {state:?}");
        };
        assert!(
            (at - expected).abs() < 1e-12,
            "expected {expected}, result {:?}",
            self.result
        );
        assert!(!self.result.hits.is_empty());
        for h in &self.result.hits {
            assert_eq!(h.at, at);
            let w = h.site.point;
            assert!(w.n_a.is_normalized() && w.gap.abs() < 1e-10, "{h:?}");
            let paths = h
                .bodies
                .map(|body| self.paths.iter().find(|p| p.body == body).unwrap());
            let [a, b] = std::array::from_fn(|i| paths[i].grid_at(at).point(w.local[i]));
            assert!(a.distance(b) < 1e-9, "{a:?}, {b:?}");
        }
    }
}

#[test]
fn bullets_and_prescribed_walls_share_absolute_time_and_leave_sleep_and_velocities_untouched() {
    for reverse in [false, true] {
        for kinematic in [false, true] {
            let mut f = Fixture::default();
            let (mut a, b, hx, expected) = if kinematic {
                (
                    mover(Vector::ZERO, Vector::ZERO),
                    RigidBodyBuilder::new(RigidBodyType::KinematicVelocityBased)
                        .translation(Vector::X)
                        .linvel(Vector::X * -80.),
                    0.0625,
                    0.0109375,
                )
            } else {
                (
                    mover(Vector::ZERO, Vector::X * 40.),
                    mover(Vector::X, Vector::X * -40.),
                    0.015625,
                    0.012109375,
                )
            };
            a.sleeping = kinematic;
            for builder in if reverse { [b, a] } else { [a, b] } {
                f.add(builder, [centered([hx, 0.5, 0.5])]);
            }
            assert_eq!(f.query(H, 2. * H, &()), Frontier::Clear);
            f.hit(2. * H, 3. * H, &(), expected);
            for (i, p) in f.paths.iter().enumerate() {
                let rb = &f.world.bodies[p.body];
                assert_eq!(rb.is_sleeping(), kinematic && i == usize::from(reverse));
                assert_eq!(rb.linvel(), p.linear);
                assert_eq!(*rb.position(), p.pose);
            }
        }
    }
}

fn rod(angle: f64, speed: f64, x: f64) -> RigidBodyBuilder {
    let mut builder = mover(Vector::X * x, Vector::ZERO).rotation(Vector::Z * angle);
    builder.angvel = Vector::Z * speed;
    builder
}

#[test]
fn a_corner_blocks_only_when_all_active_axes_are_entering() {
    let at = 0.25;
    for reverse in [false, true] {
        for (offset, velocity, slope) in [
            ([1., 1., 0.25], [-2., -1., 0.], -1.),
            ([1., 1., 0.25], [-2., 1., 0.], 1.),
            ([1., 1., 0.25], [-2., 0., 0.], 0.),
            ([1., 1., 1.], [-1., -3., -2.], -1.),
            ([1., 1., 1.], [-2., -2., 1.], 1.),
        ] {
            let v = Vector::from_array(velocity);
            let b = mover(Vector::from_array(offset) - v * at, v);
            let a = RigidBodyBuilder::fixed();
            let mut f = Fixture::default();
            for builder in if reverse { [b, a] } else { [a, b] } {
                f.add(builder, [centered([0.5; 3])]);
            }
            if slope >= 0. {
                assert_eq!(f.query(0., 0.5, &()), Frontier::Clear);
                continue;
            }
            f.hit(0., 0.5, &(), at);
            for hit in &f.result.hits {
                let speed = if reverse { -v } else { v };
                assert_eq!(vec3(speed).dot(hit.site.point.n_a), slope);
            }
        }
    }
}

#[test]
fn spinning_blades_enter_between_clear_endpoints_but_miss_by_a_tenth_millimeter() {
    let speed = 10. * PI;
    let radius = 4_f64.hypot(0.01);
    let half_angle = PI / 12.;
    for double in [false, true] {
        for d in [3.96, radius - 0.0000001, radius, radius + 0.0001] {
            let mut f = Fixture::default();
            let blade = || [centered([4., 0.01, 0.01])];
            f.add(rod(-half_angle, speed, 0.), blade());
            if double {
                f.add(rod(half_angle, -speed, d * 2.), blade());
            } else {
                f.add(
                    RigidBodyBuilder::fixed(),
                    [block([d, -2., -1.], [d + 0.125, 2., 1.])],
                );
            }
            if d < radius {
                let touch_angle = 0.01_f64.atan2(4.) + (d / radius).acos();
                f.hit(0., 4. * H, &(), (half_angle - touch_angle) / speed);
            } else {
                assert_eq!(f.query(0., 4. * H, &()), Frontier::Clear);
                assert!(f.result.hits.is_empty());
            }
            let full = f.paths[0].at(4. * H);
            assert!((full.rotation.to_scaled_axis().z - half_angle).abs() < 1e-13);
        }
    }
}

#[test]
fn a_persisting_pivot_does_not_hide_the_first_impact_at_the_other_end() {
    let mut failures = Vec::new();
    let arrival = 0.0625;
    for parent in [0, 1] {
        let child = 1 - parent;
        for split in [false, true] {
            let mut f = Fixture::default();
            let housing = vec![block([-2., -2., -0.5], [2., 2., 0.])];
            let panel = if split {
                vec![
                    block([-1., -0.25, 0.], [-0.5, 0.25, 0.25]),
                    block([-0.5, -0.25, 0.], [0., 0.25, 0.25]),
                ]
            } else {
                vec![block([-1., -0.25, 0.], [0., 0.25, 0.25])]
            };
            let mut parts = [
                (RigidBodyBuilder::fixed(), housing),
                (
                    mover(Vector::ZERO, Vector::ZERO).rotation(0.125 * Vector::Y),
                    panel,
                ),
            ];
            parts.swap(0, parent);
            for (i, (builder, shapes)) in parts.into_iter().enumerate() {
                let h = f.add(builder, shapes);
                f.world
                    .colliders
                    .index_mut_internal(h)
                    .flags
                    .filter_contacts = i == parent;
            }
            let middle = Mount {
                parent,
                head: Bounds {
                    min: DVec3::new(-0.8, -1., -1.),
                    max: DVec3::new(-0.2, 1., 1.),
                },
            };
            let cases: [(&dyn PhysicsHooks, &str); 2] = [(&(), "whole"), (&middle, "strip")];
            for (mask, label) in cases {
                for rate in [0., 2., -2.] {
                    f.paths[child].local_com = Vector::ZERO;
                    f.paths[child].angular.y = rate;
                    for time in [0., 0.03125, arrival, 0.08] {
                        let pose = f.paths[child].grid_at(time);
                        assert_eq!(pose.point(0.25 * DVec3::Y).z, 0.);
                        let tip_z = pose.point(-DVec3::X).z;
                        assert!((tip_z - (0.125 + rate * time).sin()).abs() < 1e-14);
                    }
                    let frontier = f.query(0., 0.08, mask);
                    let sites: Vec<_> = f
                        .result
                        .hits
                        .iter()
                        .map(|h| (h.site.raw[child], h.site.point.local[child]))
                        .collect();
                    eprintln!(
                        "pivot parent={parent} split={split} {label} rate={rate} expected={} first={frontier:?} child={sites:?}",
                        if rate < 0. { arrival } else { f64::INFINITY }
                    );
                    if rate >= 0. {
                        assert_eq!(frontier, Frontier::Clear);
                        continue;
                    }
                    if !matches!(frontier, Frontier::Hit { at } if (at - arrival).abs() < 1e-12)
                        || ![-0.25, 0.25].iter().all(|&y| {
                            sites.iter().any(|(raw, p)| {
                                *raw == Raw(0) && p.abs_diff_eq(DVec3::new(-1., y, 0.), 1e-12)
                            })
                        })
                    {
                        failures.push((parent, split, label, frontier));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn the_exponential_arc_enters_on_a_distant_feature_while_the_near_edge_stays_loaded() {
    let mut failures = Vec::new();
    for parent in [0, 1] {
        let child = 1 - parent;
        for split in [false, true] {
            let mut f = Fixture::default();
            let plate = |x, y| block([x, -0.125, 0.], [y, 0.125, 0.125]);
            let board = if split {
                vec![plate(0., 0.5), plate(0.5, 1.)]
            } else {
                vec![plate(0., 1.)]
            };
            let mut parts = [
                (
                    RigidBodyBuilder::fixed(),
                    vec![block([-2., -2., -1.], [2., 2., 0.])],
                ),
                (
                    mover(Vector::ZERO, Vector::ZERO).rotation(-0.04 * Vector::Y),
                    board,
                ),
            ];
            parts.swap(0, parent);
            for (i, (builder, shapes)) in parts.into_iter().enumerate() {
                let co = f.add(builder, shapes);
                let collider = f.world.colliders.index_mut_internal(co);
                collider.flags.filter_contacts = i == parent;
                assert_eq!(collider.geometry.as_ref().unwrap().surface_len(), 1);
            }
            let half = Mount {
                parent,
                head: Bounds {
                    min: -DVec3::ONE,
                    max: DVec3::ONE.with_y(0.),
                },
            };
            let strip = Mount {
                parent,
                head: Bounds {
                    min: DVec3::new(0.2, -1., -1.),
                    max: DVec3::new(0.8, 1., 1.),
                },
            };
            let cases: [(&dyn PhysicsHooks, &str); 3] =
                [(&(), "whole"), (&half, "half"), (&strip, "strip")];
            for (hooks, name) in cases {
                for spin in [0., -20., 20.] {
                    f.paths[child].local_com = Vector::ZERO;
                    f.paths[child].angular = Vector::Y * spin;
                    let path = f.paths[child];
                    for at in [0., 0.001, 0.002, H] {
                        let at_t = path.grid_at(at);
                        let arm = at_t.point(DVec3::X);
                        assert_eq!(at_t.point(DVec3::Y * 0.125).z, 0.);
                        assert!((arm.z - (0.04 - spin * at).sin()).abs() < 1e-14);
                        if spin == 20. && at == 0.002 {
                            assert_eq!(path.velocity_at(at, Vector::X).z, -20.);
                        }
                    }
                    let result = f.query(0., H, hooks);
                    let sites: Vec<_> = f
                        .result
                        .hits
                        .iter()
                        .map(|h| (h.site.raw[child], h.site.point.local[child]))
                        .collect();
                    let low = if name == "half" { 0. } else { -0.125 };
                    let valid = if spin == 20. {
                        // 禁带把下表面分成两段。三条同时进入的边各有两个端点，x=0 仍是旧支点。
                        let xs: &[f64] = if name == "strip" {
                            &[0.2, 0.8, 1.]
                        } else {
                            &[1.]
                        };
                        matches!(result, Frontier::Hit { at } if (at - 0.002).abs() < 1e-13)
                            && sites.len() == 2 * xs.len()
                            && xs.iter().all(|&x| {
                                [low, 0.125].iter().all(|&y| {
                                    let target = DVec3::new(x, y, 0.);
                                    f.result.hits.iter().any(|h| {
                                        let w = h.site.point;
                                        let n = f.paths[0].grid_at(h.at).rotation * w.n_a;
                                        let up = if parent == 0 { n } else { -n };
                                        let velocity =
                                            vec3(path.velocity_at(h.at, Vector::new(x, y, 0.)));
                                        result == Frontier::Hit { at: h.at }
                                            && h.site.raw[child]
                                                == Raw(usize::from(split && x > 0.5))
                                            && h.site.raw[parent] == Raw(0)
                                            && w.local.iter().all(|&p| p.abs_diff_eq(target, 1e-12))
                                            && w.gap.abs() < 1e-12
                                            && up.abs_diff_eq(DVec3::Z, 1e-12)
                                            && (velocity.dot(up) + 20. * x).abs() < 1e-12
                                    })
                                })
                            })
                    } else {
                        result == Frontier::Clear && sites.is_empty()
                    };
                    eprintln!(
                        "arc {parent} split={split} {name} ω={spin} tip_z={} {result:?} sites={sites:?}",
                        path.grid_at(H).point(DVec3::X).z
                    );
                    if !valid {
                        failures.push((parent, split, name, spin, result));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn a_submerged_pivot_does_not_hide_an_independently_entering_rim() {
    let mut failures = Vec::new();
    for parent in [0, 1] {
        let child = 1 - parent;
        let mount = |lo, hi, y| Mount {
            parent,
            head: Bounds {
                min: DVec3::new(lo, -1., -1.),
                max: DVec3::new(hi, y, 1.),
            },
        };
        let cases: [(&dyn PhysicsHooks, &str, f64, f64); 5] = [
            (&(), "whole", 1., -0.125),
            (&mount(-1., 1., 0.), "half", 1., 0.),
            (&mount(-1., 1., 1.), "none", 0., 0.),
            (&mount(-1., 0.8, 1.), "right", 0.8, -0.125),
            (&mount(0.2, 0.8, 1.), "strip", 0.2, -0.125),
        ];
        for split in [false, true] {
            let mut f = Fixture::default();
            let plate = |x, y| block([x, -0.125, 0.], [y, 0.125, 0.125]);
            let board = if split {
                vec![plate(0., 0.5), plate(0.5, 1.)]
            } else {
                vec![plate(0., 1.)]
            };
            let mut parts = [
                (
                    RigidBodyBuilder::fixed(),
                    vec![block([-2., -2., -1.], [2., 2., 0.])],
                ),
                (
                    mover(Vector::ZERO, Vector::ZERO).rotation(-0.04 * Vector::Y),
                    board,
                ),
            ];
            parts.swap(0, parent);
            for (i, (builder, shapes)) in parts.into_iter().enumerate() {
                let co = f.add(builder, shapes);
                let collider = f.world.colliders.index_mut_internal(co);
                collider.flags.filter_contacts = i == parent;
                assert_eq!(collider.geometry.as_ref().unwrap().surface_len(), 1);
            }
            for depth in [1e-12_f64, 1e-6] {
                for spin in [0., -20., 20.] {
                    f.paths[child].pose.translation.z = -depth;
                    f.paths[child].local_com = Vector::ZERO;
                    f.paths[child].angular = Vector::Y * spin;
                    let path = f.paths[child];
                    assert_eq!(path.grid_at(H).point(DVec3::ZERO).z, -depth);
                    for (hooks, name, x, low) in cases {
                        let result = f.query(0., H, hooks);
                        let hits = &f.result.hits;
                        let valid = if spin <= 0. || x == 0. {
                            result == Frontier::Clear && hits.is_empty()
                        } else {
                            // z(x,t)=x sin(.04−20t)−δ。只查有正隙史的新极点，穿入中的旧棱不重复入射。
                            let at = (0.04 - (depth / x).asin()) / spin;
                            let world_x = (x * x - depth * depth).sqrt();
                            let before = at - depth / (2. * x * spin);
                            assert!(path.grid_at(before).point(DVec3::X * x).z > 0.);
                            assert!(path.grid_at(H).point(DVec3::X * x).z < 0.);
                            matches!(result, Frontier::Hit { at: t } if (t - at).abs() < 1e-15)
                                && hits.len() == 2
                                && [low, 0.125].into_iter().all(|y| {
                                    hits.iter().any(|h| {
                                        let w = h.site.point;
                                        let n = f.paths[0].grid_at(h.at).rotation * w.n_a;
                                        let up = if parent == 0 { n } else { -n };
                                        let p = DVec3::new(x, y, 0.);
                                        let q = DVec3::new(world_x, y, 0.);
                                        let speed = vec3(path.velocity_at(h.at, vector(q))).dot(up);
                                        result == Frontier::Hit { at: h.at }
                                            && h.site.raw[child]
                                                == Raw(usize::from(split && x > 0.5))
                                            && h.site.raw[parent] == Raw(0)
                                            && w.local[child].abs_diff_eq(p, 1e-12)
                                            && w.local[parent].abs_diff_eq(q, 1e-12)
                                            && w.gap.abs() < 1e-13
                                            && up.abs_diff_eq(DVec3::Z, 1e-12)
                                            && (speed + spin * world_x).abs() < 1e-12
                                    })
                                })
                                && {
                                    let expected = f.result.hits.clone();
                                    f.query(0., before, hooks) == Frontier::Clear
                                        && f.query(before, H, hooks) == result
                                        && f.result.hits == expected
                                }
                        };
                        if !valid {
                            let anchors: Vec<_> = f
                                .result
                                .hits
                                .iter()
                                .map(|h| h.site.point.local[child])
                                .collect();
                            failures.push((parent, split, depth, spin, name, result, anchors));
                        }
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} / 120: {failures:?}",
        failures.len()
    );
}

#[test]
fn pivot_entry_belongs_to_the_right_endpoint_even_after_an_adjacent_refinement() {
    let at = 0.002_f64;
    let before = at.next_down();
    let mut failures = Vec::new();
    for parent in [0, 1] {
        let child = 1 - parent;
        let mut f = Fixture::default();
        let mut parts = [
            (
                RigidBodyBuilder::fixed(),
                block([-2., -2., -1.], [2., 2., 0.]),
            ),
            (
                mover(Vector::ZERO, Vector::ZERO).rotation(-0.04 * Vector::Y),
                block([0., -0.125, 0.], [1., 0.125, 0.125]),
            ),
        ];
        parts.swap(0, parent);
        for (builder, shape) in parts {
            f.add(builder, [shape]);
        }
        f.paths[child].local_com = Vector::ZERO;
        f.paths[child].angular = Vector::Y * 20.;
        let paths = f.paths.clone();
        let height = |t| paths[child].grid_at(t).point(DVec3::X).z;
        assert!(height(before) > 0. && height(at) == 0. && height(at.next_up()) < 0.);
        let hit = Frontier::Hit { at };
        // 区间左端已处理，细化不重锚轨迹；同一次抵达只属于包含右端的片段。
        for (start, end, expected) in [
            (0., before, Frontier::Clear),
            (before, at, hit),
            (0., at, hit),
            (before, H, hit),
            (at, H, Frontier::Clear),
        ] {
            let result = f.query(start, end, &());
            let sites = &f.result.hits;
            let valid = if expected == hit {
                sites.len() == 2
                    && [-0.125, 0.125].iter().all(|&y| {
                        sites.iter().any(|h| {
                            h.at == at
                                && h.site.raw == [Raw(0); 2]
                                && h.site
                                    .point
                                    .local
                                    .iter()
                                    .all(|p| p.abs_diff_eq(DVec3::new(1., y, 0.), 1e-12))
                        })
                    })
            } else {
                sites.is_empty()
            };
            if result != expected || !valid {
                failures.push((parent, start, end, expected, result, sites.len()));
            }
            assert_eq!(f.paths, paths);
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn far_translation_preserves_simultaneous_cut_rims_and_distinct_nearby_entries() {
    let offset = Vector::new(1048576., -1048576., 16384.);
    for parent in [0, 1] {
        let child = 1 - parent;
        let mut together = Fixture::default();
        let mut parts = [
            (
                RigidBodyBuilder::fixed(),
                block([-2., -2., -1.], [2., 2., 0.]),
            ),
            (
                mover(Vector::ZERO, Vector::ZERO).rotation(-0.04 * Vector::Y),
                block([0., -0.125, 0.], [1., 0.125, 0.125]),
            ),
        ];
        parts.swap(0, parent);
        for (i, (body, geometry)) in parts.into_iter().enumerate() {
            let h = together.add(body, [geometry]);
            together
                .world
                .colliders
                .index_mut_internal(h)
                .flags
                .filter_contacts = i == parent;
        }
        together.paths[child].local_com = Vector::ZERO;
        together.paths[child].angular = 20. * Vector::Y;
        let strip = Mount {
            parent,
            head: Bounds {
                min: DVec3::new(0.2, -1., -1.),
                max: DVec3::new(0.8, 1., 1.),
            },
        };
        let at = 0.002_f64;
        assert_eq!(together.query(0., H, &strip), Frontier::Hit { at });
        let expected = together.result.hits.clone();
        assert_eq!(expected.len(), 6, "{expected:?}");
        for x in [0.2, 0.8, 1.] {
            for y in [-0.125, 0.125] {
                assert!(expected.iter().any(|h| {
                    h.at == at
                        && h.site.raw == [Raw(0); 2]
                        && h.site
                            .point
                            .local
                            .iter()
                            .all(|p| p.abs_diff_eq(DVec3::new(x, y, 0.), 1e-12))
                }));
            }
        }
        for path in &mut together.paths {
            path.pose.translation += offset;
        }
        for (start, end) in [(0., H), (at.next_down(), at)] {
            assert_eq!(together.query(start, end, &strip), Frontier::Hit { at });
            assert_eq!(together.result.hits, expected);
        }

        // 保留原微隙的切向平移，再用可精确平移的二进制高度覆盖法向平移。
        for (angle, shift) in [
            (0.002_f64 * 2.87293756863e-8, offset.with_z(0.)),
            (2_f64.powi(-34), offset),
        ] {
            let t0 = 0.003;
            let h = 0.125;
            let height = h * (angle.sin() + angle.cos());
            assert_eq!(shift.z + height - shift.z, height);
            let mut separate = Fixture::default();
            let mut parts = [
                (
                    RigidBodyBuilder::fixed(),
                    block([-1., -1., -1.], [1., 1., 0.]),
                ),
                (
                    mover(Vector::Z * height, -30. * Vector::Z).rotation(angle * Vector::Y),
                    centered([h; 3]),
                ),
            ];
            parts.swap(0, parent);
            for (builder, shape) in parts {
                separate.add(builder, [shape]);
            }
            separate.paths[child].time = t0;
            separate.paths[child].angular.y = -240.;
            let root = separate.query(t0, H, &());
            assert!(
                matches!(root, Frontier::Hit { at } if at > t0 && (at - t0 - angle / 240.).abs() < 1e-16),
                "{root:?}"
            );
            let hits = separate.result.hits.clone();
            assert_eq!(hits.len(), 2, "{hits:?}");
            for y in [-h, h] {
                assert!(
                    hits.iter().any(
                        |e| e.site.point.local[child].abs_diff_eq(DVec3::new(-h, y, -h), 1e-12)
                    )
                );
            }
            for path in &mut separate.paths {
                path.pose.translation += shift;
            }
            assert_eq!(separate.query(t0, H, &()), root);
            assert_eq!(separate.result.hits, hits);
        }
    }
}

#[test]
fn the_other_rim_can_enter_within_a_trillionth_of_a_second_of_the_first_one() {
    let angle = 0.002_f64 * 2.87293756863e-8;
    let t0 = 0.003;
    let h = 0.125;
    for parent in [0, 1] {
        let mut f = Fixture::default();
        let mut parts = [
            (
                RigidBodyBuilder::fixed(),
                block([-1., -1., -1.], [1., 1., 0.]),
            ),
            (
                mover(
                    Vector::Z * (h * (angle.sin() + angle.cos())),
                    -30. * Vector::Z,
                )
                .rotation(angle * Vector::Y),
                centered([h; 3]),
            ),
        ];
        parts.swap(0, parent);
        for (builder, shape) in parts {
            f.add(builder, [shape]);
        }
        let child = 1 - parent;
        f.paths[child].time = t0;
        f.paths[child].angular.y = -240.;
        let expected = t0 + angle / 240.;
        let result = f.query(t0, H, &());
        assert!(
            matches!(result, Frontier::Hit { at } if (at - expected).abs() < 1e-16),
            "{result:?}"
        );
        assert_eq!(f.result.hits.len(), 2, "{:?}", f.result.hits);
        for y in [-h, h] {
            assert!(f.result.hits.iter().any(|e| {
                e.site.point.local[child].abs_diff_eq(DVec3::new(-h, y, -h), 1e-12)
                    && e.site.point.gap.abs() < 1e-13
            }));
        }
    }
}

#[test]
fn a_rotating_pair_that_starts_inside_can_leave_and_reenter_the_same_leaf() {
    let mut f = Fixture::default();
    f.add(rod(0., PI, 0.), [centered([4., 0.01, 0.01])]);
    f.add(
        RigidBodyBuilder::fixed(),
        [block([3.96, -2., -1.], [4.2, 2., 1.])],
    );
    let angle = 0.01_f64.atan2(4.) + (3.96 / 4_f64.hypot(0.01)).acos();
    f.hit(0., 1., &(), 1. - angle / PI);
}

#[test]
fn parallel_touching_edges_separate_before_the_opposite_edges_arrive() {
    let angle = 0.6_f64.atan2(0.8);
    let turn = angle * 0.5;
    for reverse in [false, true] {
        for antiparallel in [false, true] {
            let mut f = Fixture::default();
            let a = rod(angle, -2., -1.4);
            let b = rod(-angle, 2., 1.4);
            for body in if reverse { [b, a] } else { [a, b] } {
                f.add(body, [centered([1., 1., 0.125])]);
            }
            if antiparallel {
                let right = &mut f.paths[usize::from(!reverse)];
                right.pose.rotation *= Rotation::from_xyzw(0., 1., 0., 0.);
            }
            assert_eq!(f.query(0., turn, &()), Frontier::Clear);
            assert_eq!(f.query(turn, 0.625, &()), Frontier::Clear);
            for start in [0., turn, 0.625] {
                f.hit(start, 0.75, &(), angle);
                let mut ends = [false; 2];
                for h in &f.result.hits {
                    let world = f.paths[0].grid_at(h.at).point(h.site.point.local[0]);
                    assert!(world.x.abs() < 1e-12 && (world.y - 0.2).abs() < 1e-12);
                    assert!((world.z.abs() - 0.125).abs() < 1e-12);
                    ends[usize::from(world.z > 0.)] = true;
                    let [a, b] = [false, true].map(|right| {
                        f.paths[usize::from(reverse != right)].velocity_at(h.at, vector(world))
                    });
                    assert!(((b - a).x + 0.8).abs() < 1e-12);
                }
                assert!(ends.into_iter().all(|seen| seen));
            }
        }
    }
}

#[test]
fn a_moving_eccentric_rod_and_wall_ignore_common_translation_and_query_partition() {
    let speed = 10. * PI;
    let start = PI / 12.;
    let radius = 4_f64.hypot(0.01);
    let at = (start - 0.01_f64.atan2(4.) - (3.96 / radius).acos()) / speed;
    let offset = Vector::new(1.5, -0.5, 0.25);
    for velocity in [Vector::ZERO, Vector::new(-80., 8., 0.)] {
        let mut f = Fixture::default();
        let initial = Rotation::from_scaled_axis(Vector::Z * -start);
        let body = rod(-start, speed, 0.)
            .translation(-(initial * offset))
            .linvel(velocity);
        f.add(body, [block([-2.5, -0.51, 0.24], [5.5, -0.49, 0.26])]);
        f.add(
            RigidBodyBuilder::new(RigidBodyType::KinematicVelocityBased).linvel(velocity),
            [block([3.96, -2., -1.], [4.2, 2., 1.])],
        );
        assert!((f.paths[0].local_com - offset).length() < 1e-12);
        f.hit(0., 4. * H, &(), at);
        let split = at * 0.75;
        assert_eq!(f.query(0., split, &()), Frontier::Clear);
        f.hit(split, 4. * H, &(), at);
    }
}

#[test]
fn crossing_step_edges_keep_their_negative_gap_after_the_second_impact() {
    let origin = Vector::new(
        0.9375121175863155,
        -0.18750167268872292,
        -3.088769397197044e-7,
    );
    let rotation = Rotation::from_xyzw(
        -1.338004495824511e-5,
        -4.036597224584148e-7,
        -2.1000401384632965e-10,
        0.9999999999104058,
    );
    let window = Window {
        time: 0.007825432205723128,
        external_dt: 0.,
        drift_dt: 1e-9,
    };
    for reverse in [false, true] {
        let step = (
            RigidBodyBuilder::fixed().translation(-origin),
            block([0., 0., -0.5], [4., 4., 0.125]),
        );
        let load = (
            mover(
                origin,
                Vector::new(-0.8306905319077525, 2.283413342900127, 5.043209831540289),
            ),
            block([-0.5, -0.375, 0.], [0.5, 0.375, 0.75]),
        );
        let mut f = Fixture::default();
        for (body, shape) in if reverse { [load, step] } else { [step, load] } {
            f.add(body, [shape]);
        }
        f.paths[usize::from(reverse)].time = H;
        let path = &mut f.paths[usize::from(!reverse)];
        path.pose.rotation = rotation;
        path.time = 0.007825418605235663;
        path.local_com = Vector::new(
            -5.551115123125783e-17,
            -0.004260224538893381,
            0.3758520449077787,
        );
        path.angular = Vector::new(
            -13.302360864469703,
            -0.0024907205224786195,
            -2.1070209779498135,
        );
        for t in [window.time, window.time + window.drift_dt] {
            let pose = path.at(t);
            let n = Vector::X.cross(pose.rotation * Vector::Z).normalize();
            let d = (pose.translation + origin)
                + (pose.rotation * Vector::new(-0.5, 0.375, 0.) - Vector::Z * 0.125);
            let gap = n.dot(d);
            assert!((-1e-13..-6.8e-14).contains(&gap), "gap={gap:e}");
        }
        let scene = SweepScene {
            bodies: &f.world.bodies,
            colliders: &f.world.colliders,
            joints: &f.world.impulse_joints,
            narrow_phase: &f.world.narrow_phase,
            solved: None,
            hooks: &(),
        };
        assert_eq!(
            f.world
                .ccd_solver
                .query_limited(scene, window, &f.paths, 1, &mut f.result),
            Frontier::Clear
        );
    }
}

#[test]
fn drifting_edge_contacts_resume_the_same_path_after_the_original_refinement() {
    use voxel::{MaterialId, StateId, Symbol};

    let pose = |p: [f64; 3], q: [f64; 4]| {
        Pose::from_parts(
            Vector::from_array(p),
            Rotation::from_xyzw(q[0], q[1], q[2], q[3]),
        )
    };
    let voxel = |id| {
        crate::geometry::cell_colliders(
            glam::IVec3::ZERO,
            Symbol::new(StateId::from_u8(id).unwrap(), MaterialId(1)),
        )
    };
    for ramp in [false, true] {
        let (time, end, cut, shapes, poses, linear, angular, edges) = if ramp {
            (
                0.008869040911336418,
                0.0125,
                [0.008869368417780396, 0.00886936841788607],
                [voxel(2), voxel(30)],
                [
                    pose(
                        [-0.020549873413169665, -0.0625, -0.12329924047901797],
                        [0., 0.08248053154489328, 0., 0.9965926760297167],
                    ),
                    pose(
                        [
                            0.04289075908965477,
                            -0.11554776817154347,
                            0.019837470408887017,
                        ],
                        [
                            -0.06465699305660014,
                            -0.09421314652569855,
                            0.1827689764600751,
                            0.9764931425843925,
                        ],
                    ),
                ],
                [
                    Vector::ZERO,
                    Vector::new(
                        0.008576553921396125,
                        -0.005742999713686308,
                        -0.07796129289428247,
                    ),
                ],
                [
                    Vector::ZERO,
                    Vector::new(
                        0.09677702544022887,
                        0.5093756823360756,
                        0.012772342826243314,
                    ),
                ],
                [
                    (Vector::Z * 0.125, Vector::Y),
                    (Vector::Y * 0.125, Vector::new(1., -1., 1.)),
                ],
            )
        } else {
            (
                0.004646809904317823,
                2. * H,
                [0.0046851803631989515, 0.004685180390665691],
                [vec![centered([0.5; 3])], vec![centered([0.5; 3])]],
                [
                    pose(
                        [
                            -8.417102315545703e-7,
                            -2.8806378148268336e-5,
                            9.00184012163501e-6,
                        ],
                        [
                            -1.2438833776633496e-6,
                            1.4193533964692792e-6,
                            -4.4082069517849055e-6,
                            0.9999999999885031,
                        ],
                    ),
                    pose(
                        [
                            1.00002149284898,
                            -0.0001299346310398992,
                            2.6912510275095157e-5,
                        ],
                        [
                            9.533424938535927e-5,
                            2.5874173399977357e-7,
                            1.676945450475976e-5,
                            0.9999999953150498,
                        ],
                    ),
                ],
                [
                    Vector::new(
                        0.000543518941853486,
                        0.0016234713887565953,
                        -0.0021322124233499377,
                    ),
                    Vector::new(
                        0.00041375823899593504,
                        0.00020689424370192374,
                        2.4549177637704835e-8,
                    ),
                ],
                [
                    Vector::new(
                        -0.0032469495087719727,
                        0.0005680878232842558,
                        7.680737577358111e-9,
                    ),
                    Vector::new(
                        1.818327628004592e-9,
                        9.456834181861352e-8,
                        -0.0008276466114559059,
                    ),
                ],
                [
                    (Vector::new(0.5, 0., 0.5), Vector::Y),
                    (Vector::new(-0.5, 0.5, 0.), Vector::Z),
                ],
            )
        };
        for reverse in [false, true] {
            let mut f = Fixture::default();
            for i in if reverse { [1, 0] } else { [0, 1] } {
                let fixed = ramp && i == 0;
                let builder = if fixed {
                    RigidBodyBuilder::fixed()
                } else {
                    mover(poses[i].translation, linear[i])
                };
                f.add(builder, shapes[i].clone());
                let path = f.paths.last_mut().unwrap();
                path.pose = poses[i];
                path.time = if fixed { 2. * H } else { time };
                path.angular = angular[i];
                path.local_com = if ramp && i == 1 {
                    Vector::new(0.046875, 0.07812500000000001, 0.09375)
                } else {
                    Vector::ZERO
                };
            }
            let signed = |at| {
                let [a, b] =
                    [usize::from(reverse), usize::from(!reverse)].map(|i| f.paths[i].at(at));
                let n = (a.rotation * edges[0].1)
                    .cross(b.rotation * edges[1].1)
                    .normalize();
                let n = if ramp { -n } else { n };
                let d = (b.translation - a.translation)
                    + (b.rotation * edges[1].0 - a.rotation * edges[0].0);
                n.dot(d)
            };
            let gaps = cut.map(signed);
            assert!(gaps.iter().all(|g| *g < 0.), "ramp={ramp} gaps={gaps:?}");
            let final_gap = signed(end);
            assert!(
                if ramp {
                    final_gap < -4e-7
                } else {
                    final_gap > 8e-12
                },
                "ramp={ramp} final={final_gap:e}"
            );
            let scene = SweepScene {
                bodies: &f.world.bodies,
                colliders: &f.world.colliders,
                joints: &f.world.impulse_joints,
                narrow_phase: &f.world.narrow_phase,
                solved: None,
                hooks: &(),
            };
            for (budget, [begin, stop]) in [(1, cut), (512, [time, end]), (4096, [time, end])] {
                let mut cursor = begin;
                let mut upper = stop;
                let mut count = 0;
                let mut refinements = 0;
                while cursor < stop {
                    count += 1;
                    let window = Window {
                        time: cursor,
                        external_dt: 0.,
                        drift_dt: upper - cursor,
                    };
                    assert_eq!(cursor + window.drift_dt, upper);
                    let result = f.world.ccd_solver.query_limited(
                        scene,
                        window,
                        &f.paths,
                        budget,
                        &mut f.result,
                    );
                    assert!(
                        f.result.hits.is_empty(),
                        "ramp={ramp} {window:?} {:?}",
                        f.result
                    );
                    match result {
                        Frontier::Clear => {
                            cursor = upper;
                            upper = stop;
                        }
                        Frontier::Refine { safe, upper: bound } => {
                            assert_ne!(budget, 1, "{window:?} {result:?} {gaps:?}");
                            let next = if cursor == safe && bound == upper {
                                safe.midpoint(bound)
                            } else {
                                bound
                            };
                            assert!(
                                cursor <= safe
                                    && safe < next
                                    && next <= upper
                                    && (safe > cursor || next < upper)
                            );
                            cursor = safe;
                            upper = next;
                            refinements += 1;
                        }
                        Frontier::Hit { .. } => unreachable!(),
                    }
                    assert!(count < 128, "ramp={ramp} {budget} {cursor:e}/{stop:e}");
                }
                eprintln!(
                    "drifting edges ramp={ramp} reverse={reverse} budget={budget} queries={count} refine={refinements} cut={gaps:?} end={final_gap:e}"
                );
            }
        }
    }
}

#[test]
fn chain_tail_keeps_an_interior_edge_contact_until_the_upper_corner_arrives() {
    use crate::geometry::{boundary::Merged, contact::Feature};

    let start = 0.013965717532431175;
    let upper_corner = 0.014174535900984952;
    let center = Vector::new(
        0.500000018885558,
        1.1846335233103477e-8,
        -2.351528871335821e-8,
    );
    let poses = [
        Pose::from_parts(
            -center,
            Rotation::from_xyzw(
                -4.574339839811339e-8,
                3.2754391761537265e-8,
                -6.859631816361629e-9,
                0.9999999999999986,
            ),
        ),
        Pose::from_parts(
            center,
            Rotation::from_xyzw(
                -2.196636994574062e-8,
                7.052550684543314e-8,
                -6.8596307171441334e-9,
                0.9999999999999973,
            ),
        ),
    ];
    let linear = [
        Vector::new(
            0.0010234075112324366,
            -0.00018352905820647554,
            9.44370314938881e-5,
        ),
        Vector::new(
            0.0008425273323043431,
            -0.00022973688559801462,
            0.00028474633274144285,
        ),
    ];
    let angular = [
        Vector::new(
            -5.1194185920966277e-5,
            -0.0005455808846699908,
            -0.0005885926123035133,
        ),
        Vector::new(
            -0.00012146795388098842,
            -0.0009073413146143115,
            -0.0005885925933102108,
        ),
    ];
    let mut failures = Vec::new();
    for reverse in [false, true] {
        let mut f = Fixture::default();
        for i in if reverse { [1, 0] } else { [0, 1] } {
            f.add(mover(poses[i].translation, linear[i]), [centered([0.5; 3])]);
            let d = f.paths.last_mut().unwrap();
            d.pose = poses[i];
            d.time = start;
            d.angular = angular[i];
        }
        let [a, b] = [usize::from(reverse), usize::from(!reverse)].map(|i| f.paths[i]);
        let edge_in_a = |time, y| {
            a.grid_at(time)
                .local(b.grid_at(time).point(DVec3::new(-0.5, y, -0.5)))
        };
        let scene = SweepScene {
            bodies: &f.world.bodies,
            colliders: &f.world.colliders,
            joints: &f.world.impulse_joints,
            narrow_phase: &f.world.narrow_phase,
            solved: None,
            hooks: &(),
        };
        for (lo, hi, y) in [
            (0.01407068118538048, 0.01407068121027357, 0.25),
            (0.014093616744926506, 0.014093616764228552, 0.41),
        ] {
            for time in [lo, hi] {
                assert!(edge_in_a(time, -0.5).z < -0.5);
                assert!(edge_in_a(time, 0.5).y > 0.5);
                assert!(edge_in_a(time, 0.).z < -0.5);
                let p = edge_in_a(time, y);
                assert!(p.y.abs() < 0.5 && p.z.abs() < 0.5 && (p.x - 0.5).abs() < 5e-15);
            }
            let window = Window {
                time: lo,
                external_dt: 0.,
                drift_dt: hi - lo,
            };
            let got = f
                .world
                .ccd_solver
                .query_limited(scene, window, &f.paths, 1, &mut f.result);
            if got != Frontier::Clear {
                failures.push((reverse, lo, got));
            }
        }
        for y in [-0.5, 0.5] {
            assert!(edge_in_a(upper_corner, y).z < -0.5);
        }
        let endpoints = [
            [
                DVec3::new(0.5, -0.49999986576795785, 0.4999999278511865),
                DVec3::new(-0.5, -0.5, 0.5),
            ],
            [
                DVec3::new(0.5, 0.5, 0.4999999607307906),
                DVec3::new(-0.5, 0.4999998657679581, 0.5),
            ],
        ];
        for from in [start, 0.01407068121027357, 0.014093616764228552] {
            let got = f.query(from, 4. * H, &());
            eprintln!(
                "chain tail reverse={reverse} from={from} {got:?} {:?}",
                f.result.hits
            );
            let Frontier::Hit { at } = got else {
                failures.push((reverse, from, got));
                continue;
            };
            assert!((at - upper_corner).abs() < 1e-12);
            assert_eq!(f.result.hits.len(), 2);
            assert!(f.result.sensors.is_empty());
            let mut found = [0; 2];
            for h in &f.result.hits {
                let side = usize::from(h.bodies[1] == b.body);
                assert_eq!(h.at, at);
                assert_eq!(h.bodies[side], b.body);
                assert_eq!(h.bodies[1 - side], a.body);
                assert_eq!(h.leaves, [Merged(0); 2]);
                assert_eq!(h.site.raw, [Raw(0); 2]);
                assert_eq!(h.site.source, [None; 2]);
                let p = h.site.point;
                let index = match [p.feature[1 - side], p.feature[side]] {
                    [Some(Feature::Face(0)), Some(Feature::Vertex(4))] => 0,
                    [Some(Feature::Edge(7)), Some(Feature::Edge(9))] => 1,
                    other => panic!("unexpected contact features {other:?}"),
                };
                found[index] += 1;
                let [pa, pb] = [p.local[1 - side], p.local[side]];
                assert!(pa.distance(endpoints[index][0]) < 1e-13);
                assert!(pb.distance(endpoints[index][1]) < 1e-13);
                let wa = a.grid_at(at).point(pa);
                let wb = b.grid_at(at).point(pb);
                let world = b.grid_at(at).point(endpoints[index][1]);
                assert!(wa.distance(world) < 1e-13 && wa.distance(wb) < 1e-13);
                assert!(p.gap.abs() < 1e-13 && p.n_a.is_normalized());
                let normal = if side == 1 {
                    a.grid_at(at).rotation * p.n_a
                } else {
                    -(b.grid_at(at).rotation * p.n_a)
                };
                let relative = b.velocity_at(at, vector(world)) - a.velocity_at(at, vector(world));
                assert!(relative.dot(a.at(at).rotation * Vector::X) < 0.);
                let delta = b.velocity_at(at, vector(wb)) - a.velocity_at(at, vector(wa));
                assert!(delta.dot(vector(normal)) < 0.);
            }
            assert_eq!(found, [1, 1]);
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn chain_tail_edge_can_slide_out_separate_and_reenter_at_the_opposite_rim() {
    let angle = PI / 3.;
    let rotation = Rotation::from_scaled_axis(Vector::Y * angle);
    let x = 0.5 + (rotation * Vector::new(0.5, 0., 0.5)).x;
    for reverse in [false, true] {
        let mut f = Fixture::default();
        let base = (RigidBodyBuilder::fixed(), centered([0.5, 0.05, 1.]));
        let moving = (
            mover(Vector::new(x, 0.35, 0.), -Vector::Y * (0.7 / angle)),
            centered([0.5; 3]),
        );
        for (body, shape) in if reverse {
            [moving, base]
        } else {
            [base, moving]
        } {
            f.add(body, [shape]);
        }
        let path = &mut f.paths[usize::from(!reverse)];
        path.pose.rotation = rotation;
        path.angular = Vector::Y;
        let body = path.body;
        let mid = 0.5 * angle;
        let middle = path.grid_at(mid);
        for z in [-0.5, 0.5] {
            for u in [-0.5, 0.5] {
                assert!(middle.point(DVec3::new(u, 0., z)).x > 0.68);
            }
        }
        assert_eq!(f.query(0., mid, &()), Frontier::Clear);
        for start in [0., mid] {
            f.hit(start, angle + 0.01, &(), angle);
            assert_eq!(f.result.hits.len(), 2, "{:?}", f.result);
            for y in [-0.05, 0.05] {
                assert!(
                    f.result.hits.iter().any(|h| {
                        let side = usize::from(h.bodies[1] == body);
                        h.site.point.local[side].abs_diff_eq(DVec3::new(0.5, y + 0.35, -0.5), 1e-12)
                            && (h.site.point.local[1 - side].y - y).abs() < 1e-12
                    }),
                    "{:?}",
                    f.result
                );
            }
        }
    }
}

#[test]
fn crossed_support_faces_need_no_time_refinement() {
    // 两个窄面交叉，所有角点和两个面心都在交叠区域之外。
    let mut f = Fixture::default();
    f.add(
        mover(Vector::ZERO, Vector::ZERO),
        [centered([0.125, 4., 0.5])],
    );
    f.add(
        mover(Vector::ONE, Vector::new(0.001, 0., -1e-13)),
        [centered([4., 0.125, 0.5])],
    );
    f.paths[1].angular = Vector::Z * 3e-8;
    let scene = SweepScene {
        bodies: &f.world.bodies,
        colliders: &f.world.colliders,
        joints: &f.world.impulse_joints,
        narrow_phase: &f.world.narrow_phase,
        solved: None,
        hooks: &(),
    };
    let window = Window {
        time: 0.,
        external_dt: H,
        drift_dt: H,
    };
    assert_eq!(
        f.world
            .ccd_solver
            .query_limited(scene, window, &f.paths, 1, &mut f.result),
        Frontier::Clear
    );
    let gap = 2_f64.powi(-35);
    f.paths[1].pose.translation.z += gap;
    f.paths[1].linear.z = -1.;
    f.hit(0., H, &(), gap);
}

#[test]
fn resting_faces_with_residual_spin_do_not_exhaust_the_sweep_budget() {
    for sliding in [0., 16.] {
        let mut f = Fixture::default();
        let v = Vector::Y * 8.;
        f.add(mover(Vector::ZERO, v), [centered([0.5; 3])]);
        f.add(
            mover(Vector::Z, v + Vector::X * sliding),
            [centered([0.5; 3])],
        );
        f.paths[0].angular = Vector::Y * 1e-15;
        f.paths[1].angular = Vector::X * -2e-15;
        let scene = SweepScene {
            bodies: &f.world.bodies,
            colliders: &f.world.colliders,
            joints: &f.world.impulse_joints,
            narrow_phase: &f.world.narrow_phase,
            solved: None,
            hooks: &(),
        };
        let window = Window {
            time: 0.,
            external_dt: H,
            drift_dt: H,
        };
        assert_eq!(
            f.world
                .ccd_solver
                .query_limited(scene, window, &f.paths, 1, &mut f.result),
            Frontier::Clear
        );
        assert_ne!(f.paths[0].at(H).rotation, f.paths[0].pose.rotation);
        let gap = 2_f64.powi(-35);
        f.paths[1].pose.translation.z += gap;
        f.paths[1].linear.z = -1.;
        f.hit(0., H, &(), gap);
    }
}

fn train_pair(f: &mut Fixture, origin: Vector, delta: Vector, speed: f64, reverse: bool) {
    let mut pair = [
        mover(origin, Vector::X * speed),
        mover(origin + delta, Vector::ZERO),
    ];
    if reverse {
        pair.reverse();
    }
    for body in pair {
        f.add(body, [centered([0.5; 3])]);
    }
}

#[test]
fn a_terminal_entry_uses_the_positions_committed_by_the_clock() {
    let mut failures = Vec::new();
    for reverse in [false, true] {
        let moving = usize::from(reverse);
        for origin in [Vector::ZERO, Vector::new(0.5, 262144., -1048576.)] {
            let mut f = Fixture::default();
            train_pair(&mut f, origin, 1.05 * Vector::X, 12., reverse);
            for anchor in [0., 3. * H] {
                for path in &mut f.paths {
                    path.time = anchor;
                }
                let end = anchor + H;
                let paths = [f.paths[moving], f.paths[1 - moving]];
                let gap = |time| {
                    let [a, b] = paths.map(|path| path.at(time).translation.x);
                    (b - 0.5) - (a + 0.5)
                };
                assert!(gap(end - 2_f64.powi(-40)) > 0.);
                assert_eq!(gap(end), 0.);
                assert_eq!(f.query(anchor, end - 2_f64.powi(-40), &()), Frontier::Clear);
                for fraction in [0., 0.25, 0.75] {
                    let start = anchor + H * fraction;
                    let result = f.query(start, end, &());
                    let corners = [-0.5, 0.5].into_iter().all(|y| {
                        [-0.5, 0.5].into_iter().all(|z| {
                            f.result.hits.iter().any(|h| {
                                let w = h.site.point;
                                let p = w.local[moving];
                                let q = w.local[1 - moving];
                                h.at == end
                                    && h.site.raw == [Raw(0); 2]
                                    && p == DVec3::new(0.5, y, z)
                                    && q == DVec3::new(-0.5, y, z)
                                    && paths[0].at(end) * vector(p) == paths[1].at(end) * vector(q)
                                    && w.n_a == if reverse { -DVec3::X } else { DVec3::X }
                                    && w.gap == 0.
                            })
                        })
                    });
                    if result != (Frontier::Hit { at: end }) || f.result.hits.len() != 4 || !corners
                    {
                        failures.push((
                            reverse,
                            origin.x,
                            anchor,
                            start,
                            end,
                            result,
                            f.result.hits.len(),
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn terminal_rounding_does_not_shorten_a_real_gap_or_create_a_tangential_hit() {
    for reverse in [false, true] {
        let moving = usize::from(reverse);
        for distance in [1.05_f64.next_up(), 1.05 + 2.484e-13] {
            let mut f = Fixture::default();
            train_pair(&mut f, Vector::ZERO, Vector::X * distance, 12., reverse);
            let left = f.paths[moving].at(H).translation.x + 0.5;
            let right = f.paths[1 - moving].at(H).translation.x - 0.5;
            assert!(right > left);
            assert_eq!(f.query(0., H, &()), Frontier::Clear);
            assert_eq!(f.query(H / 4., H, &()), Frontier::Clear);
            assert!(matches!(f.query(H, 2. * H, &()), Frontier::Hit { at } if at > H));
        }
        let mut f = Fixture::default();
        train_pair(
            &mut f,
            Vector::ZERO,
            Vector::X * 1.05_f64.next_down(),
            12.,
            reverse,
        );
        assert!(matches!(f.query(0., H, &()), Frontier::Hit { at } if at < H));
        let mut f = Fixture::default();
        train_pair(
            &mut f,
            Vector::ZERO,
            Vector::new(1.05, 1., 0.),
            12.,
            reverse,
        );
        assert_eq!(f.query(0., 2. * H, &()), Frontier::Clear);
    }
}

#[test]
fn a_zero_gap_only_in_the_centered_frame_cannot_arm_a_terminal_impact() {
    // 独立的两体舍入对照。实际列车第二次入射另由主钟的首击解后轨迹确定。
    for reverse in [false, true] {
        let mut f = Fixture::default();
        let a = 1.05;
        let b = 2.075;
        let speed = 12. / 2.;
        let half = (b - a) * 0.5;
        train_pair(&mut f, Vector::X * a, Vector::X * (b - a), speed, reverse);
        for path in &mut f.paths {
            path.time = H;
        }
        let moving = usize::from(reverse);
        let left = f.paths[moving].at(2. * H).translation.x + 0.5;
        let right = f.paths[1 - moving].at(2. * H).translation.x - 0.5;
        assert!(right > left);
        assert_eq!(half - (-half + speed * H), 1.);
        assert_eq!(f.query(H, 2. * H, &()), Frontier::Clear);
    }
}

#[test]
fn a_second_pair_whose_analytic_root_rounds_late_still_joins_the_same_terminal_batch() {
    for reverse in [false, true] {
        for first in [false, true] {
            let mut f = Fixture::default();
            for (index, rounded) in [first, !first].into_iter().enumerate() {
                let (x, speed) = if rounded { (1.05, 12.) } else { (1.0625, 15.) };
                let origin = Vector::Y * (2. * index as f64);
                train_pair(&mut f, origin, Vector::X * x, speed, reverse);
            }
            assert_eq!(f.query(0., H, &()), Frontier::Hit { at: H });
            for pair in f.paths.as_chunks::<2>().0 {
                let expected = [pair[0].body, pair[1].body];
                assert_eq!(
                    f.result
                        .hits
                        .iter()
                        .filter(|h| h.bodies == expected && h.at == H)
                        .count(),
                    4
                );
            }
            assert_eq!(f.result.hits.len(), 8);
        }
    }
}

#[test]
fn only_a_loaded_face_covers_shallow_reclosure_during_its_solved_drift() {
    for reversed in [false, true] {
        for (gravity, bounce) in [(9.81, 0.), (0., 0.), (9.81, 0.5)] {
            let mut f = Fixture::default();
            let floor = RigidBodyBuilder::fixed();
            let cargo = mover(Vector::Z, Vector::ZERO);
            for builder in if reversed {
                [cargo, floor]
            } else {
                [floor, cargo]
            } {
                let handle = f.add(builder, [centered([0.5; 3])]);
                f.world
                    .colliders
                    .index_mut_internal(handle)
                    .material
                    .restitution = bounce;
            }
            let mut pass = f.solve_support(gravity);
            assert_eq!(pass.rows.len(), 4);
            let i = usize::from(!reversed);
            f.paths[i].pose.translation.z += 0.0001;
            f.paths[i].linear = -0.05 * Vector::Z;
            let entry = f.query(0., H, &());
            assert!(matches!(entry, Frontier::Hit { at } if (at - 0.002).abs() < 1e-12));
            let expected = if gravity > 0. && bounce == 0. {
                Frontier::Clear
            } else {
                entry
            };
            assert_eq!(f.query_after(0., H, &(), Some(&pass)), expected);
            f.paths[i].linear = -Vector::Z;
            assert!(matches!(
                f.query_after(0., H, &(), Some(&pass)),
                Frontier::Hit { .. }
            ));
            f.paths[i].pose.translation = 1.0001 * Vector::X;
            f.paths[i].linear = -0.05 * Vector::X;
            assert_eq!(f.query_after(0., H, &(), Some(&pass)), entry);
            f.paths[i].pose.translation = 1.0001 * Vector::Z;
            f.paths[i].linear = -0.05 * Vector::Z;
            pass.rows.clear();
            assert_eq!(f.query_after(0., H, &(), Some(&pass)), entry);
        }
    }
}

#[test]
fn only_solved_cuboids_can_defer_unloaded_reclosure_with_bounded_anchor_motion() {
    for reversed in [false, true] {
        let mut f = Fixture::default();
        let mut boxes = [RigidBodyBuilder::fixed(), mover(Vector::Z, Vector::ZERO)];
        if reversed {
            boxes.reverse()
        }
        for b in boxes {
            f.add(b, [centered([0.5; 3])]);
        }
        let mut pass = f.solve_support(0.);
        let i = usize::from(!reversed);
        f.paths[i].pose.translation.z += 0.00005;
        f.paths[i].linear = -0.02 * Vector::Z;
        let first = f.query(0., H, &());
        assert!(matches!(first, Frontier::Hit { at } if (at - 0.0025).abs() < 1e-12));
        assert_eq!(f.query_after(0., H, &(), Some(&pass)), Frontier::Clear);
        f.paths[i].linear += 0.1 * Vector::X;
        assert_eq!(f.query_after(0., H, &(), Some(&pass)), first);
        f.paths[i].linear = -0.02 * Vector::Z;
        pass.window.external_dt = 0.;
        assert_eq!(f.query_after(0., H, &(), Some(&pass)), first);
        pass.window.external_dt = H;
        pass.rows.clear();
        assert_eq!(f.query_after(0., H, &(), Some(&pass)), first);
    }
}

#[test]
fn matching_endpoints_do_not_hide_a_spinning_corner() {
    let mut f = Fixture::default();
    f.add(RigidBodyBuilder::fixed(), [centered([0.5; 3])]);
    f.add(mover(Vector::Z, Vector::ZERO), [centered([0.5; 3])]);
    let pass = f.solve_support(9.81);
    f.paths[1].pose.translation.z += 0.0001;
    f.paths[1].angular = (2. * PI / H) * Vector::Y;
    let first = f.query(0., H, &());
    assert!(matches!(first, Frontier::Hit { at } if at > 0. && at < H / 8.));
    assert_eq!(f.query_after(0., H, &(), Some(&pass)), first);
}

#[test]
fn reclosure_of_a_loaded_wedge_retains_its_arrival() {
    use voxel::{Face, MaterialId, Orientation, ShapeKind, Spin, StateId, Symbol};
    let base = Orientation {
        base: Face::NegZ,
        spin: Spin::ALL[0],
    };
    let wedge = crate::geometry::cell_colliders(
        glam::IVec3::ZERO,
        Symbol::new(
            StateId::for_orientation(ShapeKind::Ramp, base),
            MaterialId(1),
        ),
    );
    let mut f = Fixture::default();
    f.add(RigidBodyBuilder::fixed(), [centered([0.5; 3])]);
    f.add(mover(0.5 * Vector::Z, Vector::ZERO), wedge);
    let pass = f.solve_support(9.81);
    assert!(pass.rows.len() > 1);
    f.paths[1].pose.translation.z += 0.0001;
    f.paths[1].linear = -0.05 * Vector::Z;
    let first = f.query(0., H, &());
    assert!(matches!(first, Frontier::Hit { at } if (at - 0.002).abs() < 1e-12));
    assert_eq!(f.query_after(0., H, &(), Some(&pass)), first);
}

#[test]
fn immediate_repeats_are_local_to_the_resolved_site_and_bounded_travel() {
    use crate::solver::kernel::pipeline::toi::{Phase, SolvedPass};
    let time = 1_f64;
    let mut f = Fixture::default();
    f.add(
        mover(Vector::ZERO, Vector::X * 0.25),
        [centered([0.125; 3])],
    );
    f.add(
        RigidBodyBuilder::fixed().translation(Vector::X * 0.25_f64.next_up()),
        [centered([0.125; 3])],
    );
    f.paths[0].time = time;
    f.hit(time, time + 0.001, &(), time.next_up());
    let mut pass = SolvedPass::new(
        Phase::Impact,
        Window {
            time,
            external_dt: 0.,
            drift_dt: 0.001,
        },
    );
    pass.arrivals = f.result.hits.clone();
    assert_eq!(pass.arrivals.len(), 4);
    for hit in &mut pass.arrivals {
        assert_eq!(hit.at, time.next_up());
        hit.at = time;
    }
    pass.contact_tolerance = 0.0005;
    let mut query = |p: &SolvedPass| {
        let scene = SweepScene {
            bodies: &f.world.bodies,
            colliders: &f.world.colliders,
            joints: &f.world.impulse_joints,
            narrow_phase: &f.world.narrow_phase,
            solved: Some(p),
            hooks: &(),
        };
        f.world
            .ccd_solver
            .query_continuous(scene, p.window, &f.paths, &mut f.result);
        f.result.hits.clone()
    };
    assert!(query(&pass).is_empty());
    let corner = pass.arrivals.pop().unwrap();
    let new = query(&pass);
    assert_eq!(new.len(), 1);
    assert_eq!(new[0].site, corner.site);
    pass.arrivals.push(corner);
    pass.window.drift_dt = 0.01;
    assert_eq!(query(&pass).len(), 4);
    pass.begin(
        Phase::Kick,
        Window {
            drift_dt: 0.001,
            ..pass.window
        },
    );
    assert_eq!(query(&pass).len(), 4);
}

#[test]
fn immediate_pivot_repeats_do_not_hide_the_faster_end() {
    use crate::solver::kernel::pipeline::toi::{Phase, SolvedPass};
    let time = 1_f64;
    let mut f = Fixture::default();
    f.add(
        mover(Vector::ZERO, Vector::new(0.25, -0.2375, 0.)),
        [centered([0.125; 3])],
    );
    f.add(
        RigidBodyBuilder::fixed().translation(Vector::X * 0.25_f64.next_up()),
        [centered([0.125; 3])],
    );
    f.paths[0].time = time;
    f.paths[0].angular.z = 1.9;
    let mut pass = SolvedPass::new(
        Phase::Impact,
        Window {
            time,
            external_dt: 0.,
            drift_dt: 0.002,
        },
    );
    pass.contact_tolerance = 0.0005;
    let end = time + pass.window.drift_dt;
    f.hit(time, end, &(), time.next_up());
    pass.arrivals = f.result.hits.clone();
    assert_eq!(pass.arrivals.len(), 4);
    for hit in &mut pass.arrivals {
        assert_eq!(hit.at, time.next_up());
        hit.at = time;
    }
    f.query_after(time, end, &(), Some(&pass));
    assert_eq!(f.result.hits.len(), 2, "{:?}", f.result.hits);
    assert!(
        f.result
            .hits
            .iter()
            .all(|hit| hit.site.point.local[0].y < 0.)
    );
}

#[test]
fn adjacent_absolute_times_resolve_an_endpoint_entry_without_another_refinement() {
    let start = 1.0_f64;
    let end = start.next_up();
    let travel = 2_f64.powi(-20);
    for spin in [0., 1.] {
        let mut f = Fixture::default();
        f.add(
            mover(Vector::ZERO, Vector::X * (travel / (end - start))),
            [centered([0.125; 3])],
        );
        f.add(
            RigidBodyBuilder::fixed().translation(Vector::X * (0.25 + travel)),
            [centered([0.125; 3])],
        );
        f.paths[0].time = start;
        f.paths[0].angular.x = spin;
        f.hit(start, end, &(), end);
        assert!(f.result.hits.iter().all(|h| h.at == end));
        f.paths[1].pose.translation.y = 0.375;
        assert_eq!(f.query(start, end, &()), Frontier::Clear);
    }
}

#[test]
fn budget_exhaustion_only_commits_proven_clear_time_before_resuming_the_same_arc() {
    let mut f = Fixture::default();
    let speed = 10. * PI;
    let half_angle = PI / 12.;
    f.add(rod(-half_angle, speed, 0.), [centered([4., 0.01, 0.01])]);
    f.add(
        RigidBodyBuilder::fixed(),
        [block([3.96, -2., -1.], [4.2, 2., 1.])],
    );
    let angle = 0.01_f64.atan2(4.) + (3.96 / 4_f64.hypot(0.01)).acos();
    let arrival = (half_angle - angle) / speed;
    let scene = SweepScene {
        bodies: &f.world.bodies,
        colliders: &f.world.colliders,
        joints: &f.world.impulse_joints,
        narrow_phase: &f.world.narrow_phase,
        solved: None,
        hooks: &(),
    };
    let window = Window {
        time: 0.,
        external_dt: 0.,
        drift_dt: 4. * H,
    };
    let frontier = f
        .world
        .ccd_solver
        .query_limited(scene, window, &f.paths, 4, &mut f.result);
    let Frontier::Refine { safe, upper } = frontier else {
        panic!("{frontier:?}")
    };
    assert!(0. < safe && safe < arrival && safe.next_up() < upper && upper < window.drift_dt);
    assert!(f.result.hits.is_empty());
    assert_eq!(f.query(0., safe, &()), Frontier::Clear);
    f.hit(safe, window.drift_dt, &(), arrival);
}

#[test]
fn only_real_steps_block_a_tangential_slide_and_a_later_wall_remains_reachable() {
    for reverse in [false, true] {
        for (gap, thickness, step, wall) in [
            (0., 0., 0., false),
            (0., 0.25, 0., false),
            (0., 0.5, 0., false),
            (0.015625, 0.5, 0., false),
            (0., 0.5, 0.125, false),
            (0., 0.5, 0., true),
            (0.015625, 0.5, 0., true),
        ] {
            let mut deck = if thickness == 0. {
                vec![block([-1., -1., -0.25], [1., 1., 0.])]
            } else {
                vec![
                    block([-1., -1., -0.25], [1., -gap, 0.]),
                    block([-1., gap, -thickness], [1., 1., step]),
                ]
            };
            if wall {
                deck.push(block([-1., 0.025, 0.], [1., 0.035, 0.125]));
            }
            let mut f = Fixture::default();
            let cargo = || mover(Vector::new(0., -0.03125, 0.00390625), Vector::Y * 16.);
            let shape = || [centered([0.03125, 0.0078125, 0.00390625])];
            if reverse {
                deck.reverse();
                f.add(cargo(), shape());
            }
            let owning_leaf = if reverse { Raw(0) } else { Raw(deck.len() - 1) };
            f.add(RigidBodyBuilder::fixed(), deck);
            if !reverse {
                f.add(cargo(), shape());
            }
            if wall || step > 0. {
                let edge = if wall { 0.025 } else { gap };
                f.hit(0., H, &(), (0.0234375 + edge) / 16.);
                for hit in &f.result.hits {
                    assert_eq!(hit.site.raw[usize::from(reverse)], owning_leaf);
                }
            } else {
                assert_eq!(f.query(0., H, &()), Frontier::Clear);
            }
        }
    }
}

struct Mount {
    head: Bounds,
    parent: usize,
}

impl PhysicsHooks for Mount {
    fn exclusion(&self, slots: [usize; 2]) -> Option<Exclusion> {
        Some(Exclusion {
            parent: slots.iter().position(|i| *i == self.parent)?,
            housing: Housing::Raw(Raw(0)),
            head_local: self.head,
        })
    }
}

#[test]
fn masked_first_edge_still_reaches_the_allowed_rim_during_the_same_overlap() {
    let angle = 0.6_f64.atan2(0.8);
    let half = DVec3::new(0.125, 0.5, 0.5);
    let mut failed = Vec::new();
    for reverse in [false, true] {
        let parent = usize::from(reverse);
        let child = 1 - parent;
        for spin in [false, true] {
            let mut f = Fixture::default();
            let mut moving = if spin {
                mover(Vector::X * 0.9, Vector::ZERO).rotation(Vector::Z * (angle + 0.25))
            } else {
                mover(Vector::ZERO, Vector::X).rotation(Vector::Z * angle)
            };
            if spin {
                moving.angvel.z = -0.5;
            }
            let wall = (
                RigidBodyBuilder::fixed(),
                block([1., -2., -1.], [2., 2., 1.]),
            );
            let object = (moving, Leaf::cuboid(-half, half));
            let mut parts = [wall, object];
            if reverse {
                parts.reverse();
            }
            for (slot, (builder, leaf)) in parts.into_iter().enumerate() {
                let h = f.add(builder, [leaf]);
                f.world
                    .colliders
                    .index_mut_internal(h)
                    .flags
                    .filter_contacts = slot == parent;
            }
            let all = Mount {
                parent,
                head: Bounds {
                    min: -half,
                    max: half,
                },
            };
            let cut = Mount {
                parent,
                head: Bounds {
                    min: -half,
                    max: half.with_y(0.),
                },
            };
            let expected = if spin { 0.5 } else { 0.9 };
            if !spin {
                let x = f.paths[child].grid_at(0.95).point(half.with_y(0.)).x;
                assert!((x - 1.05).abs() < 1e-14);
            }
            let variants: [(_, _, &dyn PhysicsHooks, _); 4] = [
                ("unmasked", 0., &(), (!spin).then_some(0.6)),
                ("whole", 0., &all, None),
                ("cut", 0., &cut, Some(expected)),
                (
                    "requery",
                    if spin { 0.25 } else { 0.8 },
                    &cut,
                    Some(expected),
                ),
            ];
            for (label, start, hooks, arrival) in variants {
                let frontier = f.query(start, 1., hooks);
                let points: Vec<_> = f
                    .result
                    .hits
                    .iter()
                    .map(|h| h.site.point.local[parent])
                    .collect();
                eprintln!(
                    "reverse={reverse} spin={spin} {label} [{start},1] {frontier:?} {points:?}"
                );
                let ok = match (arrival, frontier) {
                    (None, Frontier::Clear) => f.result.hits.is_empty(),
                    (Some(t), Frontier::Hit { at }) => {
                        let y = if label == "unmasked" { -0.325 } else { 0.075 };
                        (at - t).abs() < 1e-12
                            && f.result.hits.iter().all(|h| {
                                h.site.raw == [Raw(0); 2] && h.site.point.gap.abs() < 1e-12
                            })
                            && [-0.5, 0.5].iter().all(|&z| {
                                points
                                    .iter()
                                    .any(|p| p.abs_diff_eq(DVec3::new(1., y, z), 1e-12))
                            })
                    }
                    _ => false,
                };
                if !ok {
                    failed.push((reverse, spin, label, frontier));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

#[test]
fn a_masked_corner_uses_only_the_permitted_interval_of_point_velocities() {
    let delta = 0.001;
    let at = Vector::new(1., 1., 0.25);
    let velocity = Vector::new(-1., 1., 0.);
    let omega = -8. * Vector::X;
    for parent in [0, 1] {
        for ahead in [0., delta] {
            let mut f = Fixture::default();
            let mut b = mover(at - velocity * ahead, velocity).rotation(-omega * ahead);
            b.angvel = omega;
            let mut parts = [RigidBodyBuilder::fixed(), b];
            parts.swap(0, parent);
            for (index, builder) in parts.into_iter().enumerate() {
                let h = f.add(builder, [centered([0.5; 3])]);
                f.world
                    .colliders
                    .index_mut_internal(h)
                    .flags
                    .filter_contacts = index == parent;
            }
            let mut mask = Mount {
                parent,
                head: Bounds {
                    min: -DVec3::ONE,
                    max: DVec3::ONE.with_z(0.),
                },
            };
            // 对所有 z≥0 的点，Y 间隙下界 t+(1−cos(8t))/2+z sin(8t)>0。
            assert_eq!(f.query(0., ahead + delta, &mask), Frontier::Clear);
            mask.head = Bounds {
                min: (-DVec3::ONE).with_z(0.),
                max: DVec3::ONE,
            };
            if ahead > 0. {
                f.hit(0., ahead + delta, &mask, ahead);
                assert!(
                    f.result
                        .hits
                        .iter()
                        .all(|h| h.site.point.local[1 - parent].z <= 0.)
                );
                f.hit(0., ahead + delta, &(), ahead);
            }
        }
    }
}

#[test]
fn masked_housing_is_not_a_dead_end_and_partial_mount_keeps_the_allowed_rim() {
    for reverse in [false, true] {
        let mut f = Fixture::default();
        let load = || mover(Vector::ZERO, Vector::X);
        let shape = || [centered([0.125, 0.5, 0.5])];
        if reverse {
            f.add(load(), shape());
        }
        let mount = f.add(
            RigidBodyBuilder::fixed(),
            [
                block([0.25, -1., -1.], [0.3125, 1., 1.]),
                block([0.75, -1., -1.], [0.875, 1., 1.]),
            ],
        );
        f.world
            .colliders
            .index_mut_internal(mount)
            .flags
            .filter_contacts = true;
        if !reverse {
            f.add(load(), shape());
        }
        let parent = usize::from(reverse);
        let mut mask = Mount {
            parent,
            head: Bounds {
                min: -DVec3::ONE,
                max: DVec3::ONE,
            },
        };
        f.hit(0., 1., &mask, 0.625);
        assert!(f.result.hits.iter().all(|h| h.site.raw[parent] == Raw(1)));
        mask.head.max.y = 0.;
        f.hit(0., 1., &mask, 0.125);
        let y = |h: &SweepHit| h.site.point.local[1 - parent].y;
        assert!(f.result.hits.iter().all(|h| y(h) >= 0.));
        assert!(f.result.hits.iter().any(|h| y(h) == 0.));
        assert!(f.result.hits.iter().any(|h| y(h) == 0.5));
        f.hit(0., 1., &(), 0.125);
        assert!(f.result.hits.iter().any(|h| y(h) == -0.5));
    }
}

#[test]
fn simultaneous_targets_are_complete_and_only_committed_sensor_crossings_are_kept() {
    let mut f = Fixture::default();
    f.add(
        mover(Vector::ZERO, Vector::X),
        [centered([0.0625, 0.5, 0.5])],
    );
    let mut sensors = Vec::new();
    for x in [0.875, 0.375, 0.125] {
        let h = f.add(
            RigidBodyBuilder::fixed().translation(Vector::X * x),
            [centered([0.01, 1., 1.])],
        );
        f.world.colliders.index_mut_internal(h).coll_type =
            crate::solver::kernel::geometry::ColliderType::Sensor;
        sensors.push(h);
    }
    let walls = [-0.25, 0.25].map(|y| {
        f.add(
            RigidBodyBuilder::fixed().translation(Vector::new(0.75, y, 0.)),
            [centered([0.0625, 0.125, 1.])],
        )
    });
    f.hit(0., 1., &(), 0.625);
    for wall in walls {
        assert!(f.result.hits.iter().any(|h| h.colliders.contains(&wall)));
    }
    assert_eq!(f.result.sensors.len(), 2);
    assert_eq!(f.result.sensors[0].colliders[1], sensors[2]);
    assert_eq!(f.result.sensors[1].colliders[1], sensors[1]);
    assert_eq!(f.query(0., 0.03125, &()), Frontier::Clear);
    assert!(f.result.hits.is_empty() && f.result.sensors.is_empty());
}

#[test]
fn a_compound_sensor_rearms_only_after_the_entire_pair_has_separated() {
    for second in [0.5, 0.625, 0.75] {
        let mut f = Fixture::default();
        f.add(mover(Vector::ZERO, Vector::X), [centered([0.125; 3])]);
        let sensor = f.add(
            RigidBodyBuilder::fixed(),
            [
                block([0.25, -1., -1.], [0.375, 1., 1.]),
                block([second, -1., -1.], [second + 0.0625, 1., 1.]),
            ],
        );
        f.world.colliders.index_mut_internal(sensor).coll_type =
            crate::solver::kernel::geometry::ColliderType::Sensor;
        let reentered = second > 0.625;
        for start in [0., 0.25] {
            assert_eq!(f.query(start, 1., &()), Frontier::Clear);
            assert!(f.result.hits.is_empty());
            let entries: Vec<_> = f.result.sensors.iter().map(|h| h.at).collect();
            let expected: Vec<_> = [
                (start == 0.).then_some(0.125),
                reentered.then_some(second - 0.125),
            ]
            .into_iter()
            .flatten()
            .collect();
            assert_eq!(entries, expected);
        }
    }
}

#[test]
fn invalid_generation_is_never_reported_as_clear() {
    let mut f = Fixture::default();
    f.add(mover(Vector::ZERO, Vector::X), [centered([0.1; 3])]);
    f.add(
        RigidBodyBuilder::fixed().translation(Vector::X),
        [centered([0.1; 3])],
    );
    let body = f.paths[0].body;
    f.paths[0].body = RigidBodyHandle::invalid();
    assert_eq!(
        f.query(0., 1., &()),
        Frontier::Refine {
            safe: 0.,
            upper: 1.
        }
    );
    f.paths[0].body = body;
    f.hit(0., 1., &(), 0.8);
}

fn rocking_patches() -> [Arc<[Leaf]>; 2] {
    use crate::geometry::cell_colliders;
    use ShapeKind::{InnerCorner as I, OuterCorner as C, Ramp as R};
    use glam::IVec3;
    use voxel::{Face, MaterialId, Orientation, ShapeKind, Spin, StateId, Symbol};
    let symbol = |kind, base, i| {
        let orientation = Orientation {
            base,
            spin: Spin::ALL[i],
        };
        Symbol::new(StateId::for_orientation(kind, orientation), MaterialId(1))
    };
    let mut floor = Vec::new();
    for (x, column) in [
        [(R, 0), (I, 1), (I, 2), (R, 1), (I, 1), (I, 1)],
        [(R, 0), (C, 0), (I, 3), (R, 1), (C, 2), (C, 0)],
        [(I, 1), (R, 1), (R, 2), (R, 0), (I, 0), (C, 2)],
        [(C, 2), (I, 0), (R, 0), (R, 0), (I, 0), (C, 1)],
        [(R, 1), (C, 3), (C, 3), (R, 3), (I, 0), (I, 1)],
        [(R, 3), (I, 2), (R, 0), (C, 1), (R, 2), (C, 0)],
    ]
    .into_iter()
    .enumerate()
    {
        for (y, (kind, spin)) in column.into_iter().enumerate() {
            floor.extend(cell_colliders(
                IVec3::new(x as i32 - 3, y as i32 - 3, -1),
                symbol(kind, Face::PosZ, spin),
            ));
        }
    }
    let mut cargo = vec![block([0.; 3], [0.125; 3])];
    cargo.extend(cell_colliders(IVec3::X, symbol(I, Face::NegZ, 0)));
    [floor.into(), cargo.into()]
}

#[test]
fn rocking_patches_reject_only_straight_paving_seams_and_reach_the_actual_rims() {
    let shapes = rocking_patches();
    let mut failures = Vec::new();
    // PVS-GEN-002 seed 0 的原锚。跨过伪命中时继续同一指数轨迹，不采用伪冲击之后的速度。
    for (phase, time, pos, [x, y, z, w], linear, angular, target, expected) in [
        (
            7,
            0.007434794018096834,
            [
                0.01313841454284182,
                0.0032621363493568756,
                2.4525246468051765e-6,
            ],
            [
                -7.887359846051995e-6,
                -5.833317148857462e-6,
                0.594623570924127,
                0.8040042343204429,
            ],
            [
                0.0058476783970991845,
                0.016594366502364982,
                -0.03503490001901523,
            ],
            [0.3590217087577551, 0.6930149369388724, 0.3881725747237235],
            0.007460348789208861,
            [0., 0., 0.],
        ),
        (
            8,
            0.007460348788408192,
            [
                0.013138777684865781,
                0.003263321932615082,
                7.683437219796474e-14,
            ],
            [
                1.0662682851252797e-6,
                -1.4417156673841526e-6,
                0.5946275586550456,
                0.8040012851262893,
            ],
            [
                0.00584767281238045,
                0.016594366451331746,
                -0.03503489142678154,
            ],
            [0.3590216565295703, 0.6930153130351902, 0.38817246271954425],
            0.0074603487892085625,
            [0., 0., 0.],
        ),
        (
            10,
            0.007470527503693419,
            [
                0.013138777685345144,
                0.0032633219328544183,
                4.7233050803896504e-14,
            ],
            [
                1.561166399798774e-6,
                1.1546186876773818e-6,
                0.5946284899971286,
                0.8040005963181647,
            ],
            [
                0.002481071686202235,
                -0.0015974124749984183,
                0.0009957405696501354,
            ],
            [
                -0.06085355570929945,
                -0.0625675266271068,
                0.05125420020697141,
            ],
            0.007520543703587795,
            [0.25, 0.125, 0.],
        ),
        (
            11,
            0.007520543581384974,
            [
                0.01313939047409129,
                0.003263134261733122,
                4.984617561210047e-7,
            ],
            [
                -5.927956957901454e-7,
                8.015304182939458e-7,
                0.5946295205373654,
                0.803999834144578,
            ],
            [
                0.002481072116475238,
                -0.0015974112750734735,
                0.0009957425307841688,
            ],
            [
                -0.060853513375098124,
                -0.0625675849092763,
                0.05125421598656955,
            ],
            0.007520543703587695,
            [0.25, 0.125, 0.],
        ),
        (
            12,
            0.007520543581384975,
            [
                0.013139390474091283,
                0.0032631342617330666,
                4.984617560932492e-7,
            ],
            [
                -5.927956957901828e-7,
                8.015304182939399e-7,
                0.5946295205373655,
                0.8039998341445782,
            ],
            [
                0.002481072116475238,
                -0.0015974112750734735,
                0.0009957425307841688,
            ],
            [
                -0.060853513375098124,
                -0.0625675849092763,
                0.05125421598656955,
            ],
            0.007520543703587695,
            [0.25, 0.125, 0.],
        ),
        (
            13,
            0.00752054369108824,
            [
                0.013139390475435364,
                0.0032631342613214515,
                4.984628494131282e-7,
            ],
            [
                -5.928004202045418e-7,
                8.015296438402985e-7,
                0.5946295205396258,
                0.8039998341429064,
            ],
            [
                0.002481072116476181,
                -0.0015974112750708417,
                0.0009957425307884702,
            ],
            [
                -0.060853513375005254,
                -0.06256758490940413,
                0.05125421598660415,
            ],
            0.007520543703587695,
            [0.25, 0.125, 0.],
        ),
        (
            36,
            0.,
            [
                0.013190931111294775,
                0.0032717770163876725,
                2.604296566981884e-5,
            ],
            [
                -8.533481833410062e-5,
                -7.2610285451919e-5,
                0.594747444427796,
                0.8039125977320676,
            ],
            [
                -0.0060798404564239945,
                0.0025982226343762888,
                -0.027657916001265177,
            ],
            [
                -0.10483777534714293,
                0.185413711831039,
                0.004159752623182134,
            ],
            6.116468758133923e-8,
            [0.125, 0.125, 0.],
        ),
        (
            162,
            0.00418176991674505,
            [
                0.013079865209178853,
                0.0033918555379564425,
                2.6275257872243607e-9,
            ],
            [
                1.79957028413479e-8,
                2.6390342909549924e-8,
                0.5948148169444408,
                0.8038627579029586,
            ],
            [
                0.003980536428886012,
                -0.004132571161743915,
                -0.01191578403438976,
            ],
            [
                0.20006685625147783,
                0.11763112327586414,
                -0.03098231315017332,
            ],
            0.004181769916745051,
            [0.125, 0., 0.],
        ),
    ] {
        for reverse in [false, true] {
            let mut f = Fixture::default();
            for i in if reverse { [1, 0] } else { [0, 1] } {
                if i == 0 {
                    f.add(RigidBodyBuilder::fixed(), shapes[i].clone());
                    f.paths.last_mut().unwrap().time = if phase == 36 { 0. } else { H };
                } else {
                    f.add(
                        mover(Vector::from_array(pos), Vector::from_array(linear)),
                        shapes[i].clone(),
                    );
                    let path = f.paths.last_mut().unwrap();
                    path.pose.rotation = Rotation::from_xyzw(x, y, z, w);
                    path.local_com =
                        Vector::new(0.109375, 0.059375000000000004, 0.05625000000000001);
                    path.time = time;
                    path.angular = Vector::from_array(angular);
                }
            }
            let path = f.paths[usize::from(!reverse)];
            let started = std::time::Instant::now();
            let state = f.query(time, if phase == 36 { H } else { 2. * H }, &());
            let elapsed = started.elapsed();
            let sites: Vec<_> = f
                .result
                .hits
                .iter()
                .map(|h| {
                    let i = usize::from(h.bodies[1] == path.body);
                    let p = h.site.point.local[i];
                    let floor = h.site.point.local[1 - i];
                    let world = path.grid_at(h.at).point(p);
                    let vz = path.velocity_at(h.at, vector(world)).z;
                    (p, floor, h.site.raw, world.distance(floor), vz)
                })
                .collect();
            eprintln!(
                "rocking p={phase} reverse={reverse} query={state:?} took={elapsed:?} sites={sites:?}"
            );
            if !matches!(state, Frontier::Hit { at } if (at-target).abs() < 1e-14)
                || sites.len() != 1
                || sites.iter().any(|&(p, floor, _, distance, vz)| {
                    !p.abs_diff_eq(DVec3::from_array(expected), 1e-13)
                        || floor.z.abs() > 1e-13
                        || distance > 1e-13
                        || vz >= 0.
                })
            {
                failures.push((phase, reverse));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn linear_rocking_rim_matches_the_uncut_deck_and_keeps_the_open_edge() {
    use crate::geometry::{
        boundary::candidates,
        contact::{Decision, PairView, Patches, Response, contact_roundoff},
        convex, patch,
    };
    let [paving, load] = rocking_patches();
    let slab = |x: f64| -> Arc<[Leaf]> { [block([x, -0.375, -0.125], [0.375, 0.375, 0.])].into() };
    let [x, y, z, w] = [
        1.0662682851252797e-6,
        -1.4417156673841526e-6,
        0.5946275586550456,
        0.8040012851262893,
    ];
    let rotation = Rotation::from_xyzw(x, y, z, w);
    let downward = 0.0959712333337289;
    let pos = Vector::new(
        0.013138777684865781,
        0.003263321932615082,
        7.683437219796474e-14 + downward * 4e-12,
    );
    let dy = DVec3::new(
        2. * (x * y - w * z),
        1. - 2. * (x * x + z * z),
        2. * (y * z + w * x),
    );
    let lip = -pos.x / dy.x;
    let root = |local_y| (pos.z + local_y * dy.z) / downward;
    assert!(root(0.125) < 0. && root(lip) > 3.9e-12 && root(lip) < 4.1e-12 && root(0.) > 4.7e-12);
    let mut failed = Vec::new();
    for (label, deck, first_y) in [
        ("tiles", paving, 0.),
        ("slab", slab(-0.375), 0.),
        ("lip", slab(0.), lip),
    ] {
        let first = root(first_y);
        for reverse in [false, true] {
            let mut f = Fixture::default();
            let floor = usize::from(reverse);
            let cargo = 1 - floor;
            for i in 0..2 {
                if i == floor {
                    f.add(RigidBodyBuilder::fixed(), deck.clone());
                } else {
                    f.add(mover(pos, -Vector::Z * downward), load.clone());
                    f.paths[cargo].pose.rotation = rotation;
                    f.paths[cargo].local_com =
                        Vector::new(0.109375, 0.059375000000000004, 0.05625000000000001);
                }
            }
            let path = f.paths[cargo];
            let mut geometry = [BoundGeometry::new(&deck), BoundGeometry::new(&load)];
            if reverse {
                geometry.swap(0, 1);
            }
            for local_y in [lip, 0.] {
                let at = root(local_y);
                let poses = [f.paths[0].grid_at(at), f.paths[1].grid_at(at)];
                let view =
                    PairView::new([geometry[0].view(), geometry[1].view()], poses, Response(0));
                let mut patches = Patches::default();
                let relative = |_| {
                    poses[0].rotation.conjugate()
                        * DVec3::Z
                        * if reverse { downward } else { -downward }
                };
                let mut witnesses = Vec::new();
                candidates(&view, 0., |leaves| {
                    let shapes = std::array::from_fn(|i| view.sides[i].leaf(leaves[i]));
                    let margin = contact_roundoff(poses.map(|p| p.translation), shapes);
                    if convex::verify_motion(
                        shapes,
                        view.b_in_a,
                        margin,
                        &[],
                        &mut witnesses,
                        relative,
                    ) != Decision::Separate
                    {
                        patch::exposed_motion(
                            &view,
                            leaves,
                            &witnesses,
                            None,
                            &mut patches,
                            relative,
                        );
                    }
                });
                let expected = DVec3::Y * local_y;
                let relevant = |site: &crate::geometry::contact::Site| {
                    let shapes = std::array::from_fn(|i| view.sides[i].raw(site.raw[i]));
                    site.point.local[cargo].abs_diff_eq(expected, 1e-13)
                        && site.point.gap.abs()
                            <= contact_roundoff(poses.map(|p| p.translation), shapes)
                        && relative(site.point.local[0]).dot(site.point.n_a) < 0.
                };
                let pre = patches
                    .vertices
                    .iter()
                    .filter(|s| relevant(s))
                    .map(|s| (s.raw, s.point.gap))
                    .collect::<Vec<_>>();
                let mut post = Vec::new();
                patch::group(&view, &patches, relevant, |rows| {
                    post.extend(rows.iter().map(|r| (r.site.raw, r.site.point.gap)))
                });
                eprintln!(
                    "linear-patch label={label} reverse={reverse} at={at:.17e} y={local_y:.17e} raw={pre:?} grouped={post:?}"
                );
                if local_y == first_y && post.len() != 1
                    || local_y == lip && label != "lip" && !post.is_empty()
                {
                    failed.push((label, reverse, "group", at));
                }
            }
            for (key, lo, hi) in [
                ("full", 0., 8e-12),
                ("prefix", 0., 3.9e-12),
                ("before", 3.9e-12, 8e-12),
                ("across", 0., 4.1e-12),
                ("after", 4.1e-12, 8e-12),
            ] {
                if lo >= first {
                    continue;
                }
                let state = f.query(lo, hi, &());
                let sites = f
                    .result
                    .hits
                    .iter()
                    .map(|h| {
                        let i = usize::from(h.bodies[1] == path.body);
                        let p = h.site.point;
                        let n = if i == 1 {
                            -(f.paths[floor].grid_at(h.at).rotation * p.n_a)
                        } else {
                            path.grid_at(h.at).rotation * p.n_a
                        };
                        let world = path.grid_at(h.at).point(p.local[i]);
                        (
                            p.local[i],
                            p.local[1 - i],
                            h.site.raw,
                            world.distance(p.local[1 - i]),
                            n.z * downward,
                        )
                    })
                    .collect::<Vec<_>>();
                eprintln!(
                    "linear-sweep label={label} reverse={reverse} key={key} target={first:.17e} state={state:?} sites={sites:?}"
                );
                let correct = if hi < first {
                    state == Frontier::Clear && sites.is_empty()
                } else {
                    matches!(state,Frontier::Hit{at} if (at-first).abs()<1e-14)
                        && sites.len() == 1
                        && sites.iter().all(|&(p, q, _, delta, vn)| {
                            p.abs_diff_eq(DVec3::Y * first_y, 1e-13)
                                && q.z.abs() < 1e-13
                                && delta < 1e-13
                                && vn < 0.
                        })
                };
                if !correct {
                    failed.push((label, reverse, key, first));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}
#[test]
fn closed_remainder_uses_the_committed_rim_and_preserves_a_real_gap() {
    let mut failures = Vec::new();
    for reverse in [false, true] {
        for height in [1.05_f64, 1.05_f64.next_up()] {
            for other in [0., -8., 8.] {
                let mut f = Fixture::default();
                let floor = (
                    RigidBodyBuilder::fixed(),
                    block([-2., -2., 0.], [2., 2., 1.]),
                );
                let plate = (
                    mover(height * Vector::Z, -12. * Vector::Z).rotation(0.125 * Vector::Y),
                    block([0., -0.125, 0.], [1., 0.125, 0.5]),
                );
                let mut pair = [floor, plate];
                if reverse {
                    pair.reverse();
                }
                for (body, c) in pair {
                    f.add(body, [c]);
                }
                let moving = usize::from(!reverse);
                let paths = [f.paths[0], f.paths[1]];
                let body = paths[moving];
                let gap = |time| body.at(time).translation.z - 1.;
                let positions = |time| {
                    [
                        gap(time),
                        (height * 0.5 - 12. * time) + height * 0.5 - 1.,
                        (height - 1.) - 12. * time,
                    ]
                };
                assert!(gap(0.) > 0. && (body.at(0.) * Vector::X).z < 1.);
                assert_eq!(gap(H), if height == 1.05 { 0. } else { f64::EPSILON });
                if other != 0. {
                    train_pair(&mut f, Vector::Y * other, Vector::X * 1.0625, 15., reverse);
                }
                for (start, end) in [(0., H), (0., 2. * H), (H, 2. * H)] {
                    let result = f.query(start, end, &());
                    let want_peer = other != 0. && start == 0.;
                    let want_rim = if height == 1.05 {
                        start == 0.
                    } else {
                        end > H && !want_peer
                    };
                    let ids = paths.map(|p| p.body);
                    let rim: Vec<_> = f.result.hits.iter().filter(|h| h.bodies == ids).collect();
                    let peer = f.result.hits.len() - rim.len();
                    let at = match result {
                        Frontier::Hit { at } => at,
                        _ => end,
                    };
                    let valid_time = match result {
                        Frontier::Clear => !want_peer && !want_rim,
                        Frontier::Refine { .. } => false,
                        Frontier::Hit { at } if want_peer || end == H => at == H,
                        Frontier::Hit { at } => {
                            want_rim
                                && at > start
                                && at <= end
                                && gap(at) <= 0.
                                && (height == 1.05 || at > H)
                        }
                    };
                    let anchors = [-0.125, 0.125].into_iter().all(|y| {
                        rim.iter().any(|h| {
                            let w = h.site.point;
                            let a = DVec3::new(0., y, 1.);
                            let b = DVec3::new(0., y, 0.);
                            let p = paths[1 - moving].at(at) * vector(a);
                            let q = body.at(at) * vector(b);
                            let n = paths[0].at(at).rotation * vector(w.n_a);
                            let v = paths[1].velocity_at(at, q) - paths[0].velocity_at(at, p);
                            h.at == at
                                && h.leaves == [Merged(0); 2]
                                && h.site.raw == [Raw(0); 2]
                                && w.local[moving].distance(b) < 1e-13
                                && w.local[1 - moving].distance(a) < 1e-13
                                && w.gap.abs() < 1e-13
                                && q.z <= p.z
                                && v.dot(n) < 0.
                        })
                    });
                    let peer_ok = if want_peer {
                        peer == 4
                            && f.result.hits.iter().filter(|h| h.bodies != ids).all(|h| {
                                h.at == H && h.bodies == [f.paths[2].body, f.paths[3].body]
                            })
                    } else {
                        peer == 0
                    };
                    let ok = valid_time
                        && peer_ok
                        && if want_rim {
                            rim.len() == 2 && anchors
                        } else {
                            rim.is_empty()
                        };
                    eprintln!(
                        "closed-rim reverse={reverse} height={height:?} peer_y={other} start={start:?} end={end:?} answer={result:?} rim={} peer={peer} anchors={anchors} source_mid_poly={:?} local={:?} ok={ok}",
                        rim.len(),
                        positions(at),
                        rim.iter()
                            .map(|h| (h.site.point.local, h.site.point.gap))
                            .collect::<Vec<_>>()
                    );
                    if !ok {
                        failures.push((
                            reverse,
                            height,
                            other,
                            start,
                            end,
                            result,
                            rim.len(),
                            peer,
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn clipped_opposite_ends_use_the_post_impact_drift_in_both_orders() {
    use voxel::{MaterialId, StateId, Symbol};
    let voxel = |id| {
        crate::geometry::cell_colliders(
            glam::IVec3::ZERO,
            Symbol::new(StateId::from_u8(id).unwrap(), MaterialId(1)),
        )
    };
    let mut failures = vec![];
    for (id, lower, upper, time, root, p, q, center, velocity, spin) in [
        (
            373,
            6,
            9,
            0.0041704938797109915,
            0.004170516063535596,
            [
                -0.05821005104563873,
                -0.022756710288447324,
                4.85056286803065e-10,
            ],
            [
                0.0801537822167574,
                0.014999967965583656,
                0.18333392467336934,
                0.9796627196240754,
            ],
            [0.0625, 0.041666666666666664, 0.08333333333333333],
            [
                -0.020175080803332354,
                0.010279065098266295,
                -0.015827328360962265,
            ],
            [
                -0.10228562411993662,
                -0.22729202610454813,
                -0.01723151215331893,
            ],
        ),
        (
            408,
            6,
            44,
            0.00416926125415371,
            0.00417020321510959,
            [
                -0.05823048751450456,
                -0.022715403507298757,
                -3.3543477995223725e-9,
            ],
            [
                0.0802464528488395,
                0.015007737953787787,
                0.18322078166237235,
                0.9796761810790945,
            ],
            [0.078125, 0.03125, 0.078125],
            [
                0.010667336714473357,
                0.016776717454914984,
                -0.014359822230628256,
            ],
            [
                -0.18874591982280967,
                0.14183018900953334,
                0.025489781243706364,
            ],
        ),
        (
            764,
            11,
            35,
            0.004169315360391628,
            0.004170406752866528,
            [
                0.022489502462453768,
                -0.05831810620801151,
                -5.810390640847984e-9,
            ],
            [
                0.015026232338513846,
                -0.08024298919401252,
                0.18344428010651595,
                0.9796343558303378,
            ],
            [0.03125, 0.078125, 0.078125],
            [
                0.006424709681419536,
                0.01762767323338279,
                -0.010948250182628964,
            ],
            [
                -0.21442685929264244,
                0.06600485644163043,
                -0.01955730588109443,
            ],
        ),
        (
            772,
            11,
            43,
            0.004169175315393988,
            0.004169893735703241,
            [
                -0.05821249589910196,
                -0.02273901478664564,
                2.386946568178061e-8,
            ],
            [
                0.08024299515223295,
                0.015026232872078122,
                0.18344428005334468,
                0.9796343553440656,
            ],
            [0.046875, 0.03125, 0.078125],
            [
                -0.015247794341000678,
                0.004728490294176003,
                -0.022794954231238316,
            ],
            [
                -0.008233560203753425,
                -0.2883133316375823,
                -0.036565547466357914,
            ],
        ),
    ] {
        let (base, fixed_com) = if lower == 6 {
            (
                Vector::new(-0.041666666666666664, -0.0625, -0.125),
                Vector::new(0.041666666666666664, 0.0625, 0.08333333333333333),
            )
        } else {
            (
                Vector::new(-0.041666666666666664, -0.08333333333333334, -0.125),
                Vector::new(
                    0.041666666666666664,
                    0.08333333333333333,
                    0.06249999999999999,
                ),
            )
        };
        for reverse in [false, true] {
            let mut f = Fixture::default();
            let v = Vector::from_array(velocity);
            let pos = Pose::from_parts(
                Vector::from_array(p),
                Rotation::from_xyzw(q[0], q[1], q[2], q[3]),
            );
            let mut pair = [
                (RigidBodyBuilder::fixed().translation(base), voxel(lower)),
                (mover(pos.translation, v), voxel(upper)),
            ];
            if reverse {
                pair.reverse();
            }
            for (builder, raw) in pair {
                f.add(builder, raw);
            }
            let moving = usize::from(!reverse);
            f.paths[1 - moving].local_com = fixed_com;
            let path = &mut f.paths[moving];
            path.time = time;
            path.pose = pos;
            path.local_com = Vector::from_array(center);
            path.angular = Vector::from_array(spin);
            let path = *path;
            let sample = |t| {
                let pose = path.at(t);
                let dir = if id == 764 { Vector::Y } else { Vector::X };
                let world = pose.rotation * dir;
                let d = match id {
                    408 => 0.125,
                    764 => (base.y + 0.125 - pose.translation.y) / world.y,
                    _ => (base.x - pose.translation.x) / world.x,
                };
                assert!((0.0..=0.125).contains(&d));
                let top = d * dir;
                let pt = pose * top;
                (pt.z, vec3(pt - base).with_z(0.125), vec3(top))
            };
            assert!(
                sample(time).0 > 0. && sample(root - 1e-9).0 > 0. && sample(root + 1e-9).0 < 0.
            );
            for (start, end, expect) in [
                (time, root - 1e-9, false),
                (time, 2. * H, true),
                (root - 1e-9, 2. * H, true),
                (time, root + 1e-9, true),
            ] {
                let result = f.query(start, end, &());
                let ok = match result {
                    Frontier::Clear => !expect,
                    Frontier::Refine { .. } => false,
                    Frontier::Hit { at } => {
                        let (height, a, b) = sample(at);
                        expect
                            && (at - root).abs() < 1e-12
                            && height.abs() < 1e-14
                            && f.result.hits.len() == 1
                            && f.result.hits.iter().all(|h| {
                                let w = h.site.point;
                                let n = f.paths[0].at(at).rotation * vector(w.n_a);
                                let p = path.at(at) * vector(b);
                                let relative =
                                    f.paths[1].velocity_at(at, p) - f.paths[0].velocity_at(at, p);
                                h.at == at
                                    && h.site.raw == [Raw(0); 2]
                                    && h.leaves == [Merged(0); 2]
                                    && w.local[moving].distance(b) < 1e-12
                                    && w.local[1 - moving].distance(a) < 1e-12
                                    && relative.dot(n) < 0.
                                    && w.gap.abs() < 1e-14
                            })
                    }
                };
                eprintln!(
                    "opp id={id} reverse={reverse} start={start:?} end={end:?} expected={expect} root={root:?} actual={result:?} count={} ok={ok} sites={:?}",
                    f.result.hits.len(),
                    f.result
                        .hits
                        .iter()
                        .map(|h| (h.site.raw, h.site.point.local, h.site.point.gap))
                        .collect::<Vec<_>>()
                );
                if !ok {
                    failures.push((id, reverse, start, end, result));
                }
            }
            f.paths[moving].linear = Vector::Z;
            assert_eq!(f.query(time, 2. * H, &()), Frontier::Clear);
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn clipped_edges_distinguish_a_hole_from_an_internal_seam_and_a_sliding_exit() {
    let mut errors = Vec::new();
    let root = H * 0.5;
    let angle = 0.025;
    for reverse in [false, true] {
        for (label, exit, speed, mask, expected) in [
            ("opening", 0., -1., None, Some(0.25)),
            ("seam", 0., -1., None, Some(0.)),
            ("slide", 0.5, -1., None, None),
            ("slide-away", -0.5, -1., None, None),
            ("leaving", 0., 1., None, None),
            ("stationary", 0., 0., None, None),
            ("masked", 0., -1., Some(1.5), None),
            ("allowed", 0., -1., Some(0.125), Some(0.25)),
            ("cropped", 0., -1., Some(0.375), Some(0.375)),
        ] {
            let mut f = Fixture::default();
            let floor = usize::from(reverse);
            let plate = 1 - floor;
            let fixed = block([0.25, -0.25, -0.2], [0.75, 0.25, 0.]);
            let left_end = if label == "seam" { 0.25 } else { -0.25 };
            let left = block([-0.5, -0.5, -0.2], [left_end, 0.5, 0.]);
            let blade = block([0., 0., 0.], [1., 0.125, 0.125]);
            let pivot = Vector::X * 0.75;
            let rotation = Rotation::from_scaled_axis(Vector::Y * angle)
                * Rotation::from_scaled_axis(Vector::X * 0.35);
            let origin = pivot - rotation * pivot;
            let mut pair = [
                (RigidBodyBuilder::fixed(), vec![fixed, left]),
                (mover(origin, Vector::Y * (exit / root)), vec![blade]),
            ];
            if reverse {
                pair.reverse();
            }
            for (i, (builder, shapes)) in pair.into_iter().enumerate() {
                let h = f.add(builder, shapes);
                f.world
                    .colliders
                    .index_mut_internal(h)
                    .flags
                    .filter_contacts = mask.is_some() && i == floor;
            }
            let moving = &mut f.paths[plate];
            moving.pose = Pose::from_parts(origin, rotation);
            moving.angular = Vector::Y * (angle / root * speed);
            moving.local_com = pivot;
            let motion = *moving;
            let mount = mask.map(|limit| Mount {
                parent: floor,
                head: Bounds {
                    min: DVec3::splat(-1.),
                    max: DVec3::new(limit, 1., 1.),
                },
            });
            let hooks: &dyn PhysicsHooks = if let Some(ref m) = mount { m } else { &() };
            let height = |t: f64, x: f64| {
                let pose = motion.at(t);
                let u = pose.rotation * Vector::X;
                let s = (x - pose.translation.x) / u.x;
                assert!(s > 0. && s < 1.);
                (pose * (Vector::X * s)).z
            };
            assert!(height(0., 0.25) > 0.);
            assert!(height(0., 0.75).abs() < 1e-15);
            if speed < 0. {
                assert!(height(root - 1e-9, 0.25) > 0. && height(root + 1e-9, 0.25) < 0.);
                if exit != 0. {
                    let pose = motion.at(root);
                    for y in [0., 0.125] {
                        for z in [0., 0.125] {
                            let p = pose * Vector::new(0.25, y, z);
                            assert!(p.y.abs() > 0.25);
                        }
                    }
                }
            }
            for (start, end) in [(0., root - 1e-9), (0., H), (root - 1e-9, H)] {
                let result = f.query(start, end, hooks);
                let target = expected.filter(|_| end > root);
                let ok = match (result, target) {
                    (Frontier::Clear, None) => f.result.hits.is_empty(),
                    (Frontier::Hit { at }, Some(x)) => {
                        let w = DVec3::X * x;
                        (at - root).abs() < 1e-12
                            && f.result.hits.len() == 1
                            && f.result.hits.iter().all(|h| {
                                let site = h.site.point;
                                let p = motion.at(at) * vector(site.local[plate]);
                                h.site.raw[floor] == Raw(usize::from(label == "seam"))
                                    && h.site.raw[plate] == Raw(0)
                                    && site.local[floor].distance(w) < 1e-12
                                    && site.local[plate].distance(w) < 1e-12
                                    && vec3(p).distance(w) < 1e-12
                                    && (motion.at(start) * vector(site.local[plate])).z > 0.
                                    && motion.velocity_at(at, p).z < 0.
                            })
                    }
                    _ => false,
                };
                eprintln!(
                    "cut-control label={label} order={reverse} start={start:?} end={end:?} expected={target:?} actual={result:?} hits={:?} ok={ok}",
                    f.result
                        .hits
                        .iter()
                        .map(|h| (h.site.raw, h.site.point.local, h.site.point.feature))
                        .collect::<Vec<_>>()
                );
                if !ok {
                    errors.push((label, reverse, start, end, result));
                }
            }
        }
    }
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn common_sweep_validation_precedes_clear_and_uses_only_enabled_proxies() {
    let mut f = Fixture::default();
    assert_eq!(f.query(0., H, &()), Frontier::Clear);
    for i in 0..3 {
        f.add(
            mover(Vector::X * (2 - i) as f64, -Vector::ZERO),
            [centered([0.75; 3])],
        );
    }
    let h = f.add(mover(-Vector::X, Vector::ZERO), [centered([0.75; 3])]);
    let original = f.paths[3];
    let refine = Frontier::Refine { safe: 0., upper: H };
    for broken in [
        Drift {
            body: RigidBodyHandle::invalid(),
            ..original
        },
        Drift {
            time: f64::NAN,
            ..original
        },
        Drift {
            time: H,
            ..original
        },
        Drift {
            local_com: Vector::splat(f64::INFINITY),
            ..original
        },
        Drift {
            linear: Vector::new(f64::INFINITY, 0., 0.),
            ..original
        },
    ] {
        f.paths[3] = broken;
        f.world.colliders.index_mut_internal(h).set_enabled(false);
        assert_eq!(f.query(0., H, &()), Frontier::Clear);
        assert_eq!(f.world.ccd_solver.proxies.len(), 3);
        f.world.colliders.index_mut_internal(h).set_enabled(true);
        assert_eq!(f.query(0., H, &()), refine);
        assert_eq!(f.query(H, H, &()), Frontier::Clear);
    }
    f.paths.pop();
    assert_eq!(f.query(0., H, &()), refine);
    f.paths.push(original);
    f.world.colliders.index_mut_internal(h).geometry = None;
    assert_eq!(f.query(0., H, &()), refine);
}

#[test]
fn common_sweep_rechecks_remainder_and_preserves_sensor_and_hit_order() {
    let mut f = Fixture::default();
    f.add(
        mover(Vector::ZERO, Vector::X),
        [centered([0.0625, 0.5, 0.5])],
    );
    let sensor = f.add(
        RigidBodyBuilder::fixed().translation(0.5 * Vector::X),
        [centered([0.0625, 1., 1.])],
    );
    f.world.colliders.index_mut_internal(sensor).coll_type =
        crate::solver::kernel::geometry::ColliderType::Sensor;
    let mut sleeper = mover(Vector::new(0.75, 0.25, 0.), Vector::ZERO);
    sleeper.sleeping = true;
    let a = f.add(sleeper, [centered([0.0625, 0.125, 1.])]);
    let b = f.add(
        RigidBodyBuilder::new(RigidBodyType::KinematicVelocityBased)
            .translation(Vector::new(0.75, -0.25, 0.)),
        [centered([0.0625, 0.125, 1.])],
    );
    f.hit(0., 1., &(), 0.625);
    let expected = f.result.clone();
    assert_eq!(expected.sensors.len(), 1);
    assert_eq!(expected.sensors[0].colliders[1], sensor);
    assert_eq!(expected.sensors[0].at, 0.375);
    assert_eq!(
        expected
            .hits
            .chunk_by(|left, right| left.colliders == right.colliders)
            .map(|group| group[0].colliders[1])
            .collect::<Vec<_>>(),
        [a, b]
    );
    let moving = f.paths[0];
    f.paths[0] = Drift {
        time: 0.25,
        pose: moving.at(0.25),
        linear: -Vector::ZERO,
        ..moving
    };
    f.world.ccd_solver.scratch.pending = Some((0.25, 0.5));
    assert_eq!(f.query(0.25, 1., &()), Frontier::Clear);
    assert!(f.result.hits.is_empty() && f.result.sensors.is_empty());
    assert!(f.world.ccd_solver.scratch.pending.is_none());
    f.paths[0].linear = Vector::X;
    f.hit(0.25, 1., &(), 0.625);
    assert_eq!(f.result.hits, expected.hits);
    assert_eq!(f.result.sensors, expected.sensors);
    assert!(f.world.bodies[f.paths[2].body].is_sleeping());
}

#[test]
fn common_sweep_equal_spin_is_not_translation_and_small_differences_still_sort() {
    let mut f = Fixture::default();
    let speed = 10. * PI;
    let angle = PI / 12.;
    let separation = 7.93;
    for x in [separation, 0.] {
        f.add(rod(-angle, speed, x), [centered([4., 0.01, 0.01])]);
    }
    f.hit(
        0.,
        4. * H,
        &(),
        (angle - (0.02 / separation).asin()) / speed,
    );
    for (velocity, spin) in [(80_f64.next_up(), 0.), (80., 1e-14)] {
        let mut f = Fixture::default();
        f.add(
            mover(4. * Vector::X, 80. * Vector::X),
            [centered([0.25; 3])],
        );
        f.add(
            mover(Vector::ZERO, velocity * Vector::X),
            [centered([0.25; 3])],
        );
        f.paths[1].angular = Vector::Z * spin;
        assert_eq!(f.query(0., H, &()), Frontier::Clear);
        assert_eq!(f.world.ccd_solver.proxies[0].slot, 1);
    }
}

#[test]
fn common_sweep_sparse_convoy_and_split_windows() {
    for (label, count, speed) in [
        ("sparse", 10000, 0.),
        ("convoy", 10000, 80.),
        ("split", 8192, 80.),
    ] {
        let mut f = Fixture::default();
        let cube: Arc<[Leaf]> = [centered([0.375; 3])].into();
        for i in 0..count {
            let x = (i % 100) as f64 * 4.;
            let y = (i / 100) as f64 * 4.;
            let v = if label == "split" && i == 0 {
                79.
            } else {
                speed
            };
            f.add(mover(Vector::new(x, y, 0.), Vector::X * v), cube.clone());
        }
        for i in 0..4 {
            assert_eq!(
                f.query(i as f64 * H, (i + 1) as f64 * H, &()),
                Frontier::Clear
            );
            assert!(f.result.hits.is_empty() && f.result.sensors.is_empty());
            let proxies = &f.world.ccd_solver.proxies;
            assert_eq!(proxies.len(), count);
            let input_order = proxies.iter().enumerate().all(|(slot, p)| p.slot == slot);
            if label == "split" {
                assert!(!input_order);
            }
            eprintln!("common-sweep {label} window={i} proxies={count} input_order={input_order}");
        }
    }
}

fn assert_preserved_sweep_order(speed: f64) {
    let mut f = Fixture::default();
    let shape: Arc<[Leaf]> = [centered([0.375; 3])].into();
    for i in 0..10000 {
        let p = Vector::new((i % 100) as f64 * 4., (i / 100) as f64 * 4., 0.);
        f.add(mover(p, Vector::X * speed), shape.clone());
    }
    let mut direct = [false; 4];
    for (i, observed) in direct.iter_mut().enumerate() {
        assert_eq!(
            f.query(i as f64 * H, (i + 1) as f64 * H, &()),
            Frontier::Clear
        );
        assert!(f.result.hits.is_empty() && f.result.sensors.is_empty());
        let proxies = &f.world.ccd_solver.proxies;
        assert_eq!(proxies.len(), 10000);
        *observed = proxies.iter().enumerate().all(|(slot, p)| slot == p.slot)
            && proxies[99].bounds.min.x > proxies[100].bounds.min.x;
        eprintln!("sweep-direct speed={speed} window={i} input_order_with_inversion={observed}");
    }
    assert_eq!(direct, [true; 4]);
}

#[test]
fn common_sweep_direct_sparse() {
    assert_preserved_sweep_order(0.);
}

#[test]
fn common_sweep_direct_convoy() {
    assert_preserved_sweep_order(80.);
}

#[test]
fn common_sweep_direct_hooks_and_sort_switch_with_one_ulp() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Probe(AtomicUsize);
    impl PhysicsHooks for Probe {
        fn exclusion(&self, slots: [usize; 2]) -> Option<Exclusion> {
            assert_eq!(slots, [0, 1]);
            self.0.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
    let probe = Probe(AtomicUsize::new(0));
    let mut f = Fixture::default();
    let right = f.add(mover(Vector::X, Vector::X * 80.), [centered([0.5; 3])]);
    f.world
        .colliders
        .index_mut_internal(right)
        .flags
        .filter_contacts = true;
    f.add(mover(Vector::ZERO, Vector::X * 80.), [centered([0.5; 3])]);
    let disabled = f.add(mover(Vector::ZERO, -Vector::X), [centered([0.5; 3])]);
    f.world
        .colliders
        .index_mut_internal(disabled)
        .set_enabled(false);
    let mut first = Vec::new();
    for (speed, calls) in [(80., 0), (80_f64.next_up(), 1), (80., 0)] {
        f.paths[0].linear.x = speed;
        assert_eq!(f.query(0., H, &probe), Frontier::Clear);
        assert!(f.result.hits.is_empty() && f.result.sensors.is_empty());
        let proxies = &f.world.ccd_solver.proxies;
        assert_eq!(proxies.len(), 2);
        assert!(proxies[0].bounds.intersects(proxies[1].bounds));
        let actual = probe.0.swap(0, Ordering::Relaxed);
        assert_eq!(actual, calls);
        first.push(proxies[0].slot);
        eprintln!(
            "sweep-hooks speed={speed:?} calls={actual} first={}",
            proxies[0].slot
        );
    }
    assert_eq!(first, [0, 1, 0]);
}

#[test]
fn swept_leaves_pass_through_an_open_slot_and_hit_the_exposed_face() {
    let panel = |lo, hi| block([lo, -1., -0.125], [hi, 1., 0.]);
    let wall = [panel(-1., -0.25), panel(0.25, 1.)];
    let dt = 1. / 60.;
    for shape in [
        vec![centered([0.125; 3])],
        vec![
            block([-0.125; 3], [0., 0.125, 0.125]),
            block([0., -0.125, -0.125], [0.125; 3]),
        ],
    ] {
        for x in [0., -0.5, 0.5] {
            let mut fixture = Fixture::default();
            fixture.add(RigidBodyBuilder::fixed(), wall.clone());
            fixture.add(
                mover(Vector::new(x, 0., 1.), -Vector::Z * (2. / dt)),
                shape.clone(),
            );
            if x == 0. {
                assert_eq!(fixture.query(0., dt, &()), Frontier::Clear);
                assert!(fixture.result.hits.is_empty());
            } else {
                fixture.hit(0., dt, &(), (1. - 0.125) * dt / 2.);
            }
        }
    }
}
