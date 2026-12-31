use super::{NarrowPhase, PAIR_HINT_COUNT_MASK};
use crate::{
    Collider,
    broad_phase::Aabb,
    geometry::{
        boundary::Raw,
        contact::{BoundGeometry, Exclusion, Housing},
    },
    solver::kernel::{
        ColliderBuilder, PhysicsPipeline, Pose, RigidBodyBuilder, State, Vector,
        dynamics::{RigidBodySet, solver::solver_contact_graph::GraphPos},
        geometry::{ColliderSet, CollisionEvent, ContactPair, PairEventStatus},
        pipeline::{ActiveEvents, EventHandler, PhysicsHooks},
    },
};
use glam::DVec3;
use std::sync::Mutex;

#[test]
fn driven_face_requires_both_impact_anchors_a_matching_normal_and_area() {
    use super::surface::matches_face;
    use crate::{Pose, geometry::contact::Witness};
    let pose = Pose {
        translation: DVec3::Z,
        rotation: glam::DQuat::from_rotation_x(0.01),
    };
    let raw = [DVec3::ZERO, DVec3::X, DVec3::Y].map(|offset| {
        let p = 0.5 * DVec3::Z + offset;
        let gap = offset.y * 0.01;
        Witness {
            local: [p, pose.local(p + gap * DVec3::Z)],
            gap,
            n_a: DVec3::Z,
            feature: [None; 2],
        }
    });
    let hit = raw[0];
    assert!(matches_face(&raw, hit, false, pose));
    let mut reversed = hit;
    reversed.local.swap(0, 1);
    reversed.n_a = pose.rotation.conjugate() * -hit.n_a;
    assert!(matches_face(&raw, reversed, true, pose));
    for i in 0..2 {
        let mut wrong = hit;
        wrong.local[i].x += 0.001;
        assert!(!matches_face(&raw, wrong, false, pose));
    }
    assert!(!matches_face(
        &raw,
        Witness {
            n_a: DVec3::Y,
            ..hit
        },
        false,
        pose
    ));
    assert!(!matches_face(&raw, raw[2], false, pose));
    assert!(!matches_face(&[hit, raw[1], raw[1]], hit, false, pose));
}

#[test]
fn a_driven_hit_can_retain_only_the_receivers_fixed_support() {
    use super::pair_update::Retention;
    use crate::solver::kernel::RigidBodyType;

    let mut bodies = RigidBodySet::default();
    let grip = bodies.insert(RigidBodyBuilder::dynamic());
    let load = bodies.insert(RigidBodyBuilder::dynamic());
    let third = bodies.insert(RigidBodyBuilder::dynamic());
    let ground = bodies.insert(RigidBodyBuilder::fixed());
    let platform = bodies.insert(RigidBodyBuilder::new(RigidBodyType::KinematicVelocityBased));
    bodies.index_mut_internal(grip).driven = true;
    for hit in [[grip, load], [load, grip]] {
        let contacts = [hit, [load, third], [third, ground]];
        let scope = Retention::impact(0.002, 0.0005, &bodies, contacts.into_iter());
        for (a, b, gap) in [
            (grip, load, 0.002),
            (ground, load, 0.0005),
            (load, third, 0.),
            (load, platform, 0.),
            (third, ground, 0.),
        ] {
            for pair in [[Some(a), Some(b)], [Some(b), Some(a)]] {
                assert_eq!(scope.distance(&bodies, pair, 0., &[]), gap);
                assert_eq!(scope.distance(&bodies, pair, 0.1, &[]), 0.);
            }
        }
    }
    let floor = [Some(load), Some(ground)];
    let next = Retention::impact(0.002, 0.0005, &bodies, [[load, ground]].into_iter());
    assert_eq!(next.distance(&bodies, floor, 0., &[]), 0.);
    let zero = Retention::impact(0., 0.0005, &bodies, [[grip, load]].into_iter());
    assert_eq!(zero.distance(&bodies, floor, 0., &[]), 0.);
}

#[test]
fn transfer_cannot_cross_an_excluded_bridge_between_opposite_quadrants() {
    use crate::{
        Pose,
        broad_phase::LocalTree,
        geometry::{
            boundary::View,
            contact::{PairView, Response, RowKey, Site, Witness},
            convex, patch,
        },
        solver::kernel::geometry::persistence::{Seed, SolvedSite, transfer},
    };
    let zero = DVec3::ZERO;
    let z = DVec3::Z;
    let base = LocalTree::new(
        [
            Collider::cuboid(-DVec3::ONE, zero),
            Collider::cuboid(-z, DVec3::ONE - z),
            Collider::cuboid(DVec3::new(0., -1., -0.5), DVec3::X),
        ]
        .into(),
    );
    let load = Collider::cuboid(zero, DVec3::ONE);
    let seed = Seed {
        loaded: true,
        normal: 2.,
        tangent_world: DVec3::X * 0.3,
        #[cfg(feature = "avbd")]
        memory: Default::default(),
    };
    let p = DVec3::new(0.01, 0.01, 0.);
    let mut failures = 0;
    for parent in 0..=1 {
        let mut sides = [View::Tree(&base), View::One(&load)];
        let mut poses = [
            Pose::IDENTITY,
            Pose {
                translation: p,
                ..Pose::IDENTITY
            },
        ];
        sides.swap(0, parent);
        poses.swap(0, parent);
        let pair = PairView::new(sides, poses, Response(0));
        let row = |index, at| {
            let mut raw = [Raw(index), Raw(0)];
            let mut local = [at, zero];
            let mut normals = [z, -z];
            raw.swap(0, parent);
            local.swap(0, parent);
            normals.swap(0, parent);
            let feature =
                std::array::from_fn(|i| convex::feature(pair.sides[i].raw(raw[i]), local[i]));
            let point = Witness {
                local,
                n_a: normals[0],
                gap: 0.,
                feature,
            };
            RowKey {
                normals,
                site: Site {
                    point,
                    raw,
                    source: [None; 2],
                },
                response: pair.response,
            }
        };
        let old = SolvedSite {
            key: row(0, -p),
            seed,
        };
        let next = [row(1, p)];
        let mask = Exclusion {
            parent,
            housing: Housing::Raw(Raw(2)),
            head_local: Aabb {
                min: zero,
                max: DVec3::ONE,
            },
        };
        for blocked in [false, true] {
            let mut out = [Seed::default()];
            transfer(
                [old.projected(pair.b_in_a)],
                &next,
                |a, b| patch::compatible(&pair, blocked.then_some(&mask), a, b),
                &mut out,
            );
            eprintln!("parent={parent} blocked={blocked} seed={:?}", out[0]);
            failures += usize::from(out[0] != if blocked { Seed::default() } else { seed });
        }
    }
    assert_eq!(failures, 0);
}

struct Mask(bool);

impl PhysicsHooks for Mask {
    fn exclusion(&self, slots: [usize; 2]) -> Option<Exclusion> {
        self.0.then_some(Exclusion {
            parent: usize::from(slots[0] != 0),
            housing: Housing::Raw(Raw(0)),
            head_local: Aabb {
                min: -DVec3::ONE,
                max: DVec3::ONE,
            },
        })
    }
}

#[test]
fn masked_cone_uses_the_allowed_edge_not_the_covered_endpoint() {
    use crate::solver::kernel::{
        MassProperties,
        pipeline::toi::{Clock, SolveSelection, SolvedPass},
    };

    #[derive(Clone, Copy, Debug)]
    enum Domain {
        Whole,
        Masked,
        Cut,
        Hidden,
    }

    struct Clip {
        parent: usize,
        domain: Domain,
    }
    impl PhysicsHooks for Clip {
        fn exclusion(&self, slots: [usize; 2]) -> Option<Exclusion> {
            let z = match self.domain {
                Domain::Whole | Domain::Cut => return None,
                Domain::Masked => 0.,
                Domain::Hidden => 1.,
            };
            Some(Exclusion {
                parent: usize::from(slots[0] != self.parent),
                housing: Housing::Raw(Raw(0)),
                head_local: Aabb {
                    min: -DVec3::ONE,
                    max: DVec3::new(1., 1., z),
                },
            })
        }
    }

    let mut failures = Vec::new();
    for parent in 0..=1 {
        for vy in [1., -3.5] {
            for domain in [Domain::Whole, Domain::Masked, Domain::Cut, Domain::Hidden] {
                let hooks = Clip { parent, domain };
                let mut state = State::default();
                let h = 1. / 240.;
                state.integration_parameters.dt = h;
                state.integration_parameters.num_solver_iterations = 1;
                state.integration_parameters.contact_recycling = false;
                state.integration_parameters.contact_clustering = false;
                let mut order = Vec::new();
                let v = Vector::new(-1., vy, 0.);
                for slot in 0..=1 {
                    let child = slot != parent;
                    let cut = child && matches!(domain, Domain::Cut);
                    let body = if child {
                        RigidBodyBuilder::dynamic()
                            .translation(Vector::new(1., 1., 0.25))
                            .linvel(v)
                    } else {
                        RigidBodyBuilder::fixed()
                    };
                    let z = if cut { 0.25 } else { 0.5 };
                    let mut builder = ColliderBuilder::cuboid(0.5, 0.5, z)
                        .density(0.)
                        .friction(0.)
                        .position(Pose::from_translation((0.5 - z) * Vector::Z));
                    builder.filter_contacts = child;
                    let (body, collider) =
                        state.insert(body.binding(slot as u64 + 1, slot), builder);
                    let min = DVec3::new(-0.5, -0.5, if cut { 0. } else { -0.5 });
                    state.colliders.index_mut_internal(collider).geometry = Some(
                        BoundGeometry::One([Collider::cuboid(min, DVec3::splat(0.5))].into()),
                    );
                    if child {
                        state.bodies[body].set_additional_mass_properties(
                            MassProperties::new(Vector::ZERO, 1., Vector::splat(1. / 6.)),
                            true,
                        );
                        state.bodies[body].set_angvel(-8. * Vector::X, true);
                    }
                    order.push(body);
                }
                let mut pipeline = PhysicsPipeline::new();
                let mut clock = Clock::default();
                clock.begin(&state, &order, 0., 0.);
                let selection = pipeline
                    .initial_due(&mut state, &hooks, &mut clock)
                    .unwrap_or_else(SolveSelection::kick);
                let mut pass = SolvedPass::new(selection.phase, clock.window(h));
                pipeline
                    .step_pass(&mut state, &hooks, &mut clock, &selection, &mut pass)
                    .unwrap();
                let child = &state.bodies[order[1 - parent]];
                let dv = child.linvel() - v;
                let rows: Vec<_> = state
                    .narrow_phase
                    .contact_pairs()
                    .flat_map(|pair| {
                        pair.solver_manifolds().iter().flat_map(|m| {
                            m.data.solver_contacts.iter().map(|row| {
                                let p = &m.points[row.contact_indices()[0] as usize];
                                (m.data.normal, p.local_p1, p.local_p2, p.data.impulse)
                            })
                        })
                    })
                    .collect();
                let j: f64 = rows.iter().map(|r| r.3).sum();
                let entered = match domain {
                    Domain::Whole => true,
                    Domain::Masked | Domain::Cut => vy < 0.,
                    Domain::Hidden => false,
                };
                eprintln!(
                    "cone parent={parent} vy={vy} domain={domain:?} phase={:?} J={j} dv={dv:?} rows={rows:?}",
                    selection.phase
                );
                if pass.rows.len() != rows.len()
                    || !j.is_finite()
                    || (j > 0.) != entered
                    || (dv.length() > 0.) != entered
                {
                    failures.push((parent, vy, domain, j));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[derive(Default)]
struct Events {
    starts: Mutex<Vec<bool>>,
    first_over: Mutex<Vec<bool>>,
}

impl EventHandler for Events {
    fn handle_collision_event(
        &self,
        _: &RigidBodySet,
        _: &ColliderSet,
        event: CollisionEvent,
        _: Option<&ContactPair>,
    ) {
        self.starts
            .lock()
            .unwrap()
            .push(matches!(event, CollisionEvent::Started(..)));
    }

    fn handle_contact_force_event(
        &self,
        dt: f64,
        _: &RigidBodySet,
        _: &ColliderSet,
        pair: &ContactPair,
        force: f64,
    ) {
        let mut impulse = 0.;
        for m in pair.solver_manifolds() {
            assert!(m.data.graph_pos.is_some());
            for c in &m.data.solver_contacts {
                impulse += m.points[c.contact_indices()[0] as usize].data.impulse;
            }
        }
        assert!(impulse > 0.);
        assert!((force * dt - impulse).abs() < 1e-12);
        assert!((pair.total_impulse().length() - impulse).abs() < 1e-12);
        let (peak, normal) = pair.max_impulse();
        assert_eq!(peak, impulse);
        assert_eq!(pair.total_impulse(), normal * peak);
        let first = !pair
            .event_status
            .contains(PairEventStatus::INITIAL_FORCE_THRESHOLD_EVENT_EMITTED);
        self.first_over.lock().unwrap().push(first);
    }
}

fn check_graph(narrow: &NarrowPhase, expected: usize) {
    assert_eq!(narrow.solver_contact_graph.len(), expected);
    let mut counted = 0;
    for (edge, pair) in narrow.contact_pairs().enumerate() {
        let active = pair
            .solver_manifolds()
            .iter()
            .filter(|m| !m.data.solver_contacts.is_empty())
            .count();
        assert_eq!(
            usize::from(narrow.pair_solver_hints[edge] & PAIR_HINT_COUNT_MASK),
            active
        );
        assert_eq!(pair.has_any_active_contact(), active > 0);
        counted += active;
    }
    assert_eq!(counted, expected);
    let edges = &narrow.contact_graph.graph.edges;
    for (bucket, entries) in narrow.solver_contact_graph.buckets() {
        for (slot, reference) in entries.iter().enumerate() {
            let pair = &edges[reference.edge as usize].weight;
            let m = &pair.solver_manifolds()[reference.manifold as usize];
            assert_eq!(
                m.data.graph_pos,
                GraphPos::new(u16::from(bucket), slot as u32)
            );
            assert!(!m.data.solver_contacts.is_empty());
            for c in &m.data.solver_contacts {
                let index = c.contact_indices()[0] as usize;
                assert!(index < 255 && index < m.points.len());
                assert!(m.points[index].data.impulse.is_finite());
            }
        }
    }
}

#[test]
fn force_lifetime_survives_empty_derived_rows_without_retaining_load() {
    for collisions in [false, true] {
        let mut state = State::default();
        let p = &mut state.integration_parameters;
        p.dt = 1. / 240.;
        p.num_solver_iterations = 1;
        p.contact_recycling = false;
        p.contact_clustering = false;
        let mut ground = ColliderBuilder::cuboid(0.5, 0.5, 0.5);
        ground.active_events = ActiveEvents::CONTACT_FORCE_EVENTS;
        if collisions {
            ground.active_events |= ActiveEvents::COLLISION_EVENTS;
        }
        let (_, a) = state.insert(RigidBodyBuilder::fixed().binding(1, 0), ground);
        let mut cube = ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.);
        cube.filter_contacts = true;
        let (body, b) = state.insert(RigidBodyBuilder::dynamic().binding(2, 1), cube);
        let half = DVec3::splat(0.5);
        for id in [a, b] {
            state.colliders.index_mut_internal(id).geometry =
                Some(BoundGeometry::One([Collider::cuboid(-half, half)].into()));
        }
        let mut pipeline = PhysicsPipeline::new();
        pipeline.set_diagnostics(false, true);
        let events = Events::default();
        for (step, mask) in [false, false, true, true, false, false]
            .into_iter()
            .enumerate()
        {
            let rb = &mut state.bodies[body];
            rb.set_position(Pose::from_translation(Vector::Z), true);
            rb.set_linvel(-Vector::Z, true);
            rb.set_angvel(Vector::ZERO, true);
            pipeline.step_with_events(&mut state, &Mask(mask), &events);
            let narrow = &state.narrow_phase;
            check_graph(narrow, usize::from(!mask));
            assert_eq!(narrow.contact_pairs().count(), 1);
            let pair = narrow.contact_pairs().next().unwrap();
            assert_eq!(
                pair.contacts.derived.is_some(),
                mask,
                "step {step}: {:?}",
                pair.contacts
                    .manifolds
                    .as_slice()
                    .iter()
                    .map(|m| {
                        (
                            m.local_n1,
                            m.points
                                .iter()
                                .map(|p| (p.local_p1, p.local_p2, p.dist))
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect::<Vec<_>>()
            );
            assert!(!pair.contacts.manifolds.as_slice().is_empty());
            assert_eq!(pipeline.seeds().count(), if mask { 0 } else { 4 });
            if mask {
                assert!(pair.solver_manifolds().is_empty());
                assert_eq!(pair.total_impulse_magnitude(), 0.);
                assert_eq!(pair.total_impulse(), Vector::ZERO);
                assert_eq!(pair.max_impulse(), (0., Vector::ZERO));
                assert!(pair.find_deepest_contact().is_none());
                assert!(narrow.force_event_pairs.is_empty());
            } else {
                let impulse = pair.total_impulse_magnitude();
                assert!((state.bodies[body].linvel().z + 1. - impulse).abs() < 1e-12);
                if step == 0 || step == 4 {
                    assert!(
                        pipeline
                            .seeds()
                            .all(|(_, _, _, j, t)| j == 0. && t == Vector::ZERO)
                    );
                }
            }
        }
        assert_eq!(
            events.first_over.into_inner().unwrap(),
            [true, false, true, false]
        );
        assert_eq!(
            events.starts.into_inner().unwrap(),
            if collisions {
                vec![true, false, true]
            } else {
                vec![]
            }
        );
    }
}

#[test]
fn only_the_entering_row_can_trigger_impact_on_a_partly_renewed_face() {
    use crate::solver::kernel::pipeline::toi::{Clock, Phase, SolveSelection, SolvedPass};
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Prior {
        Missing,
        Unloaded,
        Loaded,
    }

    let eps = 1e-10;
    let h = 1. / 256.;
    let mut failures = Vec::new();
    for reverse in [false, true] {
        for (prior, right) in [
            (Prior::Missing, eps),
            (Prior::Missing, 0.),
            (Prior::Missing, -eps),
            (Prior::Unloaded, -eps),
            (Prior::Loaded, -eps),
        ] {
            let mut state = State::default();
            let p = &mut state.integration_parameters;
            p.dt = h;
            p.num_solver_iterations = 1;
            p.contact_clustering = false;
            p.contact_recycling = false;
            let mut pipeline = PhysicsPipeline::new();
            let half = DVec3::splat(0.5);
            let order = [0, 1].map(|slot| {
                let top = (slot == 1) != reverse;
                let z = if top { 1. } else { 0. };
                let (id, co) = state.insert(
                    RigidBodyBuilder::dynamic()
                        .binding(1 + slot as u64, slot)
                        .translation(z * Vector::Z),
                    ColliderBuilder::cuboid(0.5, 0.5, 0.5)
                        .density(1.)
                        .friction(0.),
                );
                state.colliders.index_mut_internal(co).geometry =
                    Some(BoundGeometry::One([Collider::cuboid(-half, half)].into()));
                state.bodies[id].add_force((if top { -8. } else { 8. }) * Vector::Z, true);
                id
            });
            let mut clock = Clock::default();
            // 只取实解载荷，保持材料锚和面法线不经历漂移。
            clock.begin(&state, &order, 0., 0.);
            assert!(pipeline.initial_due(&mut state, &(), &mut clock).is_none());
            let mut pass = SolvedPass::new(Phase::Kick, clock.window(h));
            pipeline
                .step_pass(
                    &mut state,
                    &(),
                    &mut clock,
                    &SolveSelection::kick(),
                    &mut pass,
                )
                .unwrap();
            let pair = &mut state.narrow_phase.contact_graph.graph.edges[0].weight;
            assert!(pair.contacts.derived.is_none());
            let m = &mut pair.solver_manifolds_mut()[0];
            assert_eq!(m.data.solver_contacts.len(), 4);
            let anchors = m
                .points
                .iter()
                .map(|p| [p.local_p1, p.local_p2])
                .collect::<Vec<_>>();
            // 换入时保留原始点的历史值，只有上一轮实际组行的点才有延续资格。
            m.data.solver_contacts.retain(|row| {
                let p = &mut m.points[row.contact_indices()[0] as usize];
                assert!(p.data.impulse > 0. && p.data.impulse.is_finite());
                if p.local_p1.x < 0. {
                    return true;
                }
                if prior == Prior::Unloaded {
                    p.data = Default::default();
                }
                prior != Prior::Missing
            });
            let [bottom, top] = [order[usize::from(reverse)], order[usize::from(!reverse)]];
            // 合成求解后的边界速度，外部改速本身会使承载资格失效。
            let left = -2. * eps;
            for id in [bottom, top] {
                let v = &mut state.bodies.index_mut_internal(id).vels;
                v.linvel = Vector::ZERO;
                v.angvel = Vector::ZERO;
            }
            let v = &mut state.bodies.index_mut_internal(top).vels;
            v.linvel.z = (left + right) / 2.;
            v.angvel.y = left - right;
            clock.begin(&state, &order, 0., h);
            let selection = pipeline.initial_due(&mut state, &(), &mut clock);
            let m = &state.narrow_phase.contact_graph.graph.edges[0]
                .weight
                .solver_manifolds()[0];
            assert_eq!(m.data.solver_contacts.len(), 4);
            for row in &m.data.solver_contacts {
                let p = &m.points[row.contact_indices()[0] as usize];
                assert!(anchors.contains(&[p.local_p1, p.local_p2]));
                let at =
                    state.bodies[m.data.rigid_body1.unwrap()].center_of_mass() + p.data.solver_dp1;
                let vn = (state.bodies[top].velocity_at_point(at)
                    - state.bodies[bottom].velocity_at_point(at))
                .z;
                let expected = if at.x < 0. { left } else { right };
                assert!((vn - expected).abs() < 1e-22);
            }
            let entering = prior != Prior::Loaded && right < 0.;
            if selection.is_some() != entering {
                failures.push((reverse, prior, right));
                continue;
            }
            let Some(selection) = selection else { continue };
            let before = [bottom, top].map(|id| state.bodies[id].linvel());
            pass.begin(Phase::Impact, clock.window(0.));
            pipeline
                .step_pass(&mut state, &(), &mut clock, &selection, &mut pass)
                .unwrap();
            assert_eq!(
                (
                    pass.rows.len(),
                    pass.window.external_dt,
                    pass.window.drift_dt
                ),
                (4, 0., 0.)
            );
            let m = &state.narrow_phase.contact_graph.graph.edges[0]
                .weight
                .solver_manifolds()[0];
            let mut j = [0.; 2];
            for row in &pass.rows {
                let p = &m.points[row.point as usize];
                j[usize::from(p.local_p1.x > 0.)] += p.data.impulse;
            }
            assert!(j[0] > 0. && j[1] > 0., "{j:?}");
            for (i, id) in [bottom, top].into_iter().enumerate() {
                let rb = &state.bodies[id];
                let dp = rb.mass() * (rb.linvel() - before[i]);
                let sign = if i == 0 { -1. } else { 1. };
                assert!((dp - sign * (j[0] + j[1]) * Vector::Z).length() < 1e-20);
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
