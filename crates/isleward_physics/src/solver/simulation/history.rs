use super::{Simulation, r};
use std::collections::HashSet;

#[derive(Default)]
struct Updates {
    owners: HashSet<r::ColliderHandle>,
    edges: Vec<[r::ColliderHandle; 2]>,
}

fn measured(s: &Simulation) -> Updates {
    let mut updates = Updates::default();
    for pair in s.world.narrow_phase.contact_pairs() {
        for _ in 0..pair.contacts.revision_updates {
            let endpoints = [pair.collider1, pair.collider2];
            updates.owners.extend(endpoints);
            updates.edges.push(endpoints);
        }
    }
    updates
}

#[cfg(test)]
mod tests {
    mod ledger;

    use super::super::{Report, Simulation, SmallStepConfig};
    use crate::{
        Body, BodyGeometry, BodyOf, Collider, DT, Mass, Pose, TreeBody,
        broad_phase::LocalTree,
        geometry::{
            Geometry,
            boundary::{Generation, GridKey, Raw, Revision, SourceKey, View},
        },
        solver::audit::StepAudit,
    };
    use glam::DVec3;

    const H: f64 = DT / 4.;

    fn simulation() -> Simulation {
        Simulation::new(SmallStepConfig {
            substeps: 1,
            ..Default::default()
        })
    }

    fn support(thickness: f64) -> Collider {
        Collider::cuboid(DVec3::new(-2., -2., -thickness), DVec3::new(2., 2., 0.))
    }

    fn remote(x: f64) -> Collider {
        Collider::cuboid(DVec3::new(x, -1., -1.), DVec3::new(x + 1., 1., 0.))
    }

    fn plate(one: bool) -> LocalTree {
        let mut pieces = vec![(10, 0, support(1.))];
        if !one {
            pieces.push((20, 0, remote(8.)));
        }
        Geometry::default().sourced_tree(GridKey(1), Revision::new(1), Generation(1), pieces, None)
    }

    fn scene(one: bool) -> [TreeBody; 2] {
        let half = DVec3::splat(0.5);
        let deck = TreeBody {
            id: 1,
            pose: Pose::IDENTITY,
            linear: DVec3::ZERO,
            angular: DVec3::ZERO,
            mass: Mass::default(),
            colliders: plate(one),
            prescribed: true,
            sleeping: false,
            gravity: DVec3::ZERO,
        };
        let load = TreeBody {
            id: 2,
            pose: Pose {
                translation: DVec3::Z * 0.5,
                ..Pose::IDENTITY
            },
            linear: DVec3::ZERO,
            angular: DVec3::ZERO,
            mass: Mass::cuboid(-half, half, 1.),
            colliders: Geometry::default().sourced_tree(
                GridKey(2),
                Revision::new(1),
                Generation(2),
                [(90, 0, Collider::cuboid(-half, half))],
                None,
            ),
            prescribed: false,
            sleeping: false,
            gravity: -9.81 * DVec3::Z,
        };
        [deck, load]
    }

    fn step(s: &mut Simulation, bodies: &mut [TreeBody; 2]) -> StepAudit {
        let mut audit = StepAudit::default();
        s.advance(bodies, H, &mut (), &mut Report::Audit(&mut audit))
            .unwrap();
        let mut actual = DVec3::ZERO;
        for substep in &audit.substeps {
            for r in &substep.rows {
                let j = r.net.normal * r.net.normal_impulse + r.net.friction_impulse;
                actual += if r.net.second == 2 { j } else { -j };
            }
        }
        let b = bodies.iter().find(|b| b.id == 2).unwrap();
        let initial = audit.substeps[0]
            .incoming
            .iter()
            .find(|b| b.id == 2)
            .unwrap();
        let measured = b.mass.kg * (b.linear - initial.linear - b.gravity * H);
        assert!(
            actual.distance(measured) < 1e-9,
            "J={actual:?}, measured={measured:?}"
        );
        audit
    }

    fn select(s: &mut Simulation, bodies: &[BodyOf<impl BodyGeometry>]) -> (usize, f64) {
        use super::r::pipeline::toi::Clock;
        s.sync(bodies, &()).unwrap();
        let mut clock = Clock::default();
        clock.begin(&s.world, &s.order, 0., H);
        let _ = s.pipeline.initial_due(&mut s.world, &(), &mut clock);
        let mut count = 0;
        let mut loaded = 0;
        let mut warm = 0.;
        for p in s.world.narrow_phase.contact_pairs() {
            for m in p.solver_manifolds() {
                for r in &m.data.solver_contacts {
                    let d = m.points[r.contact_indices()[0] as usize].data;
                    assert_eq!(d.impulse, 0.);
                    assert_eq!(d.tangent_impulse.norm_squared(), 0.);
                    assert!(!d.loaded);
                    count += 1;
                    loaded += usize::from(r.was_loaded());
                    warm += d.warmstart_impulse;
                }
            }
        }
        assert_eq!(count, 4);
        (loaded, warm)
    }

    #[test]
    fn only_a_live_contact_can_bridge_a_gap_within_retention() {
        for one in [true, false] {
            for retention_m in [0.001, 0.002] {
                let mut sim = Simulation::new(SmallStepConfig {
                    substeps: 1,
                    retention_m,
                    ..Default::default()
                });
                let mut bodies = scene(one);
                bodies[1].gravity = DVec3::ZERO;
                let near = retention_m - 1e-7;
                for (gap, active) in [
                    (near, false),
                    (0., true),
                    (near, true),
                    (near, false),
                    (0., true),
                    (near, true),
                    (retention_m + 1e-7, false),
                    (near, false),
                    (0., true),
                ] {
                    bodies[1].pose.translation.z = 0.5 + gap;
                    let audit = step(&mut sim, &mut bodies);
                    assert_eq!(!audit.substeps[0].rows.is_empty(), active, "{one} {gap}");
                    assert_eq!(bodies[1].linear, DVec3::ZERO);
                }
                bodies[1].pose.translation.z += near;
                bodies[0].colliders = plate(one);
                assert!(step(&mut sim, &mut bodies).substeps[0].rows.is_empty());
            }
        }
    }

    #[test]
    fn only_the_directly_pressed_neighbor_can_keep_a_separated_floor_contact() {
        for driven in [2, 3, 4] {
            let mut sim = simulation();
            let [deck, mut bottom] = scene(true);
            bottom.gravity = DVec3::ZERO;
            let above = |id| {
                let mut body = bottom.clone();
                body.id = id;
                body.pose.translation.z += (id - 2) as f64;
                body
            };
            let mut bodies = [deck, bottom.clone(), above(3), above(4)];
            for (gap, held, floor) in [
                (0., false, true),
                (0.001, true, true),
                (0.001, true, driven == 3),
                (0.001, false, false),
            ] {
                for b in &mut bodies[1..] {
                    b.pose.translation.z = 0.5 + (b.id - 2) as f64 + gap;
                }
                if held {
                    sim.mark_driven(driven);
                }
                let mut audit = StepAudit::default();
                sim.advance(&mut bodies, H, &mut (), &mut Report::Audit(&mut audit))
                    .unwrap();
                let rows = &audit.substeps[0].rows;
                let touches = |id| rows.iter().any(|r| r.net.first == id || r.net.second == id);
                assert!(touches(4));
                assert_eq!(touches(1), floor, "driven={driven}, gap={gap}, held={held}");
                assert!(bodies.iter().all(|b| b.linear == DVec3::ZERO));
            }
        }
    }

    #[test]
    fn drive_is_scoped_to_the_bound_body_and_one_tick_only() {
        let mut s = simulation();
        let mut bodies = scene(true);
        s.keep_awake(2);
        s.mark_driven(2);
        s.keep_awake(2);
        step(&mut s, &mut bodies);
        let h = s.order[1];
        assert!(s.world.bodies[h].driven);
        assert!(!s.world.bodies[s.order[0]].driven);
        bodies.reverse();
        s.keep_awake(2);
        step(&mut s, &mut bodies);
        assert_eq!(s.order[0], h);
        assert!(!s.world.bodies[h].driven);
        s.mark_driven(2);
        step(&mut s, &mut bodies);
        assert!(s.world.bodies[h].driven);
        step(&mut s, &mut bodies);
        assert!(!s.world.bodies[h].driven);
    }

    fn raw_pair() -> [Body; 2] {
        let half = DVec3::splat(1. / 16.);
        std::array::from_fn(|i| Body {
            id: 3 + i as u64,
            pose: Pose {
                translation: 30. * DVec3::Y + i as f64 * 0.125 * DVec3::Z,
                ..Pose::IDENTITY
            },
            linear: DVec3::ZERO,
            angular: DVec3::ZERO,
            mass: Mass::cuboid(-half, half, 1.),
            colliders: [Collider::cuboid(-half, half)].into(),
            prescribed: i == 0,
            sleeping: false,
            gravity: -9.81 * i as f64 * DVec3::Z,
        })
    }

    #[test]
    fn a_live_plain_contact_survives_switching_tables_without_a_rebind() {
        let mut s = Simulation::new(SmallStepConfig::default());
        let mut bodies = raw_pair();
        let mut audit = StepAudit::default();
        s.before_collect = Some(|slice, state, _| {
            let pair = state.narrow_phase.contact_pairs().next().unwrap();
            let plain = std::ptr::eq(pair.candidates(), pair.solver_manifolds());
            if slice <= 2 {
                assert_eq!(plain, slice < 2);
            }
            for m in pair.solver_manifolds() {
                assert!(m.data.graph_pos.is_some());
                for row in &m.data.solver_contacts {
                    let d = m.points[row.contact_indices()[0] as usize].data;
                    assert_eq!(
                        row.was_loaded(),
                        slice != 0,
                        "slice={slice} plain={plain} d={d:?}"
                    );
                }
            }
            if slice == 1 {
                // 主动施加近共面倾角，避免测试依赖迭代残差造成的横漂。
                let h = [pair.collider1, pair.collider2]
                    .map(|c| state.colliders[c].parent().unwrap())
                    .into_iter()
                    .find(|&h| state.bodies[h].is_dynamic())
                    .unwrap();
                let body = &mut state.bodies[h];
                let mut pose = *body.position();
                pose.rotation = super::r::Rotation::from_rotation_x(1e-10);
                body.set_position(pose, false);
            }
        });
        s.advance(
            &mut bodies,
            1. / 64.,
            &mut (),
            &mut Report::Audit(&mut audit),
        )
        .unwrap();
        for pass in audit.substeps.windows(2).take(3) {
            let prior: f64 = pass[0].rows.iter().map(|r| r.net.normal_impulse).sum();
            let current: f64 = pass[1].rows.iter().map(|r| r.seed_normal).sum();
            assert!(
                prior > 0. && (current - prior).abs() < 1e-10,
                "{prior} -> {current}"
            );
        }
    }

    #[test]
    fn equal_raw_boxes_reallocated_in_a_new_arc_start_cold() {
        for changed in [false, true] {
            let mut s = simulation();
            let mut bodies = raw_pair();
            let mut audit = StepAudit::default();
            s.advance(&mut bodies, H, &mut (), &mut Report::Audit(&mut audit))
                .unwrap();
            assert!(
                audit.substeps[0]
                    .rows
                    .iter()
                    .all(|r| r.net.normal_impulse > 0.)
            );
            if changed {
                bodies[0].colliders = bodies[0].colliders.to_vec().into();
            }
            let (count, warm) = select(&mut s, &bodies);
            assert_eq!(count, if changed { 0 } else { 4 });
            assert_eq!(warm > 0., !changed);
        }
    }

    fn sleep_loads(s: &mut Simulation, bodies: &mut [TreeBody]) {
        for b in bodies.iter_mut().filter(|b| !b.prescribed) {
            let handle = s.bindings[&b.id].handle;
            s.world.bodies[handle].sleep();
            b.linear = DVec3::ZERO;
            b.angular = DVec3::ZERO;
            b.sleeping = true;
        }
        s.advance(bodies, H, &mut (), &mut Report::Off).unwrap();
        assert!(bodies.iter().all(|b| b.prescribed || b.sleeping));
        assert!(s.impulses().is_empty());
    }

    #[test]
    fn a_loaded_face_keeps_its_kick_without_replaying_residual_velocity_as_impact() {
        let mut sim = simulation();
        let mut bodies = raw_pair();
        let mut audit = StepAudit::default();
        sim.advance(&mut bodies, H, &mut (), &mut Report::Audit(&mut audit))
            .unwrap();
        let impulse = audit.substeps[0]
            .rows
            .iter()
            .map(|r| r.net.normal_impulse)
            .sum::<f64>();
        assert!(impulse > 0.);
        let mut audit = StepAudit::default();
        sim.advance(&mut bodies, H, &mut (), &mut Report::Audit(&mut audit))
            .unwrap();
        let support = &audit.substeps[0];
        assert!(support.impact.is_none());
        assert_eq!(support.rows.len(), 4);
        let warm = support.rows.iter().map(|r| r.seed_normal).sum::<f64>();
        assert!((warm - impulse).abs() < 1e-10, "{warm} vs {impulse}");
    }

    #[test]
    fn reallocated_boxes_reuse_the_handle_but_discard_the_previous_seed() {
        for (changed, impact) in [(false, true), (true, true), (false, false), (true, false)] {
            let mut s = simulation();
            let mut bodies = raw_pair();
            s.advance(&mut bodies, H, &mut (), &mut Report::Off)
                .unwrap();
            let handle = s.world.bodies[s.order[0]].colliders()[0];
            // 静载残差属于持续承压，真实再入射需要新的相对速度。
            bodies[1].linear = if impact { -DVec3::Z } else { DVec3::ZERO };
            bodies[1].angular = DVec3::ZERO;
            if changed {
                bodies[0].colliders = bodies[0].colliders.to_vec().into();
            }
            let mut audit = StepAudit::default();
            s.advance(&mut bodies, H, &mut (), &mut Report::Audit(&mut audit))
                .unwrap();
            assert_eq!(s.world.bodies[s.order[0]].colliders(), &[handle]);
            let sub = &audit.substeps[0];
            assert_eq!(
                sub.impact.as_ref().map(|p| p.rows.clone()),
                impact.then_some(0..4)
            );
            let (collision, kick) = sub.rows.split_at(if impact { 4 } else { 0 });
            assert_eq!(kick.len(), 4);
            for row in collision {
                assert_eq!((row.seed_normal, row.seed_friction), (0., DVec3::ZERO));
            }
            for row in kick {
                if changed || impact {
                    assert_eq!((row.seed_normal, row.seed_friction), (0., DVec3::ZERO));
                } else {
                    assert!(row.seed_normal > 0.);
                }
            }
        }
    }

    #[test]
    fn remote_edit_keeps_sleep_only_with_a_matching_predecessor_and_mass() {
        for (revision, motion, mass_changed, asleep) in [
            (2, 1, false, true),
            (3, 1, false, false),
            (2, 2, false, false),
            (2, 1, true, false),
        ] {
            let mut s = simulation();
            let mut bodies = scene(true);
            step(&mut s, &mut bodies);
            sleep_loads(&mut s, &mut bodies);
            bodies[0].colliders = Geometry::default().sourced_tree(
                GridKey(1),
                Revision::new(revision),
                Generation(motion),
                [(10, 0, support(1.)), (20, 0, remote(8.))],
                Some((&bodies[0].colliders, &[20])),
            );
            if mass_changed {
                bodies[0].mass = Mass::cuboid(-DVec3::ONE, DVec3::ONE, 4.);
            }
            let mut audit = StepAudit::default();
            s.advance(&mut bodies, H, &mut (), &mut Report::Audit(&mut audit))
                .unwrap();
            assert_eq!(
                bodies[1].sleeping, asleep,
                "{revision} {motion} {mass_changed}"
            );
            let rows = &audit.substeps[0].rows;
            assert_eq!(rows.len(), if asleep { 0 } else { 4 });
            assert!(
                rows.iter()
                    .all(|r| r.seed_normal == 0. && r.seed_friction == DVec3::ZERO)
            );
        }
    }

    #[test]
    fn dormant_rows_follow_current_sources_across_two_edits_then_wake_cold() {
        for one in [false, true] {
            for reversed in [false, true] {
                let mut bodies = scene(one);
                let mut s = simulation();
                if reversed {
                    bodies.reverse();
                }
                let mut ground = usize::from(reversed);
                let first =
                    std::sync::Arc::downgrade(bodies[ground].colliders.sources.as_ref().unwrap());
                let first_step = step(&mut s, &mut bodies);
                assert_eq!(first_step.substeps[0].rows.len(), 4);
                sleep_loads(&mut s, &mut bodies);
                let owner = s.bindings[&1].handle;
                let &[co] = s.world.bodies[owner].colliders() else {
                    panic!()
                };
                for rank in 1..=2 {
                    let mut parts = vec![(5, 0, remote(-8.)), (10, 0, support(1.))];
                    if rank == 2 {
                        parts.push((4, 0, remote(-12.)));
                    }
                    if !one {
                        parts.push((20, 0, remote(8.)));
                    }
                    bodies[ground].colliders = Geometry::default().sourced_tree(
                        GridKey(1),
                        Revision::new(rank as u64 + 1),
                        Generation(1),
                        parts,
                        Some((&bodies[ground].colliders, &[4, 5])),
                    );
                    bodies.reverse();
                    ground = 1 - ground;
                    let mut audit = StepAudit::default();
                    s.advance(&mut bodies, H, &mut (), &mut Report::Audit(&mut audit))
                        .unwrap();
                    assert!(bodies[1 - ground].sleeping);
                    assert!(audit.substeps.iter().all(|sub| sub.rows.is_empty()));
                    assert!(s.impulses().is_empty());
                    assert_eq!(s.order[ground], owner);
                    assert_eq!(s.world.bodies[owner].colliders(), &[co]);
                    let pair = s.world.narrow_phase.contact_pairs().next().unwrap();
                    assert_eq!(pair.contacts.revision_updates, 0);
                    let side = usize::from(pair.collider1 != co);
                    let views = [pair.collider1, pair.collider2]
                        .map(|h| s.world.colliders[h].geometry.as_ref().unwrap().view());
                    let mut rows = 0;
                    for (ordinal, m) in pair.solver_manifolds().iter().enumerate() {
                        assert!(!m.data.graph_pos.is_some());
                        for row in &m.data.solver_contacts {
                            let point = row.contact_indices()[0] as usize;
                            let key = pair.current_row(views, ordinal, point).unwrap();
                            assert_eq!(key.site.raw[side], Raw(rank));
                            assert_eq!(
                                key.site.source[side],
                                Some(SourceKey::Part { part: 10, piece: 0 })
                            );
                            assert!(key.site.point.local[side].z.abs() < 1e-12);
                            rows += 1;
                        }
                    }
                    assert_eq!(rows, 4);
                    let frame = s.frame(H);
                    assert_eq!(frame.final_contacts.len(), 4);
                    assert!(
                        frame
                            .final_contacts
                            .iter()
                            .all(|c| c.normal_impulse == 0. && c.point.z.abs() < 1e-5)
                    );
                    assert!(frame.events.is_empty());
                }
                assert!(first.upgrade().is_none());
                s.keep_awake(2);
                let next = step(&mut s, &mut bodies);
                let rows = &next.substeps[0].rows;
                assert!(!bodies[1 - ground].sleeping);
                assert_eq!(rows.len(), 4);
                assert!(
                    rows.iter()
                        .all(|r| r.leaves[usize::from(r.net.first != 1)] == 2
                            && r.seed_normal == 0.
                            && r.seed_friction == DVec3::ZERO)
                );
                assert!(rows.iter().any(|r| r.net.normal_impulse > 0.));
                assert_eq!(super::measured(&s).edges.len(), 1);
            }
        }
    }

    #[test]
    fn sleeping_sources_cannot_resolve_to_a_reused_rank_or_to_a_new_owner() {
        for one in [false, true] {
            let mut bodies = scene(one);
            let mut s = simulation();
            let _ = step(&mut s, &mut bodies);
            sleep_loads(&mut s, &mut bodies);
            let pair = s.world.narrow_phase.contact_pairs().next().unwrap();
            let side = usize::from(s.world.colliders[pair.collider1].parent() != Some(s.order[0]));
            for (part, motion, lifted) in [(9, 1, false), (10, 2, false), (10, 1, true)] {
                let leaf = if lifted { remote(5.) } else { support(1.) };
                let current = Geometry::default().sourced_tree(
                    GridKey(1),
                    Revision::new(2),
                    Generation(motion),
                    [(part, 0, leaf)],
                    Some((&bodies[0].colliders, &[9, 10, 20])),
                );
                let mut sides = [View::Tree(&bodies[1].colliders); 2];
                sides[side] = View::Tree(&current);
                let m = &pair.solver_manifolds()[0];
                assert_eq!(m.data.solver_contacts.len(), 4);
                for r in &m.data.solver_contacts {
                    assert!(
                        pair.current_row(sides, 0, r.contact_indices()[0] as usize)
                            .is_none()
                    );
                }
            }
        }
    }

    #[test]
    fn removing_one_pad_does_not_rebind_sleepers_on_the_same_collider() {
        for remote in [1_u64, 32] {
            let mut s = simulation();
            let [mut base, load] = scene(true);
            let pad = |i: u64| {
                let x = DVec3::X * (6. * i as f64);
                let support = support(1.);
                (
                    100 + i,
                    0,
                    Collider::cuboid(support.min + x, support.max + x),
                )
            };
            base.colliders = Geometry::default().sourced_tree(
                GridKey(1),
                Revision::new(1),
                Generation(1),
                (0..=remote).map(pad),
                None,
            );
            let cargo = |i: u64| {
                let mut b = load.clone();
                b.id = 2 + i;
                b.pose.translation.x = 6. * i as f64;
                b.colliders = Geometry::default().sourced_tree(
                    GridKey(b.id),
                    Revision::new(1),
                    Generation(b.id),
                    [(90, 0, load.colliders.raw(Raw(0)).clone())],
                    None,
                );
                b
            };
            let mut bodies = vec![base];
            bodies.extend((0..=remote).map(cargo));
            s.advance(&mut bodies, H, &mut (), &mut Report::Off)
                .unwrap();
            assert_eq!(s.impulses().len(), (remote as usize + 1) * 4);
            sleep_loads(&mut s, &mut bodies);
            bodies[0].colliders = Geometry::default().sourced_tree(
                GridKey(1),
                Revision::new(2),
                Generation(1),
                (1..=remote).map(pad),
                Some((&bodies[0].colliders, &[100])),
            );
            let mut sentinel = cargo(remote + 1);
            sentinel.gravity = DVec3::ZERO;
            sentinel.linear = DVec3::Y;
            bodies.push(sentinel);
            bodies.rotate_left(1);
            let mut audit = StepAudit::default();
            s.advance(&mut bodies, H, &mut (), &mut Report::Audit(&mut audit))
                .unwrap();
            assert!(!bodies[0].sleeping);
            assert!((bodies[0].linear.z + 9.81 * H).abs() < 1e-12);
            assert!(bodies[1..=remote as usize].iter().all(|b| b.sleeping));
            assert!(audit.substeps.iter().all(|sub| sub.rows.is_empty()));
            let active = super::measured(&s);
            let load = s.order[0];
            assert!(active.edges.len() <= 1);
            assert!(
                active
                    .edges
                    .iter()
                    .all(|edge| edge.contains(&s.world.bodies[load].colliders()[0]))
            );
            eprintln!(
                "history edit sleeping={remote} rebindings={}",
                active.edges.len()
            );
        }
    }

    #[test]
    fn both_changed_endpoints_migrate_one_edge_once_or_not_at_all() {
        for replaced in [false, true] {
            let mut s = simulation();
            let mut bodies = scene(false);
            let old = step(&mut s, &mut bodies);
            let prior: f64 = old.substeps[0]
                .rows
                .iter()
                .map(|r| r.net.normal_impulse)
                .sum();
            for (side, b) in bodies.iter_mut().enumerate() {
                let (part, grid) = if side == 0 { (10, 1) } else { (90, 2) };
                let same = b.colliders.raw(crate::geometry::boundary::Raw(0)).clone();
                b.colliders = Geometry::default().sourced_tree(
                    GridKey(grid),
                    Revision::new(2),
                    Generation(if replaced && side == 1 { 3 } else { grid }),
                    [
                        (5, 0, remote(if side == 0 { -10. } else { 15. })),
                        (part, 0, same),
                    ],
                    Some((&b.colliders, &[5, 20])),
                );
            }
            bodies.reverse();
            let (count, warm) = select(&mut s, &bodies);
            let saved = super::measured(&s);
            assert_eq!(saved.edges.len(), 1);
            assert_eq!(saved.owners.len(), 2);
            assert_eq!(count, if replaced { 0 } else { 4 });
            assert!((warm - if replaced { 0. } else { prior }).abs() < 1e-10);
        }
    }

    #[test]
    fn a_recreated_owner_has_separate_cold_impact_and_kick_ledgers() {
        let mut s = simulation();
        let mut bodies = scene(false);
        let first = step(&mut s, &mut bodies);
        assert!(
            first.substeps[0]
                .rows
                .iter()
                .all(|r| r.net.normal_impulse > 0.)
        );
        bodies[0].colliders = Geometry::default().sourced_tree(
            GridKey(1),
            Revision::new(2),
            Generation(2),
            [(10, 0, support(1.)), (20, 0, remote(8.))],
            Some((&bodies[0].colliders, &[10])),
        );
        bodies[1].angular = DVec3::Y * 0.001;
        let next = step(&mut s, &mut bodies);
        let sub = &next.substeps[0];
        let first = sub.impact.as_ref().unwrap();
        assert_eq!(first.rows, 0..4);
        let second = first.rows.end..sub.rows.len();
        assert_eq!(second.len(), 4);
        assert_eq!(sub.external_dt, H);
        assert!(sub.free[1].applied);
        assert_eq!(sub.free[1].external_linear, bodies[1].gravity * H);
        assert!(
            (sub.before[1].linear - first.solved[1].linear).distance(bodies[1].gravity * H) < 1e-12
        );
        for (range, before, after) in [
            (first.rows.clone(), first.before[1], first.solved[1]),
            (second, sub.before[1], sub.solved[1]),
        ] {
            let mut j = DVec3::ZERO;
            for r in &sub.rows[range] {
                assert_eq!(r.seed_normal, 0.);
                assert_eq!(r.seed_friction, DVec3::ZERO);
                let signed = if r.net.second == 2 { 1. } else { -1. };
                j += signed * (r.net.normal * r.net.normal_impulse + r.net.friction_impulse);
            }
            assert!(j.z > 0.);
            let expected = bodies[1].mass.kg * (after.linear - before.linear);
            assert!(
                j.distance(expected) < 1e-10,
                "J={j:?} expected={expected:?}"
            );
        }
    }

    #[test]
    fn first_selection_installs_the_verified_seed_without_any_old_net_impulse() {
        use super::r::pipeline::toi::Clock;
        for old_one in [false, true] {
            for new_one in [false, true] {
                for cold in [false, true] {
                    let mut sim = simulation();
                    let mut bodies = scene(old_one);
                    let old = step(&mut sim, &mut bodies);
                    let loaded: f64 = old.substeps[0]
                        .rows
                        .iter()
                        .map(|r| r.net.normal_impulse)
                        .sum();
                    assert!(loaded > 0.);
                    let mut parts = vec![(10, 0, support(if cold { 2. } else { 1. }))];
                    if !new_one {
                        parts.push((5, 0, remote(-10.)));
                    }
                    bodies[0].colliders = Geometry::default().sourced_tree(
                        GridKey(1),
                        Revision::new(2),
                        Generation(1),
                        parts,
                        Some((&bodies[0].colliders, &[5, 10, 20])),
                    );
                    bodies.reverse();
                    sim.sync(&bodies, &()).unwrap();
                    let mut clock = Clock::default();
                    clock.begin(&sim.world, &sim.order, 0., H);
                    let first = sim.pipeline.initial_due(&mut sim.world, &(), &mut clock);
                    let mut installed = 0.;
                    let mut count = 0;
                    let mut flags = 0;
                    for pair in sim.world.narrow_phase.contact_pairs() {
                        for m in pair.solver_manifolds() {
                            for c in &m.data.solver_contacts {
                                let d = m.points[c.contact_indices()[0] as usize].data;
                                assert!(!d.loaded);
                                assert_eq!((d.impulse, d.tangent_impulse.norm_squared()), (0., 0.));
                                count += 1;
                                installed += d.warmstart_impulse;
                                flags += usize::from(c.was_loaded());
                            }
                        }
                    }
                    let impact = first.is_some();
                    assert_eq!(count, 4);
                    assert_eq!(
                        flags,
                        if cold { 0 } else { 4 },
                        "old_one={old_one} new_one={new_one} cold={cold} impact={impact} W={installed} J={loaded}"
                    );
                    assert!((installed - if cold { 0. } else { loaded }).abs() < 1e-10);
                }
            }
        }
    }

    #[test]
    fn far_edit_keeps_the_solved_load_through_renumbering_in_both_orders() {
        for one in [false, true] {
            for reversed in [false, true] {
                let mut s = simulation();
                let mut bodies = scene(one);
                if reversed {
                    bodies.reverse();
                }
                let first = step(&mut s, &mut bodies);
                let old = &first.substeps[0].rows;
                assert_eq!(old.len(), 4);
                assert!(
                    old.iter()
                        .all(|r| r.net.normal_impulse > 0. && r.seed_normal == 0.)
                );
                let deck = &mut bodies[usize::from(reversed)];
                let mut parts = vec![(5, 0, remote(-10.)), (10, 0, support(1.))];
                if !one {
                    parts.push((20, 0, remote(8.)));
                }
                deck.colliders = Geometry::default().sourced_tree(
                    GridKey(1),
                    Revision::new(2),
                    Generation(1),
                    parts,
                    Some((&deck.colliders, &[5])),
                );
                bodies.reverse();
                eprintln!("far edit one={one} reversed={reversed}");
                ledger::verify(&mut s, &mut bodies, old, ledger::Case::ReboundImpact);
            }
        }
    }

    #[test]
    fn a_different_owner_or_mass_cannot_inherit_the_previous_solution() {
        for (generation, version, thickness, mass, fork) in [
            (2, 2, 1., 1., false),
            (1, 3, 1., 1., false),
            (1, 2, 2., 1., false),
            (1, 2, 1., 2., false),
            (1, 2, 1., 1., true),
        ] {
            let mut s = simulation();
            let mut bodies = scene(false);
            let first = step(&mut s, &mut bodies);
            assert!(
                first.substeps[0]
                    .rows
                    .iter()
                    .any(|r| r.net.normal_impulse > 0.)
            );
            let branch = plate(false);
            let base = if fork { &branch } else { &bodies[0].colliders };
            bodies[0].colliders = Geometry::default().sourced_tree(
                GridKey(1),
                Revision::new(version),
                Generation(generation),
                [(10, 0, support(thickness)), (20, 0, remote(8.))],
                Some((base, &[10])),
            );
            let half = DVec3::splat(0.5);
            bodies[1].mass = Mass::cuboid(-half, half, mass);
            eprintln!(
                "cold generation={generation} version={version} thickness={thickness} mass={mass} fork={fork}"
            );
            ledger::verify(
                &mut s,
                &mut bodies,
                &first.substeps[0].rows,
                ledger::Case::ColdImpact,
            );
        }
    }

    #[test]
    fn removed_support_cannot_bill_a_load_on_the_next_pass() {
        let mut s = simulation();
        let mut bodies = scene(false);
        assert_eq!(step(&mut s, &mut bodies).substeps[0].rows.len(), 4);
        bodies[0].colliders = Geometry::default().sourced_tree(
            GridKey(1),
            Revision::new(2),
            Generation(1),
            [(20, 0, remote(8.))],
            Some((&bodies[0].colliders, &[10])),
        );
        let second = step(&mut s, &mut bodies);
        assert!(second.substeps.iter().all(|s| s.rows.is_empty()));
        assert!(
            s.world
                .narrow_phase
                .contact_pairs()
                .all(|p| p.total_impulse_magnitude() == 0.)
        );
    }
}
