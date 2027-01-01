use super::*;
use crate::part::{PartId, PartType};
use voxel::{Orientation, Shape};

mod compound;
mod loaded;
mod moving_weld;
mod pvs5;

const BASE: IVec3 = IVec3::ZERO;
const STRUT: IVec3 = IVec3::Z;
const REPLACEMENT: IVec3 = IVec3::new(0, 1, 1);
const TOP: IVec3 = IVec3::new(0, 0, 2);
const FULL: Symbol = Symbol::cube(7);

fn island(cells: impl IntoIterator<Item = IVec3>, velocity: DVec3) -> (LogicWorld, SpatialId) {
    let mut world = LogicWorld::default();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for cell in cells {
        edit.set(cell, FULL).unwrap();
    }
    edit.publish();
    let id = world.spawn(model, Pose::IDENTITY).unwrap();
    world.enable_island(id, BASE, velocity).unwrap();
    (world, id)
}

fn fixture() -> (LogicWorld, SpatialId) {
    island([BASE, IVec3::Y, STRUT, TOP, TOP + IVec3::Y], DVec3::X * 1.5)
}

fn brush(target: SpatialId, action: Action, cell: IVec3) -> Command {
    EditCommand {
        target,
        action,
        material: FULL,
        cells: vec![cell],
    }
    .into()
}

fn structure(target: SpatialId, changes: Vec<Change>) -> StructureCommand {
    StructureCommand {
        target,
        action: Action::Place,
        voxels: changes,
        remove: vec![],
        install: vec![],
    }
}

fn accept(
    world: &mut LogicWorld,
    commands: impl IntoIterator<Item = Command>,
) -> (u64, Vec<TransactionId>) {
    let result = world.step_commands(commands).unwrap();
    let tickets = result
        .accepted
        .into_iter()
        .map(|r| r.unwrap().transaction.unwrap())
        .collect();
    (result.tick + Action::Place.duration(), tickets)
}

fn settle(world: &mut LogicWorld, due: u64) -> TickReport {
    world.advance_before(due).unwrap();
    world.step([]).unwrap()
}

fn child(world: &LogicWorld, parent: SpatialId) -> SpatialSnapshot {
    let snapshots = world.snapshots();
    assert_eq!(snapshots.len(), 2);
    let fragment = snapshots.into_iter().find(|s| s.id != parent).unwrap();
    assert_eq!(fragment.family, parent);
    fragment
}

#[test]
fn overlapping_fields_keep_identity_ties_and_do_not_survive_retirement() {
    let (mut world, first) = island([BASE], DVec3::X);
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set(BASE, FULL).unwrap();
    edit.publish();
    let second = world.spawn(model, Pose::IDENTITY).unwrap();
    world.enable_island(second, BASE, -DVec3::X).unwrap();
    let point = DVec3::Y * 3.;
    let old = world.snapshot(first).unwrap();
    for _ in 0..2 {
        assert_eq!(world.field_at(point).unwrap().id, first.local);
        assert!(world.field_at(DVec3::Y * (6. + CELL)).is_none());
        world.rebuild_indexes();
    }
    assert!(world.despawn(first));
    assert_eq!(world.field_at(point).unwrap().id, second.local);
    assert!(world.despawn(second));
    assert!(world.field_at(point).is_none());
    assert_eq!(old.bodies.field_at(point).unwrap().id, first.local);
}

#[test]
fn same_tick_cross_block_cuts_and_retirement_do_not_resurrect_old_owners() {
    let cell = |x| IVec3::new(x, 0, 0);
    let (mut world, island) = island((-66..=0).map(cell), DVec3::ZERO);
    let (due, tickets) = accept(
        &mut world,
        [
            brush(island, Action::Dismantle, cell(-32)),
            brush(island, Action::Dismantle, cell(-65)),
        ],
    );
    let report = settle(&mut world, due);
    assert_eq!(report.committed, 2);
    assert_eq!(
        report.outcomes,
        [
            Outcome::Committed(tickets[0], 1),
            Outcome::Committed(tickets[1], 2)
        ]
    );
    let group = world.snapshots();
    assert_eq!(group.len(), 3);
    for s in &group {
        assert_eq!(s.family, island);
        assert_eq!(s.family_size(), 3);
        assert_eq!(s.active().len(), 0);
    }
    for x in -66..=0 {
        let count = group
            .iter()
            .filter(|s| s.voxels.symbol_at(cell(x)) == FULL)
            .count();
        assert_eq!(count, usize::from(x != -65 && x != -32), "x={x}");
    }
    let single = group
        .iter()
        .find(|s| s.voxels.symbol_at(cell(-66)) == FULL)
        .unwrap();
    let middle = group
        .iter()
        .find(|s| s.voxels.symbol_at(cell(-33)) == FULL)
        .unwrap();
    assert_ne!(single.id, middle.id);
    assert!(middle.voxels.symbol_at(cell(-64)) == FULL);
    let (at, ids) = accept(&mut world, [brush(single.id, Action::Dismantle, cell(-66))]);
    let applied = settle(&mut world, at);
    assert!(matches!(&applied.outcomes[..], [Outcome::Committed(t, _)] if *t == ids[0]));
    assert!(world.snapshot(single.id).is_none());
    assert_eq!(world.snapshots().len(), 2);
    assert!(world.snapshots().iter().all(|s| s.family_size() == 2));
    assert!(
        world
            .step_commands([brush(single.id, Action::Place, cell(-66))])
            .unwrap()
            .accepted[0]
            .is_err()
    );
    assert_eq!(
        world
            .snapshot(middle.id)
            .unwrap()
            .voxels
            .symbol_at(cell(-64)),
        FULL
    );
}

#[test]
fn one_atomic_swap_and_two_independent_orders_have_distinct_topology() {
    for mode in 0..3 {
        let (mut world, id) = fixture();
        let cut = brush(id, Action::Dismantle, STRUT);
        let add = brush(id, Action::Place, REPLACEMENT);
        let commands = match mode {
            0 => vec![
                structure(
                    id,
                    vec![
                        Change {
                            cell: STRUT,
                            before: FULL,
                            after: Symbol::AIR,
                        },
                        Change {
                            cell: REPLACEMENT,
                            before: Symbol::AIR,
                            after: FULL,
                        },
                    ],
                )
                .into(),
            ],
            1 => vec![add, cut],
            _ => vec![cut, add],
        };
        let (due, tickets) = accept(&mut world, commands);
        world.advance_before(due).unwrap();
        let old = world.snapshot(id).unwrap();
        assert_eq!(old.voxels.symbol_at(STRUT), FULL);
        assert_eq!(world.snapshots().len(), 1);
        let applied = world.step([]).unwrap();
        assert_eq!(
            applied.outcomes,
            tickets
                .iter()
                .enumerate()
                .map(|(n, t)| Outcome::Committed(*t, n as u64 + 1))
                .collect::<Vec<_>>()
        );
        let parent = world.snapshot(id).unwrap();
        assert_eq!(parent.voxels.symbol_at(REPLACEMENT), FULL);
        assert!(parent.voxels.symbol_at(STRUT).is_air());
        if mode == 2 {
            let platform = child(&world, id);
            assert!(parent.voxels.symbol_at(TOP).is_air());
            assert_eq!(platform.voxels.symbol_at(TOP), FULL);
            assert_eq!(parent.family_size(), 2);
            assert_eq!(platform.family_size(), 2);
            assert!(!platform.blocked_cell(TOP, FULL));
        } else {
            assert_eq!(world.snapshots().len(), 1);
            assert_eq!(parent.voxels.symbol_at(TOP), FULL);
        }
    }
}

#[test]
fn combined_split_has_one_published_predecessor_and_preserves_both_edits() {
    let (mut world, id) = fixture();
    let base = world.snapshot(id).unwrap();
    let new_base = -IVec3::X;
    let new_top = TOP + IVec3::X;
    let steel = Symbol::cube(21);
    let changes = vec![
        Change {
            cell: new_top,
            before: Symbol::AIR,
            after: steel,
        },
        Change {
            cell: STRUT,
            before: FULL,
            after: Symbol::AIR,
        },
        Change {
            cell: new_base,
            before: Symbol::AIR,
            after: FULL,
        },
    ];
    let (due, _) = accept(&mut world, [structure(id, changes).into()]);
    assert_eq!(settle(&mut world, due).committed, 3);
    let parent = world.snapshot(id).unwrap();
    let platform = child(&world, id);
    assert!(parent.voxels.follows(&base.voxels));
    assert_eq!(parent.voxels.version(), base.voxels.version() + 1);
    assert_eq!(parent.voxels.dirty_count(), 2);
    assert_eq!(parent.voxels.symbol_at(new_base), FULL);
    assert_eq!(platform.voxels.symbol_at(new_top), steel);
    assert!(parent.voxels.symbol_at(new_top).is_air());
    assert!(parent.voxels.symbol_at(STRUT).is_air());
    assert!(platform.voxels.symbol_at(new_base).is_air());
    for (state, kg) in [(&parent, 3000.), (&platform, 9850.)] {
        let rigid = world.entities[&state.id].simulation.rigid.as_ref().unwrap();
        assert_eq!(rigid.topology.cell_count(), 3);
        assert_eq!(rigid.body.mass.kg, kg * CELL.powi(3));
        let full = Geometry::compile(&state.voxels, None, density);
        assert_eq!(rigid.body.mass.center, full.mass().center);
        assert_eq!(rigid.body.mass.inertia, full.mass().inertia);
    }
}

#[test]
fn removing_a_link_transfers_motion_before_any_new_contact_impulses() {
    let (mut world, id) = fixture();
    let (tick, _) = accept(
        &mut world,
        [
            brush(id, Action::Dismantle, STRUT),
            brush(id, Action::Place, REPLACEMENT),
        ],
    );
    world.advance_before(tick).unwrap();
    let before = world.snapshot(id).unwrap();
    assert_eq!(world.editing.pop_due(tick), Some((tick, id)));
    world.entities.get_mut(&id).unwrap().edit_at = None;
    let mut outcomes = Vec::new();
    assert_eq!(world.settle_physical(vec![id], tick, &mut outcomes), 2);
    let platform = child(&world, id);
    assert_eq!(platform.pose, before.pose);
    assert_eq!(platform.linear, DVec3::X * 1.5);
    assert_eq!(platform.angular, DVec3::ZERO);
    assert_eq!(platform.pose, world.snapshot(id).unwrap().pose);
    assert_eq!(platform.family_size(), 2);
    assert!(world.despawn(platform.id));
    assert_eq!(world.snapshot(id).unwrap().family_size(), 1);
}

#[test]
fn split_migrates_part_key_sparse_health_and_due_check_not_old_parent_access() {
    let (mut world, id) = fixture();
    let mut install = structure(id, vec![]);
    install.install.push(
        Placement::new(
            PartType::native(PartId::Oak),
            TOP + IVec3::Z,
            Orientation::default(),
        )
        .supported_by(TOP),
    );
    let (at, _) = accept(&mut world, [install.into()]);
    assert_eq!(settle(&mut world, at).committed, 1);
    let old = world.attachments(id).unwrap().next().unwrap().0;
    let health = Health {
        current: 71,
        limit: 100,
    };
    world.set_health(old, health).unwrap();
    let (at, _) = accept(&mut world, [brush(id, Action::Dismantle, STRUT)]);
    let ticket = world.schedule_health_check(old, at + 1).unwrap();
    assert_eq!(settle(&mut world, at).committed, 1);
    let platform = child(&world, id);
    let new = platform.part_ref(old.key()).unwrap();
    assert!(world.part(old).is_none());
    assert!(world.set_health(old, health).is_err());
    assert!(!world.cancel_health_check(ticket));
    assert_eq!(world.health(new), Ok(health));
    assert_eq!(world.state_counts().health_rows, 1);
    world.rebuild_indexes();
    let checks = world.step([]).unwrap().health_checks;
    assert_eq!(checks.len(), 1);
    assert_eq!(checks[0].0.target(), new);
    assert_eq!(checks[0].0.due(), at + 1);
    assert_eq!(checks[0].1, health);
    assert_eq!(world.state_counts().checks, 0);
    let (at, _) = accept(&mut world, [brush(platform.id, Action::Dismantle, TOP)]);
    let before = world.snapshot(platform.id).unwrap();
    let failed = settle(&mut world, at);
    assert!(
        matches!(&failed.outcomes[..],[Outcome::Rejected(_,reason)] if reason.contains("support"))
    );
    let after = world.snapshot(platform.id).unwrap();
    assert!(Arc::ptr_eq(&before.voxels, &after.voxels));
    assert!(Arc::ptr_eq(&before.parts, &after.parts));
    assert_eq!(world.health(new), Ok(health));
}

#[test]
fn pending_operations_move_to_fragment_and_original_receipts_remain_unique() {
    for cancel in [false, true] {
        let (mut world, id) = fixture();
        let (due, _) = accept(&mut world, [brush(id, Action::Dismantle, STRUT)]);
        let cell = TOP + IVec3::X;
        let (later, orders) = accept(&mut world, [brush(id, Action::Place, cell)]);
        let ticket = orders[0];
        settle(&mut world, due);
        let fragment = child(&world, id);
        assert!(world.snapshot(id).unwrap().transaction(ticket).is_none());
        assert_eq!(fragment.transaction(ticket).unwrap().due(), later);
        assert!(fragment.reserved(cell));
        assert_eq!(world.next_tick(), later);
        let report = world
            .step_commands(cancel.then_some(Command::Cancel(ticket)))
            .unwrap();
        assert_eq!(
            report.outcomes,
            [if cancel {
                Outcome::Cancelled(ticket)
            } else {
                Outcome::Committed(ticket, 2)
            }]
        );
        let snapshot = world.snapshot(fragment.id).unwrap();
        assert_eq!(snapshot.voxels.symbol_at(cell).is_air(), cancel);
        assert!(!snapshot.reserved(cell));
        assert!(
            world
                .step_commands([Command::Cancel(ticket)])
                .unwrap()
                .accepted[0]
                .is_err()
        );
    }
}

#[test]
fn cancelling_last_cut_and_rejecting_anchor_removal_preserve_exact_model() {
    let (mut world, id) = fixture();
    let before = world.snapshot(id).unwrap();
    let (at, tickets) = accept(
        &mut world,
        [
            brush(id, Action::Dismantle, STRUT),
            brush(id, Action::Dismantle, BASE),
        ],
    );
    world.advance_before(at).unwrap();
    let report = world.step_commands([Command::Cancel(tickets[0])]).unwrap();
    assert!(
        matches!(report.outcomes.as_slice(),[Outcome::Cancelled(a),Outcome::Rejected(b,_)] if [*a,*b] == tickets.as_slice())
    );
    let after = world.snapshot(id).unwrap();
    assert_eq!(world.snapshots().len(), 1);
    assert!(Arc::ptr_eq(&before.voxels, &after.voxels));
    assert_eq!(after.active().len(), 0);
}

#[test]
fn free_fragment_retains_grid_point_speed_during_rotating_mass_transfer() {
    let (world, id) = fixture();
    let entity = &world.entities[&id];
    let mut old = Rigid::compile(
        id,
        &entity.config,
        BASE,
        entity.simulation.rigid.as_ref().unwrap().topology.clone(),
        None,
    )
    .unwrap();
    old.body.pose = Pose {
        translation: DVec3::new(2., -3., 4.),
        rotation: DQuat::from_rotation_y(0.73),
    };
    old.body.linear = DVec3::new(1., 4., -7.);
    old.body.angular = DVec3::new(-2., 4., 1.);
    let mut new = Rigid::compile(id, &entity.config, BASE, old.topology.clone(), None).unwrap();
    new.body.mass.center += DVec3::new(10., 11., 12.);
    new.inherit(&old, false);
    assert_ne!(new.body.linear, old.body.linear);
    for local in [DVec3::ZERO, DVec3::ONE, new.body.mass.center] {
        let p = new.body.pose.point(local);
        assert!(
            new.body
                .velocity_at(p)
                .abs_diff_eq(old.body.velocity_at(p), 1e-12)
        );
    }
}

#[test]
fn falling_strut_stops_one_cell_lower_then_wakes_when_floor_is_removed() {
    let (mut world, id) = island(
        [BASE, IVec3::X, IVec3::X + STRUT, IVec3::X + TOP],
        DVec3::ZERO,
    );
    let (at, _) = accept(&mut world, [brush(id, Action::Dismantle, IVec3::X + STRUT)]);
    world.advance_before(at + 90).unwrap();
    let body = child(&world, id);
    let mass = world.entities[&body.id]
        .simulation
        .rigid
        .as_ref()
        .unwrap()
        .body
        .mass;
    let lo = (IVec3::X + TOP).as_dvec3() * CELL;
    let expected = Mass::cuboid(
        lo,
        lo + DVec3::splat(CELL),
        density(voxel::MaterialId(7)) * CELL.powi(3),
    );
    assert!(
        mass.inertia.abs_diff_eq(expected.inertia, 1e-13),
        "{mass:?} != {expected:?}"
    );
    assert!(
        (body.pose.translation.z + CELL).abs() < 1e-4,
        "{:?}",
        body.pose
    );
    assert!(body.sleeping);
    let (at, _) = accept(&mut world, [brush(id, Action::Dismantle, IVec3::X)]);
    settle(&mut world, at);
    let awake = world.snapshot(body.id).unwrap();
    assert!(!awake.sleeping && awake.linear.z < 0.);
    assert_eq!(awake.angular, DVec3::ZERO);
    assert_eq!(awake.linear.truncate(), glam::DVec2::ZERO);
    world.advance_before(at + 160).unwrap();
    let exited = world.snapshot(body.id).unwrap();
    assert!(exited.pose.translation.z < -17.);
    world.advance_before(at + 200).unwrap();
    let coasting = world.snapshot(body.id).unwrap();
    assert_eq!(coasting.linear, exited.linear);
    assert!(
        (coasting.pose.translation - exited.pose.translation)
            .abs_diff_eq(exited.linear * (40. * DT), 1e-9),
        "exit {:?} coast {:?} v={:?} omega={:?} first={:?}/{:?}",
        exited.pose,
        coasting.pose,
        exited.linear,
        exited.angular,
        awake.linear,
        awake.angular
    );
}

#[test]
fn observing_before_landing_and_reopening_after_balance_show_the_same_load() {
    let (mut world, id) = island(
        [BASE, IVec3::X, IVec3::X + STRUT, IVec3::X + TOP],
        DVec3::ZERO,
    );
    let (at, _) = accept(&mut world, [brush(id, Action::Dismantle, IVec3::X + STRUT)]);
    world.set_contact_debug(true);
    world.advance_before(at + 60).unwrap();
    assert!(world.physics.balanced);
    let fragment = child(&world, id).id;
    let measure = |frame: &super::super::debug::ContactFrame| {
        let mut points: Vec<_> = frame
            .final_contacts
            .iter()
            .filter(|c| c.supporting)
            .map(|c| (c.point, c.normal_impulse))
            .collect();
        points.sort_by(|a, b| a.0.x.total_cmp(&b.0.x).then(a.0.y.total_cmp(&b.0.y)));
        assert_eq!(points.len(), 4);
        (frame.source_tick, points)
    };
    let initial = world.snapshot(fragment).unwrap();
    let live = measure(initial.debug_contacts().unwrap());
    world.set_contact_debug(false);
    world.step([]).unwrap();
    world.set_contact_debug(true);
    world.step([]).unwrap();
    let reopened = world.snapshot(fragment).unwrap();
    let cached = measure(reopened.debug_contacts().unwrap());
    assert_eq!(live.0, cached.0);
    for ((a, ja), (b, jb)) in live.1.iter().zip(cached.1) {
        assert!(a.distance(b) < 1e-12 && (ja - jb).abs() < 1e-10);
    }
}

fn impulses(world: &LogicWorld) -> &[solver::ContactDiagnostic] {
    world.physics.small_steps.impulses()
}

#[test]
fn solver_layout_keeps_world_ids_and_never_wakes_a_balanced_world() {
    use debug::Sampling;
    for velocity in [DVec3::new(0.75, 0.25, 0.), DVec3::ZERO] {
        let setup = || {
            let (mut world, base) =
                island([BASE, IVec3::X, IVec3::X + STRUT, IVec3::X + TOP], velocity);
            let (due, _) = accept(
                &mut world,
                [brush(base, Action::Dismantle, IVec3::X + STRUT)],
            );
            world.advance_before(due).unwrap();
            (world, base)
        };
        let (mut world, base) = setup();
        let (mut reference, _) = setup();
        world.set_physics_debug(Sampling::Solver);
        let mut sampled = false;
        for _ in 0..60 {
            world.step([]).unwrap();
            reference.step([]).unwrap();
            assert_eq!(world.physics.balanced, reference.physics.balanced);
            assert_eq!(impulses(&world), impulses(&reference));
            for (a, b) in world
                .physics
                .projection
                .iter()
                .zip(reference.physics.projection.iter())
            {
                assert_eq!(a.body.pose, b.body.pose);
                assert_eq!(a.body.linear, b.body.linear);
                assert_eq!(a.body.angular, b.body.angular);
                assert_eq!(a.body.sleeping, b.body.sleeping);
            }
            let frame = world.physics.contact_frame.as_ref().unwrap();
            let layout = frame.layout.as_ref().unwrap();
            for constraint in &layout.constraints {
                assert!(constraint.bodies.contains(&base));
                assert!(constraint.bodies.contains(&child(&world, base).id));
                assert!(constraint.point.is_finite());
                sampled = true;
            }
            if layout.backend == debug::SolverBackend::Avbd {
                assert!(layout.constraints.is_empty());
                sampled = true;
            }
        }
        assert!(sampled);
        if velocity != DVec3::ZERO {
            continue;
        }
        assert!(world.physics.balanced);
        let snapshot = world.snapshot(base).unwrap();
        let cached = snapshot.debug_contacts().unwrap();
        world.step([]).unwrap();
        let frame = world.physics.contact_frame.as_ref().unwrap();
        assert_eq!(frame.tick, cached.tick + 1);
        assert_eq!(frame.source_tick, cached.source_tick);
        assert_eq!(frame.layout, cached.layout);
        for sampling in [Sampling::Contacts, Sampling::Off, Sampling::Solver] {
            world.set_physics_debug(sampling);
            world.step([]).unwrap();
            assert!(world.physics.balanced);
            let frame = world.physics.contact_frame.as_ref();
            assert_eq!(frame.is_some(), sampling.enabled());
            if let Some(f) = frame {
                assert_eq!(f.source_tick, cached.source_tick);
                assert!(f.layout.is_none());
            }
        }
    }
}

#[test]
fn default_steps_keep_debug_observational_and_move_cached_reactions_with_the_base() {
    for velocity in [DVec3::ZERO, DVec3::new(0.75, 0.25, 0.)] {
        let setup = || {
            let (mut world, id) =
                island([BASE, IVec3::X, IVec3::X + STRUT, IVec3::X + TOP], velocity);
            let (due, _) = accept(&mut world, [brush(id, Action::Dismantle, IVec3::X + STRUT)]);
            world.advance_before(due).unwrap();
            world
        };
        let mut live = setup();
        let mut reference = setup();
        let mut impact = false;
        for tick in 0..60 {
            let debug = !(50..59).contains(&tick);
            live.set_contact_debug(debug);
            live.step([]).unwrap();
            reference.step([]).unwrap();
            let contacts = live.physics.contact_frame.as_ref();
            assert_eq!(contacts.is_some(), debug);
            impact |= contacts.is_some_and(|frame| !frame.events.is_empty());
            for (a, b) in live
                .physics
                .projection
                .iter()
                .zip(reference.physics.projection.iter())
            {
                assert_eq!(a.body.pose, b.body.pose);
                assert_eq!(a.body.linear, b.body.linear);
                assert_eq!(a.body.angular, b.body.angular);
                assert_eq!(a.body.sleeping, b.body.sleeping);
            }
            assert_eq!(impulses(&live), impulses(&reference));
        }
        assert!(impact);
        assert!(live.physics.balanced, "{velocity:?}");
        let frame = live.physics.contact_frame.as_ref().unwrap();
        assert!(frame.events.is_empty() && frame.source_tick < frame.tick);
        let load: f64 = frame
            .final_contacts
            .iter()
            .filter(|c| c.supporting)
            .map(|c| c.normal_impulse)
            .sum();
        assert!((load - 9.81 * DT * density(voxel::MaterialId(7)) * CELL.powi(3)).abs() < 1e-10);
        let mut expected = impulses(&live).to_vec();
        assert!(!expected.is_empty());
        for impulse in &mut expected {
            impulse.point += velocity * DT;
        }
        live.step([]).unwrap();
        assert_eq!(impulses(&live), expected);
    }
}

#[test]
fn remote_shaft_keeps_the_fragments_four_support_impulses_until_the_floor_is_removed() {
    let support = -6 * IVec3::X;
    let (mut world, base) = island(
        (-6..=1)
            .map(|x| IVec3::X * x)
            .chain([IVec3::X + STRUT, IVec3::X + TOP]),
        DVec3::ZERO,
    );
    let (due, _) = accept(
        &mut world,
        [brush(base, Action::Dismantle, IVec3::X + STRUT)],
    );
    world.set_contact_debug(true);
    world.advance_before(due + 60).unwrap();
    let fragment = child(&world, base).id;
    assert!(world.physics.balanced);
    assert!(!impulses(&world).is_empty());

    let mut install = structure(base, vec![]);
    install.install.push(
        Placement::new(
            PartType::native(PartId::Rotor),
            support + IVec3::Z,
            Orientation::default(),
        )
        .supported_by(support),
    );
    let (due, _) = accept(&mut world, [install.into()]);
    assert_eq!(settle(&mut world, due).committed, 1);
    assert!(!world.physics.shafts.is_empty() && !world.physics.balanced);
    let h = DT / 4.;
    let expected = 9.81 * density(voxel::MaterialId(7)) * CELL.powi(3) * h;
    for i in 0..4 {
        let j: f64 = impulses(&world)
            .iter()
            .filter(|c| c.time == f64::from(i) * h)
            .map(|c| {
                assert_eq!((c.first, c.second), (base.local, fragment.local));
                (c.normal * c.normal_impulse + c.friction_impulse).z
            })
            .sum();
        assert!((j - expected).abs() < 1e-10, "{i} {j} {expected}");
    }
    #[cfg(feature = "test-support")]
    assert!(world.small_step_stats().is_none() && world.small_step_impulses().is_none());
    let mounted = world.snapshot(base).unwrap();
    let contacts = mounted.debug_contacts().unwrap();
    assert_eq!(contacts.source_tick, mounted.tick);
    assert!(contacts.events.is_empty());
    let support = contacts
        .final_contacts
        .iter()
        .filter(|c| c.supporting)
        .map(|c| c.normal_impulse)
        .sum::<f64>();
    assert!((support - 4. * expected).abs() < 1e-10);
    let key = mounted.parts.iter().next().unwrap().key();
    let remove = StructureCommand {
        target: base,
        action: Action::Dismantle,
        voxels: vec![Change {
            cell: IVec3::X,
            before: FULL,
            after: Symbol::AIR,
        }],
        remove: vec![key],
        install: vec![],
    };
    let (due, _) = accept(&mut world, [remove.into()]);
    assert_eq!(settle(&mut world, due).committed, 2);
    assert!(world.physics.shafts.is_empty());
    let released = world.snapshot(fragment).unwrap();
    assert!(!released.sleeping && released.linear.z < 0.);
    let frame = released.debug_contacts().unwrap();
    assert_eq!(frame.source_tick, released.tick);
    assert!(frame.events.is_empty() && !frame.final_contacts.is_empty());
    assert!(frame.final_contacts.iter().all(|c| !c.supporting
        && c.normal.z == 0.
        && c.normal_impulse == 0.
        && c.friction_impulse == DVec3::ZERO));
    assert!(impulses(&world).is_empty());
    #[cfg(feature = "test-support")]
    assert!(!world.small_step_stats().unwrap().reused_balance);
}

#[test]
#[cfg(feature = "test-support")]
fn substep_changes_update_integration_and_recertify_moving_balance() {
    let velocity = DVec3::new(0.75, 0.25, 0.);
    let (mut world, base) = island([BASE, IVec3::X, IVec3::X + STRUT, IVec3::X + TOP], velocity);
    let (due, _) = accept(
        &mut world,
        [brush(base, Action::Dismantle, IVec3::X + STRUT)],
    );
    world.advance_before(due).unwrap();
    world.set_contact_debug(true);
    let mut fall = 0.;
    for (tick, steps) in [4, 1, 3].into_iter().enumerate() {
        if tick != 0 {
            world
                .set_small_steps(SmallStepConfig {
                    substeps: steps,
                    ..Default::default()
                })
                .unwrap();
        }
        world.step([]).unwrap();
        fall += 9.81 * DT.powi(2) * (tick as f64 + (steps + 1) as f64 / (2 * steps) as f64);
        let body = child(&world, base);
        assert!((body.pose.translation.z + fall).abs() < 1e-12);
        assert_eq!(body.debug_contacts().unwrap().source_tick, body.tick);
    }
    world.advance_before(due + 60).unwrap();
    assert!(world.small_step_stats().unwrap().reused_balance);
    assert_eq!(child(&world, base).linear, velocity);
    let reactions = world.small_step_impulses().unwrap().to_vec();
    assert!(!reactions.is_empty());
    let source = world.physics.contact_source_tick.unwrap();
    assert!(
        world
            .set_small_steps(SmallStepConfig {
                substeps: 0,
                ..Default::default()
            })
            .is_err()
    );
    assert_eq!(world.physics.small_steps.substeps(), 3);
    assert!(world.physics.balanced && world.small_step_stats().unwrap().reused_balance);
    assert_eq!(world.small_step_impulses().unwrap(), reactions);
    assert_eq!(
        world.physics.contact_frame.as_ref().unwrap().source_tick,
        source
    );

    world.set_small_steps(SmallStepConfig::default()).unwrap();
    assert!(!world.physics.balanced);
    assert!(world.physics.contact_frame.is_none() && world.physics.contact_source_tick.is_none());
    let stats = world.small_step_stats().unwrap();
    assert!(!stats.reused_balance && stats.solves == 0 && stats.cached_rows == 0);
    assert!(world.small_step_impulses().unwrap().is_empty());
    world.step([]).unwrap();
    let body = child(&world, base);
    assert_eq!(body.debug_contacts().unwrap().source_tick, body.tick);
    assert!(!world.small_step_stats().unwrap().reused_balance);
    assert!(!world.small_step_impulses().unwrap().is_empty());
    world.step([]).unwrap();
    assert!(world.small_step_stats().unwrap().reused_balance);
    assert_eq!(child(&world, base).linear, velocity);
}

#[test]
#[cfg(feature = "test-support")]
fn small_steps_reuses_stationary_reactions_only_until_the_floor_changes() {
    let (mut world, id) = island(
        [BASE, IVec3::X, IVec3::X + STRUT, IVec3::X + TOP],
        DVec3::ZERO,
    );
    world.set_small_steps(SmallStepConfig::default()).unwrap();
    let (due, _) = accept(&mut world, [brush(id, Action::Dismantle, IVec3::X + STRUT)]);
    world.advance_before(due + 60).unwrap();
    let fragment = child(&world, id);
    let weight = fragment.free_mass.unwrap() * 9.81;
    for _ in 0..4 {
        world.step([]).unwrap();
        let stats = world.small_step_stats().unwrap();
        assert!(stats.reused_balance && stats.solves == 0);
        let load: f64 = world
            .small_step_impulses()
            .unwrap()
            .iter()
            .map(|c| c.normal_impulse)
            .sum();
        assert!((load / DT - weight).abs() < 1e-8);
    }
    let (due, _) = accept(&mut world, [brush(id, Action::Dismantle, IVec3::X)]);
    settle(&mut world, due);
    let released = world.snapshot(fragment.id).unwrap();
    assert!(!world.small_step_stats().unwrap().reused_balance);
    assert!(!released.sleeping && world.small_step_impulses().unwrap().is_empty());
    assert!((released.linear.z + 9.81 * DT).abs() < 1e-12);
    world
        .set_small_steps(SmallStepConfig {
            substeps: 1,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(world.small_step_stats().unwrap().solves, 0);
    assert!(world.small_step_impulses().unwrap().is_empty());
    world.step([]).unwrap();
    assert!((world.snapshot(fragment.id).unwrap().linear.z + 2. * 9.81 * DT).abs() < 1e-12);
}

#[test]
fn balanced_motion_matches_full_solves_until_the_floor_changes() {
    for velocity in [DVec3::ZERO, DVec3::new(0.75, 0.25, 0.)] {
        let (mut world, id) = island([BASE, IVec3::X, IVec3::X + STRUT, IVec3::X + TOP], velocity);
        let (at, _) = accept(&mut world, [brush(id, Action::Dismantle, IVec3::X + STRUT)]);
        world.advance_before(at + 60).unwrap();
        let fragment = child(&world, id).id;
        assert!(world.physics.balanced);
        let before_debug = world.snapshot(fragment).unwrap();
        world.set_contact_debug(true);
        world.step([]).unwrap();
        let debug = world.snapshot(fragment).unwrap();
        let contacts = debug.debug_contacts().unwrap();
        assert_eq!(contacts.tick, debug.tick);
        assert!(contacts.source_tick < contacts.tick);
        assert!(contacts.events.is_empty());
        assert!(!contacts.final_contacts.is_empty());
        assert!(
            contacts
                .final_contacts
                .iter()
                .all(|contact| contact.supporting)
        );
        let source_tick = contacts.source_tick;
        let prior_points: Vec<_> = contacts.final_contacts.iter().map(|c| c.point).collect();
        for offset in 1..=3 {
            world.step([]).unwrap();
            let frame = world.snapshot(fragment).unwrap();
            let contacts = frame.debug_contacts().unwrap();
            assert_eq!(contacts.source_tick, source_tick);
            assert_eq!(contacts.tick, frame.tick);
            assert_eq!(contacts.final_contacts.len(), prior_points.len());
            for (contact, point) in contacts.final_contacts.iter().zip(&prior_points) {
                let expected = *point + velocity * (DT * offset as f64);
                assert!(contact.point.distance(expected) <= 1e-14);
            }
        }
        world.set_contact_debug(false);
        assert!(world.snapshot(fragment).unwrap().debug_contacts().is_none());
        assert!(world.physics.balanced);
        assert!(
            world
                .snapshot(fragment)
                .unwrap()
                .pose
                .translation
                .distance(debug.pose.translation + velocity * (DT * 3.))
                <= 1e-14
        );
        assert_ne!(before_debug.tick, debug.tick);
        let mut reference: Vec<_> = world
            .physics
            .projection
            .iter()
            .map(|b| b.body.clone())
            .collect();
        let mut solver = SmallSteps::default();
        let mut broad = BroadPhase::default();
        for _ in 0..120 {
            solver.step(&mut broad, &mut reference, DT).unwrap();
            world.step([]).unwrap();
            assert!(world.physics.balanced);
            for (b, expected) in world.physics.projection.iter().zip(&reference) {
                assert_eq!(b.body.id, expected.id);
                assert_eq!(b.body.pose, expected.pose);
                assert_eq!(b.body.linear, expected.linear);
                assert_eq!(b.body.angular, expected.angular);
                assert_eq!(b.body.sleeping, expected.sleeping);
            }
        }
        let (at, _) = accept(&mut world, [brush(id, Action::Dismantle, IVec3::X)]);
        world.advance_before(at).unwrap();
        assert!(world.physics.balanced);
        world.step([]).unwrap();
        let released = world.snapshot(fragment).unwrap();
        assert!(!world.physics.balanced && !released.sleeping);
        assert_eq!(released.linear, velocity - DVec3::Z * (9.81 * DT));
    }
}

#[test]
fn cutting_underfoot_invalidates_jump_until_the_fragment_lands() {
    let deck = |z| (0..13).flat_map(move |x| (0..13).map(move |y| IVec3::new(x, y, z)));
    let post = || (1..13).map(|z| IVec3::new(6, 6, z));
    let feet = DVec3::new(6.5, 6.5, 14.) * CELL;
    for velocity in [DVec3::ZERO, DVec3::new(0.75, 0.25, 0.)] {
        let (mut world, parent) = island(deck(0).chain(post()).chain(deck(13)), velocity);
        world.spawn_player(feet).unwrap();
        let (due, _) = accept(
            &mut world,
            [EditCommand {
                target: parent,
                action: Action::Dismantle,
                material: FULL,
                cells: post().collect(),
            }
            .into()],
        );
        world.advance_before(due).unwrap();
        assert_eq!(world.player().unwrap().support.unwrap().body, parent.get());
        let jump = Control {
            jump: true,
            ..Control::default()
        };
        for tick in 0..25 {
            world.control(jump);
            world.step([]).unwrap();
            let platform = child(&world, parent);
            let player = world.player().unwrap();
            assert!(player.support.is_none(), "tick={tick}: {player:?}");
            assert!(player.velocity.abs_diff_eq(platform.linear, 1e-9));
            let relative = platform.pose.local(player.feet);
            assert!(
                relative.abs_diff_eq(feet, 1e-5),
                "tick={tick}: {relative:?}"
            );
        }
        world.advance_before(due + 90).unwrap();
        let platform = child(&world, parent);
        let player = world.player().unwrap();
        assert_eq!(player.support.unwrap().body, platform.id.get());
        assert!(platform.pose.local(player.feet).abs_diff_eq(feet, 1e-5));
        assert!(player.velocity.abs_diff_eq(velocity, 1e-6));
        world.control(jump);
        world.step([]).unwrap();
        assert!(world.player().unwrap().velocity.z > 0.);
    }
}

#[test]
fn building_rechecks_player_and_clips_only_brush_not_atomic_structure() {
    for atomic in [true, false] {
        let (mut world, id) = island(
            (0..48).flat_map(|x| (0..8).map(move |y| IVec3::new(x, y, 0))),
            DVec3::ZERO,
        );
        let near = IVec3::new(16, 4, 1);
        let far = IVec3::new(27, 4, 1);
        world.spawn_player(DVec3::new(0.5, 0.55, CELL)).unwrap();
        world.step([]).unwrap();
        assert!(!world.snapshot(id).unwrap().blocked_cell(near, FULL));
        let command = if atomic {
            structure(
                id,
                [near, far]
                    .map(|cell| Change {
                        cell,
                        before: Symbol::AIR,
                        after: FULL,
                    })
                    .into(),
            )
            .into()
        } else {
            EditCommand {
                target: id,
                action: Action::Place,
                material: FULL,
                cells: vec![near, far],
            }
            .into()
        };
        let (at, _) = accept(&mut world, [command]);
        world.control(Control {
            direction: DVec3::X,
            run: false,
            jump: false,
        });
        world.advance_before(at - 6).unwrap();
        world.control(Control::default());
        world.advance_before(at).unwrap();
        let state = world.snapshot(id).unwrap();
        assert!(state.blocked_cell(near, FULL), "{:?}", world.player());
        assert!(!state.blocked_cell(far, FULL));
        let report = world.step([]).unwrap();
        assert_eq!(report.committed, usize::from(!atomic));
        let state = world.snapshot(id).unwrap();
        assert!(state.voxels.symbol_at(near).is_air());
        assert_eq!(state.voxels.symbol_at(far).is_air(), atomic);
        assert_eq!(state.active().len(), 0);
    }
}

#[test]
fn support_checks_real_face_in_final_configuration() {
    let (mut world, id) = island([BASE], DVec3::ZERO);
    let mut install = structure(id, vec![]);
    let part = Placement::new(PartType::native(PartId::Cargo), TOP, Orientation::default())
        .supported_by(STRUT);
    install.install.push(part.clone());
    assert!(
        world
            .step_commands([install.clone().into()])
            .unwrap()
            .accepted[0]
            .is_err()
    );
    assert!(part.supported_by(BASE).resolve().is_err());
    install.voxels.push(Change {
        cell: STRUT,
        before: Symbol::AIR,
        after: FULL,
    });
    let (at, _) = accept(&mut world, [install.into()]);
    assert_eq!(settle(&mut world, at).committed, 2);
    let change = Change {
        cell: STRUT,
        before: FULL,
        after: Symbol::from_geometry(Shape::RampUpXPos as u8, 7),
    };
    let (at, _) = accept(&mut world, [structure(id, vec![change]).into()]);
    assert_eq!(settle(&mut world, at).committed, 0);
    assert_eq!(world.snapshot(id).unwrap().voxels.symbol_at(STRUT), FULL);
}
