use super::*;
use isleward_logic::material::{OAK, STEEL_PANEL};
use voxel::{Face, Spin};

const ARMS: [i32; 2] = [9, 7];

fn beam(target: SpatialId, start: i32) -> StructureCommand {
    let mut order = build(
        target,
        (start..3).flat_map(|x| (1..3).map(move |y| IVec3::new(x, y, 1))),
    );
    for v in &mut order.voxels {
        v.after = Symbol::cube(STEEL_PANEL);
    }
    order
}

fn assemble<const N: usize>(
    height: i32,
    lengths: [i32; N],
    deck: [std::ops::Range<i32>; 2],
    anchor: IVec3,
) -> (LogicWorld, [RotorState; N]) {
    let mut world = LogicWorld::default();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let steel = Symbol::cube(STEEL_PANEL);
    for x in deck[0].clone() {
        for y in deck[1].clone() {
            edit.set(IVec3::new(x, y, -1), steel).unwrap();
        }
    }
    for x in -2..2 {
        for z in 0..height + 2 {
            edit.set(IVec3::new(x, 0, z), steel).unwrap();
        }
    }
    edit.publish();
    let support = IVec3::new(-1, 0, height - 1);
    let base = world.spawn(model, Pose::IDENTITY).unwrap();
    world.enable_island(base, anchor, DVec3::ZERO).unwrap();
    let side = Orientation {
        base: Face::PosY,
        spin: Spin::Deg270,
    };
    let mut parent = base;
    let mut mount = support;
    let axes = lengths.map(|length| {
        let root = parent == base;
        let orientation = if root { side } else { Orientation::default() };
        commit(&mut world, install(parent, mount, orientation));
        let axis = rotor(&world, parent);
        if root {
            run(&mut world, axis, 0, 1);
        }
        parent = axis.head;
        mount = IVec3::new(3 - length, 1, 1);
        commit(&mut world, beam(parent, mount.x));
        axis
    });
    world.set_contact_debug(true);
    (world, axes)
}

fn replay(
    height: i32,
    lengths: [i32; 2],
    sequence: &[[Option<i16>; 2]],
    period: u64,
) -> Result<(), String> {
    let support = IVec3::new(-1, 0, height - 1);
    let (mut world, axes) = assemble(height, lengths, [-16..16, -8..1], support);
    let start = world.next_tick();
    let mut touched = false;
    for i in 0..period * sequence.len() as u64 {
        let targets = sequence[(i / period) as usize];
        let commands = axes
            .into_iter()
            .zip(targets)
            .filter(|_| i.is_multiple_of(period))
            .map(|(a, t)| drive(a, t.is_some(), t.unwrap_or(15)));
        let previous = axes.map(|r| rotor(&world, r.base));
        let report = world.step_commands(commands).map_err(|e| {
            format!(
                "{height} {lengths:?} {targets:?}, tick {} (+{i}) {e}, q,w={:?}",
                start + i,
                previous.map(|r| (r.angle, r.rpm))
            )
        })?;
        assert_eq!(
            report.accepted.len(),
            if i.is_multiple_of(period) { 2 } else { 0 }
        );
        assert!(report.accepted.iter().all(Result::is_ok));
        let [a, b] = axes.map(|r| world.snapshot(r.head).unwrap());
        let [s, e] = [&a, &b].map(|x| x.rotor_head().unwrap());
        vector(
            a.pose.point(HUB * CELL),
            DVec3::new(0., -1., height as f64) * CELL,
        );
        vector(
            b.pose.point(HUB * CELL),
            a.pose
                .point(DVec3::new(4. - f64::from(lengths[0]), 2., 3.) * CELL),
        );
        vector(a.angular, -DVec3::Y * (s.rpm * TAU / 60.));
        vector(b.angular, -DVec3::Y * ((s.rpm + e.rpm) * TAU / 60.));
        for (idx, (r, head)) in [(s, &a), (e, &b)].into_iter().enumerate() {
            assert_eq!(
                (r.key, r.head, head.tick),
                (axes[idx].key, axes[idx].head, start + i)
            );
            assert!(r.angle.is_finite() && r.load_n.is_finite() && r.load_n >= 0.);
            assert_eq!(
                (r.powered, r.target_rpm),
                (targets[idx].is_some(), targets[idx].unwrap_or(15))
            );
            assert!(r.power_w >= 0. && r.power_w <= 1800. + 1e-8);
            near(r.energy_j, previous[idx].energy_j + r.power_w * DT);
            if targets[idx].is_none() {
                near(r.power_w, 0.);
            }
            for x in [3. - f64::from(lengths[idx]), 3.] {
                for y in [1., 3.] {
                    let p = head.pose.point(DVec3::new(x, y, 1.) * CELL);
                    assert!(p.z >= -1e-10, "{height} {targets:?} {i} {p:?}");
                }
            }
        }
        let contacts = a.debug_contacts().unwrap();
        assert!(!contacts.truncated);
        for hit in &contacts.events {
            assert!(hit.penetration <= 1e-10 && (0.0..=DT).contains(&hit.time));
            if hit.first == axes[0].base || hit.second == axes[0].base {
                assert!((hit.point.z).abs() <= 1e-8);
                touched |= hit.normal_impulse > 0.;
            }
        }
    }
    if height >= 20 {
        assert!(!touched);
    } else {
        assert!(touched);
    }
    Ok(())
}

#[test]
fn unloaded_arm_bearings_do_not_collide_with_their_rotating_heads() {
    let (mut world, axes) = assemble(24, ARMS, [-48..48, -48..16], -IVec3::Z);
    for tick in 0..240 {
        let commands = axes
            .into_iter()
            .zip([15, -15])
            .filter(|_| tick == 0)
            .map(|(axis, rpm)| drive(axis, true, rpm));
        let report = world.step_commands(commands).unwrap();
        assert!(report.accepted.iter().all(Result::is_ok));
        let head = world.snapshot(axes[1].head).unwrap();
        let frame = head.debug_contacts().unwrap();
        assert!(!frame.truncated);
        for c in frame.events.iter().chain(&frame.final_contacts) {
            assert!(
                !axes.iter().any(|axis| {
                    (c.first == axis.base && c.second == axis.head)
                        || (c.first == axis.head && c.second == axis.base)
                }),
                "tick {tick}: {c:?}"
            );
        }
    }
}

#[test]
fn live_motors_publish_power_and_reverse_without_rebuilding_the_assembly() {
    let (mut world, axes) = assemble(20, ARMS, [-48..48, -48..16], -IVec3::Z);
    let mut energy = axes.map(|r| rotor(&world, r.base).energy_j);
    for (powered, targets) in [(true, [15, -15]), (true, [-15, 15]), (false, [15, 15])] {
        let mut moved = [false; 2];
        let initial = energy;
        for tick in 0..180 {
            let orders = axes
                .into_iter()
                .zip(targets)
                .filter(|_| tick == 0)
                .map(|(axis, target)| drive(axis, powered, target));
            let report = world.step_commands(orders).unwrap();
            assert_eq!(report.accepted.len(), if tick == 0 { 2 } else { 0 });
            assert!(report.accepted.iter().all(Result::is_ok));
            for (i, axis) in axes.iter().enumerate() {
                let state = rotor(&world, axis.base);
                assert_eq!((state.key, state.head), (axis.key, axis.head));
                assert_eq!((state.powered, state.target_rpm), (powered, targets[i]));
                assert!((0.0..=1800.).contains(&state.power_w));
                assert!(state.load_n.is_finite() && state.load_n >= 0.);
                near(state.energy_j, energy[i] + DT * state.power_w);
                energy[i] = state.energy_j;
                moved[i] |= state.rpm * f64::from(targets[i]) > 0.;
            }
        }
        if powered {
            assert_eq!(moved, [true; 2]);
            assert!(
                energy
                    .into_iter()
                    .zip(initial)
                    .all(|(end, start)| end > start)
            );
        } else {
            assert_eq!(energy, initial);
        }
    }
}

#[test]
fn two_horizontal_rotors_carry_offset_steel_arms_above_and_against_the_deck() {
    let mut failures = Vec::new();
    for height in [6, 8, 20] {
        for targets in [
            [None, None],
            [Some(15), None],
            [None, Some(-15)],
            [Some(15), Some(15)],
            [Some(30), Some(-30)],
            [Some(0), Some(0)],
        ] {
            if let Err(e) = replay(height, ARMS, &[targets], 180) {
                failures.push(e);
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn long_running_horizontal_arms_and_control_changes_keep_both_pivots() {
    let cycle = [
        [Some(15), Some(15)],
        [None, None],
        [Some(-30), Some(30)],
        [Some(0), None],
        [None, Some(15)],
        [Some(30), Some(-30)],
        [Some(0), Some(0)],
        [Some(-15), Some(-15)],
    ];
    let mut failures = Vec::new();
    for (height, sequence, period) in [
        (6, &cycle[..1], 8_000),
        (8, &cycle[..], 1_000),
        (20, &cycle[..], 1_000),
    ] {
        if let Err(e) = replay(height, ARMS, sequence, period) {
            failures.push(e);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn alternating_motors_release_and_pick_up_the_arm_across_nearby_grid_sizes() {
    let controls = [
        [None, None],
        [Some(15), None],
        [Some(15), Some(-15)],
        [None, Some(30)],
        [Some(-30), Some(0)],
    ];
    let mut failures = Vec::new();
    for height in [5, 7] {
        for lengths in [[7, 5], [8, 6], [9, 7], [10, 8]] {
            if let Err(e) = replay(height, lengths, &controls, 120) {
                failures.push(e);
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn short_forearms_can_drop_onto_the_deck_and_restart_under_load() {
    let controls = [
        [None, None],
        [Some(15), Some(15)],
        [Some(15), None],
        [Some(-15), Some(15)],
        [None, None],
        [Some(-15), Some(-15)],
    ];
    let mut failures = Vec::new();
    for height in [4, 5, 6, 7] {
        for lengths in [[8, 5], [8, 6], [9, 6], [10, 6]] {
            if let Err(e) = replay(height, lengths, &controls, 90) {
                failures.push(e);
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn drop_chain<const N: usize>(lengths: [i32; N]) {
    let height = 20;
    let (mut world, axes) = assemble(height, lengths, [-48..48, -48..16], -IVec3::Z);
    let island = axes[0].base;
    let cut = StructureCommand {
        action: Action::Dismantle,
        voxels: (-2..2)
            .map(|x| isleward_logic::placement::Change {
                cell: IVec3::new(x, 0, 0),
                before: Symbol::cube(STEEL_PANEL),
                after: Symbol::AIR,
            })
            .collect(),
        ..build(island, [])
    };
    let due = world.next_tick() + cut.action.duration();
    let orders = axes.map(|a| drive(a, false, 15));
    let report = world
        .step_commands(orders.into_iter().chain([cut.into()]))
        .unwrap();
    assert_eq!(report.accepted.len(), N + 1);
    assert!(report.accepted.iter().all(Result::is_ok));
    let tx = report.accepted[N].as_ref().unwrap().transaction.unwrap();
    world.advance_before(due).unwrap();
    let before = axes.map(|a| rotor(&world, a.base));
    let mut touched_post = false;
    let mut touched_arm = false;
    let mut multiple = false;
    let mut tipped = false;
    let mut swung = [false; N];
    let mut post = None;
    for tick in due..due + 600 {
        let report = world
            .step([])
            .unwrap_or_else(|e| panic!("arms={lengths:?} tick={tick} {e}"));
        if tick == due {
            assert!(matches!(report.outcomes.as_slice(), [Outcome::Committed(id, _)] if *id == tx));
            assert!(world.snapshot(island).unwrap().rotor(axes[0].key).is_none());
            assert_eq!(world.snapshots().len(), N + 2);
            let id = world
                .snapshot(axes[0].head)
                .unwrap()
                .rotor_head()
                .unwrap()
                .base;
            assert_ne!(id, island);
            post = Some(id);
        }
        let root = post.unwrap();
        let mut parent = world.snapshot(root).unwrap();
        assert!(parent.free_mass.is_some());
        tipped |= (parent.pose.rotation * DVec3::Z).z < std::f64::consts::FRAC_1_SQRT_2;
        let contacts = parent.debug_contacts().unwrap();
        assert!(!contacts.truncated);
        let mut first = None;
        for hit in &contacts.events {
            assert!(
                (0.0..=DT).contains(&hit.time) && hit.penetration <= 1e-10,
                "{tick} {hit:?}"
            );
            if hit.normal_impulse <= 0. || (hit.first != island && hit.second != island) {
                continue;
            }
            let id = if hit.first == island {
                hit.second
            } else {
                hit.first
            };
            touched_post |= id == root;
            touched_arm |= axes.iter().any(|a| a.head == id);
            let (time, other) = *first.get_or_insert((hit.time, id));
            multiple |= time == hit.time && other != id;
            if time != hit.time {
                first = Some((hit.time, id));
            }
        }
        let mut pivot = DVec3::new(0., -1., height as f64) * CELL;
        for (i, old) in before.iter().enumerate() {
            let head = world.snapshot(old.head).unwrap();
            let r = head.rotor_head().unwrap();
            assert_eq!(
                (r.key, r.base, r.head, head.tick),
                (old.key, parent.id, old.head, tick)
            );
            assert_eq!(parent.rotor(old.key), Some(r));
            assert!(!r.powered && r.power_w == 0. && r.energy_j == old.energy_j);
            assert!(r.angle.is_finite() && r.rpm.is_finite() && r.load_n.is_finite());
            vector(parent.pose.point(pivot), head.pose.point(HUB * CELL));
            let axis = head.pose.rotation * DVec3::Z;
            let local = if i == 0 { -DVec3::Y } else { DVec3::Z };
            vector(axis, parent.pose.rotation * local);
            let turn = DQuat::from_axis_angle(local, r.angle);
            vector(
                head.pose.rotation * DVec3::X,
                parent.pose.rotation * (turn * DVec3::X),
            );
            // 根体快照尚未接收延迟一刻的反冲，臂间角速度已经同刻结算。
            if i > 0 {
                vector(head.angular, parent.angular + axis * (r.rpm * TAU / 60.));
            }
            swung[i] |= (r.angle - old.angle).abs() > 0.01;
            parent = head;
            pivot = DVec3::new(4. - f64::from(lengths[i]), 2., 3.) * CELL;
        }
    }
    assert!(
        touched_post && touched_arm && multiple && tipped,
        "arms={lengths:?} {touched_post} {touched_arm} {multiple} {tipped}"
    );
    assert!(swung.iter().all(|v| *v), "arms={lengths:?} swung={swung:?}");
    assert_eq!(world.next_tick(), due + 600);
}

#[test]
fn detached_double_arm_keeps_both_pivots_through_landing() {
    drop_chain([9, 7]);
}

#[test]
fn detached_triple_arm_swings_and_lands_with_the_post() {
    drop_chain([9, 7, 6]);
}

#[test]
fn detached_four_arms_share_deck_support() {
    drop_chain([9, 7, 6, 6]);
}

#[test]
fn detached_side_rotor_falls_with_its_post_and_keeps_the_disk_attached() {
    for driven_ticks in [0, 12, 18, 24, 30, 36, 48, 60, 72, 90, 120] {
        let mut world = LogicWorld::default();
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        for x in -48..16 {
            for y in -40..16 {
                edit.set(IVec3::new(x, y, 0), Symbol::cube(STEEL_PANEL))
                    .unwrap();
            }
        }
        for x in -22..-18 {
            for z in 1..22 {
                edit.set(IVec3::new(x, -12, z), Symbol::cube(OAK)).unwrap();
            }
        }
        edit.publish();
        let base = world.spawn(model, Pose::IDENTITY).unwrap();
        world.enable_island(base, IVec3::ZERO, DVec3::ZERO).unwrap();
        let cargo = std::array::from_fn::<_, 8, _>(|i| {
            let at = DVec3::new(-16. + i as f64 * 4., 8., 1.) * CELL;
            (drop_box(&mut world, at, DVec3::ZERO), at)
        });
        let side = Orientation {
            base: Face::PosY,
            spin: Spin::Deg270,
        };
        commit(&mut world, install(base, IVec3::new(-21, -12, 19), side));
        let axis = rotor(&world, base);
        let pivot = DVec3::new(-20., -13., 20.) * CELL;
        vector(
            world.snapshot(axis.head).unwrap().pose.point(HUB * CELL),
            pivot,
        );
        let mut arm = beam(axis.head, -11);
        for v in &mut arm.voxels {
            v.cell = IVec3::new(v.cell.y, v.cell.x, v.cell.z);
        }
        commit(&mut world, arm);
        if driven_ticks > 0 {
            let stop = world.next_tick() + driven_ticks;
            world
                .step_commands([drive(axis, true, 15)])
                .unwrap()
                .accepted[0]
                .as_ref()
                .unwrap();
            world.advance_before(stop).unwrap();
            let running = rotor(&world, base);
            assert!(running.powered && running.target_rpm == 15 && running.energy_j > 0.);
            world
                .step_commands([drive(axis, false, 15)])
                .unwrap()
                .accepted[0]
                .as_ref()
                .unwrap();
        }
        let cut = StructureCommand {
            action: Action::Dismantle,
            voxels: (-22..-18)
                .map(|x| isleward_logic::placement::Change {
                    cell: IVec3::new(x, -12, 1),
                    before: Symbol::cube(OAK),
                    after: Symbol::AIR,
                })
                .collect(),
            ..build(base, [])
        };
        commit(&mut world, cut);
        let moved = world.snapshot(axis.head).unwrap().rotor_head().unwrap();
        assert_ne!(moved.base, base);
        assert_eq!(world.snapshots().len(), 11);
        near(
            world.snapshot(moved.base).unwrap().free_mass.unwrap(),
            141.1875,
        );
        let start = world.next_tick();
        world.set_contact_debug(true);
        let mut touched = false;
        for i in 0..600 {
            world
                .step([])
                .unwrap_or_else(|e| panic!("driven_ticks={driven_ticks}, tick={} {e}", start + i));
            let post = world.snapshot(moved.base).unwrap();
            let disk = world.snapshot(axis.head).unwrap();
            let r = disk.rotor_head().unwrap();
            assert_eq!(post.rotor(axis.key), Some(r));
            assert!(!r.powered && r.power_w == 0. && r.energy_j == moved.energy_j);
            vector(post.pose.point(pivot), disk.pose.point(HUB * CELL));
            for hit in &disk.debug_contacts().unwrap().events {
                assert!(
                    hit.penetration <= 1e-10 && (0.0..=DT).contains(&hit.time),
                    "driven_ticks={driven_ticks}, tick={} {hit:?}",
                    start + i
                );
                touched |= (hit.first == moved.base || hit.second == moved.base)
                    && hit.normal_impulse > 0.;
            }
        }
        assert!(touched);
        assert_eq!(world.next_tick(), start + 600);
        for (id, at) in cargo {
            let b = world.snapshot(id).unwrap();
            assert!(b.sleeping);
            vector(b.pose.translation, at);
        }
    }
}

#[test]
fn long_perpendicular_arms_coast_and_restart_over_the_workshop_deck() {
    let mut world = LogicWorld::default();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in -72..72 {
        for y in -64..72 {
            edit.set(IVec3::new(x, y, -1), Symbol::cube(STEEL_PANEL))
                .unwrap();
        }
    }
    for x in -33..-29 {
        for z in 0..20 {
            edit.set(
                IVec3::new(x, -3, z),
                Symbol::cube(isleward_logic::material::OAK),
            )
            .unwrap();
        }
    }
    edit.publish();
    let support = IVec3::new(-31, -3, 16);
    let base = world.spawn(model, Pose::IDENTITY).unwrap();
    world.enable_island(base, support, DVec3::ZERO).unwrap();
    let cargo = std::array::from_fn::<_, 8, _>(|i| {
        let at = DVec3::new(16. + i as f64 * 4., 8., 0.) * CELL;
        (drop_box(&mut world, at, DVec3::ZERO), at)
    });
    let side = Orientation {
        base: Face::PosY,
        spin: Spin::Deg0,
    };
    commit(&mut world, install(base, support, side));
    let a = rotor(&world, base);
    run(&mut world, a, 0, 1);
    commit(&mut world, beam(a.head, -11));
    commit(
        &mut world,
        install(a.head, IVec3::new(-10, 1, 1), Orientation::default()),
    );
    let b = rotor(&world, a.head);
    let mut forearm = beam(b.head, -13);
    for v in &mut forearm.voxels {
        v.cell = IVec3::new(v.cell.y, v.cell.x, v.cell.z);
    }
    commit(&mut world, forearm);
    assert_eq!(world.snapshots().len(), 11);
    world.set_contact_debug(true);
    let mut touched = false;
    let mut powered_motion = false;
    for targets in [
        [None, None],
        [Some(15), Some(15)],
        [None, None],
        [Some(-15), Some(15)],
        [None, None],
    ] {
        for t in 0..1600 {
            let commands = [a, b]
                .into_iter()
                .zip(targets)
                .filter(|_| t == 0)
                .map(|(r, rpm)| drive(r, rpm.is_some(), rpm.unwrap_or(15)));
            let result = world.step_commands(commands).unwrap();
            assert_eq!(result.accepted.len(), if t == 0 { 2 } else { 0 });
            assert!(result.accepted.iter().all(Result::is_ok));
            let [s, e] = [a, b].map(|r| world.snapshot(r.head).unwrap());
            vector(s.pose.point(HUB * CELL), DVec3::new(-31., -4., 17.) * CELL);
            vector(
                e.pose.point(HUB * CELL),
                s.pose.point(DVec3::new(-9., 2., 3.) * CELL),
            );
            for (head, xs, ys, rpm) in [
                (&s, [-11., 3.], [1., 3.], targets[0]),
                (&e, [1., 3.], [-13., 3.], targets[1]),
            ] {
                let r = head.rotor_head().unwrap();
                assert_eq!(
                    (r.powered, r.target_rpm),
                    (rpm.is_some(), rpm.unwrap_or(15))
                );
                assert!(r.load_n.is_finite() && r.power_w >= 0. && r.power_w <= 1800. + 1e-8);
                if r.powered {
                    powered_motion |= r.power_w > 0. && r.rpm.abs() > 1.;
                } else {
                    assert_eq!(r.power_w, 0.);
                }
                for x in xs {
                    for y in ys {
                        let p = head.pose.point(DVec3::new(x, y, 1.) * CELL);
                        assert!(p.z >= -1e-10, "tick={} {p:?}", head.tick);
                    }
                }
            }
            let contacts = e.debug_contacts().unwrap();
            assert!(!contacts.truncated);
            for hit in &contacts.events {
                if hit.first == b.head || hit.second == b.head {
                    assert!(hit.penetration <= 1e-10 && (0.0..=DT).contains(&hit.time));
                    touched |= !e.rotor_head().unwrap().powered
                        && hit.normal_impulse > 0.
                        && hit.point.z.abs() <= 1e-8;
                }
            }
            for (id, at) in cargo {
                let box_ = world.snapshot(id).unwrap();
                assert!(box_.sleeping);
                vector(box_.pose.translation, at);
            }
        }
    }
    assert!(touched && powered_motion);
}
