use super::*;

const G: f64 = 9.81;

fn slab(center: IVec3) -> impl Iterator<Item = IVec3> {
    (-1..=1).flat_map(move |x| (-1..=1).map(move |y| center + IVec3::new(x, y, 0)))
}

fn solid(cells: impl IntoIterator<Item = IVec3>) -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for cell in cells {
        edit.set(cell, FULL).unwrap();
    }
    edit.publish();
    model
}

fn load(world: &LogicWorld, lower: SpatialId, upper: SpatialId, expected: f64) {
    let snap = world.snapshot(upper).unwrap();
    let frame = snap.debug_contacts().unwrap();
    assert!(!frame.truncated && frame.tick == snap.tick);
    let mut j = DVec3::ZERO;
    for c in &frame.final_contacts {
        let sign = match (c.first, c.second) {
            p if p == (lower, upper) => 1.,
            p if p == (upper, lower) => -1.,
            _ => continue,
        };
        assert!(c.normal_impulse >= 0.);
        if c.normal_impulse > 1e-10 {
            assert!(c.supporting);
        }
        j += sign * (c.normal * c.normal_impulse + c.friction_impulse);
    }
    assert!(
        j.distance(expected * DVec3::Z) < 1e-8,
        "tick={} {lower:?}->{upper:?} J={j:?}, expected={expected} N s",
        frame.tick
    );
}

fn cut(free: bool, cancel: bool, x: i32, v: DVec3) {
    let center = IVec3::X * x;
    let foot = center + IVec3::Z * i32::from(free);
    let post = foot + IVec3::Z;
    let tray = post + IVec3::Z;
    let floor = slab(center).chain((x..=0).map(|x| x * IVec3::X));
    let stand = [post].into_iter().chain(slab(tray));
    let (mut world, base, owner) = if free {
        let (mut world, base) = island(floor, v);
        let owner = world
            .spawn_rigid(solid(slab(foot).chain(stand)), Pose::IDENTITY, v)
            .unwrap();
        (world, base, owner)
    } else {
        let (world, base) = island(floor.chain(stand), v);
        (world, base, base)
    };
    let cargo = [1, 2].map(|z| {
        world
            .spawn_rigid(solid([tray + z * IVec3::Z]), Pose::IDENTITY, v)
            .unwrap()
    });
    world.set_contact_debug(true);
    world.advance_before(90).unwrap();
    let unit = 1000. * CELL.powi(3);
    let weight = unit * G * DT;
    let (due, tickets) = accept(&mut world, [brush(owner, Action::Dismantle, post)]);
    world.advance_before(due).unwrap();
    let old = world.snapshot(owner).unwrap();
    assert!(world.physics.balanced && old.reserved(post));
    assert_eq!(old.tick + 1, due);
    assert_eq!(old.voxels.symbol_at(post), FULL);
    assert_eq!(old.voxels.symbol_at(tray), FULL);
    load(&world, owner, cargo[0], 2. * weight);
    load(&world, cargo[0], cargo[1], weight);
    if free {
        load(&world, base, owner, 21. * weight);
    }
    let report = world
        .step_commands(cancel.then_some(Command::Cancel(tickets[0])))
        .unwrap();
    assert_eq!(report.tick, due);
    if cancel {
        assert_eq!(report.outcomes, [Outcome::Cancelled(tickets[0])]);
        let now = world.snapshot(owner).unwrap();
        assert!(!now.reserved(post) && Arc::ptr_eq(&old.voxels, &now.voxels));
        assert_eq!(world.snapshots().len(), 3 + usize::from(free));
        assert!(cargo.iter().all(|&id| world.snapshot(id).unwrap().sleeping));
        load(&world, owner, cargo[0], 2. * weight);
        return;
    }
    assert_eq!(report.outcomes, [Outcome::Committed(tickets[0], 1)]);
    let family = world.snapshots();
    assert_eq!(family.len(), 4 + usize::from(free));
    let find = |cell| {
        let mut found = family.iter().filter(|s| s.voxels.symbol_at(cell) == FULL);
        let s = found.next().unwrap();
        assert_eq!(s.family, owner);
        assert!(found.next().is_none());
        s.id
    };
    let lower = find(foot);
    let upper = find(tray);
    assert_ne!(lower, upper);
    assert!(lower == owner || upper == owner);
    assert!(
        family
            .iter()
            .all(|s| s.voxels.symbol_at(post).is_air() && !s.reserved(post))
    );
    assert_eq!(old.voxels.symbol_at(post), FULL);
    assert_eq!(world.snapshot(upper).unwrap().free_mass, Some(9. * unit));
    if free {
        assert_eq!(world.snapshot(lower).unwrap().free_mass, Some(9. * unit));
    } else {
        assert_eq!(base, lower);
    }
    let h = DT / 4.;
    let fall = |k: u32| G * h.powi(2) * f64::from(k * (k + 1)) / 2.;
    assert!(fall(37) < CELL && fall(38) > CELL);
    for n in 1..=90 {
        if n > 1 {
            let r = world.step([]).unwrap();
            assert!(r.outcomes.is_empty() && r.tick == due + u64::from(n - 1));
        }
        let reference = world.snapshot(base).unwrap().pose.translation;
        let dz = if n < 10 { fall(4 * n) } else { CELL };
        let vz = if n < 10 { -G * DT * f64::from(n) } else { 0. };
        for id in [upper, cargo[0], cargo[1]] {
            let s = world.snapshot(id).unwrap();
            assert!(
                s.linear.distance(v + vz * DVec3::Z) <= 1e-8,
                "tick={} id={id:?} v={:?} expected vz={vz}",
                s.tick,
                s.linear
            );
            assert!(
                s.angular.length() <= 1e-8 && s.pose.rotation.to_scaled_axis().length() <= 1e-8
            );
            assert!((s.pose.translation - reference + dz * DVec3::Z).length() <= 1e-8);
            if n < 10 {
                assert!(!s.sleeping);
            }
            if n == 90 {
                assert!(s.sleeping);
            }
        }
        let s = world.snapshot(upper).unwrap();
        let f = s.debug_contacts().unwrap();
        assert!(!f.truncated && f.tick == s.tick && f.source_tick >= due);
        if n < 10 {
            assert!(f.events.iter().chain(&f.final_contacts).all(|c| {
                ![upper, cargo[0], cargo[1]]
                    .iter()
                    .any(|&id| c.first == id || c.second == id)
                    || c.normal_impulse <= 1e-10
            }));
        } else if n == 10 {
            let t = h + (CELL - fall(37)) / (38. * G * h);
            let times = [t, 2. * h, 3. * h];
            let mut impulses = [0.; 3];
            for c in &f.events {
                if [lower, upper].contains(&c.first) && [lower, upper].contains(&c.second) {
                    let i = times
                        .iter()
                        .position(|&at| (c.time - at).abs() <= 1e-8 / (10. * G * DT))
                        .unwrap_or_else(|| panic!("unexpected landing event {c:?}"));
                    impulses[i] += c.normal_impulse;
                }
            }
            for (j, k) in impulses.into_iter().zip([38., 1., 1.]) {
                assert!(
                    (j - 11. * unit * G * h * k).abs() <= 1e-8,
                    "substep J={j} N s"
                );
            }
            let j = impulses.iter().sum::<f64>();
            assert!((j - 110. * weight).abs() <= 1e-8, "landing J={j} N s");
        } else if n == 90 {
            load(&world, lower, upper, 11. * weight);
            load(&world, upper, cargo[0], 2. * weight);
            load(&world, cargo[0], cargo[1], weight);
            if free {
                load(&world, base, lower, 20. * weight);
            }
        }
    }
}

#[test]
fn split_a_loaded_shelf_and_transfer_both_layers_on_impact() {
    for x in [0, -32] {
        for v in [DVec3::ZERO, DVec3::new(0.75, -0.25, 0.)] {
            for free in [false, true] {
                for cancel in [true, false] {
                    cut(free, cancel, x, v);
                }
            }
        }
    }
}

#[test]
fn dividing_a_loaded_beam_keeps_two_supports_until_one_is_retired() {
    for side in [-1, 1] {
        for v in [DVec3::ZERO, DVec3::new(-0.75, 0.25, 0.)] {
            let row = |z| (-2..=2).map(move |x| IVec3::new(x, 0, z));
            let (mut world, base) = island(row(0), v);
            let [beam, bridge] =
                [1, 2].map(|z| world.spawn_rigid(solid(row(z)), Pose::IDENTITY, v).unwrap());
            world.set_contact_debug(true);
            world.advance_before(90).unwrap();
            let weight = 1000. * CELL.powi(3) * G * DT;
            assert!(world.snapshot(bridge).unwrap().sleeping);
            load(&world, base, beam, 10. * weight);
            load(&world, beam, bridge, 5. * weight);
            let (due, tx) = accept(&mut world, [brush(beam, Action::Dismantle, STRUT)]);
            assert_eq!(
                settle(&mut world, due).outcomes,
                [Outcome::Committed(tx[0], 1)]
            );
            let group = world.snapshots();
            assert_eq!(group.len(), 4);
            let [remove, keep] = [side, -side].map(|x| {
                group
                    .iter()
                    .find(|s| s.voxels.symbol_at(IVec3::new(x, 0, 1)) == FULL)
                    .unwrap()
                    .id
            });
            assert_ne!(remove, keep);
            for n in 0..60 {
                if n > 0 {
                    world.step([]).unwrap();
                }
                let s = world.snapshot(bridge).unwrap();
                let f = s.debug_contacts().unwrap();
                assert!(!f.truncated && f.tick == due + n && f.source_tick >= due);
                if v == DVec3::ZERO && n < 29 {
                    assert!(!s.sleeping && !world.physics.balanced, "n={n}");
                    assert_eq!(f.source_tick, f.tick);
                }
                let center = s.pose.point((DVec3::splat(0.5) + 2. * DVec3::Z) * CELL);
                let mut j = [DVec3::ZERO; 2];
                let mut moment = DVec3::ZERO;
                for c in &f.final_contacts {
                    let (id, sign) = if c.first == bridge {
                        (c.second, -1.)
                    } else if c.second == bridge {
                        (c.first, 1.)
                    } else {
                        continue;
                    };
                    let index = [remove, keep].iter().position(|&x| x == id).unwrap();
                    let local =
                        (c.point - center).x * f64::from(if index == 0 { side } else { -side });
                    assert!((0.5 * CELL - 1e-10..=2.5 * CELL + 1e-10).contains(&local));
                    let impulse = sign * (c.normal_impulse * c.normal + c.friction_impulse);
                    j[index] += impulse;
                    moment += (c.point - center).cross(impulse);
                }
                assert!(
                    j.iter().all(|p| p.z > 0.)
                        && (j[0] + j[1]).distance(5. * weight * DVec3::Z) < 1e-8
                );
                assert!(moment.length() < 1e-9);
                assert!(s.linear.distance(v) < 1e-8 && s.angular.length() < 1e-8);
            }
            let command = EditCommand {
                target: remove,
                action: Action::Dismantle,
                material: FULL,
                cells: [side, 2 * side].map(|x| IVec3::new(x, 0, 1)).to_vec(),
            };
            let (at, tx) = accept(&mut world, [command.into()]);
            world.advance_before(at).unwrap();
            assert!(world.snapshot(bridge).unwrap().sleeping);
            assert!(
                matches!(&world.step([]).unwrap().outcomes[..], [Outcome::Committed(ticket, _)] if *ticket == tx[0])
            );
            assert!(world.snapshot(remove).is_none());
            let b = world.snapshot(bridge).unwrap();
            assert!(!b.sleeping && b.linear.z < 0. && b.angular.y * f64::from(side) > 0.);
            let contacts = b.debug_contacts().unwrap();
            assert_eq!(contacts.source_tick, at);
            assert!(
                !contacts.truncated
                    && contacts
                        .events
                        .iter()
                        .chain(&contacts.final_contacts)
                        .all(|c| c.first != remove && c.second != remove)
            );
        }
    }
}
