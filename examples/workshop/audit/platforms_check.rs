use super::*;
use platforms::{DOCK, DOCK_PINS, HOME, SITES};
use voyage::TRANSIT_SECONDS;

pub(super) fn travel(
    h: &mut Workshop,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    h.grab(true)?;
    let start = h.camera.clone();
    let mut aim = start.clone();
    aim.look_at(SITES[DOCK].ring());
    let launch = 120;
    let arrival = launch + (TRANSIT_SECONDS * 60.).round() as u64;
    for frame in 0..arrival + 60 {
        if frame == launch {
            assert_eq!(h.navigation().unwrap().aiming.unwrap().target, Some(DOCK));
            h.launch_travel()?;
        } else {
            h.advance(h.tick + 1)?;
        }
        if frame < launch {
            let t = ((frame as f64 - 30.) / 54.).clamp(0., 1.);
            let u = t * t * (3. - 2. * t);
            h.camera.yaw = start.yaw + (aim.yaw - start.yaw) * u;
            h.camera.pitch = start.pitch + (aim.pitch - start.pitch) * u;
        } else if frame > launch && h.traveling() {
            h.advance_travel(1. / 60.);
        }
        assert_eq!(h.traveling(), (launch..arrival).contains(&frame));
        draw(h, &format!("{frame:04}"))?;
    }
    assert_eq!(h.navigation().unwrap().current, Some(DOCK));
    assert_eq!(h.camera.position, h.deck().player.unwrap().eye());
    Ok(())
}

pub(super) fn replay(
    h: &mut Workshop,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    draw(h, "00-arrival")?;
    assert!(h.navigation().unwrap().aiming.is_none());
    h.check_controls_at(1., &[("resume".into(), panel::Message::Resume)]);
    h.click_ui("resume".into())?;
    assert!(h.captured);
    assert!(!h.navigation_key(KeyCode::KeyM, false)?);
    let aim = h.navigation().unwrap().aiming.unwrap();
    assert!(aim.anchors.iter().flatten().count() >= 2);
    assert_eq!(aim.target, None);
    h.launch_travel()?;
    assert!(!h.traveling());
    draw(h, "01-beacons")?;
    target_gate(h, DOCK);
    draw(h, "01-aim")?;
    for tool in [Tool::Build, Tool::Weld, Tool::Gravity] {
        h.equip(tool)?;
        assert!(h.navigation().unwrap().aiming.is_none());
        h.launch_travel()?;
        assert!(!h.traveling());
    }
    h.equip(Tool::Hand)?;
    assert!(h.navigation_key(KeyCode::KeyF, false)?);
    let bearing = h.navigation().unwrap().bearing.unwrap();
    assert_eq!(bearing.target, DOCK);
    assert!(bearing.turn.abs() < 1.);
    draw(h, "02-flight")?;
    assert!(h.navigation_key(KeyCode::Backspace, false)?);
    assert!(h.navigation().unwrap().bearing.is_none());
    h.jump_pending = true;
    let initial: Vec<_> = h
        .states
        .iter()
        .map(|s| (s.id, s.structure_revision))
        .collect();
    for (step, i) in (1..SITES.len()).chain([HOME]).enumerate() {
        if i == DOCK {
            let before = h.camera.position;
            h.launch_travel()?;
            assert!(!h.jump_pending && h.traveling() && h.captured);
            assert!(h.navigation().unwrap().cinematic);
            assert_eq!(h.camera.position, before);
            let tick = h.tick;
            h.launch_travel()?;
            assert_eq!(h.tick, tick);
            for key in [KeyCode::KeyE, KeyCode::KeyB, KeyCode::KeyQ, KeyCode::F4] {
                assert!(h.navigation_key(key, false)?);
            }
            for k in 1..=8 {
                h.advance(tick + 18 * k)?;
                h.advance_travel(TRANSIT_SECONDS / 8.);
                if k != 8 {
                    assert!(h.traveling());
                    draw(h, &format!("02-transit-{k}"))?;
                }
            }
        } else {
            visit(h, i)?;
        }
        assert!(h.captured && !h.traveling());
        assert!(!h.navigation().unwrap().cinematic);
        let player = h.deck().player.unwrap();
        assert!(player.feet.distance(SITES[i].feet()) < 1e-5);
        assert_eq!(h.camera.position, player.eye());
        assert_eq!(h.navigation().unwrap().current, Some(i));
        assert!(h.navigation().unwrap().bearing.is_none());
        assert!(
            initial
                .iter()
                .copied()
                .eq(h.states.iter().map(|s| (s.id, s.structure_revision)))
        );
        draw(h, &format!("{:02}-site-{i}", step + 3))?;
        if i == DOCK {
            ship_check::replay(h, &mut draw)?;
        }
        if i == platforms::DRIVE {
            assert!(h.rotor_key(KeyCode::KeyE, false)?);
            assert!(h.rotor_menu.is_some() && h.navigation().unwrap().aiming.is_none());
            draw(h, "06-motor")?;
            assert!(h.rotor_key(KeyCode::Escape, false)?);
        }
    }
    h.debug_camera = true;
    assert!(h.navigation().is_none());
    h.set_view(DVec3::new(86., -236., 166.), DVec3::new(0., -40., 0.));
    draw(h, "09-overview")?;
    for (i, s) in SITES.iter().enumerate() {
        let center = s.origin.as_dvec3();
        let distance = f64::from(s.size[0].max(s.size[1]));
        h.set_view(
            center + DVec3::new(0.45, -0.74, 0.49) * distance,
            center + DVec3::Z * 2.,
        );
        draw(h, &format!("{:02}-aerial-{i}", i + 10))?;
    }
    h.set_view(DVec3::new(3.5, 1., 2.), SITES[HOME].feet() + DVec3::Z * 2.);
    draw(h, "15-gate")?;
    h.debug_camera = false;
    h.home();
    let site = SITES[platforms::FREE];
    let target = h
        .states
        .iter()
        .find(|s| s.pose.translation == site.origin.as_dvec3())
        .unwrap()
        .id;
    let Driver::Replay(world) = &mut h.driver else {
        unreachable!()
    };
    let place = EditCommand {
        target,
        action: crate::placement::Action::Place,
        cells: vec![site.pad],
        material: Symbol::cube(21),
    };
    let tx = world
        .step_commands([place.into()])
        .map_err(BootError::Generic)?
        .accepted
        .pop()
        .unwrap()
        .unwrap()
        .transaction
        .unwrap();
    target_gate(h, platforms::FREE);
    let before = (h.camera.position, h.camera.forward());
    h.launch_travel()?;
    assert!(!h.traveling() && h.captured);
    assert!(!h.navigation().unwrap().cinematic);
    assert_eq!(h.navigation().unwrap().current, Some(HOME));
    assert_eq!(before, (h.camera.position, h.camera.forward()));
    assert_eq!(h.notice.unwrap().1, "落点正在施工，请稍后再试");
    draw(h, "16-occupied")?;
    let Driver::Replay(world) = &mut h.driver else {
        unreachable!()
    };
    let cancel = world
        .step_commands([Command::Cancel(tx)])
        .map_err(BootError::Generic)?;
    assert!(cancel.accepted[0].is_ok());
    visit(h, platforms::FREE)?;
    target_gate(h, HOME);
    draw(h, "16-through-ring")?;
    dock_round_trip(h, &mut draw)?;
    realtime_return(h)
}

fn target_gate(h: &mut Workshop, site: usize) {
    h.camera.look_at(SITES[site].ring());
    assert_eq!(h.navigation().unwrap().aiming.unwrap().target, Some(site));
}

fn visit(h: &mut Workshop, site: usize) -> GameResult {
    target_gate(h, site);
    h.launch_travel()?;
    assert!(h.traveling());
    h.advance_travel(TRANSIT_SECONDS);
    assert!(h.captured && !h.traveling());
    assert_eq!(h.navigation().unwrap().current, Some(site));
    Ok(())
}

fn dock_round_trip(
    h: &mut Workshop,
    draw: &mut impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    visit(h, DOCK)?;
    let station = h.hit().unwrap().0;
    let dock = station.id;
    let cargo = station.parts.iter().next().unwrap().key();
    let origin = SITES[DOCK].origin.as_dvec3();
    let mut hint = h.navigation().unwrap().hint.unwrap();
    for (index, pin) in DOCK_PINS.into_iter().enumerate() {
        h.activate_tool(Tool::Build)?;
        assert!(h.navigation().unwrap().hint.is_none());
        h.brush.toggle_removal();
        let dismantle = h.navigation().unwrap().hint.unwrap();
        assert_eq!(dismantle != hint, index == 0);
        h.begin_input(h.tick + 1)?;
        h.follow_player();
        h.camera.look_at(origin + (pin.as_dvec3() + 0.5) / 8.);
        h.begin_build();
        assert_eq!(h.brush.owner(), Some(dock));
        h.release()?;
        h.advance(h.tick + crate::placement::Action::Dismantle.duration())?;
        let state = h.states.iter().find(|s| s.id == dock).unwrap();
        assert!(state.voxels.symbol_at(pin).is_air());
        assert_eq!(state.family_size(), index + 1);
        assert_eq!(state.parts.get(cargo).is_some(), index == 0);
        h.equip(Tool::Hand)?;
        h.home();
        let next = h.navigation().unwrap().hint.unwrap();
        assert_ne!(hint, next);
        hint = next;
        if index == 0 {
            draw(h, "17-one-pin")?;
        }
    }
    let table = h
        .states
        .iter()
        .find(|s| s.family == dock && s.id != dock)
        .unwrap();
    let id = table.id;
    assert!(table.parts.get(cargo).is_some() && table.linear.z < 0.);
    visit(h, HOME)?;
    h.advance(h.tick + 90)?;
    visit(h, DOCK)?;
    let table = h.states.iter().find(|s| s.id == id).unwrap();
    assert!(table.pose.translation.z < origin.z - 0.5);
    assert!(table.parts.get(cargo).is_some());
    let rest = table.pose;
    assert_eq!(h.navigation().unwrap().hint, Some(hint));
    draw(h, "18-returned")?;
    let scene = h.renderer.as_ref().unwrap();
    for s in h.states.iter().filter(|s| s.family == dock) {
        assert_eq!(scene.published_structure(s.id), Some(s.structure_revision));
        assert_eq!(scene.published_revision(s.id), Some(s.voxels.version()));
    }
    h.activate_tool(Tool::Gravity)?;
    h.camera
        .look_at(rest.point(DVec3::new(171.5, -95.5, 7.5) / 8.));
    assert_eq!(h.hit().unwrap().0.id, id);
    h.start_grab()?;
    h.reel_held(-6)?;
    h.advance(h.tick + 80)?;
    h.camera.pitch = 0.;
    h.aim_held()?;
    h.advance(h.tick + 90)?;
    let carried = h.states.iter().find(|s| s.id == id).unwrap();
    assert!(carried.parts.get(cargo).is_some() && carried.grip.is_some());
    assert!(
        carried.pose.translation.z > rest.translation.z + 0.4,
        "{:?}",
        carried.pose
    );
    draw(h, "19-carry")?;
    h.drop_held()?;
    h.advance(h.tick + 1)?;
    Ok(())
}

fn realtime_return(h: &mut Workshop) -> GameResult {
    let Driver::Replay(world) = &mut h.driver else {
        unreachable!()
    };
    h.driver = Driver::Live(Realtime::start_scene(*std::mem::take(world)));
    h.equip(Tool::Hand)?;
    for (target, dismiss) in [(HOME, true), (platforms::CAMP, false)] {
        target_gate(h, target);
        let before = h.camera.position;
        h.launch_travel()?;
        assert!(h.traveling());
        h.advance_travel(TRANSIT_SECONDS);
        assert_eq!(h.camera.position, before);
        assert!(!h.navigation().unwrap().cinematic);
        assert_eq!(h.navigation().unwrap().aiming.unwrap().target, Some(target));
        h.launch_travel()?;
        if dismiss {
            assert!(h.navigation_key(KeyCode::Escape, false)?);
            assert!(!h.captured);
            assert!(h.navigation_key(KeyCode::KeyB, false)?);
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while h.traveling() {
            assert!(Instant::now() < deadline, "missing live travel receipt");
            std::thread::sleep(Duration::from_millis(2));
            h.poll_live()?;
            h.advance_travel(1. / 60.);
            assert!(!h.stopped());
        }
        assert_eq!(h.navigation().unwrap().current, Some(target));
        assert_eq!(h.camera.position, h.deck().player.unwrap().eye());
        assert_eq!(h.captured, !dismiss);
        h.grab(true)?;
    }
    Ok(())
}
