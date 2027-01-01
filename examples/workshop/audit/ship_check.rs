use super::*;
use isleward_logic::material::GLASS;
use platforms::{DOCK, SITES};

fn walk(h: &mut Workshop, direction: DVec3, ticks: u64) -> GameResult {
    let Driver::Replay(world) = &mut h.driver else {
        unreachable!()
    };
    world.workshop_control(WorkshopControl {
        movement: Control {
            direction,
            ..Control::default()
        },
        ..WorkshopControl::default()
    });
    h.advance(h.tick + ticks)?;
    h.follow_player();
    Ok(())
}

fn steer(h: &mut Workshop, keys: &[KeyCode], ticks: u64) -> GameResult {
    let ship = h.piloting().unwrap().id;
    h.steer(ship, helm::controls(|k| keys.contains(&k)))?;
    h.advance(h.tick + ticks)?;
    h.follow_player();
    Ok(())
}

fn sortie(h: &mut Workshop, mut draw: impl FnMut(&mut Workshop, &str) -> GameResult) -> GameResult {
    use KeyCode::*;
    h.follow_player();
    let ship = h.states.iter().find(|s| s.gangway().is_some()).unwrap();
    let start = ship.pose.translation;
    h.camera
        .look_at(ship.pose.point(DVec3::new(6.35, 0., 4.45)));
    assert_eq!(
        h.helm_display(),
        Some(helm::Display::Aboard { aimed: true })
    );
    draw(h, "03-ship-10-helm")?;
    assert!(h.helm_key(KeyE, false)?);
    h.follow_player();
    assert_eq!(h.camera.position, h.deck().player.unwrap().eye());
    draw(h, "03-ship-11-pilot")?;
    assert!(h.helm_key(KeyV, false)?);
    assert!(h.helm_key(KeyG, false)?);
    steer(h, &[Space], 70)?;
    assert!(!h.piloting().unwrap().pilot.unwrap().powered);
    assert!(h.piloting().unwrap().gangway().unwrap().moving());
    draw(h, "03-ship-12-retract")?;
    steer(h, &[], 170)?;
    assert!(h.piloting().unwrap().gangway().unwrap().stowed());
    draw(h, "03-ship-13-stowed")?;
    steer(h, &[Space], 120)?;
    draw(h, "03-ship-14-takeoff")?;
    steer(h, &[], 165)?;
    let ship = h.piloting().unwrap();
    assert!(ship.pose.translation.z > start.z + 6. && ship.linear.length() < 0.05);
    assert!(h.helm_key(KeyE, false)? && h.helm_key(KeyG, false)?);
    assert!(h.piloting().unwrap().gangway().unwrap().stowed());
    assert!(h.helm_key(KeyV, false)?);
    steer(h, &[KeyW], 46)?;
    draw(h, "03-ship-15-forward")?;
    assert!(h.helm_key(Escape, false)?);
    h.advance(h.tick + 125)?;
    h.follow_player();
    let ship = h.piloting().unwrap();
    assert!(ship.pose.translation.x < start.x - 2. && ship.linear.length() < 0.05);
    h.grab(true)?;
    assert!(h.helm_key(KeyV, false)?);
    h.helm_camera.pan(-785., 115.);
    steer(h, &[KeyS], 46)?;
    steer(h, &[], 125)?;
    draw(h, "03-ship-16-hover")?;
    steer(h, &[ControlLeft], 430)?;
    steer(h, &[], 45)?;
    let ship = h.piloting().unwrap();
    assert!(ship.pilot.is_some_and(|p| p.landed && !p.powered));
    assert!(ship.pose.translation.distance(start) < 0.5);
    assert!(h.helm_key(KeyG, false)?);
    steer(h, &[], 230)?;
    assert!(h.piloting().unwrap().gangway().unwrap().deployed());
    draw(h, "03-ship-17-landing")?;
    assert!(h.helm_key(KeyE, false)?);
    assert!(h.piloting().is_none());
    h.follow_player();
    assert_eq!(h.camera.position, h.deck().player.unwrap().eye());
    Ok(())
}

pub(super) fn replay(
    h: &mut Workshop,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    let dock = SITES[DOCK].origin.as_dvec3();
    let approach = (DVec3::Y - DVec3::X).normalize();
    h.camera.look_at(dock + DVec3::new(14., 0., 0.));
    draw(h, "03-ship-approach")?;
    walk(h, approach, 257)?;
    h.camera.look_at(dock + DVec3::new(6.5, 0., 3.1));
    draw(h, "03-ship-00-gangway")?;
    for (name, ticks, focus) in [
        ("01-entrance", 116, DVec3::new(4.5, 0., 3.85)),
        ("02-workshop", 55, DVec3::new(1., -0.3, 3.8)),
        ("03-steps", 47, DVec3::new(-3.5, 0., 4.65)),
        ("04-bridge", 52, DVec3::new(-6.5, 0., 4.8)),
        ("05-windscreen", 41, DVec3::new(-10., 0., 4.85)),
    ] {
        walk(h, DVec3::NEG_X, ticks)?;
        h.camera.look_at(dock + focus);
        draw(h, &format!("03-ship-{name}"))?;
    }
    let eye = h.deck().player.unwrap().eye();
    assert_eq!(h.camera.position, eye);
    let (ship, hit) = pick::pick_scene(&h.states, eye, DVec3::NEG_X, 3.).unwrap();
    let HitTarget::Voxel { cell, .. } = hit.target else {
        unreachable!()
    };
    assert_eq!(ship.voxels.symbol_at(cell).material(), GLASS);
    assert_eq!(
        h.deck().player.unwrap().support.unwrap().body,
        ship.id.get()
    );
    h.camera.look_at(eye + DVec3::new(0.35, 1., -0.14));
    draw(h, "03-ship-06-side")?;
    h.camera.look_at(dock + DVec3::new(7., 0., 3.6));
    draw(h, "03-ship-07-aft")?;
    h.debug_camera = true;
    for (name, origin, focus) in [
        ("03-ship-08-glass", [-10.5, 4.5, 7.1], [-4.4, 0., 4.95]),
        ("03-ship-09-bow", [-16., 12., 10.6], [0., 0., 3.]),
    ] {
        h.set_view(dock + DVec3::from(origin), dock + DVec3::from(focus));
        draw(h, name)?;
    }
    h.debug_camera = false;
    sortie(h, &mut draw)?;
    walk(h, DVec3::X, 303)?;
    walk(h, -approach, 255)?;
    walk(h, DVec3::ZERO, 1)?;
    assert!(h.navigation().unwrap().on_pad);
    h.home();
    Ok(())
}
