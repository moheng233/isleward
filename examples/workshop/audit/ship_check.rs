use super::*;
use isleward_logic::material::GLASS;
use platforms::{DOCK, SITES};

pub(super) fn replay(
    h: &mut Workshop,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    let dock = SITES[DOCK].origin.as_dvec3();
    h.grab(true)?;
    draw(h, "00-gangway")?;
    for (name, ticks, focus) in [
        ("01-entrance", 123, DVec3::new(-4.5, 0., 3.85)),
        ("02-workshop", 55, DVec3::new(-1., 0.3, 3.8)),
        ("03-steps", 47, DVec3::new(3.5, 0., 4.65)),
        ("04-bridge", 52, DVec3::new(6.5, 0., 4.8)),
        ("05-windscreen", 41, DVec3::new(10., 0., 4.85)),
    ] {
        let Driver::Replay(world) = &mut h.driver else {
            unreachable!()
        };
        world.workshop_control(WorkshopControl {
            movement: Control {
                direction: DVec3::X,
                ..Control::default()
            },
            ..WorkshopControl::default()
        });
        h.advance(h.tick + ticks)?;
        h.follow_player();
        h.camera.look_at(dock + focus);
        draw(h, name)?;
    }
    let eye = h.deck().player.unwrap().eye();
    assert_eq!(h.camera.position, eye);
    let (ship, hit) = pick::pick_scene(&h.states, eye, DVec3::X, 3.).unwrap();
    let HitTarget::Voxel { cell, .. } = hit.target else {
        unreachable!()
    };
    assert_eq!(ship.voxels.symbol_at(cell).material(), GLASS);
    assert_eq!(
        h.deck().player.unwrap().support.unwrap().body,
        ship.id.get()
    );
    h.camera.look_at(eye + DVec3::new(-0.35, -1., -0.14));
    draw(h, "06-side")?;
    h.camera.look_at(dock + DVec3::new(-7., 0., 3.6));
    draw(h, "07-aft")?;
    h.debug_camera = true;
    for (name, origin, focus) in [
        ("08-glass", [10.5, -4.5, 7.1], [4.4, 0., 4.95]),
        ("09-ship", [16., -12., 10.6], [0., 0., 3.]),
    ] {
        h.set_view(dock + DVec3::from(origin), dock + DVec3::from(focus));
        draw(h, name)?;
    }
    Ok(())
}
