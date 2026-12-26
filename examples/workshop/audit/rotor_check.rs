use super::*;
use crate::logic::RotorState;

fn head(h: &Workshop) -> (&SpatialSnapshot, RotorState) {
    h.states
        .iter()
        .find_map(|s| Some((s, s.rotor_head()?)))
        .expect("installed rotor")
}

pub(super) fn replay(
    h: &mut Workshop,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    h.advance(h.tick + 4)?;
    h.brush.tool = Tool::Build;
    h.brush.item = BuildItem::Part;
    h.parts.choose(fittings::Kind::Rotor);
    let seat = DVec3::new(0.125, 0.125, 0.);
    let view = seat + DVec3::new(0.76, -1.03, 0.83);
    h.set_view(view, seat - DVec3::new(0.0625, 0.0625, 0.));
    h.library = Some(panel::Library::Quick(BuildItem::Part));
    draw(h, "rotor-library")?;
    h.library = None;
    h.captured = true;
    h.begin_input(h.tick + 1)?;
    draw(h, "rotor-place")?;
    let install = h.part_aim().unwrap().command.unwrap();
    assert_eq!(install.target, h.deck_id);
    h.submit_part(Ok(install))?;
    h.advance(h.tick + Action::Place.duration())?;
    let (disc, axis) = head(h);
    assert_eq!(axis.base, h.deck_id);
    assert!(!axis.powered);
    let center = disc.pose.point(DVec3::new(0.25, 0.25, 0.125));
    assert!(center.distance(seat + DVec3::Z * 0.25) < 1e-9);
    h.brush.tool = Tool::Hand;
    h.set_view(view, center);
    assert_eq!(h.hit().unwrap().0.id, axis.head);
    h.control_rotor(rotor::Action::Power)?;
    h.advance(h.tick + 24)?;
    draw(h, "rotor-running")?;
    let (disc, running) = head(h);
    assert!((running.rpm - 15.).abs() <= 1e-8 && running.angle.sin().abs() > 0.5);
    let cell = disc.pose.point(DVec3::new(1.5, 1.5, 1.) / 8.);
    h.set_view(view, cell);
    h.brush.tool = Tool::Build;
    h.parts.choose(fittings::Kind::Cargo);
    h.begin_input(h.tick + 1)?;
    let add = h.part_aim().unwrap().command.unwrap();
    assert_eq!(add.target, axis.head);
    h.submit_part(Ok(add))?;
    h.advance(h.tick + Action::Place.duration())?;
    let (disc, loaded) = head(h);
    assert_eq!(disc.parts.len(), 1);
    assert!(loaded.load_n >= running.load_n + 40. * 9.81 - 1e-8);
    h.brush.tool = Tool::Hand;
    let low = seat + DVec3::new(1.08, -1.54, 0.47);
    h.set_view(low, seat - DVec3::Y * 0.25 + DVec3::Z * 0.0625);
    assert_eq!(h.hit().unwrap().1.target, HitTarget::Part(axis.key));
    h.control_rotor(rotor::Action::Power)?;
    h.advance(h.tick + 12)?;
    let (_, off) = head(h);
    assert!(!off.powered && off.power_w == 0.);
    assert!((off.rpm - loaded.rpm).abs() < 1e-8 && off.angle > loaded.angle);
    assert_eq!(off.energy_j, loaded.energy_j);
    draw(h, "rotor-coasting")?;
    h.set_view(
        seat + DVec3::new(1.05, -1.34, 1.12),
        center + DVec3::Z * 0.18,
    );
    draw(h, "rotor-payload")?;
    println!("shaft empty={running:?} loaded={loaded:?} coast={off:?}");
    Ok(())
}
