use super::*;
use crate::logic::weld::{WeldCommand, WeldFace};

const SOURCE: IVec3 = IVec3::new(-2, -3, 3);
const DECK: IVec3 = IVec3::new(-7, -4, -1);

fn load(h: &Workshop) -> &SpatialSnapshot {
    let mut free = h.states.iter().filter(|s| s.free_mass.is_some());
    let s = free.next().expect("independent practice crate");
    assert!(free.next().is_none());
    assert_eq!(s.voxels.occupied_voxels(), 288);
    s
}

fn sight(h: &mut Workshop, base: bool, cell: IVec3, normal: IVec3) {
    let state = if base { h.deck() } else { load(h) };
    let id = state.id;
    let point = cell.as_dvec3() + 0.5 * (IVec3::ONE + normal).as_dvec3();
    h.camera.look_at(state.pose.point(point / 8.));
    let (target, hit) = h.hit().unwrap();
    assert_eq!(target.id, id);
    assert_eq!(
        hit.target,
        HitTarget::Voxel { cell, normal },
        "tick={} eye={:?} local_eye={:?} pose={:?}",
        h.tick,
        h.camera.position,
        target
            .pose
            .local_ray(h.camera.position, h.camera.forward())
            .0,
        target.pose
    );
}

pub(super) fn window(h: &mut Workshop, ctx: &mut Context, n: u64) -> GameResult {
    let click = |h: &mut Workshop, ctx: &mut Context, button| {
        h.mouse_button_down_event(ctx, button, 0., 0.)?;
        h.mouse_button_up_event(ctx, button, 0., 0.)
    };
    match n {
        0 => {
            h.captured = true;
            h.press_key(ctx, KeyCode::KeyE, false)?;
            assert_eq!(h.brush.tool, Tool::Weld);
            sight(h, true, DECK, IVec3::Z);
            click(h, ctx, MouseButton::Right)?;
            assert!(h.weld.is_none());
            // Fly past the crate before selecting its far face.
            sight(h, false, IVec3::new(-2, 2, 3), IVec3::Y);
            click(h, ctx, MouseButton::Right)?;
            assert_eq!(h.weld.as_ref().unwrap().source.entity, load(h).id);
            click(h, ctx, MouseButton::Left)?;
            assert!(h.weld.is_none());
            click(h, ctx, MouseButton::Right)?;
            sight(h, true, DECK, IVec3::Z);
        }
        1 => {
            h.press_key(ctx, KeyCode::KeyR, false)?;
            h.press_key(ctx, KeyCode::KeyR, true)?;
            assert_eq!(h.weld.as_ref().unwrap().turns, 1);
        }
        2 => {
            click(h, ctx, MouseButton::Right)?;
            assert!(h.weld.is_none());
            assert_eq!(h.deck().active().count(), 1);
        }
        32 => {
            assert_eq!(h.states.len(), 9);
            assert!(h.deck().voxels.symbol_at(DECK + IVec3::Z).is_air());
        }
        33 => {
            assert_eq!(h.states.len(), 8);
            assert_eq!(h.notice.unwrap().1, "焊接完成，已合并为一个实体");
            let deck = h.deck();
            for x in -4..4 {
                for y in -3..3 {
                    for z in 0..6 {
                        let p = DECK + IVec3::new(3 - z, x + 2, 3 - y);
                        assert!(
                            !deck.voxels.symbol_at(p).is_air(),
                            "missing welded cell {p:?}"
                        );
                    }
                }
            }
            assert_eq!(h.deck().active().count(), 0);
            check_revision(h, h.deck().voxels.version());
            h.press_key(ctx, KeyCode::KeyE, false)?;
            assert_eq!(h.brush.tool, Tool::Hand);
            println!(
                "workshop weld check passed: E, fixed base rejected, select, cancel, quarter turn, commit, 9 -> 8"
            );
            let Driver::Replay(world) = &mut h.driver else {
                unreachable!()
            };
            gravity::practice_crate(world).map_err(BootError::Generic)?;
        }
        _ => (),
    }
    Ok(())
}

pub(super) fn replay(
    h: &mut Workshop,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    h.advance(h.tick + 20)?;
    h.follow_player();
    h.captured = true;
    h.brush.tool = Tool::Build;
    h.brush.item = BuildItem::Part;
    h.parts.choose(fittings::Kind::Cargo);
    let top = IVec3::new(-1, 0, 5);
    sight(h, false, top, IVec3::Z);
    h.begin_input(h.tick + 1)?;
    h.submit_part(h.part_aim().and_then(|a| a.command))?;
    h.advance(h.tick + Action::Place.duration())?;
    let key = load(h).parts.occupant(top + IVec3::Z).unwrap();
    let from = load(h).id;
    let old = h.deck().voxels.occupied_voxels();
    assert_eq!(load(h).parts.get(key).unwrap().support(), Some(top));
    assert_eq!(part_count(h), 142);

    gravity_check::objects(h, &mut draw)?;
    h.brush.tool = Tool::Weld;
    sight(h, false, SOURCE, IVec3::NEG_Y);
    draw(h, "00-source")?;
    h.select_weld()?;
    draw(h, "01-picked")?;
    let source = h.weld.as_ref().unwrap().source;
    assert_eq!(source, WeldFace::new(load(h), SOURCE, IVec3::NEG_Y));
    let below = (h.camera.position * 8.).floor().as_ivec3().with_z(-1);
    sight(h, true, below, IVec3::Z);
    draw(h, "02-obstructed")?;
    h.select_weld()?;
    assert!(h.weld.is_some() && h.deck().active().len() == 0);

    sight(h, true, DECK, IVec3::Z);
    draw(h, "03-preview")?;
    h.turn_weld();
    draw(h, "04-rotated")?;
    let command = WeldCommand {
        source,
        target: WeldFace::new(h.deck(), DECK, IVec3::Z),
        turns: 1,
    };
    let expected = command.preview(load(h), h.deck()).unwrap();
    expected.check(load(h), h.deck()).unwrap();
    assert_eq!(expected.voxels().len(), 288);
    assert_eq!(expected.parts().len(), 1);
    assert_eq!(expected.parts()[0].key(), key);
    assert_eq!(expected.parts()[0].support(), Some(IVec3::new(-5, -3, 3)));
    let start = h.tick + 1;
    let due = start + Action::Place.duration();
    h.begin_input(start)?;
    h.select_weld()?;
    assert!(h.weld.is_none());
    assert_eq!(h.deck().active().len(), 1);
    h.advance(start + 15)?;
    draw(h, "05-building")?;
    h.advance(due - 1)?;
    draw(h, "06-before")?;
    assert_eq!(h.notice.unwrap().1, "正在焊接");
    assert_eq!(h.states.len(), 9);
    assert_eq!(h.deck().voxels.occupied_voxels(), old);
    assert!(h.deck().parts.get(key).is_none());
    assert_eq!(load(h).parts.get(key).unwrap().support(), Some(top));
    check_revision(h, h.deck().voxels.version());
    h.advance(due)?;
    draw(h, "07-merged")?;
    assert_eq!(h.notice.unwrap().1, "焊接完成，已合并为一个实体");
    assert_eq!(h.states.len(), 8);
    assert_eq!(h.deck().active().len(), 0);
    assert_eq!(h.deck().voxels.occupied_voxels(), old + 288);
    for change in expected.voxels() {
        assert_eq!(h.deck().voxels.symbol_at(change.cell), change.after);
    }
    let part = h.deck().parts.get(key).unwrap();
    assert_eq!(part.support(), expected.parts()[0].support());
    assert_eq!(part.attachment(), expected.parts()[0].attachment());
    assert_eq!(part_count(h), 142);
    check_revision(h, h.deck().voxels.version());
    let scene = h.renderer.as_ref().unwrap();
    assert!(scene.published_structure(from).is_none());
    assert_eq!(scene.part_stats().instances, 142);
    println!(
        "workshop weld replay passed: {from:?} -> {:?}, 288 cells, {key:?} transferred once",
        h.deck_id
    );
    Ok(())
}
