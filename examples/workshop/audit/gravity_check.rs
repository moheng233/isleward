use super::*;
use gravity::Sight;

fn load(h: &Workshop) -> &SpatialSnapshot {
    let mut free = h.states.iter().filter(|s| s.free_mass.is_some());
    let s = free.next().expect("practice crate");
    assert!(free.next().is_none());
    assert_eq!(s.voxels.occupied_voxels(), 288);
    s
}

fn sight(h: &mut Workshop) {
    h.follow_player();
    let center = load(h).pose.point(DVec3::new(0., 0., 0.375));
    h.camera.look_at(center);
    assert_eq!(h.hit().unwrap().0.id, load(h).id);
    assert!(matches!(h.gravity_sight(), Sight::Ready { .. }));
}

fn aligned(h: &Workshop) {
    let Sight::Holding {
        range,
        distance,
        anchor: Some([u, v]),
        ..
    } = h.gravity_sight()
    else {
        panic!("no projected grip at tick {}", h.tick);
    };
    assert!(
        (range - distance).abs() < 1e-4 && (u - 0.5).abs() < 1e-4 && (v - 0.5).abs() < 1e-4,
        "tick {}: {range}/{distance} at {u},{v}",
        h.tick
    );
}

pub(super) fn window(h: &mut Workshop, ctx: &mut Context, n: u64) -> GameResult {
    use KeyCode::*;
    use MouseButton::*;
    match n {
        0 => {
            assert!(h.deck().player.unwrap().support.is_some());
            h.captured = true;
            h.press_key(ctx, KeyQ, false)?;
            assert_eq!(h.brush.tool, Tool::Gravity);
            h.press_key(ctx, KeyQ, true)?;
            h.camera.look_at(h.camera.position - DVec3::Z);
            h.mouse_button_down_event(ctx, Right, 0., 0.)?;
            assert!(h.held.is_none());
            h.mouse_button_up_event(ctx, Right, 0., 0.)?;
            sight(h);
            h.press_key(ctx, KeyF, false)?;
            h.press_key(ctx, KeyF, true)?;
            assert!(matches!(
                h.gravity_sight(),
                Sight::Copying {
                    blocked: Some(_),
                    ..
                }
            ));
            h.mouse_button_down_event(ctx, Right, 0., 0.)?;
            h.mouse_button_up_event(ctx, Right, 0., 0.)?;
            assert!(h.held.is_none() && h.replica.is_some());
            h.mouse_button_down_event(ctx, Left, 0., 0.)?;
            assert!(h.replica.is_none() && load(h).grip.is_none());
            h.mouse_button_down_event(ctx, Right, 0., 0.)?;
            assert!(matches!(h.gravity_sight(), Sight::Pending));
            ctx.mouse.last_wheel_delta = Some(MouseScrollDelta::LineDelta(0., -1.));
            h.mouse_wheel_event(ctx, 0., -1.)?;
            h.raw_mouse_motion_event(ctx, 0., h.camera.pitch / 0.002)?;
        }
        1 => {
            let grip = load(h).grip.unwrap();
            let from = gravity::PRACTICE + grip.local_point;
            let range = from.distance(h.camera.position);
            assert!(
                (range - 0.25 - grip.distance).abs() < 1e-5,
                "eye={:?}, point={from:?}, range={range}, grip={grip:?}",
                h.camera.position
            );
            assert_eq!(h.brush.tool, Tool::Gravity);
            let forward = h.camera.forward();
            ctx.keyboard.pressed.insert(KeyR);
            h.press_key(ctx, KeyR, false)?;
            h.raw_mouse_motion_event(ctx, -100., -25.)?;
            ctx.keyboard.pressed.remove(&KeyR);
            assert_eq!(forward, h.camera.forward());
        }
        69 => {
            aligned(h);
            let s = load(h);
            assert!(s.pose.translation.z > 1. && s.pose.rotation.to_scaled_axis().length() > 0.5);
            h.mouse_button_up_event(ctx, Right, 0., 0.)?;
        }
        70 => {
            assert!(load(h).grip.is_none() && load(h).linear.z < 0.);
            sight(h);
            h.mouse_button_down_event(ctx, Right, 0., 0.)?;
        }
        71 => {
            assert!(load(h).grip.is_some());
            h.press_key(ctx, KeyX, false)?;
            assert!(matches!(h.gravity_sight(), Sight::Deleting { .. }));
            h.mouse_button_down_event(ctx, Left, 0., 0.)?;
            assert!(matches!(h.gravity_sight(), Sight::Holding { .. }));
            h.press_key(ctx, KeyX, false)?;
            h.press_key(ctx, KeyB, false)?;
            assert_eq!(h.brush.tool, Tool::Build);
            assert!(h.held.is_none());
        }
        72 => {
            assert!(load(h).grip.is_none());
            h.press_key(ctx, KeyQ, false)?;
            sight(h);
            h.mouse_button_down_event(ctx, Right, 0., 0.)?;
        }
        73 => {
            assert!(load(h).grip.is_some());
            h.press_key(ctx, F4, false)?;
            assert!(h.held.is_none());
            h.mouse_button_down_event(ctx, Right, 0., 0.)?;
            assert!(h.held.is_none());
        }
        74 => {
            assert!(load(h).grip.is_none());
            h.press_key(ctx, F4, false)?;
            sight(h);
            h.mouse_button_down_event(ctx, Right, 0., 0.)?;
        }
        75 => {
            assert!(load(h).grip.is_some());
            h.focus_event(ctx, false)?;
            assert!(!h.captured && h.held.is_none());
        }
        76 => {
            assert!(load(h).grip.is_none());
            h.captured = true;
            sight(h);
            h.mouse_button_down_event(ctx, Right, 0., 0.)?;
            h.press_key(ctx, KeyG, false)?;
            h.mouse_button_up_event(ctx, Right, 0., 0.)?;
        }
        77 => {
            assert!(h.held.is_none() && matches!(h.gravity_sight(), Sight::Locked { .. }));
            h.press_key(ctx, KeyG, true)?;
            h.press_key(ctx, KeyB, false)?;
        }
        78 => {
            assert_eq!(h.brush.tool, Tool::Build);
            h.press_key(ctx, KeyQ, false)?;
            assert!(matches!(h.gravity_sight(), Sight::Locked { .. }));
            h.press_key(ctx, KeyG, false)?;
        }
        79 => {
            sight(h);
            h.mouse_button_down_event(ctx, Left, 0., 0.)?;
        }
        80 => {
            assert!(load(h).grip.is_none() && load(h).linear.dot(h.camera.forward()) > 14.);
            h.mouse_wheel_event(ctx, 0., 1.)?;
            assert_eq!(h.brush.tool, Tool::Weld);
            h.mouse_wheel_event(ctx, 0., 1.)?;
            assert_eq!(h.brush.tool, Tool::Hand);
            h.mouse_wheel_event(ctx, 0., -1.)?;
            assert_eq!(h.brush.tool, Tool::Weld);
            h.mouse_wheel_event(ctx, 0., -1.)?;
            assert_eq!(h.brush.tool, Tool::Gravity);
            h.press_key(ctx, KeyQ, false)?;
            assert_eq!(h.brush.tool, Tool::Hand);
            println!(
                "workshop gravity check passed: fixed deck rejected, copy collision, cancel copy/delete, grab, reel, rotate, drop, B/F4/focus release, lock, unlock, push, wheel and Q"
            );
            ctx.request_quit();
        }
        _ => (),
    }
    Ok(())
}

pub(super) fn objects(
    h: &mut Workshop,
    draw: &mut impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    let original = load(h);
    let (source, pose, revision) = (original.id, original.pose, original.structure_revision);
    let key = original.parts.iter().next().unwrap().key();
    h.brush.tool = Tool::Gravity;
    sight(h);
    h.toggle_replica();
    assert!(matches!(
        h.gravity_sight(),
        Sight::Copying {
            blocked: Some(_),
            ..
        }
    ));
    h.start_grab()?;
    assert_eq!(load(h).id, source);
    draw(h, "copy-blocked")?;

    h.rotate_held(60., 0.)?;
    h.reel_held(2)?;
    let mut copies = Vec::new();
    for x in [-0.24, -1.15] {
        h.camera
            .look_at(h.camera.position + DVec3::new(x, 1., -0.07));
        h.refresh_replica();
        assert!(matches!(
            h.gravity_sight(),
            Sight::Copying { blocked: None, .. }
        ));
        draw(
            h,
            if copies.is_empty() {
                "copy-preview"
            } else {
                "copy-repeat"
            },
        )?;
        h.start_grab()?;
        assert!(h.held.is_none() && h.replica.is_some());
        let duplicate = h
            .states
            .iter()
            .find(|s| s.free_mass.is_some() && s.id != source && !copies.contains(&s.id))
            .expect("new entity from the same sample");
        assert_eq!(duplicate.voxels.occupied_voxels(), 288);
        assert_eq!(duplicate.parts.len(), 1);
        assert!(duplicate.parts.get(key).is_none());
        assert!((duplicate.pose.rotation.to_scaled_axis().z + 0.36).abs() < 1e-5);
        copies.push(duplicate.id);
        assert_eq!(part_count(h), 142 + copies.len());
    }
    h.launch_held()?;
    assert!(h.replica.is_none() && h.held.is_none());
    for id in copies {
        let body = h.states.iter().find(|s| s.id == id).unwrap();
        h.camera.look_at(body.pose.point(DVec3::Z * 0.375));
        assert_eq!(h.hit().unwrap().0.id, id);
        h.start_grab()?;
        h.advance(h.tick + 1)?;
        h.begin_delete();
        h.advance(h.tick + 47)?;
        h.advance_delete()?;
        assert!(matches!(
            h.gravity_sight(),
            Sight::Deleting {
                cells: 288,
                parts: 1,
                ..
            }
        ));
        h.cancel_delete();
        h.advance(h.tick + 1)?;
        h.advance_delete()?;
        assert!(matches!(h.gravity_sight(), Sight::Holding { .. }));
        h.begin_delete();
        h.advance(h.tick + 24)?;
        if part_count(h) == 144 {
            draw(h, "delete-half")?;
        }
        h.advance(h.tick + 24)?;
        h.advance_delete()?;
        h.drop_held()?;
        assert!(h.states.iter().all(|s| s.id != id));
    }
    assert_eq!(part_count(h), 142);
    assert_eq!(load(h).id, source);
    assert_eq!(load(h).structure_revision, revision);
    assert_eq!(load(h).pose, pose);
    assert!(load(h).parts.get(key).is_some());
    println!(
        "workshop object replay passed: two independent copies, delete cancelled at 47 and accepted at 48 ticks, original unchanged"
    );
    Ok(())
}

pub(super) fn replay(
    h: &mut Workshop,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    let start = h.tick;
    h.advance(start + 20)?;
    h.follow_player();
    assert_eq!(h.states.len(), 9);
    assert_eq!(part_count(h), 141);
    assert!(load(h).sleeping);
    let id = load(h).id;
    draw(h, "00-spawn")?;
    h.captured = true;
    h.brush.tool = Tool::Gravity;
    assert!(matches!(h.gravity_sight(), Sight::Unavailable(_)));
    draw(h, "01-fixed")?;
    sight(h);
    draw(h, "02-ready")?;
    h.start_grab()?;
    assert!(matches!(h.gravity_sight(), Sight::Pending));
    h.reel_held(-5)?;
    h.camera.look_at(h.camera.position + DVec3::Y);
    h.aim_held()?;
    h.advance(start + 28)?;
    assert!(load(h).grip.is_some() && load(h).linear.z > 0.);
    draw(h, "03-lifting")?;
    h.advance(start + 101)?;
    aligned(h);
    draw(h, "04-held")?;
    h.rotate_held(100., 0.)?;
    h.reel_held(3)?;
    h.advance(start + 182)?;
    aligned(h);
    assert!((load(h).pose.rotation.to_scaled_axis().z + 0.6).abs() < 1e-5);
    draw(h, "05-turn")?;
    let pose = load(h).pose;
    h.toggle_position_lock()?;
    h.drop_held()?;
    h.advance(start + 183)?;
    assert_eq!(h.notice.map(|(_, text)| text), Some("已原位锁定"));
    assert!(matches!(h.gravity_sight(), Sight::Locked { .. }));
    draw(h, "05a-locked")?;
    h.start_grab()?;
    h.launch_held()?;
    assert!(h.held.is_none());
    h.advance(start + 242)?;
    let frozen = h.states.iter().find(|s| s.id == id).unwrap();
    assert!(frozen.position_locked && frozen.grip.is_none());
    assert_eq!(frozen.pose, pose);
    assert_eq!((frozen.linear, frozen.angular), (DVec3::ZERO, DVec3::ZERO));
    h.toggle_position_lock()?;
    h.advance(start + 255)?;
    assert_eq!(h.notice.map(|(_, text)| text), Some("已解除锁定"));
    assert!(load(h).grip.is_none() && load(h).linear.z < -1.);
    draw(h, "06-drop")?;
    h.advance(start + 320)?;
    assert!(
        load(h).sleeping,
        "{:?} {:?}",
        load(h).linear,
        load(h).angular
    );
    sight(h);
    h.start_grab()?;
    h.camera.look_at(h.camera.position + DVec3::Y);
    h.aim_held()?;
    h.advance(start + 400)?;
    aligned(h);
    h.launch_held()?;
    h.advance(start + 408)?;
    let body = load(h);
    assert_eq!(id, body.id);
    assert!(body.grip.is_none() && body.linear.y > 15. && body.linear.z < -1.);
    draw(h, "07-launch")?;
    assert_eq!(
        h.renderer.as_ref().unwrap().published_revision(id),
        Some(load(h).voxels.version())
    );
    Ok(())
}
