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
            h.mouse_button_down_event(ctx, Right, 0., 0.)?;
            assert!(matches!(h.gravity_sight(), Sight::Pending));
            ctx.mouse.last_wheel_delta = Some(MouseScrollDelta::LineDelta(0., -1.));
            h.mouse_wheel_event(ctx, 0., -1.)?;
            h.raw_mouse_motion_event(ctx, 0., h.camera.pitch / 0.002)?;
        }
        1 => {
            let grip = load(h).grip.unwrap();
            let from = gravity::PRACTICE + grip.local_point;
            assert!((from.distance(h.camera.position) - 0.25 - grip.distance).abs() < 1e-5);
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
            h.press_key(ctx, KeyB, false)?;
            assert_eq!(h.brush.tool, Tool::Part);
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
            h.mouse_button_down_event(ctx, Left, 0., 0.)?;
        }
        77 => {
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
                "workshop gravity check passed: fixed deck rejected, grab, reel, rotate, drop, B/F4/focus release, push, wheel and Q"
            );
            ctx.request_quit();
        }
        _ => (),
    }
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
    h.drop_held()?;
    h.advance(start + 195)?;
    assert!(load(h).grip.is_none() && load(h).linear.z < -1.);
    draw(h, "06-drop")?;
    h.advance(start + 260)?;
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
    h.advance(start + 340)?;
    aligned(h);
    h.launch_held()?;
    h.advance(start + 348)?;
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
