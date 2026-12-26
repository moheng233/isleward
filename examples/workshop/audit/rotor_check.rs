use super::*;
use crate::logic::{ObjectCommand, ObjectCopy, RotorState};
use bootstarp_render::{
    InputRouter, InputStatus, KeyboardContext, MouseContext,
    winit::{
        dpi::PhysicalPosition,
        event::{DeviceId, ElementState, TouchPhase, WindowEvent},
    },
};
use rotor::{EditSetting::*, MenuAction};

fn check_menu(h: &mut Workshop) {
    use MenuAction::Edit;
    let controls = [
        ("on", Edit(Power(true))),
        ("off", Edit(Power(false))),
        ("forward", Edit(Reverse(false))),
        ("reverse", Edit(Reverse(true))),
        ("minus", Edit(Adjust(-1))),
        ("plus", Edit(Adjust(1))),
        ("speed", Edit(Speed(15))),
        ("apply", MenuAction::Apply),
        ("cancel", MenuAction::Cancel),
    ];
    h.check_controls_at(
        1.,
        &controls.map(|(id, action)| (format!("rotor/{id}"), panel::Message::Rotor(action))),
    );
}

fn head(h: &Workshop) -> (&SpatialSnapshot, RotorState) {
    h.states
        .iter()
        .find_map(|s| Some((s, s.rotor_head()?)))
        .expect("installed rotor")
}

fn check_modal_input(h: &mut Workshop) -> GameResult {
    use KeyCode::*;
    let mut input = InputRouter::default();
    let mut keys = KeyboardContext::default();
    let mut mouse = MouseContext::default();
    let device_id = DeviceId::dummy();
    let outside = WindowEvent::CursorMoved {
        device_id,
        position: PhysicalPosition::new(2., 2.),
    };
    input.route(Some(h), &outside, &mut keys, &mut mouse);
    assert!(input.accepts_raw_motion());
    keys.pressed.extend([KeyW, ShiftLeft, Space]);
    h.jump_pending = true;
    assert!(h.rotor_key(KeyE, false)?);
    input.route(Some(h), &outside, &mut keys, &mut mouse);
    assert!(!h.captured && !h.jump_pending && !input.accepts_raw_motion());
    assert!(keys.pressed.is_empty());
    let draft = h.rotor_menu.unwrap();
    for key in [KeyE, KeyB, KeyQ, KeyF, KeyR, KeyW, Space, Tab, KeyP, F4] {
        assert!(h.rotor_key(key, false)?);
        assert!(h.rotor_key(key, true)?);
    }
    for button in [MouseButton::Left, MouseButton::Middle, MouseButton::Right] {
        for state in [ElementState::Pressed, ElementState::Released] {
            let event = WindowEvent::MouseInput {
                device_id,
                state,
                button,
            };
            assert_eq!(
                input.route(Some(h), &event, &mut keys, &mut mouse),
                InputStatus::Captured
            );
        }
    }
    let wheel = WindowEvent::MouseWheel {
        device_id,
        delta: MouseScrollDelta::LineDelta(0., 1.),
        phase: TouchPhase::Moved,
    };
    assert_eq!(
        input.route(Some(h), &wheel, &mut keys, &mut mouse),
        InputStatus::Captured
    );
    h.apply_ui()?;
    assert!(mouse.just_pressed.is_empty() && mouse.wheel == (0., 0.));
    assert!(h.library.is_none() && !h.inspector.settings && !h.jump_pending);
    assert_eq!(h.rotor_menu, Some(draft));
    keys.pressed.extend([KeyD, Space]);
    assert!(h.rotor_key(Escape, false)?);
    input.route(Some(h), &outside, &mut keys, &mut mouse);
    assert!(input.accepts_raw_motion() && keys.pressed.is_empty());
    assert!(h.captured && h.rotor_menu.is_none());
    Ok(())
}

fn check_dismantle(h: &mut Workshop, eye: DVec3, mount: DVec3) -> GameResult {
    h.brush.tool = Tool::Build;
    h.brush.removing = true;
    let (_, axis) = head(h);
    let (target, hit) = h.hit().unwrap();
    assert_eq!(target.id, axis.head);
    assert!(matches!(hit.target, HitTarget::Part(_)));
    assert!(!h.rotor_key(KeyCode::KeyE, false)?);
    for id in [axis.head, axis.base] {
        if id == axis.base {
            h.set_view(eye, mount);
            let start = h.tick;
            assert!(h.rotor_key(KeyCode::KeyE, false)?);
            h.click_ui("rotor/plus".into())?;
            h.click_ui("rotor/reverse".into())?;
            assert_eq!(h.tick, start);
            h.click_ui("rotor/apply".into())?;
            assert_eq!(h.tick, start + 1);
            let (_, result) = head(h);
            assert_eq!((result.powered, result.target_rpm), (false, -16));
            assert!((result.rpm - axis.rpm).abs() < 1e-8);
        }
        h.begin_input(h.tick + 1)?;
        let remove = h.part_aim().unwrap().command.unwrap();
        assert_eq!((remove.target, remove.action), (id, Action::Dismantle));
        h.submit_part(Ok(remove))?;
        if id == axis.base {
            assert!(h.rotor_key(KeyCode::KeyE, false)?);
            assert_eq!(h.rotor_menu.unwrap().live.head, axis.head);
            h.click_ui("rotor/on".into())?;
            h.click_control("rotor/apply".into());
        }
        h.advance(h.tick + Action::Dismantle.duration())?;
    }
    assert!(h.captured && h.rotor_menu.is_none());
    assert!(h.deck().rotor(axis.key).is_none());
    h.apply_ui()?;
    assert!(h.pending_rotor.is_none());
    Ok(())
}

fn loose_crate(
    h: &mut Workshop,
    seat: DVec3,
    view: DVec3,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    h.brush.removing = false;
    h.parts.choose(fittings::Kind::Rotor);
    h.set_view(view, seat - DVec3::new(0.0625, 0.0625, 0.));
    h.begin_input(h.tick + 1)?;
    let install = h.part_aim().unwrap().command.unwrap();
    h.submit_part(Ok(install))?;
    h.advance(h.tick + Action::Place.duration())?;
    h.brush.tool = Tool::Hand;
    let center = seat + 0.25 * DVec3::Z;
    h.set_view(view, center);
    assert!(h.rotor_key(KeyCode::KeyE, false)?);
    draw(h, "")?;
    h.click_ui("rotor/on".into())?;
    h.click_ui("rotor/apply".into())?;
    h.advance(h.tick + 24)?;
    let (_, empty) = head(h);
    assert!((empty.rpm - 15.).abs() < 1e-8);

    let eye = h.deck().player.unwrap().eye();
    let sample = ObjectCopy::pick(&h.states, gravity::PRACTICE + 0.375 * DVec3::Z - eye).unwrap();
    let source = sample.target();
    let pose = Pose {
        translation: center + DVec3::Z + 0.125 * DVec3::X,
        ..Pose::IDENTITY
    };
    assert!(h.submit_object(ObjectCommand::Copy { sample, pose }.into())?);
    let kg = (12. * 1_200. + 56. * 750. + 220. * 200.) / 512.;
    let id = h
        .states
        .iter()
        .find(|s| s.id != source && s.free_mass == Some(kg))
        .unwrap()
        .id;
    let start = h.tick;
    h.set_view(
        seat + DVec3::new(1.4, -1.85, 1.26),
        center + 0.59 * DVec3::Z,
    );
    draw(h, "rotor-drop")?;
    h.advance(start + 26)?;
    let (_, impact) = head(h);
    assert!(impact.load_n > empty.load_n + kg * 9.81);
    h.advance(start + 119)?;
    let (disc, loaded) = head(h);
    assert!(disc.parts.is_empty() && !loaded.has_direct_mounts);
    assert!(loaded.load_n >= empty.load_n + kg * 9.81 - 1e-6);
    let cargo = h.states.iter().find(|s| s.id == id).unwrap();
    assert_eq!(cargo.free_mass, Some(kg));
    assert!(cargo.grip.is_none() && cargo.angular.z > 0.);
    assert!((cargo.pose.translation.z - center.z).abs() < 1e-5);
    let mount = seat - DVec3::Y * 0.25 + DVec3::Z * 0.0625;
    h.set_view(seat + DVec3::new(1.15, -1.85, 0.39), mount);
    assert_eq!(h.hit().unwrap().1.target, HitTarget::Part(empty.key));
    draw(h, "rotor-supported")?;
    assert!(h.rotor_key(KeyCode::KeyE, false)?);
    draw(h, "")?;
    h.click_ui("rotor/reverse".into())?;
    draw(h, "rotor-loaded-settings")?;
    assert_eq!(head(h).1, loaded);
    h.click_ui("rotor/apply".into())?;
    h.advance(h.tick + 120)?;
    let (_, reverse) = head(h);
    assert!(reverse.powered && reverse.target_rpm == -15 && reverse.rpm < 0.);
    let cargo = h.states.iter().find(|s| s.id == id).unwrap();
    assert!(cargo.angular.z < 0. && (cargo.pose.translation.z - center.z).abs() < 1e-5);
    println!("free crate {id:?} impact={impact:?} loaded={loaded:?} reverse={reverse:?}");
    draw(h, "rotor-reversed")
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
    for key in [
        KeyCode::KeyM,
        KeyCode::KeyN,
        KeyCode::Digit0,
        KeyCode::ArrowLeft,
        KeyCode::ArrowRight,
    ] {
        assert!(!h.rotor_key(key, false)?);
    }
    check_modal_input(h)?;
    assert_eq!(h.brush.tool, Tool::Hand);
    assert!(h.rotor_key(KeyCode::KeyE, false)?);
    assert!(!h.captured && !h.jump_pending);
    draw(h, "")?;
    h.click_ui("rotor/plus".into())?;
    h.click_ui("rotor/reverse".into())?;
    assert_eq!(h.rotor_menu.unwrap().target(), -16);
    draw(h, "")?;
    check_menu(h);
    assert!(h.rotor_key(KeyCode::Tab, false)?);
    assert!(h.rotor_key(KeyCode::Escape, false)?);
    assert!(h.captured && h.rotor_menu.is_none());
    assert_eq!(head(h).1, axis);
    assert!(h.rotor_key(KeyCode::KeyE, false)?);
    draw(h, "")?;
    h.click_ui("rotor/on".into())?;
    h.click_ui("rotor/cancel".into())?;
    assert!(h.captured && h.rotor_menu.is_none());
    assert_eq!(head(h).1, axis);
    h.brush.tool = Tool::Build;
    check_modal_input(h)?;
    assert_eq!(h.brush.tool, Tool::Build);
    assert!(h.rotor_key(KeyCode::KeyE, false)?);
    draw(h, "")?;
    h.click_ui("rotor/on".into())?;
    h.click_control("rotor/apply".into());
    h.window_event(&WindowEvent::Focused(false));
    h.window_event(&WindowEvent::Focused(true));
    h.apply_ui()?;
    assert!(!h.captured && h.rotor_menu.is_none());
    assert_eq!(h.brush.tool, Tool::Build);
    assert_eq!(head(h).1, axis);
    h.grab(true)?;
    h.brush.tool = Tool::Hand;
    assert!(h.rotor_key(KeyCode::KeyE, false)?);
    draw(h, "")?;
    h.click_ui("rotor/on".into())?;
    draw(h, "rotor-settings")?;
    assert_eq!(head(h).1, axis);
    h.click_ui("rotor/apply".into())?;
    assert!(h.captured && h.rotor_menu.is_none());
    assert!(h.rotor_key(KeyCode::KeyE, false)?);
    let initial = h.rotor_menu.unwrap().live;
    draw(h, "")?;
    h.click_ui("rotor/minus".into())?;
    h.click_ui("rotor/reverse".into())?;
    h.advance(h.tick + 24)?;
    let menu = h.rotor_menu.unwrap();
    assert_eq!(menu.live, head(h).1);
    assert!(menu.live.angle > initial.angle);
    assert_eq!((menu.live.target_rpm, menu.target()), (15, -14));
    assert!(h.rotor_key(KeyCode::Escape, false)?);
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
    assert!(h.rotor_key(KeyCode::KeyE, false)?);
    draw(h, "rotor-telemetry")?;
    h.click_ui("rotor/off".into())?;
    h.click_ui("rotor/apply".into())?;
    assert!(h.captured && h.rotor_menu.is_none());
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
    check_dismantle(h, low, seat - DVec3::Y * 0.25 + DVec3::Z * 0.0625)?;
    loose_crate(h, seat, view, draw)
}
