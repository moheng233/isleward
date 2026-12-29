use super::*;
use crate::workshop::{EventHandler, MouseButton, gravity};
use glam::DVec3;

fn aim(h: &mut Workshop) -> SpatialId {
    let body = h.states.iter().find(|s| s.free_mass.is_some()).unwrap();
    let id = body.id;
    h.camera.look_at(body.debug_body_state().unwrap().center());
    assert_eq!(h.hit().unwrap().0.id, id);
    id
}

pub(in crate::workshop) fn window(h: &mut Workshop, ctx: &mut Context, n: u64) -> GameResult {
    use KeyCode::*;
    use MouseButton::*;
    match n {
        0 => {
            h.captured = true;
            let id = aim(h);
            h.press_key(ctx, KeyC, false)?;
            h.press_key(ctx, KeyC, true)?;
            assert!(h.inspector.options.has(Layer::Center));
            h.mouse_button_down_event(ctx, Middle, 0., 0.)?;
            assert_eq!(h.inspector.pins, [id]);
        }
        1 => {
            h.press_key(ctx, KeyK, false)?;
            h.press_key(ctx, KeyJ, false)?;
            assert!(h.inspector.options.has(Layer::Collider));
            assert!(h.inspector.options.sampling());
            h.camera.look_at(h.camera.position - DVec3::Z);
            assert_eq!(h.hit().unwrap().0.id, h.deck_id);
            ctx.keyboard.pressed.insert(ShiftLeft);
            h.mouse_button_down_event(ctx, Middle, 0., 0.)?;
            assert_eq!(h.inspector.pins.len(), 2);
            h.mouse_button_down_event(ctx, Middle, 0., 0.)?;
            assert_eq!(h.inspector.pins.len(), 1);
        }
        2 | 6 => {
            ctx.keyboard.pressed.insert(ShiftRight);
            h.press_key(ctx, KeyP, false)?;
            assert!(h.inspector.settings && !h.captured);
        }
        3 => {
            h.check_controls(ctx, &display::controls());
            h.click_ui(Action::Preset(Preset::Balance).id())?;
            assert_eq!(h.inspector.options.layers, Preset::Balance.layers());
            h.mouse_button_down_event(ctx, Right, 0., 0.)?;
            assert!(!h.brush.dragging() && h.held.is_none() && h.weld.is_none());
        }
        4 => {
            h.press_key(ctx, Escape, false)?;
            assert!(!h.inspector.settings && h.captured);
            aim(h);
        }
        5 => {
            assert!(h.deck().debug_contacts().is_some());
            h.press_key(ctx, KeyP, false)?;
            assert!(!h.inspector.options.enabled);
        }
        7 => {
            h.focus_event(ctx, false)?;
            assert!(!h.inspector.settings && !h.captured);
        }
        8 => {
            assert!(h.deck().debug_contacts().is_none());
            h.mouse_button_down_event(ctx, Left, 0., 0.)?;
            h.press_key(ctx, KeyP, false)?;
            assert!(h.captured && h.inspector.options.enabled);
            assert_eq!(h.inspector.options.layers, Preset::Balance.layers());
        }
        9 => {
            h.press_key(ctx, F4, false)?;
            h.configure(Action::Preset(Preset::Player));
        }
        10 => {
            h.press_key(ctx, F4, false)?;
            h.configure(Action::Unpin);
            h.press_key(ctx, KeyP, false)?;
        }
        11 => {
            assert!(h.inspector.pins.is_empty() && !h.debug_camera);
            assert!(!h.inspector.options.enabled && h.deck().debug_contacts().is_none());
        }
        12 => {
            let id = aim(h);
            h.mouse_button_down_event(ctx, Middle, 0., 0.)?;
            assert_eq!(h.inspector.pins, [id]);
        }
        13 => {
            assert!(h.inspector.pins.is_empty() && h.inspector.lost);
            assert!(h.inspector.alert.is_some());
            aim(h);
            assert!(h.observation_focus().is_empty());
            h.configure(Action::Unpin);
            h.configure(Action::Master);
            assert!(!h.inspector.options.enabled);
            println!(
                "workshop inspector check passed: independent layers, pins, selection, focus, camera, sampling, weld retirement"
            );
        }
        _ => unreachable!(),
    }
    Ok(())
}

pub(in crate::workshop) fn replay(
    h: &mut Workshop,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    let start = h.tick;
    h.advance(start + 20)?;
    h.meter = Some(Default::default());
    draw(h, "welcome")?;
    h.meter = None;
    h.captured = true;
    draw(h, "explore")?;
    h.debug_camera = true;
    h.set_view(
        gravity::PRACTICE + DVec3::new(1.75, -2.15, 1.52),
        gravity::PRACTICE,
    );
    let id = aim(h);
    draw(h, "00-before")?;
    h.pin_inspection(Some(id), false);
    h.advance(start + 21)?;
    draw(h, "01-structure")?;
    h.configure(Action::Geometry(Geometry::Compare));
    draw(h, "02-compare")?;
    h.configure(Action::Preset(Preset::Balance));
    h.advance(start + 22)?;
    let frame = h
        .deck()
        .debug_contacts()
        .expect("contact sampling on balanced platform");
    assert_eq!(frame.tick, h.tick);
    assert!(
        frame
            .final_contacts
            .iter()
            .any(|c| c.supporting && (c.first == id || c.second == id))
    );
    draw(h, "03-balance")?;
    h.inspector.settings = true;
    draw(h, "04-settings")?;
    h.inspector.settings = false;
    h.configure(Action::Preset(Preset::Collision));
    h.configure(Action::Depth(Depth::Always));
    draw(h, "05-contact")?;
    h.configure(Action::Master);
    h.advance(start + 23)?;
    assert!(h.deck().debug_contacts().is_none());
    draw(h, "06-after")?;
    h.configure(Action::Unpin);
    h.configure(Action::Preset(Preset::Player));
    h.configure(Action::Toggle(Layer::Collider));
    h.configure(Action::Depth(Depth::XRay));
    let feet = h.deck().player.unwrap().feet;
    h.set_view(feet + DVec3::new(1.75, -2.8, 1.4), feet + DVec3::Z * 0.9);
    draw(h, "07-player")?;
    h.pin_inspection(Some(id), false);
    h.configure(Action::Preset(Preset::Collision));
    for layer in [
        Layer::Center,
        Layer::Character,
        Layer::Support,
        Layer::Group,
    ] {
        h.configure(Action::Toggle(layer));
    }
    h.set_view(
        gravity::PRACTICE + DVec3::new(1.75, -2.15, 1.52),
        gravity::PRACTICE,
    );
    h.advance(start + 24)?;
    h.meter = Some(Default::default());
    draw(h, "08-all-layers")?;
    h.captured = false;
    h.brush.tool = crate::workshop::Tool::Build;
    h.browse()?;
    draw(h, "09-library")?;
    h.click_ui(crate::workshop::panel::Choice::Tab(crate::workshop::BuildItem::Part).id())?;
    draw(h, "10-parts")?;
    h.check_model_preview(draw)
}
