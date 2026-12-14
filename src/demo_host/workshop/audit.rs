//! Deterministic camera and brush inputs, using the actual workshop renderer.
use super::*;
use bootstarp_render::{GraphicsOptions, OffscreenDevice};
use capture::{CaptureTarget, FORMAT, FrameReadbacks, HEIGHT, WIDTH};

// Drive application callbacks, never synthesise OS input or grab the user's cursor.
pub(super) fn step(h: &mut Workshop, ctx: &mut Context, n: u64) -> GameResult {
    h.advance(n)?;
    match n {
        1 => {
            h.captured = true;
            h.mouse_wheel_event(ctx, 0., 1.)?;
            assert_eq!(h.brush.tool, Tool::Place);
            h.captured = false;
            h.menu = true;
            panel::check_clicks(h, ctx)?;
        }
        2 => {
            h.menu = false;
            h.captured = true;
            // Choose a ramp that rises towards the camera so it is easy to hit.
            h.brush.shape = 3;
            h.camera.look_at(DVec3::new(0.0625, 0.3125, 0.));
            h.mouse_button_down_event(ctx, MouseButton::Right, 0., 0.)?;
            h.mouse_button_up_event(ctx, MouseButton::Right, 0., 0.)?;
            assert_eq!(h.agenda.active().count(), 1);
        }
        36 => {
            assert_eq!(
                h.agenda.model.symbol_at(IVec3::new(0, 2, 0)),
                h.brush.symbol()
            );
            assert_eq!(h.renderer.as_ref().unwrap().published_revision(ID), Some(2));
            h.scroll = None;
            h.mouse_wheel_event(ctx, 0., 1.)?;
            assert_eq!(h.brush.tool, Tool::Remove);
            h.camera.look_at(DVec3::new(0.0625, 0.3125, 0.0625));
            h.mouse_button_down_event(ctx, MouseButton::Right, 0., 0.)?;
            h.mouse_button_up_event(ctx, MouseButton::Right, 0., 0.)?;
        }
        72 => {
            assert!(h.agenda.model.symbol_at(IVec3::new(0, 2, 0)).is_air());
            assert_eq!(h.renderer.as_ref().unwrap().published_revision(ID), Some(3));
            println!(
                "workshop window check passed: {}x{}, 38 choices, placed/removed, revision 3",
                h.camera.width, h.camera.height
            );
            ctx.request_quit();
        }
        _ => {}
    }
    Ok(())
}

pub(super) enum Capture {
    Brush,
    Transactions,
    Occlusion,
}

pub(super) fn run(dir: &Path, mode: Capture) -> GameResult {
    std::fs::create_dir(dir).map_err(|e| capture_error(dir, e))?;
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default())?;
    let (d, q) = (&gpu.device, &gpu.queue);
    let target = CaptureTarget::new(d);
    let mut reads = FrameReadbacks::new();
    let mut h = Workshop::new(d, FORMAT, WIDTH, HEIGHT);
    // Offscreen targets have no swapchain backpressure. Bound outstanding draws
    // here, not in the interactive renderer or the authority/commit path.
    let mut submitted = std::collections::VecDeque::new();
    let mut draw = |h: &mut Workshop, name: &str| -> GameResult {
        if submitted.len() == 2 {
            gs0::wait_for(d, submitted.pop_front().unwrap(), Duration::from_secs(10))?;
        }
        submitted.push_back(h.render(d, q, target.view())?);
        bootstarp_render::profile::frame();
        assert_eq!(
            h.renderer.as_ref().unwrap().published_revision(ID),
            Some(h.agenda.model.version()),
            "visual/authority mismatch at tick {}",
            h.tick
        );
        if !name.is_empty() {
            reads
                .enqueue(d, q, &target, dir.join(format!("{name}.ppm")))
                .map_err(|e| capture_error(dir, e))?;
            println!(
                "{name} tick={} version={} pending={} drawn={:?}",
                h.tick,
                h.agenda.model.version(),
                h.agenda.active().count(),
                h.renderer.as_ref().unwrap().published_revision(ID)
            );
        }
        Ok(())
    };
    if !matches!(mode, Capture::Brush) {
        match mode {
            Capture::Occlusion => occlusion_replay(&mut h, draw)?,
            Capture::Transactions => transaction_replay(&mut h, draw)?,
            Capture::Brush => unreachable!(),
        }
        h.finish_profile(d, q);
        return reads.finish_sync(d).map_err(|e| capture_error(dir, e));
    }
    draw(&mut h, "start")?;
    h.captured = true;
    h.brush.wheel(1);
    h.menu = true;
    draw(&mut h, "library")?;
    h.menu = false;
    let aim = |h: &mut Workshop, x: f64, y: f64, z: f64| h.camera.look_at(DVec3::new(x, y, z) / 8.);
    let press = |h: &mut Workshop| h.brush.press(&h.camera, &h.agenda.model, h.tick);
    aim(&mut h, -8.5, 1.5, 0.);
    draw(&mut h, "point")?;
    press(&mut h);
    h.release()?;
    let first = IVec3::new(-9, 1, 0);
    assert!(h.agenda.model.symbol_at(first).is_air());
    for t in 1..=14 {
        h.advance(t)?;
        draw(&mut h, "")?;
    }
    aim(&mut h, -6.5, 1.5, 0.);
    press(&mut h);
    h.advance(27)?;
    aim(&mut h, 5.5, 8.5, 0.);
    draw(&mut h, "floor")?;
    h.release()?;
    for t in 28..=60 {
        h.advance(t)?;
        draw(&mut h, if t == 43 { "pending" } else { "" })?;
    }
    assert_eq!(h.agenda.model.symbol_at(first), h.brush.symbol());
    assert_eq!(
        h.agenda.model.symbol_at(IVec3::new(5, 8, 0)),
        h.brush.symbol()
    );
    h.brush.cycle_plane();
    h.brush.shape = 3;
    h.brush.material = 1;
    aim(&mut h, -6.5, 8.5, 1.);
    press(&mut h);
    h.advance(75)?;
    aim(&mut h, 5.5, 8.5, 7.5);
    draw(&mut h, "wall")?;
    h.release()?;
    for t in 76..=108 {
        h.advance(t)?;
        draw(&mut h, "")?;
    }
    assert_eq!(
        h.agenda.model.symbol_at(IVec3::new(0, 8, 3)),
        h.brush.symbol()
    );
    h.brush.cycle_plane();
    h.brush.shape = 0;
    h.brush.material = 2;
    aim(&mut h, -4.5, 1.5, 1.);
    press(&mut h);
    h.brush.wheel(3);
    h.advance(124)?;
    aim(&mut h, 1.5, 4.5, 1.);
    draw(&mut h, "volume")?;
    h.release()?;
    for t in 125..=158 {
        h.advance(t)?;
        draw(&mut h, "")?;
    }
    let cell = IVec3::new(0, 3, 4);
    assert_eq!(h.agenda.model.symbol_at(cell), h.brush.symbol());
    h.brush.wheel(1);
    aim(&mut h, -2.5, 1.5, 5.);
    press(&mut h);
    h.brush.wheel(-3);
    h.advance(174)?;
    aim(&mut h, 0.5, 3.5, 5.);
    draw(&mut h, "remove")?;
    h.release()?;
    for t in 175..=210 {
        h.advance(t)?;
        draw(&mut h, "")?;
    }
    assert!(h.agenda.model.symbol_at(cell).is_air());
    assert_eq!(
        h.renderer.as_ref().unwrap().published_revision(ID),
        Some(h.agenda.model.version())
    );
    h.finish_profile(d, q);
    reads.finish_sync(d).map_err(|e| capture_error(dir, e))?;
    println!(
        "workshop: all edits published at revision {}",
        h.agenda.model.version()
    );
    Ok(())
}

fn occlusion_replay(
    h: &mut Workshop,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    h.captured = true;
    h.target.ao_enabled = false;
    draw(h, "yard-off")?;
    h.target.ao_enabled = true;
    draw(h, "yard-on")?;
    let wall = Region {
        lo: IVec3::new(-12, 2, 0),
        hi: IVec3::new(11, 3, 17),
    };
    let shell = wall
        .cells()
        .filter(|c| c.y == 2 || c.x == -12 || c.x == 11 || c.z == 0 || c.z == 17);
    let accepted = h
        .agenda
        .request(1, Action::Place, Symbol::new(1, 31), shell)
        .map_err(BootError::Generic)?;
    assert_eq!(accepted, 24 * 18 * 2 - 22 * 16);
    let center = DVec3::new(0., 0.375, 1.125);
    // Look squarely at the unlit side, aligned with two inner edges.
    h.camera.position = DVec3::new(-1.375, 3.1, 2.125);
    h.camera.look_at(h.camera.position - DVec3::Y);
    for tick in 1..=32 {
        h.advance(tick)?;
        draw(h, "")?;
    }
    for (name, angle) in [("recess", false), ("side", true)] {
        if angle {
            h.camera.position = DVec3::new(2.25, 3.1, 2.3);
            h.camera.look_at(center);
        }
        for enabled in [false, true] {
            h.target.ao_enabled = enabled;
            draw(h, &format!("{name}-{}", if enabled { "on" } else { "off" }))?;
        }
    }
    h.wireframe = true;
    draw(h, "wire")
}

/// No brush, cursor or animation command. Only the authority gets events.
fn transaction_replay(
    h: &mut Workshop,
    mut draw: impl FnMut(&mut Workshop, &str) -> GameResult,
) -> GameResult {
    let wall = Region {
        lo: IVec3::new(-8, 2, 0),
        hi: IVec3::new(7, 3, 7),
    };
    let middle = Region {
        lo: IVec3::new(-2, 2, 0),
        hi: IVec3::new(1, 3, 7),
    };
    let block = Symbol::new(1, 31);
    h.captured = true; // In-flight HUD only; no OS input or active brush.
    h.camera.look_at(DVec3::new(0., 0.375, 0.5));
    for tick in 0..=118 {
        let command = match tick {
            1 => Some((Action::Place, wall, 256)),
            40 => Some((Action::Dismantle, wall, 256)),
            50 => Some((Action::Destroy, middle, 64)),
            55 => Some((Action::Destroy, middle, 0)),
            _ => None,
        };
        if let Some((action, area, accepted)) = command {
            assert_eq!(
                h.agenda.request(tick, action, block, area.cells()).unwrap(),
                accepted
            );
        }
        h.advance(tick)?;
        assert_eq!(h.brush.tool, Tool::Hand);
        assert_eq!(
            h.agenda.active().len(),
            match tick {
                1..=30 | 40..=49 | 70..=109 => 1,
                50..=69 => 2,
                _ => 0,
            }
        );
        for cell in wall.cells() {
            let occupied = (31..70).contains(&tick)
                || ((70..110).contains(&tick) && (-2..=1).contains(&cell.x));
            assert_eq!(
                h.agenda.model.symbol_at(cell),
                if occupied { block } else { Symbol::AIR }
            );
        }
        draw(
            h,
            match tick {
                10 => "placing",
                31 => "placed",
                46 => "dismantling",
                50 => "preempted",
                70 => "second",
                85 => "between",
                90 => "third",
                110 => "gone",
                _ => "",
            },
        )?;
    }
    assert_eq!(h.agenda.model.version(), 4);
    Ok(())
}
