use super::{Cargo, Console, Coupling, InputLayer, PhysicalSize, Ui, display};
use bootstarp_render::winit::{
    dpi::PhysicalPosition,
    event::{DeviceId, ElementState, MouseButton, WindowEvent},
};
use bootstarp_ui::InputStatus;

pub(super) fn controls(ui: &mut Ui<Console>) -> Result<(), String> {
    let device_id = DeviceId::dummy();
    let left = |state| WindowEvent::MouseInput {
        device_id,
        state,
        button: MouseButton::Left,
    };
    for (width, height) in [(800, 600), (1280, 800), (2560, 1440)] {
        let size = PhysicalSize::new(width, height);
        let scale = display::scale(size);
        ui.resize(size, scale);
        let click = |ui: &mut Ui<Console>, id: &'static str| {
            let r = ui
                .container_bounds(id)
                .ok_or_else(|| format!("missing control {id}"))?;
            if r.x < 0.
                || r.y < 0.
                || r.height < 28.
                || f64::from(r.x + r.width) * scale > f64::from(width)
                || f64::from(r.y + r.height) * scale > f64::from(height)
            {
                return Err(format!("clipped control {id} at {width}x{height}: {r:?}"));
            }
            let cursor = |fraction: f32| WindowEvent::CursorMoved {
                device_id,
                position: PhysicalPosition::new(
                    f64::from(r.x + r.width * fraction) * scale,
                    f64::from(r.center_y()) * scale,
                ),
            };
            ui.window_event(&cursor(0.5));
            if ui.window_event(&left(ElementState::Pressed)) != InputStatus::Captured {
                return Err(format!("missed control {id} at {width}x{height}"));
            }
            if id == "rpm" {
                ui.window_event(&cursor(0.9));
            }
            ui.window_event(&left(ElementState::Released));
            Ok(())
        };
        for key in ["空格", "E", "T", "rpm", "Q"] {
            click(ui, key)?;
        }
        let input = ui.program.input;
        if !ui.program.paused
            || !input.powered
            || input.rpm >= -20
            || input.cargo != Some(Cargo::Timber)
            || ui.program.bench.meter().tick != 0
        {
            return Err(format!("staged input {input:?} at {width}x{height}"));
        }
        click(ui, ".")?;
        if ui.program.bench.input() != input || ui.program.bench.meter().rpm >= 0. {
            return Err("single step did not drive table".into());
        }
        for key in ["G", "2", ".", "1", "C", "."] {
            click(ui, key)?;
        }
        let bench = &ui.program.bench;
        if bench.meter().tick != 3
            || bench.input().coupling != Coupling::Free
            || bench.input().cargo.is_some()
        {
            return Err(format!("detach and unload at {width}x{height}"));
        }
        for key in ["3", "0", "R"] {
            click(ui, key)?;
        }
        if ui.program.paused || ui.program.bench.meter().tick != 0 {
            return Err("reset did not replace world".into());
        }
    }
    ui.window_event(&WindowEvent::CursorLeft { device_id });
    Ok(())
}
