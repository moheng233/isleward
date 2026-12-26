use super::{Cargo, Console, Coupling, KeyCode::*, STEP_SECONDS, display::Action};
use bootstarp_ui::Program;

#[test]
fn paused_edits_are_applied_together_on_a_single_tick() {
    let mut panel = Console::new().unwrap();
    let start = panel.bench.meter();
    panel.press(Space, false);
    panel.press(Space, true);
    panel.press(KeyE, false);
    panel.press(KeyE, true);
    let _ = panel.update(Action::Speed(23));
    let _ = panel.update(Action::Press(KeyT));
    panel.advance(2.);
    assert!(panel.paused && panel.input.powered);
    assert_eq!(panel.bench.meter(), start);
    assert_eq!(panel.bench.snapshots().len(), 2);
    panel.press(Period, false);
    let after = panel.bench.meter();
    assert_eq!(after.tick, start.tick + 1);
    assert_eq!(panel.bench.input(), panel.input);
    assert_eq!(panel.input.cargo, Some(Cargo::Timber));
    assert_eq!(panel.input.rpm, 23);
    assert!(after.rpm > 0. && after.rpm < 23. && after.power_w > 0.);
    assert_eq!(panel.bench.snapshots().len(), 3);
    panel.advance(1.);
    assert_eq!(panel.bench.meter(), after);
}

#[test]
fn cutting_the_drive_disconnects_power_and_reset_replaces_the_world() {
    let mut panel = Console::new().unwrap();
    let original = panel.bench.snapshots()[0].id;
    for code in [KeyE, KeyG, Period, Digit2, KeyE, Period] {
        panel.press(code, false);
    }
    assert_eq!(panel.bench.input().coupling, Coupling::Bearing);
    assert_eq!(panel.bench.input().cargo, Some(Cargo::Steel));
    assert!(!panel.input.powered);
    assert!(panel.bench.meter().rpm > 0.);
    assert_eq!(panel.bench.meter().power_w, 0.);
    for code in [Digit1, KeyC, Period] {
        panel.press(code, false);
    }
    assert_eq!(panel.bench.input().coupling, Coupling::Free);
    assert_eq!(panel.bench.meter().load_n, 0.);
    assert_eq!(panel.bench.snapshots().len(), 2);
    panel.press(KeyR, false);
    assert_ne!(panel.bench.snapshots()[0].id, original);
    assert_eq!(panel.input.coupling, Coupling::Motor);
    assert_eq!(panel.bench.meter().energy_j, 0.);
    assert_eq!(panel.bench.meter().tick, 0);
    assert!(panel.bench.snapshots().iter().all(|s| s.tick == 0));
}

#[test]
fn render_cadence_does_not_change_motor_or_cargo_motion() {
    let run = |periods: usize, ticks: f64| {
        let mut panel = Console::new().unwrap();
        let start = panel.bench.meter().tick;
        assert_eq!(start, 0);
        for code in [KeyQ, KeyE, KeyG] {
            panel.press(code, false);
        }
        for _ in 0..periods {
            panel.advance(STEP_SECONDS * ticks);
            let tick = panel.bench.meter().tick;
            assert!(panel.bench.snapshots().iter().all(|s| s.tick == tick));
        }
        let meter = panel.bench.meter();
        assert_eq!(meter.tick, start + 120);
        assert!(meter.rpm < 0. && meter.contact_ns > 0.);
        let states = panel.bench.snapshots();
        (meter, states[1].pose, states[2].pose)
    };
    let reference = run(120, 1.);
    assert_eq!(run(60, 2.), reference);
    assert_eq!(run(240, 0.5), reference);
}

#[test]
fn labels_fit_the_shipped_font() {
    use bootstarp_ui::iced_wgpu::graphics::text::cosmic_text::skrifa::{FontRef, MetadataProvider};
    let font = FontRef::new(super::display::FONT).unwrap();
    let glyphs = font.charmap();
    for ch in include_str!("display.rs").chars().filter(|c| !c.is_ascii()) {
        assert!(glyphs.map(ch).is_some(), "{ch}");
    }
}
