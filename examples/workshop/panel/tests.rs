use super::hud::shortcuts;
use super::*;
use isleward::scenes::hud as text_engine;

#[test]
fn worker_failure_replaces_open_menu_and_blocks_queued_and_late_actions() {
    let mut panel = Panel {
        state: Some(state(true)),
        focus: Some(Choice::Material(2)),
        commands: vec![Message::Resume],
        ..Panel::default()
    };
    panel.stop(73, "projection failed".into());
    let _ = panel.update(Message::Resume);
    let _ = panel.update(Message::Hover(Choice::Material(1)));
    assert!(panel.commands.is_empty());
    assert!(panel.focus.is_none());
    assert_eq!(panel.stopped, Some((73, "projection failed".into())));
    let _ = panel.view();
}

#[test]
fn embedded_font_rasterizes_the_hud_without_fallback() {
    let chars: std::collections::BTreeSet<_> = concat!(
        include_str!("../mod.rs"),
        include_str!("../build.rs"),
        include_str!("../panel.rs"),
        include_str!("../platforms.rs"),
        include_str!("../voyage.rs"),
        include_str!("../helm.rs"),
        include_str!("library.rs"),
        include_str!("flight.rs"),
        include_str!("hud.rs"),
        include_str!("style.rs"),
        include_str!("marks.rs"),
        include_str!("art.rs"),
        include_str!("../pvs/display.rs"),
        include_str!("../pvs.rs"),
        include_str!("../overlay.rs"),
        include_str!("../forest.rs"),
        include_str!("../gravity.rs"),
        include_str!("../weld.rs"),
        include_str!("../inspector.rs"),
        include_str!("../inspector/display.rs"),
        include_str!("../inspector/draw.rs"),
        include_str!("../inspector/solver.rs"),
        include_str!("../fittings.rs"),
        include_str!("../../../crates/isleward_logic/src/logic/physics/objects.rs"),
        include_str!("../../../src/scenes/hud.rs")
    )
    .chars()
    .chain(MATERIALS.iter().flat_map(|(_, name)| name.chars()))
    .filter(|c| !c.is_ascii())
    .chain('!'..='~')
    .collect();
    let mut text = text_engine::text();
    let mut antialiased = false;
    for ch in chars {
        let line = text.line(16., &ch.to_string());
        assert_eq!(line.glyphs.len(), 1, "{ch}");
        let glyph = line.glyphs[0];
        assert_ne!(glyph.id, 0, "missing glyph: {ch}");
        let pixels = text.coverage(glyph).unwrap();
        assert!(pixels.iter().any(|&a| a > 0), "blank glyph: {ch}");
        antialiased |= pixels.iter().any(|a| (1..255).contains(a));
    }
    assert!(antialiased);
}

#[test]
fn shaped_labels_fit_their_panels() {
    let mut text = text_engine::text();
    text.set_scale(1.);
    assert_eq!(text.line(16., "体素工坊").width, 64.);
    for site in platforms::SITES {
        assert!(text.line(14., site.task).width <= 344., "{}", site.task);
    }
    for base in Face::ALL {
        for spin in Spin::ALL {
            let label = pose_name(Orientation { base, spin });
            assert!(text.line(16., &label).width <= 172., "{label}");
        }
    }
    for (m, name) in MATERIALS {
        assert!(text.line(16., name).width <= 172., "{name}");
        let density = format!("{:.0} kg/m³", density(MaterialId(m.slot)));
        let columns = library::MATERIAL_COLUMNS as f32;
        let card_width = (612. - (columns - 1.) * 10.) / columns;
        let text_width = card_width - 52. - 6.;
        assert!(
            text.line(17., name).width + 5. + 16. <= text_width,
            "{name}"
        );
        assert!(text.line(13., &density).width <= text_width, "{density}");
    }
    for kind in fittings::Kind::ALL {
        let (first, note) = kind.details();
        for line in [Some(first), note].into_iter().flatten() {
            assert!(text.line(14., line).width <= 140., "{kind:?} {line}");
        }
        assert!(
            text.line(14., &kind.description()).width <= 218.,
            "{kind:?}"
        );
    }
}

#[test]
fn part_library_keeps_existing_slots_and_adds_the_rotor_once() {
    use fittings::Kind;
    let parts = choices(BuildItem::Part, true).filter_map(|choice| match choice {
        Choice::Part(kind) => Some(kind),
        _ => None,
    });
    assert!(parts.eq([
        Kind::Cargo,
        Kind::Beacon,
        Kind::Oak,
        Kind::Rotor,
        Kind::Helm,
        Kind::Console,
        Kind::Seat,
        Kind::Locker,
        Kind::Workbench,
    ]));
    assert_eq!(Kind::Rotor.name(), "旋转轴");
    assert!(Kind::Rotor.description().contains("4 × 4 × 2"));
}

fn state(menu: bool) -> State {
    State {
        navigation: None,
        helm: None,
        rotor_menu: None,
        rotor_target: None,
        equipped: BuildItem::Voxel,
        tool: Tool::Build,
        plane: plane_name(Plane::Auto, Some(1)),
        dragging: true,
        part_pressed: false,
        target: Some(BuildItem::Voxel),
        fixed_base: true,
        material: 2,
        sample: None,
        form: Form::Inner,
        orientation: Orientation {
            base: Face::PosY,
            spin: Spin::Deg270,
        },
        library: menu.then_some(Library::Quick(BuildItem::Voxel)),
        captured: true,
        forest: false,
        player: false,
        flying: false,
        physical_tools: false,
        weld: None,
        sight: None,
        part: None,
        spin: Spin::Deg0,
        removing: false,
        active: 1,
        message: Some("128 × 8 × 32".into()),
    }
}

#[test]
fn build_hints_follow_the_operation_not_the_last_placement() {
    let mut b = state(false);
    b.removing = true;
    b.part = Some(fittings::Kind::Beacon);
    assert!(shortcuts(&b).contains(&("滚轮", "调深度")));
    b.dragging = false;
    assert!(shortcuts(&b).contains(&("右键拖动", "框选")));
    b.target = Some(BuildItem::Part);
    assert!(
        shortcuts(&b)
            .iter()
            .all(|(_, action)| !action.contains("框选"))
    );
    assert!(shortcuts(&b).contains(&("右键", "单击拆除整件")));
    b.part_pressed = true;
    assert!(shortcuts(&b).contains(&("松开右键", "拆除整件")));
    b.removing = false;
    assert!(shortcuts(&b).contains(&("松开右键", "放置部件")));
    b.part_pressed = false;
    b.tool = Tool::Hand;
    b.player = true;
    assert!(shortcuts(&b).contains(&("双击空格", "飞行")));
    b.flying = true;
    assert!(shortcuts(&b).contains(&("双击空格", "退出飞行")));
}

#[test]
fn gravity_hints_follow_the_operation() {
    let mut b = state(false);
    b.tool = Tool::Gravity;
    b.physical_tools = true;
    b.dragging = false;
    b.sight = Some(Sight::Ready {
        mass: 40.,
        range: 4.,
    });
    assert!(shortcuts(&b).contains(&("G", "原位锁定")));
    b.sight = Some(Sight::Locked {
        mass: 40.,
        range: 4.,
    });
    assert!(shortcuts(&b).contains(&("G", "解除锁定")));
    assert!(shortcuts(&b).contains(&("F", "复制实体")));
    assert!(
        !shortcuts(&b)
            .iter()
            .any(|(key, _)| matches!(*key, "左键" | "按住右键"))
    );
    b.sight = Some(Sight::Copying {
        mass: 40.,
        distance: 4.,
        blocked: None,
    });
    assert!(shortcuts(&b).contains(&("右键", "放置副本")));
    assert!(!shortcuts(&b).iter().any(|(key, _)| *key == "G"));
    b.sight = Some(Sight::Deleting {
        mass: 40.,
        cells: 288,
        parts: 1,
        progress: 0.5,
    });
    assert!(shortcuts(&b).contains(&("松开 X 或右键", "取消")));
}
