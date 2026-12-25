//! Virtual canvas shared by picking and drawing; physical pointer coordinates.
use super::*;
use gravity::Sight;
use isleward::scenes::hud::{
    self, Canvas, Color, HAND_HELP, INK, MUTED, TEAL, TILE, Viewport, WHITE,
};
use isleward_logic::material::{density, mass_kg};
use isleward_render::hud::{Hud, Item, Text};
use performance::Reading;

const HOVER: Color = [0.075, 0.155, 0.20, 1.];
const CORAL: Color = [1., 0.28, 0.12, 1.];
const BEAM: Color = [0.11, 0.78, 1., 1.];
const AMBER: Color = [1., 0.65, 0.14, 1.];
const BLACK: Color = [0.003, 0.009, 0.014, 0.73];
const LIBRARY_WIDTH: f32 = 780.;
const LIBRARY_HEIGHT: f32 = 452.;
const METER_HEIGHT: f32 = 172.;

fn form_name(form: Form) -> &'static str {
    match form {
        Form::Cube => "方块",
        Form::Ramp => "斜坡",
        Form::Outer => "外凸角",
        Form::Inner => "内凹角",
    }
}

fn pose_name(pose: Orientation) -> String {
    let face = match pose.base {
        Face::NegX => "−X",
        Face::PosX => "+X",
        Face::NegY => "−Y",
        Face::PosY => "+Y",
        Face::NegZ => "−Z",
        Face::PosZ => "+Z",
    };
    let angle = match pose.spin {
        Spin::Deg0 => 0,
        Spin::Deg90 => 90,
        Spin::Deg180 => 180,
        Spin::Deg270 => 270,
    };
    format!("底面 {face}    转角 {angle}°")
}

fn plane_name(mode: Plane, axis: Option<usize>) -> &'static str {
    match (mode, axis) {
        (Plane::Auto, None) => "自动选面",
        (Plane::Auto, Some(2)) => "自动 · 水平框选",
        (Plane::Auto, Some(_)) => "自动 · 垂直框选",
        (Plane::Wall, _) => "固定 · 垂直框选",
        (Plane::Floor, _) => "固定 · 水平框选",
    }
}

fn library_origin(view: Viewport) -> [f32; 2] {
    [
        (view.w - LIBRARY_WIDTH) / 2.,
        (view.h - LIBRARY_HEIGHT) / 2.,
    ]
}

fn hover(view: Viewport, mouse: [f32; 2], tool: Tool) -> Option<Choice> {
    let [left, top] = library_origin(view);
    let x = mouse[0] / view.scale - left;
    let y = mouse[1] / view.scale - top;
    choices(tool)
        .find(|(_, [u, v, w, h])| (*u..*u + *w).contains(&x) && (*v..*v + *h).contains(&y))
        .map(|p| p.0)
}

#[derive(PartialEq)]
pub(super) struct State {
    view: Viewport,
    tool: Tool,
    plane: &'static str,
    dragging: bool,
    fixed_base: bool,
    material: usize,
    sample: Option<brush::Sample>,
    form: Form,
    orientation: Orientation,
    menu: bool,
    over: Option<Choice>,
    captured: bool,
    forest: bool,
    player: bool,
    physical_tools: bool,
    weld: Option<(u8, u64, usize)>,
    sight: Option<Sight>,
    part: Option<fittings::Kind>,
    spin: Spin,
    removing: bool,
    active: usize,
    message: Option<String>,
}
impl State {
    pub fn new(
        h: &Workshop,
        preview: Preview,
        editable: usize,
        hint: Option<String>,
        sample: Option<brush::Sample>,
    ) -> Self {
        let view = Viewport::new(&h.camera);
        let b = &h.brush;
        let sight = (b.tool == Tool::Gravity && h.captured).then(|| h.gravity_sight());
        let message = if b.dragging() {
            Some(match (preview.area, preview.axis) {
                (Some(r), _) if r.volume() > brush::MAX_CELLS => "选区过大".into(),
                (Some(r), Some(axis)) => {
                    let (direction, action) = if b.tool == Tool::Place {
                        ("向外", "放置")
                    } else {
                        ("向内", "拆除")
                    };
                    let s = r.size();
                    let mut label = format!(
                        "{} × {} × {}    {direction} {} 层    {action} {editable} 格",
                        s.x, s.y, s.z, s[axis]
                    );
                    if b.tool == Tool::Place && editable > 0 {
                        let added = mass_kg(preview.symbol) * editable as f64;
                        label.push_str(&format!("    +{added:.2} kg"));
                    }
                    if let Some(note) = hint {
                        label.push_str("    ");
                        label.push_str(&note);
                    }
                    label
                }
                _ => "超出操作范围".into(),
            })
        } else {
            h.notice
                .filter(|(t, _)| *t > h.tick)
                .map(|(_, s)| s.to_owned())
                .or(hint)
                .or_else(|| match &sight {
                    Some(Sight::Unavailable(reason)) => Some((*reason).into()),
                    Some(_) => None,
                    None => h.trees.as_ref()?.label(&h.camera, h.hit()?.0),
                })
        };
        Self {
            view,
            tool: b.tool,
            plane: plane_name(b.plane, preview.axis),
            dragging: b.dragging(),
            fixed_base: b.fixed_base.is_some(),
            material: b.material,
            sample,
            form: b.form,
            orientation: preview.pose,
            menu: h.menu,
            over: if h.menu {
                hover(view, h.mouse, b.tool)
            } else {
                None
            },
            captured: h.captured,
            forest: h.trees.as_ref().is_some_and(|o| o.close_up.is_none()),
            player: b.physical_tools && !h.debug_camera,
            physical_tools: b.physical_tools,
            weld: h.weld.as_ref().and_then(|w| {
                let s = h.states.iter().find(|s| s.id == w.source.entity)?;
                Some((w.turns, s.voxels.occupied_voxels(), s.parts.len()))
            }),
            sight,
            part: h.catalog.as_ref().map(|_| h.parts.selected),
            spin: h.parts.spin,
            removing: h.parts.removing,
            active: h.states.iter().map(|s| s.active().len()).sum(),
            message,
        }
    }
}

pub(super) struct Panel {
    previous: Option<State>,
    meter: Option<(Viewport, Reading)>,
    text: Text,
    layers: [Vec<Item>; 3],
    settings: bool,
}
impl Panel {
    pub fn new() -> Self {
        Self {
            previous: None,
            meter: None,
            text: hud::text(),
            layers: Default::default(),
            settings: false,
        }
    }
    pub fn inspection(
        &mut self,
        data: &super::inspector::Frame,
        camera: &isleward_render::Camera,
        meter: bool,
    ) {
        let items = &mut self.layers[2];
        items.clear();
        self.settings = data.display.as_ref().is_some_and(|d| d.settings);
        if let Some(display) = &data.display {
            let view = Viewport::new(camera);
            self.text.set_scale(view.scale);
            display.paint(&mut Canvas::new(view, items, &mut self.text), meter);
        }
    }
    pub fn update(&mut self, state: State, reading: Option<Reading>) -> Hud<'_> {
        let view = state.view;
        self.text.set_scale(view.scale);
        if self.settings {
            return Hud {
                size: [view.w, view.h],
                layers: &self.layers[2..],
                text: Some(&self.text),
            };
        }
        let [tools, performance, _] = &mut self.layers;
        let meter = reading.filter(|_| !state.menu).map(|r| (state.view, r));
        if self.previous.as_ref() != Some(&state) || self.meter.is_some() != meter.is_some() {
            tools.clear();
            let mut c = Canvas::new(view, tools, &mut self.text);
            if state.menu {
                library(&mut c, &state);
            } else {
                toolbar(&mut c, &state, meter.is_some());
            }
            self.previous = Some(state);
        }
        if self.meter != meter {
            performance.clear();
            if let Some((view, reading)) = meter {
                let mut c = Canvas::new(view, performance, &mut self.text);
                performance_panel(&mut c, reading);
            }
            self.meter = meter;
        }
        Hud {
            size: [view.w, view.h],
            layers: &self.layers,
            text: Some(&self.text),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Choice {
    Material(usize),
    Shape(Form),
    Part(fittings::Kind),
}
fn choices(tool: Tool) -> impl Iterator<Item = (Choice, [f32; 4])> {
    let stride = (LIBRARY_WIDTH - 60. + 8.) / MATERIALS.len() as f32;
    let mat = (0..MATERIALS.len()).map(move |i| {
        (
            Choice::Material(i),
            [30. + i as f32 * stride, 94., stride - 8., 121.],
        )
    });
    let shapes = Form::ALL.into_iter().enumerate().map(|(i, form)| {
        (
            Choice::Shape(form),
            [30. + i as f32 * 184., 256., 168., 130.],
        )
    });
    let parts = fittings::Kind::ALL
        .into_iter()
        .enumerate()
        .map(|(i, kind)| (Choice::Part(kind), [30. + i as f32 * 244., 97., 232., 246.]));
    mat.chain(shapes)
        .chain(parts)
        .filter(move |(c, _)| matches!(c, Choice::Part(_)) == (tool == Tool::Part))
}
pub(super) fn click(h: &mut Workshop) {
    match hover(Viewport::new(&h.camera), h.mouse, h.brush.tool) {
        Some(Choice::Material(i)) => h.brush.material = i,
        Some(Choice::Shape(form)) => h.brush.form = form,
        Some(Choice::Part(kind)) => {
            h.parts.choose(kind);
            h.notice = None;
        }
        None => {}
    }
}
pub(super) fn check_clicks(h: &mut Workshop, ctx: &mut Context) -> GameResult {
    let view = Viewport::new(&h.camera);
    let [left, top] = library_origin(view);
    let mut reached = std::collections::BTreeSet::new();
    let tool = h.brush.tool;
    let expected = if tool == Tool::Part {
        fittings::Kind::ALL.len()
    } else {
        MATERIALS.len() + Form::ALL.len()
    };
    assert_eq!(choices(tool).count(), expected);
    for (choice, [u, v, w, a]) in choices(tool) {
        let x = (left + u + w * 0.5) * view.scale;
        let y = (top + v + a * 0.5) * view.scale;
        h.mouse_motion_event(ctx, x, y, 0., 0.)?;
        assert_eq!(hover(view, h.mouse, tool), Some(choice));
        h.mouse_button_down_event(ctx, MouseButton::Left, x, y)?;
        match choice {
            Choice::Shape(form) => {
                assert_eq!(h.brush.form, form);
                let first = h.preview().symbol;
                if form == Form::Cube {
                    assert!(reached.insert(first.state().as_u8()));
                    h.press_key(ctx, KeyCode::KeyR, false)?;
                    h.press_key(ctx, KeyCode::KeyF, false)?;
                } else {
                    for _ in Face::ALL {
                        let base = h.preview().pose;
                        for _ in Spin::ALL {
                            assert!(reached.insert(h.preview().symbol.state().as_u8()));
                            h.press_key(ctx, KeyCode::KeyR, false)?;
                            assert_eq!(h.preview().pose.base, base.base);
                        }
                        assert_eq!(h.preview().pose, base);
                        h.press_key(ctx, KeyCode::KeyF, false)?;
                        assert_eq!(h.preview().pose.spin, base.spin);
                    }
                }
                assert_eq!(h.preview().symbol, first);
                h.press_key(ctx, KeyCode::KeyG, false)?;
                assert_eq!(h.brush.fixed_base, None);
                assert_eq!(h.preview().symbol, first);
            }
            Choice::Material(i) => assert_eq!(h.brush.material, i),
            Choice::Part(kind) => assert_eq!(h.parts.selected, kind),
        }
    }
    if tool != Tool::Part {
        assert!(reached.into_iter().eq(1..voxel::STATE_COUNT as u8));
    }
    Ok(())
}

fn part_card(c: &mut Canvas, kind: fittings::Kind, x: f32, y: f32) {
    let iron = [0.14, 0.24, 0.32, 1.];
    let brass = [1., 0.56, 0.065, 1.];
    let mut block = |dx, dy, w, h, color| c.rect([x + dx, y + dy, w, h], color, 2.);
    match kind {
        fittings::Kind::Cargo => {
            block(-61., -39., 122., 78., [0.66, 0.24, 0.05, 1.]);
            block(-59., -39., 118., 16., [0.95, 0.41, 0.08, 1.]);
            for dy in [-27., 32.] {
                block(-62., dy, 124., 8., iron);
            }
            for dx in [-51., 40.] {
                block(dx, -39., 11., 79., MUTED);
            }
            block(-10., -33., 20., 20., brass);
        }
        fittings::Kind::Beacon => {
            block(-8., -17., 16., 66., MUTED);
            block(-34., 41., 68., 14., iron);
            block(-27., 35., 54., 7., brass);
            block(-21., -56., 42., 44., iron);
            block(-17., -49., 34., 30., TEAL);
            block(-10., -46., 6., 24., WHITE);
        }
        fittings::Kind::Oak => {
            block(-9., -15., 18., 70., [0.58, 0.25, 0.09, 1.]);
            block(-51., -29., 92., 47., [0.12, 0.38, 0.10, 1.]);
            block(-63., -40., 55., 42., [0.28, 0.59, 0.10, 1.]);
            block(7., -36., 51., 47., [0.21, 0.48, 0.06, 1.]);
            block(-29., -61., 61., 50., [0.45, 0.73, 0.13, 1.]);
        }
    }
}

fn library(c: &mut Canvas, b: &State) {
    let [x, y] = library_origin(c.view);
    let mat = if let Some(Choice::Material(i)) = b.over {
        i
    } else {
        b.material
    };
    let form = if let Some(Choice::Shape(form)) = b.over {
        form
    } else {
        b.form
    };
    c.rect(
        [0., 0., c.view.w, c.view.h],
        [0.005, 0.015, 0.035, 0.51],
        0.,
    );
    c.rect([x, y + 7., LIBRARY_WIDTH, LIBRARY_HEIGHT], BLACK, 18.);
    c.rect([x, y, LIBRARY_WIDTH, LIBRARY_HEIGHT], INK, 18.);
    c.rect([x + 30., y + 26., 5., 23.], TEAL, 2.);
    c.text(
        x + 50.,
        y + 37.,
        24.,
        WHITE,
        if b.tool == Tool::Part {
            "部件库"
        } else {
            "建造库"
        },
    );
    c.right(x + 750., y + 37., 16., MUTED, "松开 Tab 关闭");
    if b.tool == Tool::Part {
        for (choice, [u, v, w, a]) in choices(b.tool) {
            let Choice::Part(kind) = choice else {
                unreachable!()
            };
            let (l, t) = (x + u, y + v);
            let selected = b.part == Some(kind);
            if selected {
                c.rect([l - 2., t - 2., w + 4., a + 4.], TEAL, 11.);
            }
            c.rect(
                [l, t, w, a],
                if b.over == Some(choice) { HOVER } else { TILE },
                9.,
            );
            let cx = l + w * 0.5;
            part_card(c, kind, cx, t + 85.);
            c.center(
                cx,
                t + 174.,
                22.,
                if selected { TEAL } else { WHITE },
                kind.name(),
            );
            c.center(cx, t + 211., 15., MUTED, kind.description());
        }
        c.text(
            x + 30.,
            y + 381.,
            17.,
            WHITE,
            "左键选择部件    右键放置    R 旋转    X 切换拆除",
        );
        c.text(
            x + 30.,
            y + 415.,
            16.,
            MUTED,
            "也可以在场景中瞄准现有部件，单击左键吸取配置",
        );
        return;
    }
    let state = form.state(b.orientation);
    let (material, name) = MATERIALS[mat];
    c.text(x + 30., y + 73., 17., TEAL, "01   材质");
    c.text(x + 141., y + 73., 17., WHITE, name);
    c.right(
        x + 750.,
        y + 73.,
        16.,
        MUTED,
        &format!(
            "密度 {:.0} kg/m³    ·    单格质量（{}）",
            density(MaterialId(material.slot)),
            form_name(form)
        ),
    );
    c.text(x + 30., y + 236., 17., TEAL, "02   形状");
    c.text(x + 141., y + 236., 17., WHITE, form_name(form));
    if form != Form::Cube {
        c.right(x + 750., y + 236., 16., TEAL, &pose_name(b.orientation));
    }
    for (choice, [u, v, w, a]) in choices(b.tool) {
        let l = x + u;
        let t = y + v;
        let selected = match choice {
            Choice::Material(i) => b.material == i,
            Choice::Shape(form) => b.form == form,
            Choice::Part(_) => unreachable!(),
        };
        if selected {
            c.rect([l - 2., t - 2., w + 4., a + 4.], TEAL, 9.);
        }
        c.rect(
            [l, t, w, a],
            if b.over == Some(choice) { HOVER } else { TILE },
            7.,
        );
        match choice {
            Choice::Part(_) => unreachable!(),
            Choice::Material(i) => {
                let center = l + w / 2.;
                let (material, name) = MATERIALS[i];
                let mass = mass_kg(Symbol::new(state, MaterialId(material.slot)));
                c.material_icon(
                    center - 37.,
                    t + 2.,
                    74.,
                    StateId::CUBE.geometry(),
                    material.slot,
                );
                c.center(
                    center,
                    t + 84.,
                    17.,
                    if selected { TEAL } else { WHITE },
                    name,
                );
                c.center(center, t + 105., 15., MUTED, &format!("{mass:.2} kg"));
            }
            Choice::Shape(form) => {
                let center = l + w / 2.;
                c.material_icon(
                    center - 48.,
                    t + 3.,
                    96.,
                    form.state(b.orientation).geometry(),
                    MATERIALS[mat].0.slot,
                );
                c.center(
                    center,
                    t + 111.,
                    17.,
                    if selected { TEAL } else { WHITE },
                    form_name(form),
                );
            }
        }
    }
    c.rect([x + 30., y + 402., 720., 1.], HOVER, 0.);
    c.text(x + 30., y + 425., 16., MUTED, "单击左键选择");
    c.right(
        x + 750.,
        y + 425.,
        16.,
        WHITE,
        "R 绕底面旋转    F 切换并固定底面    G 自动贴面",
    );
}

fn performance_panel(c: &mut Canvas, reading: Reading) {
    let (rate, values) = match reading {
        Reading::Sampling => ("采样中".into(), std::array::from_fn(|_| "—".into())),
        Reading::Live {
            fps,
            mean_ms,
            worst_ms,
            render_ms,
            triangles,
            geometry_bytes,
        } => {
            let kib = geometry_bytes as f64 / 1024.;
            let geometry = if kib < 1024. {
                format!("{kib:.1} KiB")
            } else {
                format!("{:.2} MiB", kib / 1024.)
            };
            (
                format!("{fps:.1} FPS"),
                [
                    format!("{mean_ms:.2} ms"),
                    format!("{worst_ms:.2} ms"),
                    format!("{render_ms:.2} ms"),
                    triangles.to_string(),
                    geometry,
                ],
            )
        }
    };
    c.rect([22., 68., 235., METER_HEIGHT], INK, 7.);
    c.text(36., 90., 17., WHITE, "性能");
    c.rect([79., 79., 31., 22.], TILE, 4.);
    c.center(94.5, 90., 14., MUTED, "F3");
    c.right(243., 90., 19., TEAL, &rate);
    c.rect([36., 181., 207., 1.], HOVER, 0.);
    let rows = [
        ("平均帧时", 118.),
        ("最慢帧", 141.),
        ("CPU 渲染", 164.),
        ("场景三角形", 199.),
        ("几何缓冲", 221.),
    ];
    for ((label, y), value) in rows.into_iter().zip(values) {
        c.text(36., y, 16., MUTED, label);
        c.right(243., y, 16., WHITE, &value);
    }
}

fn tractor(c: &mut Canvas, sight: &Sight) {
    let Viewport { w, h, .. } = c.view;
    let (x, y) = (w * 0.5, h * 0.5);
    let (title, tint, reading) = match *sight {
        Sight::Unavailable(_) => ("未锁定", MUTED, None),
        Sight::Pending => ("锁定中", TEAL, None),
        Sight::Ready { mass, range } => ("可抓取", TEAL, Some((mass, range))),
        Sight::Holding { mass, range, .. } => ("牵引中", BEAM, Some((mass, range))),
    };
    let holding = matches!(sight, Sight::Holding { .. });
    let left = w - 245.;
    c.rect(
        [
            left,
            22.,
            223.,
            if holding {
                111.
            } else if reading.is_some() {
                79.
            } else {
                42.
            },
        ],
        INK,
        7.,
    );
    c.text(left + 15., 43., 18., WHITE, "重力枪");
    c.right(w - 37., 43., 16., tint, title);
    if let Some((mass, range)) = reading {
        c.rect([left + 15., 62., 193., 1.], TILE, 0.);
        c.text(left + 15., 81., 16., WHITE, &format!("{mass:.1} kg"));
        c.right(w - 37., 81., 16., WHITE, &format!("{range:.2} m"));
    }
    if let Sight::Holding {
        distance, anchor, ..
    } = *sight
    {
        c.text(left + 15., 110., 15., MUTED, "目标距离");
        c.right(w - 37., 110., 16., BEAM, &format!("{distance:.2} m"));
        if let Some([u, v]) = anchor {
            let (ax, ay) = (u * w, v * h);
            let (dx, dy) = (w * 0.82 - ax, h * 1.03 - ay);
            let n = ((dx.hypot(dy) / 9.).ceil() as usize).clamp(8, 160);
            for i in 1..n {
                let t = i as f32 / n as f32;
                let px = ax + t * dx;
                let py = ay + t * dy + t * (1. - t) * h * 0.27;
                let r = 1.5 + t * 1.9;
                c.rect(
                    [px - r * 2., py - r * 2., r * 4., r * 4.],
                    [0., 0.48, 1., 0.25],
                    r * 2.,
                );
                c.rect([px - r, py - r, r * 2., r * 2.], [0.25, 0.93, 1., 0.95], r);
            }
            c.rect([ax - 6., ay - 6., 12., 12.], BLACK, 6.);
            c.rect([ax - 4., ay - 4., 8., 8.], BEAM, 4.);
        }
    }
    let r = if holding { 17. } else { 23. };
    for sx in [-1., 1.] {
        for sy in [-1., 1.] {
            let (cx, cy) = (x + sx * r, y + sy * r);
            for (width, color) in [(4., BLACK), (2., tint)] {
                c.rect([cx - sx * 4. - 5., cy - width / 2., 10., width], color, 1.);
                c.rect([cx - width / 2., cy - sy * 4. - 5., width, 10.], color, 1.);
            }
        }
    }
}

fn toolbar(c: &mut Canvas, b: &State, show_meter: bool) {
    let Viewport { w, h, .. } = c.view;
    let x = w / 2.;
    let y = h / 2.;
    let accent = if b.tool == Tool::Remove || (b.tool == Tool::Part && b.removing) {
        CORAL
    } else if b.tool == Tool::Gravity {
        BEAM
    } else if b.tool == Tool::Weld {
        AMBER
    } else {
        TEAL
    };
    let order_top = if show_meter {
        68. + METER_HEIGHT + 6.
    } else {
        68.
    };
    hud::title(c, accent, b.active, order_top);
    if b.captured {
        if let Some(sight) = &b.sight {
            tractor(c, sight);
        }
        for (size, color) in [(3.5, BLACK), (1.5, WHITE)] {
            for d in [-1., 1.] {
                c.rect([x - 3.5 + d * 8., y - size / 2., 7., size], color, 0.);
                c.rect([x - size / 2., y - 3.5 + d * 8., size, 7.], color, 0.);
            }
        }
        c.rect([x - 1., y - 1., 2., 2.], WHITE, 0.);
        if let Some(message) = &b.message {
            c.banner(h - 142., 0., 17., WHITE, message);
        }
    } else if b.player {
        c.rect([x - 245., y - 40., 490., 80.], INK, 10.);
        c.center(x, y - 15., 20., TEAL, "单击左键操控玩家");
        c.center(
            x,
            y + 15.,
            16.,
            WHITE,
            "WASD 移动    空格 跳跃    Shift 奔跑    Q 重力枪    E 焊枪",
        );
    } else {
        hud::flight_hint(c);
    }
    let help = match b.tool {
        Tool::Hand if b.player => {
            "Q 重力枪   E 焊枪   B 部件   H 林岛   T 种树或移除   滚轮切换工具   Esc 释放"
        }
        Tool::Hand if b.forest => {
            "B 部件工具   H 林岛   T 种树或移除   滚轮切换工具   R 复位   Esc 释放"
        }
        Tool::Hand => HAND_HELP,
        Tool::Place if b.dragging => "滚轮增减层数    松开右键放置    左键取消",
        Tool::Remove if b.dragging => "滚轮增减层数    松开右键拆除    左键取消",
        Tool::Place => "右键放置    按住拖动框选、滚轮调厚度    左键吸取    Tab 建造库",
        Tool::Remove => "右键拆除    按住拖动框选、滚轮调深度    R 复位",
        Tool::Part if b.removing => "右键拆除部件    X 切换放置    左键吸取    Tab 部件库",
        Tool::Part => "右键放置    R 旋转    左键吸取    X 切换拆除    Tab 部件库",
        Tool::Gravity if matches!(b.sight, Some(Sight::Holding { .. } | Sight::Pending)) => {
            "松开右键放下    滚轮调距    按住 R 移动鼠标旋转    左键发射"
        }
        Tool::Gravity => "按住右键抓取    左键推射    滚轮切换工具    Q 收起",
        Tool::Weld if b.weld.is_some() => {
            "右键确认焊接    R 绕目标面旋转 90°    左键取消选面    E 收起"
        }
        Tool::Weld => "右键选择独立结构的体素面    滚轮切换工具    E 收起",
    };
    hud::tool_strip(
        c,
        help,
        b.tool as usize,
        if b.physical_tools {
            6
        } else if b.part.is_some() {
            4
        } else {
            3
        },
        (
            b.form.state(b.orientation).geometry(),
            MATERIALS[b.material].0.slot,
        ),
        accent,
    );
    if let Some(sample) = b.sample {
        let y = match b.tool {
            Tool::Place if b.form != Form::Cube => 177.,
            Tool::Place => 129.,
            Tool::Remove => 68.,
            _ => 22.,
        };
        let name = MATERIALS[sample.material].1;
        let mass = mass_kg(sample.symbol);
        c.rect([w - 224., y, 202., 40.], INK, 7.);
        c.text(w - 209., y + 20., 15., MUTED, &format!("目标  {name}"));
        c.right(w - 37., y + 20., 15., WHITE, &format!("{mass:.2} kg"));
    }
    if b.tool == Tool::Weld {
        let left = w - 272.;
        c.rect([left, 22., 250., 82.], INK, 7.);
        if let Some((turns, cells, parts)) = b.weld {
            c.text(left + 15., 45., 17., accent, "02   贴合目标面");
            c.right(
                w - 37.,
                45.,
                18.,
                WHITE,
                &format!("{}°", u16::from(turns) * 90),
            );
            c.text(
                left + 15.,
                79.,
                16.,
                MUTED,
                &format!("{cells} 格    {parts} 个部件"),
            );
        } else {
            c.text(left + 15., 45., 17., accent, "01   选择源面");
            c.text(left + 15., 79., 16., MUTED, "整件结构将并入目标网格");
        }
    } else if b.tool == Tool::Part {
        c.rect([w - 224., 22., 202., 82.], INK, 7.);
        c.text(
            w - 209.,
            45.,
            18.,
            accent,
            if b.removing {
                "拆除部件"
            } else {
                "放置部件"
            },
        );
        if b.removing {
            c.text(w - 209., 79., 16., WHITE, "瞄准部件后按右键");
        } else if let Some(kind) = b.part {
            c.text(w - 209., 79., 17., WHITE, kind.name());
            c.right(
                w - 37.,
                79.,
                16.,
                MUTED,
                &format!("转角 {}°", b.spin as u16 * 90),
            );
        }
    } else if matches!(b.tool, Tool::Place | Tool::Remove) {
        c.rect([w - 224., 22., 202., 40.], INK, 7.);
        c.text(w - 209., 42., 18., accent, "V");
        c.text(w - 179., 42., 17., WHITE, b.plane);
        if b.tool == Tool::Place {
            let oriented = b.form != Form::Cube;
            c.rect(
                [w - 224., 68., 202., if oriented { 103. } else { 55. }],
                INK,
                7.,
            );
            let (material, name) = MATERIALS[b.material];
            let mass = mass_kg(Symbol::new(
                b.form.state(b.orientation),
                MaterialId(material.slot),
            ));
            c.text(w - 209., 84., 16., MUTED, name);
            c.right(w - 37., 84., 16., MUTED, &format!("{mass:.2} kg"));
            c.text(w - 209., 106., 16., WHITE, form_name(b.form));
            if oriented {
                let base = if b.fixed_base {
                    "固定底面"
                } else {
                    "自动贴面"
                };
                c.text(w - 101., 106., 16., TEAL, base);
                c.text(w - 209., 128., 16., WHITE, &pose_name(b.orientation));
                let keys = if b.fixed_base {
                    "R 旋转   F 换面   G 贴面"
                } else {
                    "R 旋转    F 换底面"
                };
                c.text(w - 209., 152., 15., TEAL, keys);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use isleward_render::hud::Kind;

    #[test]
    fn embedded_font_rasterizes_the_hud_without_fallback() {
        let chars: std::collections::BTreeSet<_> = concat!(
            include_str!("mod.rs"),
            include_str!("panel.rs"),
            include_str!("forest.rs"),
            include_str!("gravity.rs"),
            include_str!("weld.rs"),
            include_str!("inspector.rs"),
            include_str!("inspector/display.rs"),
            include_str!("inspector/draw.rs"),
            include_str!("fittings.rs"),
            include_str!("../../src/scenes/hud.rs")
        )
        .chars()
        .chain(MATERIALS.iter().flat_map(|(_, name)| name.chars()))
        .filter(|c| !c.is_ascii())
        .chain('!'..='~')
        .collect();
        let mut text = hud::text();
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
        let mut text = hud::text();
        text.set_scale(1.);
        assert_eq!(text.line(16., "体素工坊").width, 64.);
        for base in Face::ALL {
            for spin in Spin::ALL {
                let label = pose_name(Orientation { base, spin });
                assert!(text.line(16., &label).width <= 172., "{label}");
            }
        }
        for (_, name) in MATERIALS {
            assert!(text.line(16., name).width <= 172., "{name}");
        }
    }

    #[test]
    fn hit_targets_follow_the_virtual_canvas() {
        let mut camera = Camera::new(DVec3::ZERO);
        for (w, h) in [(1120, 720), (1280, 800), (2560, 1440), (720, 1080)] {
            camera.resize(w, h);
            let view = Viewport::new(&camera);
            assert_eq!(choices(Tool::Place).count(), 10);
            assert_eq!(
                choices(Tool::Place)
                    .filter(|(choice, _)| matches!(choice, Choice::Material(_)))
                    .count(),
                6
            );
            assert_eq!(
                choices(Tool::Place)
                    .filter(|(choice, _)| matches!(choice, Choice::Shape(_)))
                    .count(),
                4
            );
            assert_eq!(choices(Tool::Part).count(), 3);
            for (choice, [u, v, width, height]) in choices(Tool::Place).chain(choices(Tool::Part)) {
                let tool = if matches!(choice, Choice::Part(_)) {
                    Tool::Part
                } else {
                    Tool::Place
                };
                let x = w as f32 / 2. + (u + width / 2. - 390.) * view.scale;
                let y = h as f32 / 2. + (v + height / 2. - 226.) * view.scale;
                assert_eq!(hover(view, [x, y], tool), Some(choice));
            }
        }
    }

    #[test]
    fn material_cards_and_shape_cards_have_disjoint_hit_targets() {
        let view = Viewport {
            w: 1280.,
            h: 800.,
            scale: 1.,
        };
        let targets: Vec<_> = choices(Tool::Place).collect();
        for (i, (choice, rect)) in targets.iter().enumerate() {
            let [x, y, w, h] = *rect;
            assert_eq!(
                hover(
                    view,
                    [
                        view.w / 2. + x + w / 2. - 390.,
                        view.h / 2. + y + h / 2. - 226.
                    ],
                    Tool::Place
                ),
                Some(*choice)
            );
            for &(other, [ox, oy, ow, oh]) in targets.iter().skip(i + 1) {
                let overlap_x = x < ox + ow && ox < x + w;
                let overlap_y = y < oy + oh && oy < y + h;
                assert!(
                    !(overlap_x && overlap_y),
                    "overlapping hit targets: {choice:?} and {other:?}"
                );
            }
        }
    }

    fn state(view: Viewport, menu: bool) -> State {
        State {
            view,
            tool: Tool::Place,
            plane: plane_name(Plane::Auto, Some(1)),
            dragging: true,
            fixed_base: true,
            material: 2,
            sample: None,
            form: Form::Inner,
            orientation: Orientation {
                base: Face::PosY,
                spin: Spin::Deg270,
            },
            menu,
            over: None,
            captured: true,
            forest: false,
            player: false,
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
    fn meter_fits_beside_labels_and_clears_on_hide_or_library() {
        let mut panel = Panel::new();
        let mut camera = Camera::new(DVec3::ZERO);
        let live = Reading::Live {
            fps: 1234.5,
            mean_ms: 16.67,
            worst_ms: 1234.56,
            render_ms: 7.89,
            triangles: 123_456_789,
            geometry_bytes: 1024 * 1024 * 1024,
        };
        for (w, h) in [(1120, 720), (1280, 800), (2560, 1440), (720, 1080)] {
            camera.resize(w, h);
            let view = Viewport::new(&camera);
            for reading in [Reading::Sampling, live] {
                let hud = panel.update(state(view, false), Some(reading));
                assert!(!hud.layers[1].is_empty());
                for item in &hud.layers[1] {
                    if !matches!(item.kind, Kind::Glyph(_)) {
                        continue;
                    }
                    let [left, top, width, height] = item.rect;
                    let right = left + width;
                    let bottom = top + height;
                    assert!(left > 22. && right < 257. && (right < 120. || left > 120.));
                    assert!(top > 68. && bottom < 68. + METER_HEIGHT);
                }
                let order = hud.layers[0]
                    .iter()
                    .find(|i| {
                        i.rect[2..] == [235., 32.] && matches!(i.kind, Kind::Rect { radius: 6. })
                    })
                    .unwrap();
                assert!(order.rect[1] > 68. + METER_HEIGHT);
            }
            let items = panel.layers.clone();
            let masks = panel.text.mask_bytes();
            let repeated = panel.update(state(view, false), Some(live));
            assert_eq!(items, repeated.layers);
            assert_eq!(masks, repeated.text.unwrap().mask_bytes());
            for (menu, reading) in [(true, Some(live)), (false, None)] {
                let hud = panel.update(state(view, menu), reading);
                assert!(hud.layers[1].is_empty());
                assert!(!hud.layers[0].is_empty());
            }
        }
    }

    #[test]
    fn unchanged_frames_reuse_masks_and_resizing_replaces_them() {
        let mut panel = Panel::new();
        let mut camera = Camera::new(DVec3::ZERO);
        for (w, h) in [(1120, 720), (1280, 800), (2560, 1440)] {
            camera.resize(w, h);
            let view = Viewport::new(&camera);
            let first = panel
                .update(state(view, false), None)
                .text
                .unwrap()
                .mask_bytes();
            assert!(first > 0 && first.is_multiple_of(4));
            assert_eq!(
                panel
                    .update(state(view, false), None)
                    .text
                    .unwrap()
                    .mask_bytes(),
                first
            );
            let both = panel
                .update(state(view, true), None)
                .text
                .unwrap()
                .mask_bytes();
            assert!(both > first);
            let hud = panel.update(state(view, false), None);
            let text = hud.text.unwrap();
            assert_eq!(text.mask_bytes(), both);
            for item in &hud.layers[0] {
                if let Kind::Glyph(glyph) = item.kind {
                    let [_, _, width, height] = glyph.bounds;
                    assert_eq!(
                        text.coverage(glyph).unwrap().len(),
                        (width * height) as usize
                    );
                    assert!((item.rect[2] * w as f32 / hud.size[0] - width).abs() < 0.001);
                    assert!((item.rect[3] * h as f32 / hud.size[1] - height).abs() < 0.001);
                }
            }
        }
    }
}
