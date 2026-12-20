//! Virtual canvas shared by picking and drawing; physical pointer coordinates.
use super::*;
use isleward_render::hud::{Hud, Item, Kind, Line, Text};
use performance::Reading;

fn workshop_text() -> Text {
    Text::new(
        include_bytes!("../../assets/fonts/NotoSansSC-Hud.ttf").to_vec(),
        "Noto Sans SC",
        "zh-CN",
    )
}

type Color = [f32; 4];
const INK: Color = [0.009, 0.021, 0.039, 0.96];
const TILE: Color = [0.027, 0.055, 0.083, 1.];
const HOVER: Color = [0.075, 0.155, 0.20, 1.];
const TEAL: Color = [0.08, 0.85, 0.79, 1.];
const WHITE: Color = [0.91, 0.96, 1., 1.];
const MUTED: Color = [0.44, 0.61, 0.70, 1.];
const CORAL: Color = [1., 0.28, 0.12, 1.];
const BLACK: Color = [0.003, 0.009, 0.014, 0.73];
const NAMES: [&str; 4] = ["空手", "放置", "拆除", "部件"];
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

#[derive(Clone, Copy, PartialEq)]
struct Viewport {
    w: f32,
    h: f32,
    scale: f32,
}
impl Viewport {
    fn new(camera: &Camera) -> Self {
        let (w, h) = (camera.width as f32, camera.height as f32);
        let scale = (w / 1120.).min(h / 720.);
        Self {
            w: w / scale,
            h: h / scale,
            scale,
        }
    }
    fn library_origin(self) -> [f32; 2] {
        [
            (self.w - LIBRARY_WIDTH) / 2.,
            (self.h - LIBRARY_HEIGHT) / 2.,
        ]
    }
    fn hover(self, mouse: [f32; 2], tool: Tool) -> Option<Choice> {
        let [left, top] = self.library_origin();
        let x = mouse[0] / self.scale - left;
        let y = mouse[1] / self.scale - top;
        choices(tool)
            .find(|(_, [u, v, w, h])| (*u..*u + *w).contains(&x) && (*v..*v + *h).contains(&y))
            .map(|p| p.0)
    }
}

#[derive(PartialEq)]
pub(super) struct State {
    view: Viewport,
    tool: Tool,
    plane: &'static str,
    dragging: bool,
    fixed_base: bool,
    material: usize,
    form: Form,
    orientation: Orientation,
    menu: bool,
    over: Option<Choice>,
    captured: bool,
    forest: bool,
    part: Option<fittings::Kind>,
    spin: Spin,
    removing: bool,
    active: usize,
    message: Option<String>,
}
impl State {
    pub fn new(h: &Workshop, preview: Preview, editable: usize, hint: Option<String>) -> Self {
        let view = Viewport::new(&h.camera);
        let b = &h.brush;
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
                .or_else(|| h.trees.as_ref()?.label(&h.camera, h.hit()?.0))
        };
        Self {
            view,
            tool: b.tool,
            plane: plane_name(b.plane, preview.axis),
            dragging: b.dragging(),
            fixed_base: b.fixed_base.is_some(),
            material: b.material,
            form: b.form,
            orientation: preview.pose,
            menu: h.menu,
            over: if h.menu {
                view.hover(h.mouse, b.tool)
            } else {
                None
            },
            captured: h.captured,
            forest: h.trees.as_ref().is_some_and(|o| o.close_up.is_none()),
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
    layers: [Vec<Item>; 2],
}
impl Panel {
    pub fn new() -> Self {
        Self {
            previous: None,
            meter: None,
            text: workshop_text(),
            layers: Default::default(),
        }
    }
    pub fn update(&mut self, state: State, reading: Option<Reading>) -> Hud<'_> {
        let view = state.view;
        self.text.set_scale(view.scale);
        let [tools, performance] = &mut self.layers;
        let meter = reading.filter(|_| !state.menu).map(|r| (state.view, r));
        if self.previous.as_ref() != Some(&state) || self.meter.is_some() != meter.is_some() {
            tools.clear();
            let mut c = Canvas {
                view: state.view,
                items: tools,
                text: &mut self.text,
            };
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
                let mut c = Canvas {
                    view,
                    items: performance,
                    text: &mut self.text,
                };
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

struct Canvas<'a> {
    view: Viewport,
    items: &'a mut Vec<Item>,
    text: &'a mut Text,
}
impl Canvas<'_> {
    fn rect(&mut self, rect: [f32; 4], color: Color, radius: f32) {
        self.items.push(Item {
            rect,
            color,
            kind: Kind::Rect { radius },
        });
    }
    fn icon(&mut self, x: f32, y: f32, size: f32, shape: Shape, rgb: [f32; 3]) {
        self.items.push(Item {
            rect: [x, y, size, size],
            color: [rgb[0], rgb[1], rgb[2], 1.],
            kind: Kind::Icon(shape),
        });
    }
    fn line(&mut self, left: f32, center_y: f32, color: Color, line: Line) {
        line.append(self.items, left, center_y, color);
    }
    fn text(&mut self, x: f32, y: f32, size: f32, color: Color, message: &str) {
        let line = self.text.line(size, message);
        self.line(x, y, color, line);
    }
    fn center(&mut self, x: f32, y: f32, size: f32, color: Color, message: &str) {
        let line = self.text.line(size, message);
        self.line(x - line.width / 2., y, color, line);
    }
    fn right(&mut self, x: f32, y: f32, size: f32, color: Color, message: &str) {
        let line = self.text.line(size, message);
        self.line(x - line.width, y, color, line);
    }
    fn banner(&mut self, y: f32, min_width: f32, size: f32, color: Color, message: &str) {
        let line = self.text.line(size, message);
        let w = min_width.max(line.width + 30.);
        self.rect([(self.view.w - w) / 2., y - 16., w, 32.], INK, 6.);
        self.line((self.view.w - line.width) / 2., y, color, line);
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
            [30. + i as f32 * stride, 103., stride - 8., 56.],
        )
    });
    let shapes = Form::ALL.into_iter().enumerate().map(|(i, form)| {
        (
            Choice::Shape(form),
            [30. + i as f32 * 184., 224., 168., 148.],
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
    match Viewport::new(&h.camera).hover(h.mouse, h.brush.tool) {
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
    let [left, top] = view.library_origin();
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
        assert_eq!(view.hover(h.mouse, tool), Some(choice));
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
    let [x, y] = c.view.library_origin();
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
    let close = c.text.line(16., "松开 Tab 关闭");
    c.line(x + 750. - close.width, y + 37., MUTED, close);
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
    c.text(x + 30., y + 82., 17., TEAL, "01   材质");
    c.text(x + 194., y + 82., 17., WHITE, MATERIALS[mat].1);
    c.text(x + 30., y + 195., 17., TEAL, "02   形状");
    c.text(x + 194., y + 195., 17., WHITE, form_name(form));
    if form != Form::Cube {
        let pose = c.text.line(17., &pose_name(b.orientation));
        c.line(x + 750. - pose.width, y + 195., TEAL, pose);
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
                let material = MATERIALS[i].0;
                let [r, g, b] = material.color;
                c.rect([l + 5., t + 5., w - 10., a - 10.], [r, g, b, 1.], 4.);
            }
            Choice::Shape(form) => {
                let center = l + w / 2.;
                c.icon(
                    center - 54.,
                    t + 6.,
                    108.,
                    form.state(b.orientation).geometry(),
                    MATERIALS[mat].0.color,
                );
                c.center(
                    center,
                    t + 124.,
                    17.,
                    if selected { TEAL } else { WHITE },
                    form_name(form),
                );
            }
        }
    }
    c.rect([x + 30., y + 394., 720., 1.], HOVER, 0.);
    c.text(x + 30., y + 423., 16., MUTED, "单击左键选择");
    c.right(
        x + 750.,
        y + 423.,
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

fn toolbar(c: &mut Canvas, b: &State, show_meter: bool) {
    let Viewport { w, h, .. } = c.view;
    let x = w / 2.;
    let y = h / 2.;
    let accent = if b.tool == Tool::Remove || (b.tool == Tool::Part && b.removing) {
        CORAL
    } else {
        TEAL
    };
    c.rect([22., 22., 235., 40.], INK, 7.);
    c.rect([35., 34., 5., 16.], accent, 2.);
    c.text(50., 42., 19., WHITE, "体素工坊");
    c.text(158., 42., 16., TEAL, "自由建造");
    if b.active > 0 {
        let top = if show_meter {
            68. + METER_HEIGHT + 6.
        } else {
            68.
        };
        c.rect([22., top, 235., 32.], INK, 6.);
        c.text(
            36.,
            top + 16.,
            16.,
            TEAL,
            &format!("进行中的订单  {}", b.active),
        );
    }
    if b.captured {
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
    } else {
        c.rect([x - 219., y - 40., 438., 80.], INK, 10.);
        c.center(x, y - 15., 20., TEAL, "单击左键进入飞行模式");
        c.center(
            x,
            y + 15.,
            16.,
            WHITE,
            "WASD 移动    空格 上升    Ctrl 下降    Shift 加速",
        );
    }
    let bar = h - 78.;
    let help = match b.tool {
        Tool::Hand if b.forest => {
            "B 部件工具   H 林岛   T 种树或移除   滚轮切换工具   R 复位   Esc 释放"
        }
        Tool::Hand => "滚轮切换工具   O 环境光遮蔽   L 线框   R 复位   Esc 释放鼠标",
        Tool::Place if b.dragging => "滚轮增减层数    松开右键放置    左键取消",
        Tool::Remove if b.dragging => "滚轮增减层数    松开右键拆除    左键取消",
        Tool::Place => "右键放置    按住拖动框选、滚轮调厚度    Tab 建造库",
        Tool::Remove => "右键拆除    按住拖动框选、滚轮调深度    R 复位",
        Tool::Part if b.removing => "右键拆除部件    X 切换放置    左键吸取    Tab 部件库",
        Tool::Part => "右键放置    R 旋转    左键吸取    X 切换拆除    Tab 部件库",
    };
    let count = if b.part.is_some() { 4 } else { 3 };
    let width = count as f32 * 144. + 6.;
    c.banner(bar - 24., width, 15., MUTED, help);
    c.rect([x - width / 2., bar, width, 54.], INK, 10.);
    for (i, title) in NAMES[..count].iter().enumerate() {
        let left = x - width / 2. + 7. + i as f32 * 144.;
        let selected = i == b.tool as usize;
        c.rect(
            [left, bar + 6., 136., 42.],
            if selected { accent } else { TILE },
            6.,
        );
        let tint = if selected { INK } else { MUTED };
        if i == 1 {
            c.icon(
                left + 18.,
                bar + 8.,
                38.,
                b.form.state(b.orientation).geometry(),
                MATERIALS[b.material].0.color,
            );
        } else {
            c.center(
                left + 37.,
                bar + 27.,
                22.,
                tint,
                match i {
                    0 => "/",
                    3 => "B",
                    _ => "−",
                },
            );
        }
        c.center(left + 86., bar + 27., 18., tint, title);
    }
    if b.tool == Tool::Part {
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
    } else if b.tool != Tool::Hand {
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
            c.text(w - 209., 84., 16., MUTED, MATERIALS[b.material].1);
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

    #[test]
    fn embedded_font_rasterizes_the_hud_without_fallback() {
        let chars: std::collections::BTreeSet<_> = concat!(
            include_str!("mod.rs"),
            include_str!("panel.rs"),
            include_str!("forest.rs"),
            include_str!("fittings.rs")
        )
        .chars()
        .filter(|c| !c.is_ascii())
        .chain('!'..='~')
        .collect();
        let mut text = workshop_text();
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
        let mut text = workshop_text();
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
            assert_eq!(choices(Tool::Place).count(), 17);
            assert_eq!(choices(Tool::Part).count(), 3);
            for (choice, [u, v, width, height]) in choices(Tool::Place).chain(choices(Tool::Part)) {
                let tool = if matches!(choice, Choice::Part(_)) {
                    Tool::Part
                } else {
                    Tool::Place
                };
                let x = w as f32 / 2. + (u + width / 2. - 390.) * view.scale;
                let y = h as f32 / 2. + (v + height / 2. - 226.) * view.scale;
                assert_eq!(view.hover([x, y], tool), Some(choice));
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
            form: Form::Inner,
            orientation: Orientation {
                base: Face::PosY,
                spin: Spin::Deg270,
            },
            menu,
            over: None,
            captured: true,
            forest: false,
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
