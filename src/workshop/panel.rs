//! Virtual canvas shared by picking and drawing; physical pointer coordinates.
use super::compositor::Item;
use super::*;
use performance::Reading;
use text::{Line, Text};
mod text;

type Color = [f32; 4];
const INK: Color = [0.009, 0.021, 0.039, 0.96];
const TILE: Color = [0.027, 0.055, 0.083, 1.];
const HOVER: Color = [0.075, 0.155, 0.20, 1.];
const TEAL: Color = [0.08, 0.85, 0.79, 1.];
const WHITE: Color = [0.91, 0.96, 1., 1.];
const MUTED: Color = [0.44, 0.61, 0.70, 1.];
const CORAL: Color = [1., 0.28, 0.12, 1.];
const BLACK: Color = [0.003, 0.009, 0.014, 0.73];
const NAMES: [&str; 3] = ["空手", "放置", "拆除"];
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
    fn hover(self, mouse: [f32; 2]) -> Option<Choice> {
        let [left, top] = self.library_origin();
        let x = mouse[0] / self.scale - left;
        let y = mouse[1] / self.scale - top;
        choices()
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
    active: usize,
    message: Option<String>,
}
impl State {
    pub fn new(h: &Workshop, preview: Preview, editable: usize) -> Self {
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
                    format!(
                        "{} × {} × {}    {direction} {} 层    {action} {editable} 格",
                        s.x, s.y, s.z, s[axis]
                    )
                }
                _ => "超出操作范围".into(),
            })
        } else {
            h.notice
                .filter(|(t, _)| *t > h.tick)
                .map(|(_, s)| s.to_owned())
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
            over: if h.menu { view.hover(h.mouse) } else { None },
            captured: h.captured,
            active: h.agenda.active().count(),
            message,
        }
    }
}

pub(super) struct Panel {
    previous: Option<State>,
    meter: Option<(Viewport, Reading)>,
    text: Text,
    items: Vec<Item>,
    meter_items: Vec<Item>,
}
impl Panel {
    pub fn new() -> Self {
        Self {
            previous: None,
            meter: None,
            text: Text::new(),
            items: Vec::new(),
            meter_items: Vec::new(),
        }
    }
    pub fn masks(&self) -> &[u8] {
        &self.text.masks
    }
    pub fn append(&mut self, state: State, reading: Option<Reading>, out: &mut Vec<Item>) -> usize {
        self.text.set_scale(state.view.scale);
        let dirty_from = self.text.masks.len();
        let meter = reading.filter(|_| !state.menu).map(|r| (state.view, r));
        if self.previous.as_ref() != Some(&state) || self.meter.is_some() != meter.is_some() {
            self.items.clear();
            let mut c = Canvas {
                view: state.view,
                items: &mut self.items,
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
            self.meter_items.clear();
            if let Some((view, reading)) = meter {
                let mut c = Canvas {
                    view,
                    items: &mut self.meter_items,
                    text: &mut self.text,
                };
                performance_panel(&mut c, reading);
            }
            self.meter = meter;
        }
        out.extend_from_slice(&self.items);
        out.extend_from_slice(&self.meter_items);
        dirty_from
    }
}

struct Canvas<'a> {
    view: Viewport,
    items: &'a mut Vec<Item>,
    text: &'a mut Text,
}
impl Canvas<'_> {
    fn rect(&mut self, r: [f32; 4], color: Color, radius: f32) {
        let [x, y, w, h] = r;
        self.items.push([
            [
                2. * x / self.view.w - 1.,
                1. - 2. * y / self.view.h,
                2. * w / self.view.w,
                -2. * h / self.view.h,
            ],
            color,
            [0., w, h, radius],
            [0.; 4],
        ]);
    }
    fn icon(&mut self, x: f32, y: f32, size: f32, shape: Shape, rgb: [f32; 3]) {
        self.rect([x, y, size, size], [rgb[0], rgb[1], rgb[2], 1.], 0.);
        self.items.last_mut().unwrap()[2][0] = shape.as_u8() as f32;
    }
    fn line(&mut self, left: f32, center_y: f32, color: Color, line: Line) {
        let scale = self.view.scale;
        let x = (left * scale).round();
        let y = (center_y * scale).round();
        for glyph in line.glyphs {
            let [dx, dy, w, h] = glyph.bounds;
            self.rect(
                [(x + dx) / scale, (y + dy) / scale, w / scale, h / scale],
                color,
                0.,
            );
            self.items.last_mut().unwrap()[2] = [-1., w, h, glyph.word as f32];
        }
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
}
fn choices() -> impl Iterator<Item = (Choice, [f32; 4])> {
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
    mat.chain(shapes)
}
pub(super) fn click(h: &mut Workshop) {
    match Viewport::new(&h.camera).hover(h.mouse) {
        Some(Choice::Material(i)) => h.brush.material = i,
        Some(Choice::Shape(form)) => h.brush.form = form,
        None => {}
    }
}
pub(super) fn check_clicks(h: &mut Workshop, ctx: &mut Context) -> GameResult {
    let view = Viewport::new(&h.camera);
    let [left, top] = view.library_origin();
    let mut reached = std::collections::BTreeSet::new();
    assert_eq!(choices().count(), MATERIALS.len() + Form::ALL.len());
    for (choice, [u, v, w, a]) in choices() {
        let x = (left + u + w * 0.5) * view.scale;
        let y = (top + v + a * 0.5) * view.scale;
        h.mouse_motion_event(ctx, x, y, 0., 0.)?;
        assert_eq!(view.hover(h.mouse), Some(choice));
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
        }
    }
    assert!(reached.into_iter().eq(1..voxel::STATE_COUNT as u8));
    Ok(())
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
    c.text(x + 50., y + 37., 24., WHITE, "建造库");
    let close = c.text.line(16., "松开 Tab 关闭");
    c.line(x + 750. - close.width, y + 37., MUTED, close);
    c.text(x + 30., y + 82., 17., TEAL, "01   材质");
    c.text(x + 194., y + 82., 17., WHITE, MATERIALS[mat].1);
    c.text(x + 30., y + 195., 17., TEAL, "02   形状");
    c.text(x + 194., y + 195., 17., WHITE, form_name(form));
    if form != Form::Cube {
        let pose = c.text.line(17., &pose_name(b.orientation));
        c.line(x + 750. - pose.width, y + 195., TEAL, pose);
    }
    for (choice, [u, v, w, a]) in choices() {
        let l = x + u;
        let t = y + v;
        let selected = match choice {
            Choice::Material(i) => b.material == i,
            Choice::Shape(form) => b.form == form,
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
            Choice::Material(i) => {
                let material = MATERIALS[i].0;
                let [r, g, b] = material.color;
                c.rect([l + 5., t + 5., w - 10., a - 10.], [r, g, b, 1.], 4.);
                let badge = match material.surface {
                    Surface::Solid => None,
                    Surface::Tiled {
                        tile: Tile::Soil, ..
                    } => Some("土"),
                    Surface::Grass { .. } => Some("草"),
                };
                if let Some(text) = badge {
                    c.center(l + w / 2., t + a / 2., 14., WHITE, text);
                }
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
    let accent = if b.tool == Tool::Remove { CORAL } else { TEAL };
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
        Tool::Hand => "滚轮切换工具   O 环境光遮蔽   L 线框   R 复位   Esc 释放鼠标",
        Tool::Place if b.dragging => "滚轮增减层数    松开右键放置    左键取消",
        Tool::Remove if b.dragging => "滚轮增减层数    松开右键拆除    左键取消",
        Tool::Place => "右键放置    按住拖动框选、滚轮调厚度    Tab 建造库",
        Tool::Remove => "右键拆除    按住拖动框选、滚轮调深度    R 复位",
    };
    c.banner(bar - 24., 438., 15., MUTED, help);
    c.rect([x - 219., bar, 438., 54.], INK, 10.);
    for (i, title) in NAMES.iter().enumerate() {
        let left = x - 212. + i as f32 * 144.;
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
                if i == 0 { "/" } else { "−" },
            );
        }
        c.center(left + 86., bar + 27., 18., tint, title);
    }
    if b.tool != Tool::Hand {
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
    fn shaped_labels_fit_their_panels() {
        let mut text = Text::new();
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
            assert_eq!(choices().count(), 19);
            for (choice, [u, v, width, height]) in choices() {
                let x = w as f32 / 2. + (u + width / 2. - 390.) * view.scale;
                let y = h as f32 / 2. + (v + height / 2. - 226.) * view.scale;
                assert_eq!(view.hover([x, y]), Some(choice));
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
            let mut items = Vec::new();
            for reading in [Reading::Sampling, live] {
                items.clear();
                panel.append(state(view, false), Some(reading), &mut items);
                assert!(!panel.meter_items.is_empty());
                for &[rect, _, [kind, ..], _] in &panel.meter_items {
                    if kind >= 0. {
                        continue;
                    }
                    let left = (1. + rect[0]) * view.w / 2.;
                    let right = left + rect[2] * view.w / 2.;
                    let top = (1. - rect[1]) * view.h / 2.;
                    let bottom = top - rect[3] * view.h / 2.;
                    assert!(left > 22. && right < 257. && (right < 120. || left > 120.));
                    assert!(top > 68. && bottom < 68. + METER_HEIGHT);
                }
                let order = panel
                    .items
                    .iter()
                    .find(|i| i[2] == [0., 235., 32., 6.])
                    .unwrap();
                assert!((1. - order[0][1]) * view.h / 2. > 68. + METER_HEIGHT);
            }
            let mut repeated = Vec::new();
            let masks = panel.masks().len();
            assert_eq!(
                panel.append(state(view, false), Some(live), &mut repeated),
                masks
            );
            assert_eq!(items, repeated);
            assert_eq!(masks, panel.masks().len());
            for (menu, reading) in [(true, Some(live)), (false, None)] {
                items.clear();
                panel.append(state(view, menu), reading, &mut items);
                assert!(panel.meter_items.is_empty());
                assert_eq!(items, panel.items);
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
            let mut items = Vec::new();
            assert_eq!(panel.append(state(view, false), None, &mut items), 0);
            let first = panel.masks().len();
            assert!(first > 0 && first.is_multiple_of(4));
            items.clear();
            assert_eq!(panel.append(state(view, false), None, &mut items), first);
            items.clear();
            assert_eq!(panel.append(state(view, true), None, &mut items), first);
            let both = panel.masks().len();
            assert!(both > first);
            items.clear();
            assert_eq!(panel.append(state(view, false), None, &mut items), both);
            assert_eq!(panel.masks().len(), both);
            for &[rect, _, [kind, width, height, word], _] in &items {
                if kind < 0. {
                    assert!(word * 4. + width * height <= both as f32);
                    assert!((rect[2] * w as f32 / 2. - width).abs() < 0.001);
                    assert!((rect[3] * h as f32 / 2. + height).abs() < 0.001);
                }
            }
        }
    }
}
