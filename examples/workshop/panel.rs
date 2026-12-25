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

fn hover(view: Viewport, mouse: [f32; 2], page: BuildItem, has_parts: bool) -> Option<Choice> {
    let [left, top] = library_origin(view);
    let x = mouse[0] / view.scale - left;
    let y = mouse[1] / view.scale - top;
    choices(page, has_parts)
        .find(|(_, [u, v, w, h])| (*u..*u + *w).contains(&x) && (*v..*v + *h).contains(&y))
        .map(|p| p.0)
}

#[derive(PartialEq)]
pub(super) struct State {
    view: Viewport,
    tool: Tool,
    plane: &'static str,
    dragging: bool,
    part_pressed: bool,
    target: Option<BuildItem>,
    fixed_base: bool,
    material: usize,
    sample: Option<brush::Sample>,
    form: Form,
    orientation: Orientation,
    library: Option<BuildItem>,
    over: Option<Choice>,
    captured: bool,
    forest: bool,
    player: bool,
    flying: bool,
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
        aiming_part: bool,
    ) -> Self {
        let view = Viewport::new(&h.camera);
        let b = &h.brush;
        let sight = (b.tool == Tool::Gravity && h.captured).then(|| h.gravity_sight());
        let part_pressed = h.part_pressed();
        let target = if b.dragging() {
            Some(BuildItem::Voxel)
        } else if part_pressed || aiming_part {
            Some(BuildItem::Part)
        } else if b.removing {
            preview.area.map(|_| BuildItem::Voxel)
        } else {
            Some(b.item)
        };
        let message = if b.dragging() {
            Some(match (preview.area, preview.axis) {
                (Some(r), _) if r.volume() > brush::MAX_CELLS => "选区过大".into(),
                (Some(r), Some(axis)) => {
                    let (direction, action) = if b.placing_voxels() {
                        ("向外", "放置")
                    } else {
                        ("向内", "拆除")
                    };
                    let s = r.size();
                    let mut label = format!(
                        "{} × {} × {}    {direction} {} 层    {action} {editable} 格",
                        s.x, s.y, s.z, s[axis]
                    );
                    if b.placing_voxels() && editable > 0 {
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
        } else if let Some(Sight::Copying {
            blocked: Some(reason),
            ..
        }) = &sight
        {
            Some((*reason).into())
        } else if matches!(sight, Some(Sight::Deleting { .. })) {
            None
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
            part_pressed,
            target,
            fixed_base: b.fixed_base.is_some(),
            material: b.material,
            sample,
            form: b.form,
            orientation: preview.pose,
            library: h.menu.then_some(h.library),
            over: if h.menu {
                hover(view, h.mouse, h.library, h.catalog.is_some())
            } else {
                None
            },
            captured: h.captured,
            forest: h.trees.as_ref().is_some_and(|o| o.close_up.is_none()),
            player: b.physical_tools && !h.debug_camera,
            flying: h.flying(),
            physical_tools: b.physical_tools,
            weld: h.weld.as_ref().and_then(|w| {
                let s = h.states.iter().find(|s| s.id == w.source.entity)?;
                Some((w.turns, s.voxels.occupied_voxels(), s.parts.len()))
            }),
            sight,
            part: h.catalog.as_ref().map(|_| h.parts.selected),
            spin: h.parts.spin,
            removing: b.removing,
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
        let meter = reading
            .filter(|_| state.library.is_none())
            .map(|r| (state.view, r));
        if self.previous.as_ref() != Some(&state) || self.meter.is_some() != meter.is_some() {
            tools.clear();
            let mut c = Canvas::new(view, tools, &mut self.text);
            if let Some(page) = state.library {
                library(&mut c, &state, page);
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
    Tab(BuildItem),
    Material(usize),
    Shape(Form),
    Part(fittings::Kind),
}
fn choices(page: BuildItem, has_parts: bool) -> impl Iterator<Item = (Choice, [f32; 4])> {
    let tabs = [
        (Choice::Tab(BuildItem::Voxel), [278., 16., 108., 38.]),
        (Choice::Tab(BuildItem::Part), [394., 16., 108., 38.]),
    ];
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
    tabs.into_iter()
        .chain(mat)
        .chain(shapes)
        .chain(parts)
        .filter(move |(c, _)| match c {
            Choice::Tab(_) => has_parts,
            Choice::Part(_) => page == BuildItem::Part && has_parts,
            Choice::Material(_) | Choice::Shape(_) => page == BuildItem::Voxel,
        })
}
pub(super) fn click(h: &mut Workshop) {
    let Some(choice) = hover(
        Viewport::new(&h.camera),
        h.mouse,
        h.library,
        h.catalog.is_some(),
    ) else {
        return;
    };
    match choice {
        Choice::Tab(page) => {
            h.library = page;
            return;
        }
        Choice::Material(i) => h.brush.material = i,
        Choice::Shape(form) => h.brush.form = form,
        Choice::Part(kind) => {
            if h.parts.selected != kind {
                h.parts.choose(kind);
            }
        }
    }
    h.brush.item = h.library;
    h.brush.removing = false;
    h.notice = None;
}
pub(super) fn check_clicks(h: &mut Workshop, ctx: &mut Context) -> GameResult {
    let view = Viewport::new(&h.camera);
    let [left, top] = library_origin(view);
    let mut reached = std::collections::BTreeSet::new();
    let page = h.library;
    let has_parts = h.catalog.is_some();
    let select = |h: &mut Workshop, ctx: &mut Context, choice| -> GameResult {
        let (_, [u, v, w, a]) = choices(h.library, has_parts)
            .find(|(c, _)| *c == choice)
            .unwrap();
        let x = (left + u + w * 0.5) * view.scale;
        let y = (top + v + a * 0.5) * view.scale;
        h.mouse_motion_event(ctx, x, y, 0., 0.)?;
        assert_eq!(hover(view, h.mouse, h.library, has_parts), Some(choice));
        h.mouse_button_down_event(ctx, MouseButton::Left, x, y)
    };
    if has_parts {
        let other = match page {
            BuildItem::Voxel => BuildItem::Part,
            BuildItem::Part => BuildItem::Voxel,
        };
        let before = (h.brush.item, h.brush.material, h.brush.form, h.parts);
        h.brush.removing = true;
        for tab in [other, page] {
            select(h, ctx, Choice::Tab(tab))?;
            assert_eq!(h.library, tab);
            assert!(h.brush.removing);
            assert!((h.brush.item, h.brush.material, h.brush.form, h.parts) == before);
        }
    }
    for (choice, _) in choices(page, has_parts) {
        if matches!(choice, Choice::Tab(_)) {
            continue;
        }
        select(h, ctx, choice)?;
        assert_eq!(h.brush.item, page);
        assert!(!h.brush.removing);
        match choice {
            Choice::Shape(form) => {
                assert_eq!(h.brush.form, form);
                let first = h.preview().symbol;
                if form == Form::Cube {
                    assert!(reached.insert(first.state().as_u8()));
                    h.press_key(ctx, KeyCode::KeyR, false)?;
                    h.press_key(ctx, KeyCode::KeyX, false)?;
                } else {
                    for _ in Face::ALL {
                        let base = h.preview().pose;
                        for _ in Spin::ALL {
                            assert!(reached.insert(h.preview().symbol.state().as_u8()));
                            h.press_key(ctx, KeyCode::KeyR, false)?;
                            assert_eq!(h.preview().pose.base, base.base);
                        }
                        assert_eq!(h.preview().pose, base);
                        h.press_key(ctx, KeyCode::KeyX, false)?;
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
            Choice::Tab(_) => unreachable!(),
        }
    }
    if page == BuildItem::Voxel {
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

fn library(c: &mut Canvas, b: &State, page: BuildItem) {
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
    c.text(x + 50., y + 37., 24., WHITE, "建造库");
    let mode = if b.removing {
        "拆除"
    } else if b.target == Some(BuildItem::Part) {
        "放置部件"
    } else {
        "放置体素"
    };
    c.right(
        x + 750.,
        y + 37.,
        15.,
        MUTED,
        &format!("{mode}   ·   松开 Tab 返回"),
    );
    let state = form.state(b.orientation);
    if page == BuildItem::Voxel {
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
    } else {
        c.text(
            x + 30.,
            y + 374.,
            16.,
            MUTED,
            "在场景中瞄准已安装的部件，单击左键吸取配置",
        );
    }
    let active = !b.removing && b.target == Some(page);
    let mark = if active { TEAL } else { MUTED };
    for (choice, [u, v, w, a]) in choices(page, b.part.is_some()) {
        let l = x + u;
        let t = y + v;
        let center = l + w / 2.;
        let background = if b.over == Some(choice) { HOVER } else { TILE };
        let selected = match choice {
            Choice::Tab(tab) => {
                let label = match tab {
                    BuildItem::Voxel => "体素",
                    BuildItem::Part => "部件",
                };
                c.rect([l, t, w, a], background, 7.);
                if page == tab {
                    c.rect([l + 12., t + a - 3., w - 24., 3.], TEAL, 1.5);
                }
                c.center(
                    center,
                    t + a * 0.5,
                    18.,
                    if page == tab { TEAL } else { WHITE },
                    label,
                );
                continue;
            }
            Choice::Material(i) => b.material == i,
            Choice::Shape(form) => b.form == form,
            Choice::Part(kind) => b.part == Some(kind),
        };
        if selected {
            c.rect([l - 2., t - 2., w + 4., a + 4.], mark, 9.);
        }
        c.rect([l, t, w, a], background, 7.);
        let label = if selected { mark } else { WHITE };
        match choice {
            Choice::Tab(_) => unreachable!(),
            Choice::Part(kind) => {
                part_card(c, kind, center, t + 85.);
                c.center(center, t + 174., 22., label, kind.name());
                c.center(center, t + 211., 15., MUTED, kind.description());
            }
            Choice::Material(i) => {
                let (material, name) = MATERIALS[i];
                let mass = mass_kg(Symbol::new(state, MaterialId(material.slot)));
                c.material_icon(
                    center - 37.,
                    t + 2.,
                    74.,
                    StateId::CUBE.geometry(),
                    material.slot,
                );
                c.center(center, t + 84., 17., label, name);
                c.center(center, t + 105., 15., MUTED, &format!("{mass:.2} kg"));
            }
            Choice::Shape(form) => {
                c.material_icon(
                    center - 48.,
                    t + 3.,
                    96.,
                    form.state(b.orientation).geometry(),
                    MATERIALS[mat].0.slot,
                );
                c.center(center, t + 111., 17., label, form_name(form));
            }
        }
    }
    c.rect([x + 30., y + 402., 720., 1.], HOVER, 0.);
    let select = if active {
        "左键选择"
    } else {
        "左键选择后切换到放置"
    };
    let keys = match page {
        BuildItem::Part => "右键放置    R 旋转    F 切换拆除",
        BuildItem::Voxel if active && b.form != Form::Cube => "R 旋转    X 换底面    G 自动贴面",
        BuildItem::Voxel => "右键拖动框选    V 切换平面    F 切换拆除",
    };
    c.text(x + 30., y + 425., 16., MUTED, select);
    c.right(x + 750., y + 425., 16., WHITE, keys);
}

fn performance_panel(c: &mut Canvas, reading: Reading) {
    let (rates, values) = match reading {
        Reading::Sampling => (None, std::array::from_fn(|_| "—".into())),
        Reading::Live {
            fps,
            ups,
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
                Some((fps, ups)),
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
    c.text(36., 86., 17., WHITE, "性能");
    c.rect([212., 75., 31., 22.], TILE, 4.);
    c.center(227.5, 86., 14., MUTED, "F3");
    if let Some((fps, ups)) = rates {
        c.text(36., 109., 17., TEAL, &format!("{fps:.1} FPS"));
        c.rect([139., 102., 1., 14.], HOVER, 0.);
        c.right(243., 109., 17., TEAL, &format!("{ups:.1} UPS"));
    } else {
        c.center(139.5, 109., 17., MUTED, "采样中");
    }
    c.rect([36., 186., 207., 1.], HOVER, 0.);
    let rows = [
        ("平均帧时", 132.),
        ("最慢帧", 152.),
        ("CPU 渲染", 172.),
        ("场景三角形", 201.),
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
        Sight::Copying {
            mass,
            distance,
            blocked,
        } => {
            let (label, color) = if blocked.is_some() {
                ("副本受阻", CORAL)
            } else {
                ("复制预览", TEAL)
            };
            (label, color, Some((mass, distance)))
        }
        Sight::Deleting {
            mass,
            cells,
            parts,
            progress,
        } => {
            let progress = progress.clamp(0., 1.);
            c.rect([x - 174., y + 41., 348., 91.], INK, 9.);
            c.text(x - 158., y + 62., 18., CORAL, "删除整个实体");
            c.right(x + 158., y + 62., 16., WHITE, "松开 X 取消");
            c.center(
                x,
                y + 91.,
                15.,
                WHITE,
                &format!("{cells} 格    {parts} 个部件    {mass:.1} kg"),
            );
            c.rect([x - 158., y + 111., 316., 6.], HOVER, 3.);
            if progress > 0. {
                c.rect([x - 158., y + 111., 316. * progress, 6.], CORAL, 3.);
            }
            ("确认删除", CORAL, None)
        }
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

fn tool_help(b: &State) -> &'static str {
    match b.tool {
        Tool::Hand if b.flying => {
            "空格上升    Ctrl 下降    Shift 加速    双击空格退出飞行    滚轮切换工具    Esc 释放"
        }
        Tool::Hand if b.player => {
            "空格跳跃    双击空格飞行    H 林岛    T 种树或移除    滚轮切换工具    Esc 释放"
        }
        Tool::Hand if b.forest => "H 林岛    T 种树或移除    滚轮切换工具    R 复位    Esc 释放",
        Tool::Hand => HAND_HELP,
        Tool::Build if b.part_pressed && b.removing => "松开右键拆除整件    移开或左键取消",
        Tool::Build if b.part_pressed => "松开右键放置部件    移开或左键取消",
        Tool::Build if b.dragging && b.removing => {
            "松开右键拆除    滚轮调深度    V 切换平面    左键取消"
        }
        Tool::Build if b.dragging => "松开右键放置    滚轮调厚度    V 切换平面    左键取消",
        Tool::Build => match (b.removing, b.target) {
            (true, Some(BuildItem::Part)) => {
                "右键单击拆除整件    左键吸取    F 返回放置    Tab 建造库"
            }
            (false, Some(BuildItem::Part)) => {
                "右键放置部件    R 旋转    左键吸取    F 拆除    Tab 建造库"
            }
            (true, Some(BuildItem::Voxel)) => {
                "右键拆除体素    按住拖动框选    左键吸取    F 返回放置    Tab 建造库"
            }
            (false, Some(BuildItem::Voxel)) => {
                "右键放置体素    按住拖动框选    左键吸取    F 拆除    Tab 建造库"
            }
            (_, None) => "瞄准体素或部件    左键吸取    F 返回放置    Tab 建造库",
        },
        Tool::Gravity => match b.sight {
            Some(Sight::Copying { .. }) => {
                "右键放置副本    滚轮调距    按住 R 旋转    左键或 F 结束复制"
            }
            Some(Sight::Deleting { .. }) => "保持抓取并按住 X 删除    松开 X 或右键取消",
            Some(Sight::Holding { .. }) => {
                "松开右键放下    滚轮调距    按住 R 旋转    左键发射    长按 X 删除整件"
            }
            Some(Sight::Pending) => "按住右键锁定实体    松开右键取消",
            _ => "按住右键抓取    左键推射    F 复制实体    滚轮切换工具    Q 收起",
        },
        Tool::Weld if b.weld.is_some() => {
            "右键确认焊接    R 绕目标面旋转 90°    左键取消选面    E 收起"
        }
        Tool::Weld => "右键选择独立结构的体素面    滚轮切换工具    E 收起",
    }
}

fn build_panel(c: &mut Canvas, b: &State, accent: Color) -> f32 {
    let left = c.view.w - 246.;
    let l = left + 15.;
    let r = c.view.w - 37.;
    let title = match (b.removing, b.target) {
        (false, Some(BuildItem::Part)) => "放置部件",
        (false, _) => "放置体素",
        (true, Some(BuildItem::Part)) => "拆除部件",
        (true, Some(BuildItem::Voxel)) => "拆除体素",
        (true, None) => "拆除",
    };
    c.rect([left, 22., 224., 71.], INK, 7.);
    c.text(l, 43., 18., accent, title);
    c.right(
        r,
        43.,
        15.,
        MUTED,
        if b.removing {
            "F 返回放置"
        } else {
            "F 拆除"
        },
    );
    match b.target {
        Some(BuildItem::Part) if b.removing => {
            c.text(l, 73., 16., WHITE, "仅单件，不可框选");
        }
        Some(BuildItem::Part) => {
            if let Some(kind) = b.part {
                c.text(l, 73., 17., WHITE, kind.name());
                c.right(r, 73., 16., WHITE, &format!("转角 {}°", b.spin as u16 * 90));
            }
        }
        Some(BuildItem::Voxel) => {
            c.text(l, 73., 16., TEAL, "V");
            c.right(r, 73., 16., WHITE, b.plane);
        }
        None => c.text(l, 73., 16., WHITE, "瞄准体素或部件"),
    }
    if b.removing || b.target != Some(BuildItem::Voxel) {
        return 99.;
    }
    let oriented = b.form != Form::Cube;
    let height = if oriented { 103. } else { 55. };
    c.rect([left, 99., 224., height], INK, 7.);
    let (material, name) = MATERIALS[b.material];
    let mass = mass_kg(Symbol::new(
        b.form.state(b.orientation),
        MaterialId(material.slot),
    ));
    c.text(l, 115., 16., MUTED, name);
    c.right(r, 115., 16., MUTED, &format!("{mass:.2} kg"));
    c.text(l, 137., 16., WHITE, form_name(b.form));
    if oriented {
        let base = if b.fixed_base {
            "固定底面"
        } else {
            "自动贴面"
        };
        c.right(r, 137., 16., TEAL, base);
        c.text(l, 159., 16., WHITE, &pose_name(b.orientation));
        let keys = if b.fixed_base {
            "R 旋转    X 换面    G 贴面"
        } else {
            "R 旋转    X 换底面"
        };
        c.text(l, 183., 15., TEAL, keys);
    }
    99. + height + 6.
}

fn toolbar(c: &mut Canvas, b: &State, show_meter: bool) {
    let Viewport { w, h, .. } = c.view;
    let x = w / 2.;
    let y = h / 2.;
    let removing = b.tool == Tool::Build && b.removing;
    let accent = match b.tool {
        Tool::Build if removing => CORAL,
        Tool::Gravity if matches!(b.sight, Some(Sight::Deleting { .. })) => CORAL,
        Tool::Gravity => BEAM,
        Tool::Weld => AMBER,
        _ => TEAL,
    };
    let order_top = if show_meter {
        68. + METER_HEIGHT + 6.
    } else {
        68.
    };
    let mode = if b.flying {
        "自由飞行"
    } else if b.player {
        "步行模式"
    } else {
        "自由相机"
    };
    hud::mode_title(c, accent, b.active, order_top, mode);
    if b.captured {
        if let Some(sight) = &b.sight {
            tractor(c, sight);
        }
        let aim = if removing { CORAL } else { WHITE };
        for (size, color) in [(3.5, BLACK), (1.5, aim)] {
            for d in [-1., 1.] {
                c.rect([x - 3.5 + d * 8., y - size / 2., 7., size], color, 0.);
                if !removing {
                    c.rect([x - size / 2., y - 3.5 + d * 8., size, 7.], color, 0.);
                }
            }
        }
        c.rect([x - 1., y - 1., 2., 2.], WHITE, 0.);
        if let Some(message) = &b.message {
            c.banner(h - 142., 0., 17., WHITE, message);
        }
    } else if b.player {
        c.rect([x - 284., y - 40., 568., 80.], INK, 10.);
        c.center(x, y - 15., 20., TEAL, "单击左键操控玩家");
        c.center(
            x,
            y + 15.,
            16.,
            WHITE,
            if b.flying {
                "WASD 移动    空格上升    Ctrl 下降    Shift 加速    双击空格退出飞行"
            } else {
                "WASD 移动    空格跳跃    Shift 奔跑    双击空格飞行    B 建造"
            },
        );
    } else {
        hud::flight_hint(c);
    }
    let placement = (!b.removing && b.target == Some(BuildItem::Voxel)).then(|| {
        (
            b.form.state(b.orientation).geometry(),
            MATERIALS[b.material].0.slot,
        )
    });
    hud::tool_strip(
        c,
        tool_help(b),
        b.tool as usize,
        if b.physical_tools { 4 } else { 2 },
        placement,
        accent,
    );
    let sample_top = if b.tool == Tool::Build {
        build_panel(c, b, accent)
    } else {
        22.
    };
    if let Some(sample) = b.sample {
        let name = MATERIALS[sample.material].1;
        let mass = mass_kg(sample.symbol);
        c.rect([w - 246., sample_top, 224., 40.], INK, 7.);
        c.text(
            w - 231.,
            sample_top + 20.,
            15.,
            MUTED,
            &format!("目标  {name}"),
        );
        c.right(
            w - 37.,
            sample_top + 20.,
            15.,
            WHITE,
            &format!("{mass:.2} kg"),
        );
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
            include_str!("build.rs"),
            include_str!("panel.rs"),
            include_str!("overlay.rs"),
            include_str!("forest.rs"),
            include_str!("gravity.rs"),
            include_str!("weld.rs"),
            include_str!("inspector.rs"),
            include_str!("inspector/display.rs"),
            include_str!("inspector/draw.rs"),
            include_str!("fittings.rs"),
            include_str!("../../crates/isleward_logic/src/logic/physics/objects.rs"),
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
            assert_eq!(choices(BuildItem::Voxel, false).count(), 10);
            assert_eq!(choices(BuildItem::Voxel, true).count(), 12);
            assert_eq!(
                choices(BuildItem::Voxel, true)
                    .filter(|(choice, _)| matches!(choice, Choice::Material(_)))
                    .count(),
                6
            );
            assert_eq!(
                choices(BuildItem::Voxel, true)
                    .filter(|(choice, _)| matches!(choice, Choice::Shape(_)))
                    .count(),
                4
            );
            assert_eq!(choices(BuildItem::Part, true).count(), 5);
            assert_eq!(
                choices(BuildItem::Part, true)
                    .filter(|(c, _)| matches!(c, Choice::Part(_)))
                    .count(),
                3
            );
            for page in [BuildItem::Voxel, BuildItem::Part] {
                for (choice, [u, v, width, height]) in choices(page, true) {
                    let x = w as f32 / 2. + (u + width / 2. - LIBRARY_WIDTH / 2.) * view.scale;
                    let y = h as f32 / 2. + (v + height / 2. - LIBRARY_HEIGHT / 2.) * view.scale;
                    assert_eq!(hover(view, [x, y], page, true), Some(choice));
                    if matches!(choice, Choice::Tab(_)) {
                        assert_eq!(hover(view, [x, y], BuildItem::Voxel, false), None);
                    }
                }
            }
        }
    }

    #[test]
    fn library_tabs_and_visible_cards_have_disjoint_hit_targets() {
        for page in [BuildItem::Voxel, BuildItem::Part] {
            let targets: Vec<_> = choices(page, true).collect();
            for (i, (choice, rect)) in targets.iter().enumerate() {
                let [x, y, w, h] = *rect;
                assert!(x >= 0. && y >= 0. && x + w <= LIBRARY_WIDTH && y + h <= LIBRARY_HEIGHT);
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
    }

    fn state(view: Viewport, menu: bool) -> State {
        State {
            view,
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
            library: menu.then_some(BuildItem::Voxel),
            over: None,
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
        let view = Viewport {
            w: 1120.,
            h: 720.,
            scale: 1.,
        };
        let mut b = state(view, false);
        b.removing = true;
        b.part = Some(fittings::Kind::Beacon);
        assert!(tool_help(&b).contains("滚轮调深度"));
        b.dragging = false;
        assert!(tool_help(&b).contains("框选"));
        b.target = Some(BuildItem::Part);
        assert!(!tool_help(&b).contains("框选"));
        assert!(tool_help(&b).contains("单击拆除整件"));
        b.part_pressed = true;
        assert!(tool_help(&b).contains("松开右键拆除整件"));
        b.removing = false;
        assert!(tool_help(&b).contains("松开右键放置部件"));
        b.part_pressed = false;
        b.tool = Tool::Hand;
        b.player = true;
        assert!(tool_help(&b).contains("双击空格飞行"));
        b.flying = true;
        assert!(tool_help(&b).contains("双击空格退出飞行"));
    }

    #[test]
    fn tool_slots_and_removal_progress_match_player_state() {
        let view = Viewport {
            w: 1120.,
            h: 720.,
            scale: 1.,
        };
        let mut panel = Panel::new();
        for physical in [false, true] {
            let mut b = state(view, false);
            b.physical_tools = physical;
            let hud = panel.update(b, None);
            let slots = hud.layers[0].iter().filter(|i| i.rect[2..] == [136., 42.]);
            assert_eq!(slots.count(), if physical { 4 } else { 2 });
        }
        let mut b = state(view, false);
        b.tool = Tool::Gravity;
        b.physical_tools = true;
        b.dragging = false;
        b.sight = Some(Sight::Copying {
            mass: 40.,
            distance: 4.,
            blocked: None,
        });
        assert!(tool_help(&b).contains("右键放置副本"));
        b.sight = Some(Sight::Deleting {
            mass: 40.,
            cells: 288,
            parts: 1,
            progress: 0.5,
        });
        assert!(tool_help(&b).contains("松开 X"));
        let hud = panel.update(b, None);
        assert!(
            hud.layers[0]
                .iter()
                .any(|item| item.color == CORAL && item.rect[2..] == [158., 6.])
        );
    }

    #[test]
    fn meter_fits_beside_labels_and_clears_on_hide_or_library() {
        let mut panel = Panel::new();
        let mut camera = Camera::new(DVec3::ZERO);
        let live = Reading::Live {
            fps: 1234.5,
            ups: 1234.5,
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
                let mut rates = [false; 2];
                for item in &hud.layers[1] {
                    if !matches!(item.kind, Kind::Glyph(_)) {
                        continue;
                    }
                    let [left, top, width, height] = item.rect;
                    let right = left + width;
                    let bottom = top + height;
                    assert!(left > 22. && right < 257.);
                    assert!(top > 68. && bottom < 68. + METER_HEIGHT);
                    if item.color == TEAL {
                        assert!(right < 139. || left > 140.);
                        rates[usize::from(left > 140.)] = true;
                    } else if top > 120. {
                        assert!(right < 120. || left > 120.);
                    }
                }
                assert_eq!(rates, [reading == live; 2]);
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
