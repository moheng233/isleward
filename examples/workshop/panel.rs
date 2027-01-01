use super::*;
use bootstarp_render::{
    InputStatus,
    winit::{
        dpi::{PhysicalPosition, PhysicalSize},
        event::WindowEvent,
    },
};
use bootstarp_ui::{
    Element, Program, Settings, Ui,
    iced::{self, Font, Task, widget::space},
};
use gravity::Sight;
use isleward_logic::material::{density, mass_kg};
use performance::Reading;

mod art;
mod check;
pub(super) use check::{check_browser, check_clicks};
mod flight;
mod hud;
mod library;
mod marks;
mod motor;
pub(super) mod style;
#[cfg(test)]
mod tests;

use style::View;

fn scale(size: PhysicalSize<u32>) -> f32 {
    let (w, h) = (size.width.max(1) as f32, size.height.max(1) as f32);
    (w / 1180.)
        .min(h / 760.)
        .max(1.)
        .min(w / 720.)
        .min(h / 680.)
}

pub(super) fn settings(size: PhysicalSize<u32>, dpi: f64) -> Settings {
    Settings {
        default_font: Font::with_name("Noto Sans SC"),
        fonts: vec![std::borrow::Cow::Borrowed(include_bytes!(
            "../../assets/fonts/NotoSansSC-Hud.ttf"
        ))],
        scale_factor: scale(size) / dpi as f32,
        ..Settings::default()
    }
}

pub(super) fn resize(ui: &mut Ui<Panel>, camera: &Camera, dpi: f64) {
    let size = PhysicalSize::new(camera.width, camera.height);
    ui.resize(size, dpi);
    ui.set_scale_factor(scale(size) / dpi as f32);
}

pub(super) fn warm_up(
    ui: &mut Ui<Panel>,
    device: &wgpu::Device,
    scene: &RenderScene,
    catalog: &fittings::Catalog,
) -> GameResult {
    ui.program.art.warm_up(scene, catalog).map_err(gpu_error)?;
    let content = library::warm_up(&ui.program.art);
    if ui
        .warm_up(device, iced::Size::new(640, 256), content)
        .is_none()
        && device.adapter_info().backend != wgpu::Backend::BrowserWebGpu
    {
        return Err(gpu_error("workshop model preview submission failed"));
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct Panel {
    state: Option<State>,
    art: art::Art,
    reading: Option<Reading>,
    inspection: Option<inspector::Display>,
    focus: Option<Choice>,
    commands: Vec<Message>,
    stopped: Option<(u64, String)>,
    pub(super) size: iced::Size,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Message {
    Hover(Choice),
    Choose(Choice),
    Inspect(inspector::Action),
    Rotor(rotor::MenuAction),
    OpenInspector,
    ToggleMeter,
    Equip(Tool),
    Browse,
    CloseLibrary,
    Build,
    Resume,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Library {
    Quick(BuildItem),
    Browser(BuildItem),
}

impl Library {
    pub(super) fn page(self) -> BuildItem {
        match self {
            Self::Quick(page) | Self::Browser(page) => page,
        }
    }
}

impl Program for Panel {
    type Message = Message;

    fn view(&self) -> View<'_> {
        if let Some((tick, reason)) = &self.stopped {
            use style::{CORAL, MUTED, WHITE, label, modal};
            return modal(
                iced::widget::column![
                    label("工坊模拟已停止", 24., CORAL),
                    label(format!("最后有效画面：第 {tick} 刻"), 16., WHITE),
                    label(reason.as_str(), 16., WHITE),
                    label("无法继续操作，请关闭窗口。", 14., MUTED),
                ]
                .spacing(12),
                540.,
            );
        }
        let Some(s) = &self.state else {
            return space().into();
        };
        let art = &self.art;
        if s.navigation.is_some_and(|nav| nav.cinematic) {
            return space().into();
        }
        if let Some(menu) = s.rotor_menu {
            return motor::view(menu, art, self.size.width);
        }
        if let Some(page) = s.library {
            return library::view(s, art, page, self.focus, self.size.width);
        }
        if let Some(i) = &self.inspection
            && i.settings
        {
            return i.menu();
        }
        hud::view(s, art, self.reading, self.inspection.as_ref(), self.size)
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        if self.stopped.is_some() {
            return Task::none();
        }
        match message {
            Message::Hover(choice) => self.focus = Some(choice),
            action => self.commands.push(action),
        }
        Task::none()
    }
}

impl Panel {
    pub(super) fn stop(&mut self, tick: u64, reason: String) {
        self.commands.clear();
        self.focus = None;
        self.stopped = Some((tick, reason));
    }

    pub(super) fn publish(
        &mut self,
        scene: &RenderScene,
        state: State,
        catalog: Option<&fittings::Catalog>,
        parts: fittings::PartTool,
        reading: Option<Reading>,
        inspection: Option<inspector::Display>,
    ) -> GameResult {
        self.set_state(scene, state, catalog, parts)?;
        self.reading = reading;
        self.inspection = inspection;
        Ok(())
    }

    fn set_state(
        &mut self,
        scene: &RenderScene,
        state: State,
        catalog: Option<&fittings::Catalog>,
        parts: fittings::PartTool,
    ) -> GameResult {
        self.art
            .prepare(scene, &state, catalog, parts)
            .map_err(gpu_error)?;
        if self.state.as_ref().and_then(|s| s.library) != state.library {
            self.focus = None;
        }
        self.state = Some(state);
        Ok(())
    }
}

impl InputLayer for Workshop {
    fn mode(&self) -> InputMode {
        if self.captured {
            InputMode::Game
        } else {
            InputMode::Overlay
        }
    }

    fn overlay_trigger(&self) -> Option<PhysicalKey> {
        matches!(self.library, Some(Library::Quick(_))).then_some(PhysicalKey::Code(KeyCode::Tab))
    }

    fn sync_pointer_position(&mut self, position: PhysicalPosition<f64>) {
        if let Some(ui) = &mut self.panel {
            ui.sync_pointer_position(position);
        }
    }

    fn window_event(&mut self, event: &WindowEvent) -> InputStatus {
        let Some(ui) = &mut self.panel else {
            return InputStatus::Ignored;
        };
        if let WindowEvent::ScaleFactorChanged { scale_factor, .. } = event {
            resize(ui, &self.camera, *scale_factor);
        }
        let minimized = matches!(event, WindowEvent::Resized(s) if s.width == 0 || s.height == 0);
        if minimized
            || matches!(
                event,
                WindowEvent::Focused(false) | WindowEvent::Occluded(true)
            )
        {
            ui.program.commands.clear();
            ui.program.focus = None;
            self.rotor_menu = None;
            if matches!(self.library, Some(Library::Quick(_))) {
                self.library = None;
            }
        }
        let focus = ui.program.focus;
        let status = ui.window_event(event);
        if ui.program.stopped.is_some() {
            return InputStatus::Captured;
        }
        // iced 先通知途经的卡片，再由详情视图捕获拖动。
        if status == InputStatus::Captured && matches!(event, WindowEvent::CursorMoved { .. }) {
            ui.program.focus = focus;
        }
        if (self.library.is_some() || self.inspector.settings || self.rotor_menu.is_some())
            && matches!(
                event,
                WindowEvent::MouseInput { .. }
                    | WindowEvent::MouseWheel { .. }
                    | WindowEvent::Touch(_)
            )
        {
            return InputStatus::Captured;
        }
        status
    }
}

impl Workshop {
    pub(super) fn stopped(&self) -> bool {
        self.panel
            .as_ref()
            .is_some_and(|ui| ui.program.stopped.is_some())
    }

    pub(super) fn activate_tool(&mut self, tool: Tool) -> GameResult {
        self.equip(tool)?;
        if !self.captured {
            self.grab(true)?;
        }
        Ok(())
    }

    pub(super) fn browse(&mut self) -> GameResult {
        self.library = Some(Library::Browser(self.brush.item));
        self.refresh_overlay()
    }

    fn begin_placement(&mut self) -> GameResult {
        if self.library != Some(Library::Browser(self.brush.item)) {
            return Ok(());
        }
        self.library = None;
        self.activate_tool(Tool::Build)
    }

    pub(super) fn refresh_overlay(&mut self) -> GameResult {
        let state = State::new(self, self.preview(), 0, None, None, false);
        if let Some(ui) = &mut self.panel {
            ui.set_mode(InputMode::Overlay);
            if let Some(scene) = &self.renderer {
                ui.program
                    .set_state(scene, state, self.catalog.as_ref(), self.parts)?;
            }
        }
        Ok(())
    }

    pub(super) fn apply_ui(&mut self) -> GameResult {
        let Some(ui) = &mut self.panel else {
            return Ok(());
        };
        if ui.program.commands.is_empty() {
            return Ok(());
        }
        for action in std::mem::take(&mut ui.program.commands) {
            if self.captured || self.stopped() || self.traveling() {
                break;
            }
            if self.rotor_menu.is_some() {
                if let Message::Rotor(action) = action {
                    self.rotor_action(action)?;
                }
                continue;
            }
            match (self.library, self.inspector.settings, action) {
                (Some(menu), _, Message::Choose(choice)) => self.select(menu, choice)?,
                (Some(Library::Browser(_)), _, Message::CloseLibrary) => self.close_browser()?,
                (Some(Library::Browser(_)), _, Message::Build) => self.begin_placement()?,
                (None, true, Message::Inspect(action)) => self.inspect_action(action)?,
                (None, false, Message::OpenInspector) => self.open_inspector()?,
                (None, false, Message::ToggleMeter) => self.toggle_meter(),
                (None, false, Message::Browse) => self.browse()?,
                (None, false, Message::Equip(tool)) => self.activate_tool(tool)?,
                (None, false, Message::Resume) => self.grab(true)?,
                _ => (),
            }
        }
        Ok(())
    }
}

fn form_name(form: Form) -> &'static str {
    match form {
        Form::Cube => "方块",
        Form::Ramp => "斜坡",
        Form::Outer => "外凸角",
        Form::Inner => "内凹角",
    }
}

fn angle(spin: Spin) -> u16 {
    match spin {
        Spin::Deg0 => 0,
        Spin::Deg90 => 90,
        Spin::Deg180 => 180,
        Spin::Deg270 => 270,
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
    format!("底面 {face}    转角 {}°", angle(pose.spin))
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

#[derive(PartialEq)]
pub(super) struct State {
    pub(super) navigation: Option<voyage::Display>,
    helm: Option<helm::Display>,
    rotor_menu: Option<rotor::Settings>,
    pub(super) rotor_target: Option<crate::logic::RotorState>,
    tool: Tool,
    equipped: BuildItem,
    plane: &'static str,
    dragging: bool,
    part_pressed: bool,
    target: Option<BuildItem>,
    fixed_base: bool,
    material: usize,
    sample: Option<brush::Sample>,
    form: Form,
    orientation: Orientation,
    library: Option<Library>,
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
                .filter(|(_, text)| {
                    !matches!(
                        (&sight, *text),
                        (Some(Sight::Locked { .. }), gravity::LOCK_NOTICE)
                    )
                })
                .map(|(_, s)| s.to_owned())
                .or(hint)
                .or_else(|| match &sight {
                    Some(Sight::Unavailable(reason)) => Some((*reason).into()),
                    Some(_) => None,
                    None => h.trees.as_ref()?.label(&h.camera, h.hit()?.0),
                })
        };
        Self {
            navigation: h.navigation(),
            helm: h.helm_display(),
            rotor_menu: h.rotor_menu,
            rotor_target: None,
            tool: b.tool,
            equipped: b.item,
            plane: plane_name(b.plane, preview.axis),
            dragging: b.dragging(),
            part_pressed,
            target,
            fixed_base: b.fixed_base.is_some(),
            material: b.material,
            sample,
            form: b.form,
            orientation: preview.pose,
            library: h.library,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Choice {
    Tab(BuildItem),
    Material(usize),
    Shape(Form),
    Part(fittings::Kind),
}

impl Choice {
    pub(super) fn id(self) -> String {
        format!("build/{self:?}")
    }
}

fn choices(page: BuildItem, parts: bool) -> impl Iterator<Item = Choice> {
    [BuildItem::Voxel, BuildItem::Part]
        .into_iter()
        .filter(move |_| parts)
        .map(Choice::Tab)
        .chain(
            (0..MATERIALS.len())
                .map(Choice::Material)
                .filter(move |_| page == BuildItem::Voxel),
        )
        .chain(
            Form::ALL
                .map(Choice::Shape)
                .into_iter()
                .filter(move |_| page == BuildItem::Voxel),
        )
        .chain(
            fittings::Kind::ALL
                .map(Choice::Part)
                .into_iter()
                .filter(move |_| page == BuildItem::Part && parts),
        )
}

impl Workshop {
    fn select(&mut self, menu: Library, choice: Choice) -> GameResult {
        if !choices(menu.page(), self.catalog.is_some()).any(|c| c == choice) {
            return Ok(());
        }
        match choice {
            Choice::Tab(page) => {
                self.library = Some(match menu {
                    Library::Quick(_) => Library::Quick(page),
                    Library::Browser(_) => Library::Browser(page),
                })
            }
            Choice::Material(i) => self.brush.material = i,
            Choice::Shape(form) => self.brush.form = form,
            Choice::Part(kind) => self.parts = self.parts.for_kind(kind),
        }
        if !matches!(choice, Choice::Tab(_)) {
            if self.brush.tool != Tool::Build {
                self.equip(Tool::Build)?;
            }
            self.brush.item = menu.page();
            self.brush.removing = false;
            self.notice = None;
            if let Some(ui) = &mut self.panel {
                ui.program.focus = Some(choice);
            }
        }
        self.refresh_overlay()
    }
}
