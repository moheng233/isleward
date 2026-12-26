use bootstarp_render::{
    GraphicsOptions, InputRouter, KeyboardContext, MouseContext, OffscreenDevice, wgpu, winit,
};
use iced::widget::{container, text, text_input};
use iced::{Color, Point, Size, Task, Theme};
use iced_nodegraph::{
    GraphStyle, Indexed, NodeGraph, PinDirection, PinRef, PinSide, edge, node, node_pin,
};
use iced_wgpu::{Renderer, core::InputMethod};
use isleward::ui::{
    Element, InputLayer, InputMode, InputStatus, Program, Settings, Ui, iced, iced_nodegraph,
    iced_wgpu, iced_winit,
};
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{
    DeviceId, ElementState, Ime, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent,
};
use winit::keyboard::ModifiersState;

#[cfg(feature = "scenes")]
#[path = "iced_overlay/models.rs"]
mod models;

const WIDTH: u32 = 640;
const HEIGHT: u32 = 320;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

#[derive(Default)]
struct Host {
    router: InputRouter,
    keyboard: KeyboardContext,
    mouse: MouseContext,
}

impl Host {
    fn send(&mut self, ui: &mut dyn InputLayer, event: WindowEvent) -> InputStatus {
        self.router
            .route(Some(ui), &event, &mut self.keyboard, &mut self.mouse)
    }
}

fn cursor(x: f64, y: f64) -> WindowEvent {
    WindowEvent::CursorMoved {
        device_id: DeviceId::dummy(),
        position: PhysicalPosition::new(x, y),
    }
}

fn button(state: ElementState) -> WindowEvent {
    WindowEvent::MouseInput {
        device_id: DeviceId::dummy(),
        state,
        button: MouseButton::Left,
    }
}

#[derive(Default)]
struct Graph {
    selections: Vec<Vec<usize>>,
    zoom: Option<f32>,
    starts: usize,
    ends: usize,
    moves: usize,
}

#[derive(Clone, Debug)]
enum GraphMessage {
    Select(Vec<usize>),
    Zoom(f32),
    Start,
    End,
    Move,
}

impl Program for Graph {
    type Message = GraphMessage;

    fn update(&mut self, message: Self::Message) -> Task<Self::Message> {
        match message {
            GraphMessage::Select(ids) => self.selections.push(ids),
            GraphMessage::Zoom(zoom) => self.zoom = Some(zoom),
            GraphMessage::Start => self.starts += 1,
            GraphMessage::End => self.ends += 1,
            GraphMessage::Move => self.moves += 1,
        }
        Task::none()
    }

    fn view(&self) -> Element<'_, Self::Message> {
        let mut graph: NodeGraph<'_, Indexed, GraphMessage, Theme, Renderer> = NodeGraph::default()
            .width(iced::Fill)
            .height(iced::Fill)
            .camera(Point::ORIGIN, 1.0)
            .graph_style(|_| GraphStyle {
                background_color: Color::TRANSPARENT,
                tiling: None,
            })
            .on_select(GraphMessage::Select)
            .on_camera(|_, zoom| GraphMessage::Zoom(zoom))
            .on_drag_start(|_| GraphMessage::Start)
            .on_drag_end(|| GraphMessage::End)
            .on_move(|_, _| GraphMessage::Move);
        for (id, x, label, side, direction) in [
            (0, 32.0, "Input", PinSide::Right, PinDirection::Output),
            (1, 216.0, "Output", PinSide::Left, PinDirection::Input),
        ] {
            let body = container(text(label)).width(72).height(40);
            let pin = node_pin(side, 0usize, body).direction(direction);
            graph = graph.push_node(node(id, Point::new(x, 60.0), Element::from(pin)));
        }
        graph
            .push_edge(edge((), PinRef::new(0, 0), PinRef::new(1, 0)))
            .into()
    }
}

fn target(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("host"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

#[test]
fn graph_overlays_host_texture_and_captures_input() {
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let mut host = Host::default();
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        PhysicalSize::new(0, 0),
        2.,
        Graph::default(),
        Settings::default(),
    );
    let texture = target(&gpu.device);
    let view = texture.create_view(&Default::default());
    assert!(ui.draw_to(&view).is_none());
    let size = PhysicalSize::new(WIDTH, HEIGHT);
    host.send(&mut ui, WindowEvent::Resized(size));
    assert_eq!(ui.viewport().unwrap().logical_size(), Size::new(320., 160.));
    host.send(&mut ui, cursor(128., 160.));
    assert_eq!(
        host.send(&mut ui, button(ElementState::Pressed)),
        InputStatus::Captured
    );
    assert_eq!(ui.program.selections, [vec![0]]);
    assert!(!host.mouse.is_button_down(MouseButton::Left));
    assert_eq!(
        host.send(&mut ui, button(ElementState::Released)),
        InputStatus::Captured
    );
    assert!(!host.mouse.is_button_released(MouseButton::Left));
    host.send(&mut ui, WindowEvent::Occluded(true));
    assert!(ui.draw_to(&view).is_none());
    host.send(&mut ui, WindowEvent::Occluded(false));
    let background = [53, 35, 22, 255];
    let queue = &gpu.queue;
    let pixels = (WIDTH * HEIGHT) as usize;
    let stride = wgpu::TexelCopyBufferLayout {
        bytes_per_row: Some(WIDTH * 4),
        ..Default::default()
    };
    queue.write_texture(
        texture.as_image_copy(),
        &background.repeat(pixels),
        stride,
        texture.size(),
    );
    ui.draw_to(&view).expect("原生队列提交失败");
    let data = readback(&gpu, &texture);
    let rows = data.as_chunks::<4>().0.as_chunks::<{ WIDTH as usize }>().0;
    assert!(rows[0].iter().all(|p| p == &background));
    for x in [128, 320, 504] {
        assert!(
            rows.iter().any(|row| row[x] != background),
            "第 {x} 列没有图形"
        );
    }
    println!(
        "{:?} 已验证宿主纹理、节点选择与连线",
        gpu.adapter_info.backend
    );
}

#[test]
fn graph_consumes_scaled_wheel_and_cancels_drag_on_focus_loss() {
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let mut host = Host::default();
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        PhysicalSize::new(WIDTH, HEIGHT),
        2.,
        Graph::default(),
        Settings::default(),
    );
    host.send(&mut ui, cursor(128., 160.));
    host.send(&mut ui, button(ElementState::Pressed));
    assert_eq!(ui.program.starts, 1);
    assert_eq!(
        host.send(&mut ui, cursor(700., 150.)),
        InputStatus::Captured
    );
    host.send(&mut ui, WindowEvent::Focused(false));
    host.send(&mut ui, WindowEvent::Focused(true));
    host.send(&mut ui, cursor(320., 200.));
    assert_eq!(
        host.send(&mut ui, button(ElementState::Released)),
        InputStatus::Captured
    );
    assert_eq!((ui.program.moves, ui.program.ends), (0, 0));
    assert!(!host.mouse.is_button_released(MouseButton::Left));
    let wheel = WindowEvent::MouseWheel {
        device_id: DeviceId::dummy(),
        phase: TouchPhase::Moved,
        delta: MouseScrollDelta::PixelDelta(PhysicalPosition::new(0., 20.)),
    };
    assert_eq!(host.send(&mut ui, wheel), InputStatus::Captured);
    assert!((ui.program.zoom.unwrap() - 1.1).abs() < 1e-5);
    assert_eq!(host.mouse.wheel, (0., 0.));
    assert!(host.mouse.last_wheel_delta.is_none());
}

#[test]
fn graph_drops_stale_modifiers_after_focus_and_mode_changes() {
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let mut host = Host::default();
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        PhysicalSize::new(WIDTH, HEIGHT),
        2.,
        Graph::default(),
        Settings::default(),
    );
    let click = |host: &mut Host, ui: &mut Ui<Graph>, x| {
        host.send(ui, cursor(x, 160.));
        host.send(ui, button(ElementState::Pressed));
        host.send(ui, button(ElementState::Released));
    };
    let shift = WindowEvent::ModifiersChanged(ModifiersState::SHIFT.into());
    click(&mut host, &mut ui, 128.);
    host.send(&mut ui, shift.clone());
    host.send(&mut ui, WindowEvent::Focused(false));
    host.send(&mut ui, WindowEvent::Focused(true));
    click(&mut host, &mut ui, 504.);
    assert_eq!(ui.program.selections.last().unwrap(), &[1]);

    host.send(&mut ui, shift.clone());
    ui.set_mode(InputMode::Game);
    host.send(&mut ui, WindowEvent::RedrawRequested);
    ui.set_mode(InputMode::Overlay);
    click(&mut host, &mut ui, 128.);
    assert_eq!(ui.program.selections.last().unwrap(), &[0]);
    host.send(&mut ui, shift);
    click(&mut host, &mut ui, 504.);
    assert_eq!(ui.program.selections.last().unwrap().len(), 2);
}

fn readback(gpu: &OffscreenDevice, texture: &wgpu::Texture) -> Vec<u8> {
    let device = &gpu.device;
    let queue = &gpu.queue;
    let pixels = (WIDTH * HEIGHT) as usize;
    let stride = wgpu::TexelCopyBufferLayout {
        bytes_per_row: Some(WIDTH * 4),
        ..Default::default()
    };
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (pixels * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut commands = device.create_command_encoder(&Default::default());
    commands.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: stride,
        },
        texture.size(),
    );
    let submission_index = queue.submit([commands.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device
        .poll(wgpu::PollType::Wait {
            submission_index,
            timeout: Some(std::time::Duration::from_secs(15)),
        })
        .unwrap();
    buffer.slice(..).get_mapped_range().unwrap().to_vec()
}

#[derive(Debug, Clone)]
enum Message {
    Input(String),
    Async(u8),
    Clipboard(Option<String>),
}

#[derive(Default)]
struct Editor {
    text: String,
    replies: Vec<u8>,
    clipboard: Option<Option<String>>,
}

impl Program for Editor {
    type Message = Message;

    fn view(&self) -> Element<'_, Message> {
        text_input("节点名称", &self.text)
            .id("name")
            .on_input(Message::Input)
            .into()
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Input(value) => self.text = value,
            Message::Async(value) => self.replies.push(value),
            Message::Clipboard(value) => self.clipboard = Some(value),
        }
        Task::none()
    }
}

#[test]
fn editor_keeps_ime_focus_and_delivers_tasks_across_frames() {
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let mut host = Host::default();
    let size = PhysicalSize::new(WIDTH, HEIGHT);
    let settings = Settings {
        fonts: vec![std::borrow::Cow::Borrowed(include_bytes!(
            "../assets/fonts/NotoSansSC-Hud.ttf"
        ))],
        default_font: iced::Font::with_name("Noto Sans SC"),
        ..Settings::default()
    };
    let mut ui = Ui::offscreen(&gpu, FORMAT, size, 2., Editor::default(), settings);
    let view = target(&gpu.device).create_view(&Default::default());
    ui.run(iced::widget::operation::focus("name"));
    assert!(ui.has_keyboard_focus());
    ui.draw_to(&view).unwrap();
    assert!(matches!(ui.input_method(), InputMethod::Enabled { .. }));
    let shift = WindowEvent::ModifiersChanged(ModifiersState::SHIFT.into());
    assert_eq!(host.send(&mut ui, shift.clone()), InputStatus::Captured);
    assert!(!host.keyboard.shift());
    host.send(&mut ui, WindowEvent::Ime(Ime::Enabled));
    host.send(
        &mut ui,
        WindowEvent::Ime(Ime::Preedit("岛屿".into(), Some((0, 3)))),
    );
    ui.draw_to(&view).unwrap();
    assert!(
        matches!(ui.input_method(), InputMethod::Enabled { preedit: Some(p), .. } if p.content == "岛屿")
    );
    assert!(ui.program.text.is_empty());
    host.send(&mut ui, WindowEvent::Ime(Ime::Preedit(String::new(), None)));
    assert_eq!(
        host.send(&mut ui, WindowEvent::Ime(Ime::Commit("岛屿".into()))),
        InputStatus::Captured
    );
    assert_eq!(ui.program.text, "岛屿");
    ui.set_scale_factor(1.25);
    assert_eq!(ui.viewport().unwrap().logical_size(), Size::new(256., 128.));
    ui.draw_to(&view).unwrap();
    assert!(ui.has_keyboard_focus());
    host.send(
        &mut ui,
        WindowEvent::Ime(Ime::Preedit("dao".into(), Some((3, 3)))),
    );
    ui.draw_to(&view).unwrap();
    host.send(&mut ui, WindowEvent::Focused(false));
    assert!(!ui.has_keyboard_focus());
    assert_eq!(*ui.input_method(), InputMethod::Disabled);
    host.send(&mut ui, WindowEvent::Focused(true));
    ui.run(iced::widget::operation::focus("name"));
    ui.draw_to(&view).unwrap();
    assert!(
        matches!(ui.input_method(), InputMethod::Enabled { preedit, .. } if preedit.as_ref().is_none_or(|p| p.content.is_empty()))
    );
    ui.set_mode(InputMode::Game);
    assert_eq!(host.send(&mut ui, shift), InputStatus::Ignored);
    assert!(host.keyboard.shift());
    ui.set_mode(InputMode::Editor);
    assert_eq!(host.send(&mut ui, cursor(64., 16.)), InputStatus::Captured);
    assert!(!host.keyboard.shift());
    assert_eq!(ui.program.text, "岛屿");
    let (tx, rx) = iced::futures::channel::oneshot::channel();
    ui.run(Task::perform(
        async move { rx.await.unwrap() },
        Message::Async,
    ));
    assert!(ui.program.replies.is_empty());
    tx.send(7).unwrap();
    host.send(&mut ui, WindowEvent::RedrawRequested);
    assert_eq!(ui.program.replies, [7]);
    ui.run(iced::clipboard::read().map(Message::Clipboard));
    ui.draw_to(&view).unwrap();
    assert_eq!(ui.program.clipboard, Some(None));
    ui.run(iced::exit());
    assert!(matches!(
        ui.take_host_actions().as_slice(),
        [iced_winit::runtime::Action::Exit]
    ));
    assert!(ui.take_host_actions().is_empty());
}

#[test]
fn widget_tasks_wait_for_layout_without_blocking_messages() {
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let mut host = Host::default();
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        PhysicalSize::new(0, 0),
        2.,
        Editor::default(),
        Settings::default(),
    );
    ui.run(iced::widget::operation::focus("name"));
    ui.run(Task::done(Message::Async(1)));
    host.send(&mut ui, WindowEvent::RedrawRequested);
    assert_eq!(ui.program.replies, [1]);
    assert!(!ui.has_keyboard_focus());
    host.send(
        &mut ui,
        WindowEvent::Resized(PhysicalSize::new(WIDTH, HEIGHT)),
    );
    assert!(ui.has_keyboard_focus());
    host.send(&mut ui, WindowEvent::Occluded(true));
    assert!(!ui.has_keyboard_focus());
    host.send(&mut ui, WindowEvent::Occluded(false));
    assert!(!ui.has_keyboard_focus());
}

#[test]
fn scene_drag_does_not_press_the_text_field_or_lose_the_cursor() {
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let mut host = Host::default();
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        PhysicalSize::new(WIDTH, HEIGHT),
        2.,
        Editor::default(),
        Settings::default(),
    );
    host.send(&mut ui, cursor(120., 250.));
    assert_eq!(
        host.send(&mut ui, button(ElementState::Pressed)),
        InputStatus::Ignored
    );
    assert_eq!(host.send(&mut ui, cursor(120., 20.)), InputStatus::Ignored);
    assert_eq!(
        host.send(&mut ui, button(ElementState::Released)),
        InputStatus::Ignored
    );
    assert!(!ui.has_keyboard_focus());
    assert_eq!(
        host.send(&mut ui, button(ElementState::Pressed)),
        InputStatus::Captured
    );
    assert!(ui.has_keyboard_focus());
    host.send(&mut ui, button(ElementState::Released));
    ui.set_mode(InputMode::Editor);
    assert!(!ui.has_keyboard_focus());
    host.send(&mut ui, button(ElementState::Pressed));
    assert!(ui.has_keyboard_focus());
}

struct Preview(wgpu::TextureView);

impl Program for Preview {
    type Message = ();

    fn view(&self) -> Element<'_, ()> {
        isleward::ui::texture(&self.0).width(120).height(80).into()
    }

    fn update(&mut self, (): ()) -> Task<()> {
        Task::none()
    }
}

#[test]
fn sampled_texture_tracks_in_place_updates_within_widget_bounds() {
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let source = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("preview"),
        size: wgpu::Extent3d {
            width: 1,
            height: 2,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        PhysicalSize::new(WIDTH, HEIGHT),
        2.,
        Preview(source.create_view(&Default::default())),
        Settings::default(),
    );
    let target = target(&gpu.device);
    let view = target.create_view(&Default::default());
    for red in [255, 0] {
        gpu.queue.write_texture(
            source.as_image_copy(),
            &[red, 0, 0, 255, 0, 0, 255, 255],
            wgpu::TexelCopyBufferLayout {
                bytes_per_row: Some(4),
                ..Default::default()
            },
            source.size(),
        );
        ui.draw_to(&view).unwrap();
        let data = readback(&gpu, &target);
        let rows = data.as_chunks::<4>().0.as_chunks::<{ WIDTH as usize }>().0;
        assert_eq!(rows[0][0], [0, 0, red, 255]);
        assert_eq!(rows[159][239], [255, 0, 0, 255]);
        assert_eq!(rows[160][239], [0; 4]);
        assert_eq!(rows[159][240], [0; 4]);
    }
}
