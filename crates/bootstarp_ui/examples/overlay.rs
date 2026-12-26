use bootstarp_render::error::WgpuError;
use bootstarp_render::winit::event::MouseButton;
use bootstarp_render::{
    BootError, Context, ContextBuilder, EventHandler, GameResult, WindowMode, event, wgpu,
};
use bootstarp_ui::{Element, InputLayer, InputMode, Program, Settings, Ui};
use iced::widget::{button, column, container, opaque, row, text, text_input};
use iced::{Font, Task};

#[derive(Default)]
struct Panel {
    name: String,
    editor: bool,
    clicks: u32,
}

#[derive(Clone, Debug)]
enum Message {
    Rename(String),
    Toggle,
    Close,
}

impl Program for Panel {
    type Message = Message;

    fn view(&self) -> Element<'_, Message> {
        let (mode, toggle) = if self.editor {
            ("编辑器", "返回叠加层")
        } else {
            ("叠加层", "进入编辑器")
        };
        let panel = column![
            text(format!("{mode}  /  {}", self.name)).size(22),
            text_input("编辑标记", &self.name)
                .on_input(Message::Rename)
                .padding(10),
            text(format!("场景点击数  {}", self.clicks)),
            row![
                button(toggle).on_press(Message::Toggle),
                button("退出")
                    .on_press(Message::Close)
                    .style(button::secondary),
            ]
            .spacing(10),
        ]
        .spacing(16);
        let card = container(panel)
            .width(320)
            .padding(22)
            .style(container::rounded_box);
        container(opaque(card)).center(iced::Fill).into()
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Rename(name) => self.name = name,
            Message::Toggle => self.editor = !self.editor,
            Message::Close => return iced::exit(),
        }
        Task::none()
    }
}

struct Example {
    ui: Ui<Panel>,
    smoke: bool,
}

impl EventHandler for Example {
    fn input_layer(&mut self) -> Option<&mut dyn InputLayer> {
        Some(&mut self.ui)
    }

    fn update(&mut self, ctx: &mut Context) -> GameResult {
        self.ui.set_mode(if self.ui.program.editor {
            InputMode::Editor
        } else {
            InputMode::Overlay
        });
        if ctx.mouse.is_button_pressed(MouseButton::Left) {
            self.ui.program.clicks += 1;
        }
        for action in self.ui.take_host_actions() {
            if matches!(action, iced_winit::runtime::Action::Exit) {
                ctx.request_quit();
            }
        }
        Ok(())
    }

    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        let gfx = &ctx.gfx;
        let frame = match gfx.acquire_frame() {
            Ok(frame) => frame,
            Err(BootError::Wgpu(WgpuError::SurfaceTimeout | WgpuError::SurfaceOccluded)) => {
                return Ok(());
            }
            Err(BootError::Wgpu(WgpuError::SurfaceOutdated | WgpuError::SurfaceLost)) => {
                gfx.surface.configure(&gfx.device, &gfx.config);
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let mut scene = gfx.device.create_command_encoder(&Default::default());
        let background = wgpu::Color {
            r: 0.02,
            g: 0.08 + f64::from(self.ui.program.clicks % 5) * 0.025,
            b: 0.12,
            a: 1.,
        };
        scene.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: frame.view(),
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(background),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        gfx.queue.submit([scene.finish()]);
        self.ui.draw(&frame);
        frame.present();
        if self.smoke {
            ctx.request_quit();
        }
        Ok(())
    }
}

fn main() -> GameResult {
    let (conf, event_loop) = ContextBuilder::new("overlay", "Isleward")
        .window_mode(WindowMode::default().title("Isleward / 叠加层"))
        .build()?;
    event::run(conf, event_loop, |ctx| {
        let settings = Settings {
            fonts: vec![std::borrow::Cow::Borrowed(include_bytes!(
                "../../../assets/fonts/NotoSansSC-Hud.ttf"
            ))],
            default_font: Font::with_name("Noto Sans SC"),
            ..Settings::default()
        };
        Example {
            ui: Ui::new(&ctx.gfx, Panel::default(), settings),
            smoke: std::env::args().any(|arg| arg == "--smoke"),
        }
    })
}
