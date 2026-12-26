use super::{KeyCode, PhysicalSize, Player, ReplayFrame};
use bootstarp_ui::{
    Element, Program, Settings,
    iced::{
        self, Center, Color, Fill, Font, Task, Theme, border, color,
        widget::{button, column, container, row, slider, space, text},
    },
};
use std::borrow::Cow;

const FONT: &[u8] = include_bytes!("../../../assets/fonts/NotoSansSC-Hud.ttf");
const INK: Color = color!(0x10212f, 0.95);
const EDGE: Color = color!(0x3d5663);
const WHITE: Color = color!(0xf2f7f6);
const MUTED: Color = color!(0xafc4ce);
const TEAL: Color = color!(0x55e4cb);
const GOLD: Color = color!(0xffc471);

pub(super) fn settings() -> Settings {
    Settings {
        fonts: vec![Cow::Borrowed(FONT)],
        default_font: Font::with_name("Noto Sans SC"),
        ..Settings::default()
    }
}

pub(super) fn scale(size: PhysicalSize<u32>) -> f64 {
    let w = f64::from(size.width.max(1));
    let h = f64::from(size.height.max(1));
    (w / 1280.)
        .min(h / 720.)
        .max(1.)
        .min(w / 800.)
        .min(h / 600.)
}

#[derive(Clone, Copy)]
pub(super) enum Message {
    Press(KeyCode),
    Seek(usize),
}

impl Program for Player {
    type Message = Message;

    fn view(&self) -> Element<'_, Message> {
        let frame = &self.data.frames[self.tick];
        let (status, accent) = if self.data.failure.is_some() {
            ("未达标", GOLD)
        } else {
            ("达标", TEAL)
        };
        let header = row![
            text("物理回放").size(20),
            text(self.data.id).size(15).color(MUTED),
            space().width(Fill),
            container(text(status).size(14).color(accent))
                .padding([3, 9])
                .style(move |_| container::Style {
                    background: Some(accent.scale_alpha(0.13).into()),
                    border: border::rounded(6),
                    ..Default::default()
                }),
        ]
        .align_y(Center)
        .spacing(12);
        let summary = column![
            header,
            text(self.data.params.as_str()).size(14).color(MUTED),
            row![
                text(format!("{} 个刚体", frame.bodies.len())),
                text(format!("{} 条冲量记录", frame.contacts.len())),
            ]
            .spacing(24),
        ]
        .spacing(10);
        let panels = row![
            container(summary).width(404).padding([14, 18]).style(panel),
            space().width(Fill),
            readings(frame),
        ];
        column![panels, space().height(Fill), self.transport()]
            .width(Fill)
            .align_x(Center)
            .padding(24)
            .into()
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Press(KeyCode::Escape) => return iced::exit(),
            Message::Press(key) => self.press(key, false),
            Message::Seek(tick) => self.seek(tick),
        }
        Task::none()
    }
}

fn panel(_: &Theme) -> container::Style {
    container::Style {
        background: Some(INK.into()),
        text_color: Some(WHITE),
        border: border::rounded(10).width(1).color(EDGE),
        ..Default::default()
    }
}

fn readings(frame: &ReplayFrame) -> Element<'_, Message> {
    let impulse = |label: &'static str, value: f64, accent| {
        row![
            text(label).size(15).color(MUTED),
            space().width(Fill),
            text(format!("{value:.6}")).size(19).color(accent),
            text("N·s").size(14).color(MUTED),
        ]
        .align_y(Center)
        .spacing(8)
    };
    let total = frame.contacts.iter().map(|r| r.normal_impulse).sum();
    let mut values = column![impulse("法向总冲量", total, TEAL)].spacing(8);
    if let Some(peak) = frame
        .contacts
        .iter()
        .max_by(|a, b| a.normal_impulse.total_cmp(&b.normal_impulse))
    {
        values = values
            .push(impulse("法向峰值", peak.normal_impulse, WHITE))
            .push(row![
                text(format!("A #{}    B #{}", peak.first, peak.second)).size(14),
                space().width(Fill),
                text(format!("t + {:.4} ms", 1000. * peak.time)).size(14),
            ]);
    } else {
        values = values.push(text("无接触冲量").size(15).color(MUTED));
    }
    container(values.push(text("橙色箭头表示 B 体所受冲量").size(14).color(GOLD)))
        .width(336)
        .padding([14, 18])
        .style(panel)
        .into()
}

impl Player {
    fn transport(&self) -> Element<'_, Message> {
        use KeyCode::*;
        let last = self.data.frames.len() - 1;
        let playback = if self.playing {
            "暂停"
        } else if self.tick == last {
            "重播"
        } else {
            "播放"
        };
        let state = if self.playing {
            "回放中"
        } else {
            "已暂停"
        };
        let scrubber = slider(0.0..=last as f64, self.tick as f64, |tick| {
            Message::Seek(tick as usize)
        })
        .height(28)
        .style(timeline);
        let position = row![
            text(state).color(TEAL),
            text(format!("{} / {last} 刻", self.tick)).width(148),
            container(scrubber).width(Fill).id("timeline"),
            control(KeyF, "F", format!("定位至 {} 刻", self.focus)),
        ]
        .align_y(Center)
        .spacing(16);
        let camera = row![
            keycap("WASD"),
            text("旋转").size(14).color(MUTED),
            keycap("+ / -"),
            text("距离").size(14).color(MUTED),
        ]
        .spacing(8)
        .align_y(Center);
        let mut commands = row![
            control(Home, "Home", "起点"),
            control(ArrowLeft, "←", "上一刻"),
            control(Space, "空格", playback),
            control(ArrowRight, "→", "下一刻"),
            control(End, "End", "终点"),
            space().width(Fill),
        ]
        .spacing(8)
        .align_y(Center);
        let size = PhysicalSize::new(self.camera.width, self.camera.height);
        let exit = control(Escape, "Esc", "退出");
        let body = if f64::from(size.width) < 1072. * scale(size) {
            column![
                position,
                commands.push(exit),
                container(camera).center_x(Fill)
            ]
        } else {
            commands = commands.push(camera).push(space().width(12)).push(exit);
            column![position, commands]
        };
        container(body.spacing(10))
            .width(1024)
            .padding([12, 18])
            .style(panel)
            .into()
    }
}

fn keycap(label: &'static str) -> Element<'static, Message> {
    container(text(label).size(14).color(WHITE))
        .padding([2, 6])
        .style(|_| container::Style {
            background: Some(color!(0x122634).into()),
            border: border::rounded(5).color(EDGE).width(1),
            ..Default::default()
        })
        .into()
}

fn control(
    key: KeyCode,
    shortcut: &'static str,
    label: impl text::IntoFragment<'static>,
) -> Element<'static, Message> {
    let body = row![keycap(shortcut), text(label).size(15)]
        .spacing(8)
        .align_y(Center);
    let button = button(body)
        .padding([7, 10])
        .style(move |_, state| {
            let primary = key == KeyCode::Space;
            let (fill, edge) = match (primary, state) {
                (true, button::Status::Hovered) => (color!(0x83f0dc), TEAL),
                (true, button::Status::Pressed) => (color!(0x39bba5), TEAL),
                (true, _) => (TEAL, TEAL),
                (_, button::Status::Hovered) => (color!(0x274555), TEAL),
                (_, button::Status::Pressed) => (color!(0x10212f), TEAL),
                _ => (color!(0x1b3443), EDGE),
            };
            button::Style {
                background: Some(fill.into()),
                text_color: if primary {
                    INK
                } else if key == KeyCode::KeyF {
                    GOLD
                } else {
                    WHITE
                },
                border: border::rounded(8).width(1).color(edge),
                ..Default::default()
            }
        })
        .on_press(Message::Press(key));
    container(button).id(shortcut).into()
}

fn timeline(_: &Theme, state: slider::Status) -> slider::Style {
    slider::Style {
        rail: slider::Rail {
            backgrounds: (TEAL.into(), EDGE.into()),
            width: 5.,
            border: border::rounded(3),
        },
        handle: slider::Handle {
            shape: slider::HandleShape::Circle { radius: 8. },
            background: if state == slider::Status::Active {
                TEAL
            } else {
                WHITE
            }
            .into(),
            border_width: 2.,
            border_color: INK,
        },
    }
}

#[test]
fn replay_labels_have_glyphs() {
    use bootstarp_ui::iced_wgpu::graphics::text::cosmic_text::skrifa::{FontRef, MetadataProvider};
    let font = FontRef::new(FONT).unwrap();
    let glyphs = font.charmap();
    for ch in include_str!("display.rs")
        .chars()
        .filter(|ch| !ch.is_ascii())
    {
        assert!(glyphs.map(ch).is_some(), "{ch}");
    }
}
