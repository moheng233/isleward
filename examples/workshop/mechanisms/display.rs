use super::{Cargo, Console, Coupling, KeyCode, MAX_RPM, PhysicalSize};
use bootstarp_ui::{
    Element, Program, Settings,
    iced::{
        Center, Color, Fill, Font, Task, Theme, border, color, exit,
        widget::{button, column, container, row, slider, space, text},
    },
};
use std::borrow::Cow;

pub(super) const FONT: &[u8] = include_bytes!("../../../assets/fonts/NotoSansSC-Hud.ttf");
pub(super) const PANEL: f64 = 324.;
const INK: Color = color!(0x0e202e, 0.97);
const MUTED: Color = color!(0xa9c1ce);
const EDGE: Color = color!(0x385464);
const WHITE: Color = color!(0xf4faf9);
const TEAL: Color = color!(0x5de5d2);
const GOLD: Color = color!(0xffca7d);

pub(super) fn settings() -> Settings {
    Settings {
        fonts: vec![Cow::Borrowed(FONT)],
        default_font: Font::with_name("Noto Sans SC"),
        ..Settings::default()
    }
}

pub(super) fn scale(size: PhysicalSize<u32>) -> f64 {
    let (w, h) = (size.width.max(1) as f64, size.height.max(1) as f64);
    (w / 1280.)
        .min(h / 720.)
        .max(1.)
        .min(w / 850.)
        .min(h / 640.)
}

#[derive(Clone, Copy)]
pub enum Action {
    Press(KeyCode),
    Speed(i16),
}

impl Program for Console {
    type Message = Action;

    fn update(&mut self, message: Action) -> Task<Action> {
        match message {
            Action::Press(KeyCode::Escape) => return exit(),
            Action::Press(key) => self.press(key, false),
            Action::Speed(value) => self.input.rpm = value,
        }
        Task::none()
    }

    fn view(&self) -> Element<'_, Action> {
        use KeyCode::*;
        let m = self.bench.meter();
        let (state, ink) = if self.error.is_some() {
            ("操作失败", GOLD)
        } else if self.input != self.bench.input() {
            ("待执行", GOLD)
        } else if self.paused {
            ("已暂停", GOLD)
        } else {
            ("运行中", TEAL)
        };
        let title = row![
            text("体素工坊").size(15).color(MUTED),
            text("/").color(EDGE),
            text("转台试验台").size(19).color(WHITE)
        ]
        .align_y(Center)
        .spacing(12);
        let status = row![
            text(state).color(ink),
            text(format!("第 {} 刻", m.tick)).color(MUTED)
        ]
        .spacing(14)
        .align_y(Center);
        let mut header = column![title, status].spacing(4);
        if let Some(message) = &self.error {
            header = header.push(text(message).size(14).color(GOLD));
        }
        let running = if self.paused { "继续" } else { "暂停" };
        let controls = row![
            key(Space, "空格", running, self.paused),
            key(Period, ".", "单步", false),
            key(KeyR, "R", "复位", false),
            key(Escape, "Esc", "退出", false),
        ]
        .spacing(6)
        .width(426);
        let left = column![
            container(header).padding([11, 16]).style(panel),
            space().height(Fill),
            container(
                column![
                    controls,
                    text("WASD  环绕视角      滚轮  缩放      ← →  微调转速")
                        .size(13)
                        .color(MUTED),
                ]
                .spacing(10)
                .align_x(Center)
            )
            .padding(12)
            .style(panel),
        ]
        .width(Fill)
        .height(Fill);
        row![left, self.instruments()]
            .spacing(16)
            .align_y(Center)
            .padding(18)
            .height(Fill)
            .into()
    }
}

impl Console {
    fn instruments(&self) -> Element<'_, Action> {
        use KeyCode::*;
        let i = self.input;
        let m = self.bench.meter();
        let fitted = i.coupling == Coupling::Motor;
        let motor = if !fitted {
            "未装马达"
        } else if i.powered {
            "断电"
        } else {
            "通电"
        };
        let mode = match self.bench.input().coupling {
            Coupling::Free => "已拆轴",
            Coupling::Bearing => "被动轴承",
            Coupling::Motor if self.bench.input().powered => "马达通电",
            Coupling::Motor => "马达断电",
        };
        let mark = if self.bench.input().powered {
            TEAL
        } else {
            GOLD
        };
        let speed = slider(-MAX_RPM..=MAX_RPM, i.rpm, Action::Speed)
            .height(28)
            .style(rail);
        let content = column![
            row![
                text("实测转速").size(16).color(WHITE),
                space().width(Fill),
                text(mode).color(mark).size(15)
            ]
            .align_y(Center),
            row![
                text(format!("{:+.2}", m.rpm)).size(38).color(TEAL),
                text("rpm").color(MUTED)
            ]
            .spacing(10)
            .align_y(Center),
            reading("马达扭矩", format!("{:+.1} N·m", m.torque_nm)),
            reading("轴向载荷", format!("{:.1} N", m.load_n)),
            reading("输入功率", format!("{:.1} W", m.power_w)),
            reading("累计耗能", format!("{:.2} J", m.energy_j)),
            rule(),
            text("连接方式").size(16).color(WHITE),
            row![
                key(Digit1, "1", "拆轴", i.coupling == Coupling::Free),
                key(Digit2, "2", "轴承", i.coupling == Coupling::Bearing),
                key(Digit3, "3", "马达", fitted)
            ]
            .spacing(6),
            reading("目标转速", format!("{:+} rpm", i.rpm)),
            container(speed).id("rpm"),
            row![
                key(KeyQ, "Q", "反向", false),
                key(Digit0, "0", "置零", false),
                control(KeyE, "E", motor, fitted && !i.powered, fitted)
            ]
            .spacing(6),
            rule(),
            reading("自由货物", format!("{:.2} kg", m.payload_kg)),
            row![
                key(KeyT, "T", "木箱", i.cargo == Some(Cargo::Timber)),
                key(KeyG, "G", "钢箱", i.cargo == Some(Cargo::Steel)),
                key(KeyC, "C", "卸货", i.cargo.is_none())
            ]
            .spacing(6),
            reading("本刻接触冲量", format!("{:.2} N·s", m.contact_ns + 0.)),
        ]
        .spacing(10);
        container(content)
            .width(PANEL as f32)
            .padding(18)
            .style(panel)
            .into()
    }
}

fn panel(_: &Theme) -> container::Style {
    container::Style {
        background: Some(INK.into()),
        border: border::rounded(14).width(1).color(EDGE),
        ..Default::default()
    }
}

fn rule() -> Element<'static, Action> {
    container(space().height(1))
        .width(Fill)
        .style(|_| container::Style {
            background: Some(EDGE.into()),
            ..Default::default()
        })
        .into()
}

fn reading(name: &'static str, value: String) -> Element<'static, Action> {
    row![
        text(name).size(15).color(MUTED),
        space().width(Fill),
        text(value).size(16).color(WHITE)
    ]
    .align_y(Center)
    .into()
}

fn key(
    code: KeyCode,
    shortcut: &'static str,
    label: &'static str,
    active: bool,
) -> Element<'static, Action> {
    control(code, shortcut, label, active, true)
}

fn control(
    code: KeyCode,
    shortcut: &'static str,
    label: &'static str,
    active: bool,
    enabled: bool,
) -> Element<'static, Action> {
    let content = row![text(shortcut).size(13), text(label).size(15)]
        .spacing(6)
        .align_y(Center);
    let b = button(container(content).center_x(Fill))
        .padding([8, 1])
        .width(Fill)
        .on_press_maybe(enabled.then_some(Action::Press(code)))
        .style(move |_, state| {
            let (bg, fg, edge) = match state {
                button::Status::Disabled => (INK, MUTED, EDGE),
                button::Status::Pressed => (color!(0x39bba5), INK, TEAL),
                button::Status::Hovered if active => (color!(0x83f0dc), INK, TEAL),
                button::Status::Hovered => (color!(0x2d4d5b), WHITE, TEAL),
                _ if active => (TEAL, INK, TEAL),
                _ => (color!(0x1d3746), WHITE, EDGE),
            };
            button::Style {
                background: Some(bg.into()),
                text_color: fg,
                border: border::rounded(7).width(1).color(edge),
                ..Default::default()
            }
        });
    container(b).width(Fill).id(shortcut).into()
}

fn rail(_: &Theme, state: slider::Status) -> slider::Style {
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
