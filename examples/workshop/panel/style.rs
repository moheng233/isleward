use super::{Element, Message, iced};
use iced::{
    Center, Color, Fill, Shadow, Theme, Vector, border, color,
    widget::{button, container, row, space, text},
};

pub type View<'a> = Element<'a, Message>;

pub const INK: Color = color!(0x0d1d2a, 0.94);
pub const EDGE: Color = color!(0x3a515e);
pub const TILE: Color = color!(0x1c3142);
pub const WHITE: Color = color!(0xf3f8fa);
pub const MUTED: Color = color!(0xb3c8d4);
pub const MINT: Color = color!(0x64f0cb);
pub const AMBER: Color = color!(0xffc471);
pub const BEAM: Color = color!(0x70dcff);
pub const CORAL: Color = color!(0xff8c78);
pub const DARK: Color = color!(0x0b2027);

pub fn box_style(bg: Color, edge: Color, radius: f32) -> container::Style {
    container::Style {
        background: Some(bg.into()),
        border: border::rounded(radius).width(1).color(edge),
        ..Default::default()
    }
}

pub fn surface(_: &Theme) -> container::Style {
    container::Style {
        shadow: Shadow {
            color: color!(0x051322, 0.20),
            offset: Vector::new(0., 4.),
            blur_radius: 14.,
        },
        ..box_style(INK, color!(0xabcddd, 0.23), 12.)
    }
}

pub fn modal<'a>(body: impl Into<View<'a>>, width: f32) -> View<'a> {
    container(
        container(body)
            .width(width)
            .padding([22, 24])
            .style(|_| container::Style {
                shadow: Shadow {
                    color: color!(0x010b14, 0.40),
                    offset: Vector::new(0., 14.),
                    blur_radius: 36.,
                },
                ..box_style(color!(0x10202e, 0.985), color!(0x496172), 18.)
            }),
    )
    .center(Fill)
    .style(|_| container::background(color!(0x03121f, 0.56)))
    .into()
}

pub fn control(
    status: button::Status,
    selected: bool,
    focused: bool,
    accent: Color,
) -> button::Style {
    let hover = focused || matches!(status, button::Status::Hovered | button::Status::Pressed);
    let bg = match (status, selected, hover) {
        (button::Status::Pressed, ..) => color!(0x35586a),
        (_, true, true) => color!(0x22504f),
        (_, true, _) => color!(0x173f41),
        (_, _, true) => color!(0x294357),
        _ => TILE,
    };
    let line = if selected {
        accent
    } else if hover {
        color!(0x9db9c9)
    } else {
        color!(0x304756)
    };
    button::Style {
        background: Some(bg.into()),
        border: border::rounded(9)
            .width(if selected { 1.7 } else { 1. })
            .color(line),
        text_color: if selected { accent } else { WHITE },
        ..Default::default()
    }
}

pub fn primary(_: &Theme, status: button::Status) -> button::Style {
    let fill = match status {
        button::Status::Pressed => BEAM,
        button::Status::Hovered => WHITE,
        _ => MINT,
    };
    button::Style {
        background: Some(fill.into()),
        text_color: DARK,
        border: border::rounded(9),
        ..button::Style::default()
    }
}

pub fn label<'a>(s: impl Into<std::borrow::Cow<'a, str>>, size: f32, color: Color) -> View<'a> {
    text(s.into()).size(size).color(color).into()
}

pub fn key<'a>(name: &'a str) -> View<'a> {
    container(label(name, 13., WHITE))
        .padding([2, 6])
        .align_x(Center)
        .style(|_| box_style(color!(0x304656), color!(0x506574), 5.))
        .into()
}

pub fn hint<'a>(button: &'a str, action: &'a str) -> View<'a> {
    row![key(button), label(action, 14., WHITE)]
        .spacing(6)
        .align_y(Center)
        .into()
}

pub fn tag<'a>(s: impl Into<std::borrow::Cow<'a, str>>, tint: Color) -> View<'a> {
    container(label(s, 14., tint))
        .padding([4, 9])
        .style(move |_| box_style(tint.scale_alpha(0.12), Color::TRANSPARENT, 6.))
        .into()
}

pub fn rule<'a>() -> View<'a> {
    container(space())
        .width(Fill)
        .height(1)
        .style(|_| container::background(EDGE.scale_alpha(0.75)))
        .into()
}

pub fn pair<'a>(
    title: &'a str,
    value: impl Into<std::borrow::Cow<'a, str>>,
    tint: Color,
) -> View<'a> {
    row![
        label(title, 14., MUTED),
        space().width(Fill),
        label(value, 14., tint)
    ]
    .spacing(6)
    .align_y(Center)
    .into()
}
