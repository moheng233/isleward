use super::style::*;
use super::*;
use crate::logic::{RotorState, mechanisms::MAX_RPM};
use iced::{
    Center, Fill, Theme, border, color,
    widget::{button, column, container, row, slider, space, text},
};
use rotor::{EditSetting, MenuAction};

pub(super) fn prompt<'a>(axis: RotorState) -> View<'a> {
    let (status, tint) = supply(axis.powered);
    let line = row![
        key("E"),
        label("配置旋转轴", 16., MINT),
        tag(status, tint),
        label(format!("{:.1} rpm", axis.rpm), 15., WHITE),
    ]
    .spacing(10)
    .align_y(Center);
    container(line).padding([8, 14]).style(surface).into()
}

fn supply(powered: bool) -> (&'static str, iced::Color) {
    if powered {
        ("已通电", MINT)
    } else {
        ("已断电", MUTED)
    }
}

fn metric<'a>(caption: &'static str, amount: String, unit: &'static str) -> View<'a> {
    let quantity = row![label(amount, 21., WHITE), label(unit, 13., MUTED)]
        .align_y(iced::Bottom)
        .spacing(4);
    column![label(caption, 13., MUTED), quantity]
        .width(Fill)
        .spacing(3)
        .into()
}

fn choice<'a>(
    id: &'static str,
    caption: &'static str,
    setting: EditSetting,
    selected: bool,
) -> View<'a> {
    let item = button(container(text(caption).size(16)).center(Fill))
        .height(39)
        .width(Fill)
        .padding(0)
        .style(move |_, status| control(status, selected, false, MINT))
        .on_press(Message::Rotor(MenuAction::Edit(setting)));
    container(item).width(Fill).id(id).into()
}

fn rail(_: &Theme, status: slider::Status) -> slider::Style {
    slider::Style {
        rail: slider::Rail {
            backgrounds: (MINT.into(), EDGE.into()),
            width: 5.,
            border: border::rounded(3),
        },
        handle: slider::Handle {
            shape: slider::HandleShape::Circle { radius: 9. },
            background: if status == slider::Status::Active {
                MINT
            } else {
                WHITE
            }
            .into(),
            border_width: 2.,
            border_color: INK,
        },
    }
}

fn speed<'a>(menu: rotor::Settings) -> View<'a> {
    let header = row![
        label("目标转速", 16., WHITE),
        space().width(Fill),
        label(menu.target().to_string(), 24., MINT),
        label("rpm", 15., MUTED),
    ]
    .align_y(Center)
    .spacing(6);
    let slide = slider(0..=MAX_RPM, menu.speed, |speed| {
        Message::Rotor(MenuAction::Edit(EditSetting::Speed(speed)))
    })
    .style(rail)
    .height(36.);
    let step = |id, caption, delta| {
        container(choice(id, caption, EditSetting::Adjust(delta), false)).width(42)
    };
    let adjust = row![
        step("rotor/minus", "−", -1),
        container(slide).width(Fill).id("rotor/speed"),
        step("rotor/plus", "+", 1),
    ]
    .spacing(12)
    .align_y(Center);
    let range = row![
        label("0", 13., MUTED),
        space().width(Fill),
        label(MAX_RPM.to_string(), 13., MUTED),
    ]
    .padding([0, 57]);
    column![header, adjust, range].spacing(4).into()
}

pub(super) fn view(menu: rotor::Settings, art: &art::Art, width: f32) -> View<'_> {
    use EditSetting::{Power, Reverse};
    let axis = menu.live;
    let (status, tint) = if menu.command().is_some() {
        ("待应用", AMBER)
    } else {
        supply(axis.powered)
    };
    let heading = row![
        container(art.part(fittings::Kind::Rotor, 54.)).style(|_| box_style(TILE, EDGE, 10.)),
        label("旋转轴设置", 23., WHITE),
        space().width(Fill),
        tag(status, tint),
    ]
    .spacing(13)
    .align_y(Center);
    let metrics = row![
        metric("实际转速", format!("{:.1}", axis.rpm), "rpm"),
        metric("功率", format!("{:.1}", axis.power_w), "W"),
        metric("轴载", format!("{:.1}", axis.load_n), "N"),
    ]
    .spacing(8)
    .padding([12, 16]);
    let option = |caption, a, b| {
        row![container(label(caption, 16., WHITE)).width(87), a, b]
            .align_y(Center)
            .spacing(9)
    };
    let power = option(
        "马达供电",
        choice("rotor/on", "通电", Power(true), menu.powered),
        choice("rotor/off", "断电", Power(false), !menu.powered),
    );
    let direction = option(
        "旋转方向",
        choice("rotor/forward", "正转", Reverse(false), !menu.reverse),
        choice("rotor/reverse", "反转", Reverse(true), menu.reverse),
    );
    let info = if menu.queue_full {
        label("操作队列已满，请重新应用。", 14., CORAL)
    } else if !menu.powered {
        label("断电后可自由转动，目标转速会保留。", 14., MUTED)
    } else if menu.speed == 0 {
        label("通电且目标为零时，马达会主动制动。", 14., AMBER)
    } else {
        label("马达会逐步调速，实际转速受负载影响。", 14., MUTED)
    };
    let cancel = button(
        container(
            row![key("Esc"), text("取消").size(16)]
                .align_y(Center)
                .spacing(8),
        )
        .center(Fill),
    )
    .on_press(Message::Rotor(MenuAction::Cancel))
    .style(|_, status| control(status, false, false, MINT))
    .width(Fill)
    .height(43);
    let apply = button(container(text("应用设置").size(16)).center(Fill))
        .on_press(Message::Rotor(MenuAction::Apply))
        .style(primary)
        .width(Fill)
        .height(43);
    let footer = row![
        container(cancel).width(Fill).id("rotor/cancel"),
        container(apply).width(Fill).id("rotor/apply"),
    ]
    .spacing(10);
    let body = column![
        heading,
        container(metrics).style(|_| box_style(color!(0x0b1926), EDGE, 10.)),
        power,
        direction,
        speed(menu),
        info,
        rule(),
        footer,
    ]
    .spacing(17);
    if width < 980. {
        return modal(body, 448.);
    }
    container(container(body).padding(24).width(448).style(surface))
        .padding(28)
        .align_right(Fill)
        .center_y(Fill)
        .style(|_| container::background(color!(0x03121f, 0.38)))
        .into()
}
