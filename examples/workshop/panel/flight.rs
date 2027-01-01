use super::style::*;
use super::*;
use iced::{
    Center, Fill,
    widget::{button, column, container, row, space, stack},
};

pub(super) fn view<'a>(s: &'a State, flight: helm::Display, meter: Option<View<'a>>) -> View<'a> {
    let helm::Display::Flying {
        outside,
        height,
        speed,
        lift,
        heading,
        pitch,
        thrust,
        input,
        sight,
        powered,
        landed,
        ramp,
    } = flight
    else {
        unreachable!()
    };
    let (mode, color) = if !powered {
        if landed {
            ("已停稳", MINT)
        } else {
            ("接地中", AMBER)
        }
    } else if input.brake && speed > 0.1 || input.forward < 0 && speed > 10. {
        ("制动", AMBER)
    } else if input.boost && input.forward > 0 && !input.brake {
        ("加力", BEAM)
    } else if input.forward == 0 && speed > 7. {
        ("滑行", MINT)
    } else if lift > 0.1 {
        ("爬升", BEAM)
    } else if lift < -0.1 {
        ("下降", AMBER)
    } else if speed < 0.1 {
        ("悬停", MINT)
    } else {
        ("巡航", MINT)
    };
    let (ladder, tint) = if ramp.blocked {
        ("登船梯受阻", CORAL)
    } else if ramp.deployed() {
        ("登船梯已放下", BEAM)
    } else if ramp.stowed() {
        ("登船梯已收起", MINT)
    } else if ramp.stow {
        ("登船梯收起中", AMBER)
    } else {
        ("登船梯放下中", AMBER)
    };
    let instruments = column![
        row![
            label("剪云", 20., WHITE),
            tag("试飞", BEAM),
            space().width(Fill),
            tag(mode, color)
        ]
        .align_y(Center)
        .spacing(9),
        rule(),
        pair("航向", format!("{heading:03}°"), WHITE),
        pair(
            "俯仰",
            format!("{:+.0}°", if pitch.abs() < 0.5 { 0. } else { pitch }),
            WHITE
        ),
        pair("水平速度", format!("{speed:.1} m/s"), WHITE),
        pair(
            "升降速度",
            format!("{:+.1} m/s", if lift.abs() < 0.05 { 0. } else { lift }),
            color
        ),
        pair("世界高度", format!("{height:.1} m"), WHITE),
        pair("推力", format!("{thrust:.0} kN"), WHITE),
        rule(),
        pair(
            ladder,
            format!("{:.0}°", ramp.angle.to_degrees().max(0.)),
            tint
        ),
    ]
    .spacing(6);
    let mut top = row![
        container(instruments)
            .width(215)
            .padding([12, 16])
            .style(surface),
        space().width(Fill)
    ];
    if let Some(meter) = meter {
        top = top.push(meter);
    }
    let mut bottom = column![].align_x(Center).spacing(8);
    if let Some(message) = &s.message {
        bottom = bottom.push(
            container(label(message, 15., AMBER))
                .padding([8, 15])
                .style(surface),
        );
    }
    if s.captured {
        let view = if outside {
            "舱内视角"
        } else {
            "跟随视角"
        };
        let commands = if powered {
            row![
                hint("空格", "上升"),
                hint("Ctrl", "下降着陆"),
                hint("Shift + W", "加力"),
                hint("X", "制动"),
                hint("V", view),
                hint("R", "改平")
            ]
        } else {
            let step = if ramp.stowed() {
                "起飞"
            } else {
                "收梯后起飞"
            };
            row![
                hint("G", if ramp.stow { "放梯" } else { "收梯" }),
                hint("空格", step),
                hint("V", view),
                hint("E", "退出驾驶")
            ]
        };
        if powered {
            let course = row![
                hint("鼠标", "转向俯仰"),
                hint("右键", "观察"),
                hint("W / S", "推进倒车"),
                hint("A / D", "转向"),
                hint("Z / C", "横移")
            ]
            .align_y(Center)
            .spacing(12);
            bottom = bottom.push(container(course).padding([8, 16]).style(surface));
        }
        bottom = bottom.push(
            container(commands.align_y(Center).spacing(14))
                .padding([10, 16])
                .style(surface),
        );
    } else {
        bottom = bottom.push(
            button(label("继续驾驶", 17., DARK))
                .on_press(Message::Resume)
                .padding([10, 20])
                .style(primary),
        );
    }
    stack![
        marks::flight_sight(sight),
        container(top).padding(20).width(Fill),
        container(bottom)
            .padding(20)
            .center_x(Fill)
            .align_bottom(Fill)
    ]
    .into()
}
