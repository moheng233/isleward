use super::style::*;
use super::*;
use iced::{
    Center, Fill,
    widget::{button, column, container, progress_bar, row, space, stack},
};
use marks::{Icon, Reticle};

type Hint = (&'static str, &'static str);

pub(super) fn shortcuts(b: &State) -> &'static [Hint] {
    const SCROLL: Hint = ("滚轮", "切换工具");
    const RELEASE: Hint = ("Esc", "释放鼠标");
    const SAMPLE: Hint = ("左键", "吸取");
    const LIBRARY: Hint = ("按住 Tab", "建造库");
    const PLACE: Hint = ("F", "返回放置");
    const REMOVE: Hint = ("F", "拆除");
    const PLANE: Hint = ("V", "切换平面");
    const CANCEL: Hint = ("左键", "取消");
    const DISTANCE: Hint = ("滚轮", "调距");
    const ROTATE: Hint = ("按住 R", "旋转");
    const LOCK: Hint = ("G", "原位锁定");
    match b.tool {
        Tool::Hand if b.flying => &[
            ("空格", "上升"),
            ("Ctrl", "下降"),
            ("Shift", "加速"),
            ("双击空格", "退出飞行"),
            SCROLL,
            RELEASE,
        ],
        Tool::Hand if b.navigation.is_some_and(|n| n.aiming.is_some()) => &[
            ("右键", "瞄准航标传送"),
            ("F", "标记航标"),
            ("双击空格", "飞行"),
            SCROLL,
            RELEASE,
        ],
        Tool::Hand if b.helm.is_some() => &[("WASD", "移动"), ("B", "改装"), SCROLL, RELEASE],
        Tool::Hand if b.navigation.is_some() => &[
            ("", "站上圆台传送"),
            ("双击空格", "飞行"),
            ("空格", "跳跃"),
            ("T", "种树或移除"),
            SCROLL,
            RELEASE,
        ],
        Tool::Hand if b.player => &[
            ("空格", "跳跃"),
            ("双击空格", "飞行"),
            ("H", "林岛"),
            ("T", "种树或移除"),
            SCROLL,
            RELEASE,
        ],
        Tool::Hand if b.forest => &[
            ("H", "林岛"),
            ("T", "种树或移除"),
            SCROLL,
            ("R", "复位"),
            RELEASE,
        ],
        Tool::Hand => &[
            SCROLL,
            ("O", "环境光遮蔽"),
            ("L", "线框"),
            ("R", "复位"),
            RELEASE,
        ],
        Tool::Build if b.part_pressed && b.removing => {
            &[("松开右键", "拆除整件"), ("移开或左键", "取消")]
        }
        Tool::Build if b.part_pressed => &[("松开右键", "放置部件"), ("移开或左键", "取消")],
        Tool::Build if b.dragging && b.removing => {
            &[("松开右键", "拆除"), ("滚轮", "调深度"), PLANE, CANCEL]
        }
        Tool::Build if b.dragging => &[("松开右键", "放置"), ("滚轮", "调厚度"), PLANE, CANCEL],
        Tool::Build => match (b.removing, b.target) {
            (true, Some(BuildItem::Part)) => &[("右键", "单击拆除整件"), SAMPLE, PLACE, LIBRARY],
            (false, Some(BuildItem::Part)) if b.part == Some(fittings::Kind::Oak) => {
                &[("右键", "种树"), SAMPLE, REMOVE, LIBRARY]
            }
            (false, Some(BuildItem::Part)) => {
                &[("右键", "放置部件"), ("R", "旋转"), SAMPLE, REMOVE, LIBRARY]
            }
            (true, Some(BuildItem::Voxel)) => &[
                ("右键", "拆除体素"),
                ("右键拖动", "框选"),
                SAMPLE,
                PLACE,
                LIBRARY,
            ],
            (false, Some(BuildItem::Voxel)) => &[
                ("右键", "放置体素"),
                ("右键拖动", "框选"),
                SAMPLE,
                REMOVE,
                LIBRARY,
            ],
            (_, None) => &[("", "瞄准体素或部件"), SAMPLE, PLACE, LIBRARY],
        },
        Tool::Gravity => match b.sight {
            Some(Sight::Copying { .. }) => &[
                ("右键", "放置副本"),
                DISTANCE,
                ROTATE,
                ("左键或 F", "结束复制"),
            ],
            Some(Sight::Deleting { .. }) => {
                &[("按住 X", "保持抓取并删除"), ("松开 X 或右键", "取消")]
            }
            Some(Sight::Locked { .. }) => {
                &[("G", "解除锁定"), ("F", "复制实体"), SCROLL, ("Q", "收起")]
            }
            Some(Sight::Holding { .. }) => &[
                ("松开右键", "放下"),
                DISTANCE,
                ROTATE,
                LOCK,
                ("左键", "发射"),
                ("长按 X", "删除整件"),
            ],
            Some(Sight::Pending) => &[("按住右键", "抓取实体"), LOCK, ("松开右键", "取消")],
            _ => &[
                ("按住右键", "抓取"),
                ("左键", "推射"),
                LOCK,
                ("F", "复制实体"),
                SCROLL,
                ("Q", "收起"),
            ],
        },
        Tool::Weld if b.weld.is_some() => &[
            ("右键", "确认焊接"),
            ("R", "绕目标面旋转 90°"),
            ("左键", "取消选面"),
            ("E", "收起"),
        ],
        Tool::Weld => &[("右键", "选择独立结构的体素面"), SCROLL, ("E", "收起")],
    }
}

fn utilities<'a>(meter: bool, inspector: bool) -> View<'a> {
    let item = |id, shortcut, caption, active, message| {
        let action = button(container(hint(shortcut, caption)).center(Fill))
            .height(38)
            .width(Fill)
            .padding(0)
            .style(move |_, st| control(st, active, false, MINT))
            .on_press(message);
        container(action).width(Fill).id(id)
    };
    row![
        item(
            "hud/inspector",
            "Shift + P",
            "观察器",
            inspector,
            Message::OpenInspector
        ),
        item("hud/meter", "F3", "性能", meter, Message::ToggleMeter)
    ]
    .spacing(8)
    .width(286)
    .into()
}

fn meter<'a>(reading: Reading, captured: bool) -> View<'a> {
    let pulse = Icon::Pulse.draw(19., MINT);
    let shortcut = if captured { key("F3") } else { space().into() };
    let body = match reading {
        Reading::Sampling => column![
            row![
                pulse,
                label("正在采样帧率", 14., MUTED),
                space().width(Fill),
                shortcut
            ]
            .align_y(Center)
            .spacing(8)
        ],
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
            let header = row![
                pulse,
                label(format!("{fps:.0}"), 18., WHITE),
                label("FPS", 12., MUTED),
                space().width(Fill),
                label(format!("{ups:.0}"), 18., WHITE),
                label("UPS", 12., MUTED),
                shortcut
            ]
            .spacing(6)
            .align_y(Center);
            column![
                header,
                rule(),
                pair("平均帧时", format!("{mean_ms:.2} ms"), WHITE),
                pair("最慢帧", format!("{worst_ms:.2} ms"), WHITE),
                pair("渲染提交", format!("{render_ms:.2} ms"), WHITE),
                pair("三角形", triangles.to_string(), WHITE),
                pair("几何内存", geometry, WHITE),
            ]
            .spacing(5)
        }
    };
    container(body)
        .padding([10, 15])
        .width(if captured { 262 } else { 286 })
        .style(surface)
        .id("hud/performance")
        .into()
}

fn brand<'a>(s: &State) -> View<'a> {
    let mode = if s.flying {
        "飞行中"
    } else if s.player {
        "玩家视角"
    } else {
        "自由相机"
    };
    let name = match s.navigation {
        None => "体素工坊",
        Some(nav) => nav.current.map_or("工坊空域", |i| platforms::SITES[i].name),
    };
    let mut bar = row![
        Icon::Island.draw(22., MINT),
        label(name, 18., WHITE),
        tag(mode, MINT)
    ]
    .align_y(Center)
    .spacing(12);
    if s.active != 0 {
        bar = bar.push(tag(format!("施工中  {}", s.active), AMBER));
    }
    if let Some(nav) = s.navigation {
        if nav.on_pad {
            bar = bar.push(tag(
                if s.tool == Tool::Hand {
                    "传送台"
                } else {
                    "空手传送"
                },
                BEAM,
            ));
        }
        let mut info = column![bar].spacing(9);
        if let Some(b) = nav.bearing {
            let direction = if b.turn.abs() < 5. {
                "正前方".to_string()
            } else if b.turn < 0. {
                format!("左转 {:.0}°", -b.turn)
            } else {
                format!("右转 {:.0}°", b.turn)
            };
            let climb = if b.climb.abs() < 1. {
                "同高度".to_string()
            } else if b.climb > 0. {
                format!("上升 {:.0} m", b.climb)
            } else {
                format!("下降 {:.0} m", -b.climb)
            };
            info = info
                .push(
                    row![
                        Icon::Target.draw(18., BEAM),
                        label(platforms::SITES[b.target].name, 16., BEAM),
                        label(format!("{:.0} m", b.meters), 16., WHITE),
                        label(direction, 15., WHITE),
                        label(climb, 15., WHITE),
                    ]
                    .spacing(10)
                    .align_y(Center),
                )
                .push(hint("Backspace", "取消标记"));
        } else if let Some(hint) = nav.hint {
            info = info.push(label(hint, 14., MUTED));
        }
        return container(info)
            .padding([10, 14])
            .max_width(372)
            .style(surface)
            .into();
    }
    container(bar).padding([10, 14]).style(surface).into()
}

fn gear<'a>(s: &State, art: &'a art::Art) -> View<'a> {
    let mut dock = row![].spacing(6);
    for (tool, icon, caption, shortcut) in [
        (Tool::Hand, Icon::Hand, "空手", None),
        (Tool::Build, Icon::Cube, "建造", Some("B")),
        (Tool::Gravity, Icon::Magnet, "引力", Some("Q")),
        (
            Tool::Weld,
            Icon::Weld,
            "焊接",
            (s.rotor_target.is_none()
                && !matches!(s.helm, Some(helm::Display::Aboard { aimed: true })))
            .then_some("E"),
        ),
    ] {
        if !s.physical_tools && matches!(tool, Tool::Gravity | Tool::Weld) {
            continue;
        }
        let selected = s.tool == tool;
        let tint = if selected { MINT } else { MUTED };
        let icon = match (tool, s.equipped, s.part) {
            (Tool::Build, BuildItem::Part, Some(kind)) => art.part(kind, 34.).into(),
            (Tool::Build, _, _) => art
                .voxel(
                    s.form.state(s.orientation).geometry(),
                    MATERIALS[s.material].0.slot,
                    34.,
                )
                .into(),
            _ => icon.draw(22., tint),
        };
        let mut content = row![
            icon,
            label(caption, 16., if selected { MINT } else { WHITE })
        ]
        .align_y(Center)
        .spacing(10);
        if let Some(k) = shortcut {
            content = content.push(key(k));
        }
        let entry = button(container(content).center(Fill))
            .width(if shortcut.is_some() { 134 } else { 104 })
            .height(48)
            .padding(0)
            .on_press_maybe((!s.captured).then_some(Message::Equip(tool)))
            .style(move |_, status| control(status, selected, false, MINT));
        dock = dock.push(container(entry).id(format!("equip/{tool:?}")));
    }
    container(dock)
        .padding(7)
        .style(surface)
        .id("hud/dock")
        .into()
}

fn help<'a>(s: &State) -> View<'a> {
    let mut line = row![].align_y(Center).spacing(16);
    for &(binding, action) in shortcuts(s) {
        line = line.push(if binding.is_empty() {
            label(action, 14., WHITE)
        } else {
            hint(binding, action)
        });
    }
    container(line).padding([8, 14]).style(surface).into()
}

fn enter<'a>(s: &State) -> View<'a> {
    let instructions = if s.player && !s.flying {
        row![
            hint("WASD", "移动"),
            hint("空格", "跳跃"),
            hint("双击空格", "飞行")
        ]
    } else {
        row![
            hint("WASD", "移动"),
            hint("空格", "上升"),
            hint("Ctrl", "下降"),
            hint("Shift", "加速")
        ]
    };
    let caption = if s.player {
        "进入工坊"
    } else {
        "操控自由相机"
    };
    let cta = button(
        row![Icon::Mouse.draw(22., DARK), label(caption, 18., DARK)]
            .align_y(Center)
            .spacing(9),
    )
    .padding([10, 21])
    .on_press(Message::Resume)
    .style(primary);
    let library = button(
        row![
            Icon::Cube.draw(21., MINT),
            label("建造库", 17., WHITE),
            key("Tab")
        ]
        .align_y(Center)
        .spacing(10),
    )
    .padding([11, 18])
    .on_press(Message::Browse)
    .style(|_, st| control(st, false, false, MINT));
    let actions = row![
        container(cta).id("resume"),
        container(library).id("library/open")
    ]
    .spacing(10)
    .align_y(Center);
    let instruction = column![actions, instructions.align_y(Center).spacing(16)]
        .spacing(14)
        .align_x(Center);
    container(instruction)
        .padding([16, 22])
        .style(surface)
        .into()
}

fn voxel_info<'a>(s: &State, art: &'a art::Art) -> View<'a> {
    let (material, name) = &MATERIALS[s.material];
    let id = s.form.state(s.orientation);
    let symbol = Symbol::new(id, MaterialId(material.slot));
    let mut info = column![
        row![
            art.voxel(id.geometry(), material.slot, 54.),
            column![
                label(format!("{name} · {}", form_name(s.form)), 17., WHITE),
                label(format!("{:.3} kg / 格", mass_kg(symbol)), 14., MUTED)
            ]
            .spacing(3)
        ]
        .spacing(12)
        .align_y(Center)
    ]
    .spacing(7);
    if s.form != Form::Cube {
        info = info.push(
            row![
                label(pose_name(s.orientation), 14., WHITE),
                space().width(Fill),
                label(if s.fixed_base { "固定" } else { "自动" }, 14., MINT)
            ]
            .align_y(Center),
        );
        info = info.push(label("R 旋转    X 换底面    G 自动", 14., MUTED));
    }
    info.into()
}

fn details<'a>(s: &State, art: &'a art::Art) -> Option<View<'a>> {
    let mut info = column![].spacing(9);
    if s.tool == Tool::Build {
        if s.removing {
            info = info.push(tag(
                match s.target {
                    Some(BuildItem::Part) => "拆除 · 整件",
                    Some(BuildItem::Voxel) => "拆除 · 体素",
                    None => "拆除模式",
                },
                CORAL,
            ));
        } else if let (BuildItem::Part, Some(k)) = (s.equipped, s.part) {
            info = info.push(
                row![
                    art.part(k, 52.),
                    column![
                        label(k.name(), 17., WHITE),
                        label(k.description(), 13., MUTED)
                    ]
                    .spacing(5)
                ]
                .align_y(Center)
                .spacing(10),
            );
            if k != fittings::Kind::Oak {
                info = info.push(pair("转角", format!("{}°", angle(s.spin)), MINT));
            }
        } else {
            info = info.push(voxel_info(s, art));
        }
        if s.target == Some(BuildItem::Voxel) {
            info = info.push(rule()).push(
                row![key("V"), label(s.plane, 14., WHITE)]
                    .spacing(8)
                    .align_y(Center),
            );
        }
    }
    if let Some(sample) = s.sample {
        let name = MATERIALS[sample.material].1;
        if s.tool == Tool::Build {
            info = info.push(rule());
        }
        let title = row![
            Icon::Target.draw(16., MUTED),
            label(format!("{name} · {}", form_name(sample.form)), 14., WHITE),
            space().width(Fill),
            label(format!("{:.3} kg", mass_kg(sample.symbol)), 14., MUTED)
        ]
        .spacing(7)
        .align_y(Center);
        info = info.push(title);
    }
    if let Some((turns, cells, parts)) = s.weld {
        info = info
            .push(tag("焊接 · 已选源面", AMBER))
            .push(pair("结构", format!("{cells} 格 · {parts} 件"), WHITE))
            .push(pair("转角", format!("{}°", u16::from(turns) * 90), MINT));
    }
    if s.tool != Tool::Build && s.sample.is_none() && s.weld.is_none() {
        return None;
    }
    Some(
        container(info)
            .width(262)
            .padding([12, 15])
            .style(surface)
            .id("hud/details")
            .into(),
    )
}

fn gravity<'a>(sight: &Sight) -> Option<View<'a>> {
    let (name, tint, values) = match *sight {
        Sight::Unavailable(_) => return None,
        Sight::Pending => ("正在抓取", AMBER, String::new()),
        Sight::Ready { mass, range } => ("可抓取", MINT, format!("{mass:.1} kg    {range:.2} m")),
        Sight::Locked { mass, range } => ("已锁定", AMBER, format!("{mass:.1} kg    {range:.2} m")),
        Sight::Holding {
            mass,
            range,
            distance,
            ..
        } => (
            "牵引中",
            BEAM,
            format!("{mass:.1} kg    距离 {range:.2} m    目标 {distance:.2} m"),
        ),
        Sight::Copying {
            mass,
            distance,
            blocked,
        } => (
            "复制",
            if blocked.is_some() { CORAL } else { MINT },
            format!("{mass:.1} kg    距离 {distance:.2} m"),
        ),
        Sight::Deleting {
            mass,
            progress,
            cells,
            parts,
        } => {
            let warning = row![
                label("删除整件", 17., CORAL),
                label(
                    format!("{cells} 格 · {parts} 件    {mass:.1} kg"),
                    15.,
                    WHITE
                ),
                label(format!("{:.0}%", progress * 100.), 15., CORAL)
            ]
            .align_y(Center)
            .spacing(18);
            let bar = progress_bar(0.0..=1., progress)
                .girth(6)
                .style(|_| progress_bar::Style {
                    background: TILE.into(),
                    bar: CORAL.into(),
                    border: iced::border::rounded(3),
                });
            return Some(
                container(column![warning, bar].spacing(10))
                    .padding([12, 16])
                    .width(400)
                    .style(surface)
                    .into(),
            );
        }
    };
    Some(
        container(
            row![label(name, 16., tint), label(values, 15., WHITE)]
                .align_y(Center)
                .spacing(14),
        )
        .padding([9, 15])
        .style(surface)
        .into(),
    )
}

fn aim<'a>(s: &State) -> View<'a> {
    let (lock, anchor) = match s.sight {
        Some(Sight::Holding { anchor, .. }) => (Some((BEAM, true)), anchor),
        Some(Sight::Ready { .. }) => (Some((MINT, false)), None),
        Some(Sight::Pending | Sight::Locked { .. }) => (Some((AMBER, false)), None),
        Some(Sight::Deleting { .. }) => (Some((CORAL, true)), None),
        Some(Sight::Copying { blocked, .. }) => (
            Some((if blocked.is_some() { CORAL } else { MINT }, true)),
            None,
        ),
        _ if s.navigation.and_then(|n| n.aiming?.target).is_some() => (Some((AMBER, false)), None),
        _ => (None, None),
    };
    Reticle {
        removing: s.tool == Tool::Build && s.removing,
        lock,
        anchor,
    }
    .view()
}

pub(super) fn view<'a>(
    s: &'a State,
    art: &'a art::Art,
    reading: Option<Reading>,
    inspection: Option<&'a inspector::Display>,
    size: iced::Size,
) -> View<'a> {
    if let Some(flight @ helm::Display::Flying { .. }) = s.helm {
        return flight::view(s, flight, reading.map(|r| meter(r, true)));
    }
    let mut left = column![brand(s)].spacing(10);
    let mut right = column![].align_x(iced::Right).spacing(10);
    if !s.captured {
        right = right.push(utilities(reading.is_some(), inspection.is_some()));
    }
    if let Some(r) = reading {
        right = right.push(meter(r, s.captured));
    }
    if let Some(i) = inspection {
        left = left.push(i.readout());
    }
    if let Some(info) = details(s, art) {
        if inspection.is_some() {
            right = right.push(info);
        } else {
            left = left.push(info);
        }
    }
    let top = row![left, space().width(Fill), right];
    let mut bottom = column![].spacing(10).align_x(Center);
    if let Some(sight) = &s.sight
        && let Some(info) = gravity(sight)
    {
        bottom = bottom.push(info);
    }
    if let Some(msg) = &s.message {
        let tint = if s.removing
            || matches!(
                s.sight,
                Some(Sight::Copying {
                    blocked: Some(_),
                    ..
                })
            ) {
            CORAL
        } else if s.dragging {
            MINT
        } else {
            AMBER
        };
        bottom = bottom.push(
            container(label(msg, 16., tint))
                .max_width(size.width * 0.74)
                .padding([9, 16])
                .style(surface),
        );
    }
    if let Some(axis) = s.rotor_target {
        bottom = bottom.push(super::motor::prompt(axis));
    } else if let Some(helm::Display::Aboard { aimed }) = s.helm {
        let prompt = if aimed {
            row![
                key("E"),
                label("接管剪云", 17., MINT),
                tag("手动试飞", BEAM)
            ]
        } else {
            row![
                label("剪云", 16., MINT),
                label("走到前窗，低头瞄准中央驾驶台", 15., WHITE)
            ]
        };
        bottom = bottom.push(
            container(prompt.align_y(Center).spacing(10))
                .padding([8, 14])
                .style(surface),
        );
    }
    if s.captured {
        bottom = bottom.push(help(s));
    } else {
        bottom = bottom.push(enter(s));
    }
    bottom = bottom.push(gear(s, art));
    let mut layers = stack![space().width(Fill).height(Fill)];
    if let Some(aiming) = s.navigation.and_then(|n| n.aiming) {
        for (i, anchor) in aiming.anchors.iter().enumerate() {
            let Some([u, v]) = anchor else { continue };
            let selected = aiming.target == Some(i);
            let title = platforms::SITES[i].name;
            let width = title.chars().count() as f32 * 15. + 22.;
            let x = u * size.width - width * 0.5;
            let y = v * size.height - 58.;
            if x < 0. || x + width > size.width || y < 0. {
                continue;
            }
            let (fg, bg, edge) = if selected {
                (DARK, AMBER, WHITE)
            } else {
                (WHITE, INK, MINT)
            };
            let caption = container(label(title, 15., fg))
                .width(width)
                .height(26)
                .align_x(Center)
                .align_y(Center)
                .style(move |_| box_style(bg, edge, 6.));
            layers = layers.push(container(caption).padding(iced::Padding::ZERO.left(x).top(y)));
        }
    }
    if s.captured {
        layers = layers.push(aim(s));
    }
    layers
        .push(container(top).width(Fill).padding(20))
        .push(
            container(bottom)
                .padding(20)
                .center_x(Fill)
                .align_bottom(Fill),
        )
        .into()
}
