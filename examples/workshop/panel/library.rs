use super::{marks::Icon, style::*, *};
use iced::{
    Center, Fill, color,
    widget::{button, column, container, mouse_area, row, space},
};

pub(super) const MATERIAL_COLUMNS: usize = Form::ALL.len();
const CABIN_START: usize = fittings::Kind::Helm as usize;

fn neighbor(page: BuildItem, from: Choice, key: KeyCode) -> Choice {
    use Choice::*;
    use KeyCode::{ArrowDown, ArrowLeft, ArrowRight, ArrowUp};
    let step = |index: usize, n: usize| match key {
        ArrowLeft => (index + n - 1) % n,
        ArrowRight => (index + 1) % n,
        _ => index,
    };
    let last_row = (MATERIALS.len() - 1) / MATERIAL_COLUMNS * MATERIAL_COLUMNS;
    let width = |row| MATERIAL_COLUMNS.min(MATERIALS.len() - row);
    let nearest = |col, from, to| (2 * col + 1) * to / (2 * from);
    match from {
        Material(i) => {
            let col = i % MATERIAL_COLUMNS;
            let row = i - col;
            let count = width(row);
            let material = |start| Material(start + nearest(col, count, width(start)));
            match key {
                ArrowUp if row > 0 => material(row - MATERIAL_COLUMNS),
                ArrowDown if row < last_row => material(row + MATERIAL_COLUMNS),
                ArrowDown | ArrowUp => Shape(Form::ALL[nearest(col, count, Form::ALL.len())]),
                _ => Material(row + step(col, count)),
            }
        }
        Shape(form) => {
            let i = Form::ALL.iter().position(|&f| f == form).unwrap();
            let material = |start| Material(start + nearest(i, Form::ALL.len(), width(start)));
            match key {
                ArrowUp => material(last_row),
                ArrowDown => material(0),
                _ => Shape(Form::ALL[step(i, Form::ALL.len())]),
            }
        }
        Part(kind) => {
            let list = fittings::Kind::ALL;
            let i = kind as usize;
            let (row, count, other) = if i < CABIN_START {
                (0, CABIN_START, CABIN_START)
            } else {
                (CABIN_START, list.len() - CABIN_START, 0)
            };
            let next = match key {
                ArrowUp | ArrowDown => other + nearest(i - row, count, list.len() - count),
                _ => row + step(i - row, count),
            };
            Part(list[next])
        }
        Tab(_) if page == BuildItem::Voxel => Material(0),
        Tab(_) => Part(fittings::Kind::ALL[0]),
    }
}

#[test]
fn glass_is_reachable_in_the_partial_last_row() {
    use Choice::{Material, Shape};
    use KeyCode::{ArrowDown, ArrowLeft, ArrowRight, ArrowUp};
    let next = |choice, key| neighbor(BuildItem::Voxel, choice, key);
    assert_eq!(MATERIALS[6].0.slot, isleward_logic::material::GLASS);
    assert_eq!(next(Material(5), ArrowRight), Material(6));
    assert_eq!(next(Material(6), ArrowRight), Material(4));
    assert_eq!(next(Material(4), ArrowLeft), Material(6));
    assert_eq!(next(Material(3), ArrowDown), Material(6));
    assert_eq!(next(Material(6), ArrowUp), Material(3));
    assert_eq!(next(Material(6), ArrowDown), Shape(Form::Inner));
    assert_eq!(next(Shape(Form::Inner), ArrowUp), Material(6));
    assert_eq!(next(Shape(Form::Inner), ArrowDown), Material(3));
}

#[test]
fn part_selection_wraps_through_the_rotor_in_both_directions() {
    use fittings::Kind::{Cargo, Oak, Rotor};
    let next = |kind, key| neighbor(BuildItem::Part, Choice::Part(kind), key);
    assert_eq!(next(Oak, KeyCode::ArrowRight), Choice::Part(Rotor));
    assert_eq!(next(Rotor, KeyCode::ArrowRight), Choice::Part(Cargo));
    assert_eq!(next(Cargo, KeyCode::ArrowLeft), Choice::Part(Rotor));
    assert_eq!(next(Rotor, KeyCode::ArrowLeft), Choice::Part(Oak));
}

#[test]
fn cabin_parts_are_reachable_by_keyboard() {
    use fittings::Kind::{self, Cargo, Helm, Rotor, Workbench};
    let mut cursor = Choice::Part(Cargo);
    let mut step = |key| {
        cursor = neighbor(BuildItem::Part, cursor, key);
        cursor
    };
    assert_eq!(step(KeyCode::ArrowDown), Choice::Part(Helm));
    assert_eq!(step(KeyCode::ArrowLeft), Choice::Part(Workbench));
    for &kind in &Kind::ALL[CABIN_START..] {
        assert_eq!(step(KeyCode::ArrowRight), Choice::Part(kind));
    }
    assert_eq!(step(KeyCode::ArrowUp), Choice::Part(Rotor));
}

impl Workshop {
    pub(super) fn close_browser(&mut self) -> GameResult {
        self.library = None;
        self.refresh_overlay()
    }

    pub(in crate::workshop) fn library_key(
        &mut self,
        menu: Library,
        key: KeyCode,
    ) -> GameResult<bool> {
        use KeyCode::*;
        let Some(ui) = &mut self.panel else {
            return Ok(false);
        };
        let page = menu.page();
        let current = ui.program.focus.unwrap_or(match page {
            BuildItem::Voxel => Choice::Material(self.brush.material),
            BuildItem::Part => Choice::Part(self.parts.selected),
        });
        let choice = match key {
            Tab | Escape if matches!(menu, Library::Browser(_)) => {
                self.close_browser()?;
                return Ok(true);
            }
            ArrowLeft | ArrowRight | ArrowUp | ArrowDown => {
                ui.program.focus = Some(neighbor(page, current, key));
                return Ok(true);
            }
            Space if matches!(menu, Library::Browser(_)) => {
                self.begin_placement()?;
                return Ok(true);
            }
            Enter | NumpadEnter => current,
            Digit1 if self.catalog.is_some() => Choice::Tab(BuildItem::Voxel),
            Digit2 if self.catalog.is_some() => Choice::Tab(BuildItem::Part),
            _ => return Ok(false),
        };
        self.select(menu, choice)?;
        Ok(true)
    }
}

fn tile<'a>(
    choice: Choice,
    selected: bool,
    over: Option<Choice>,
    body: View<'a>,
    height: f32,
) -> View<'a> {
    let focus = over == Some(choice);
    let action = button(container(body).center(Fill))
        .padding(0)
        .height(height)
        .width(Fill)
        .style(move |_, status| control(status, selected, focus, MINT))
        .on_press(Message::Choose(choice));
    let body = container(action).width(Fill).id(choice.id());
    if matches!(choice, Choice::Tab(_)) {
        return body.into();
    }
    mouse_area(body)
        .on_move(move |_| Message::Hover(choice))
        .into()
}

fn header<'a>(s: &State, menu: Library, over: Option<Choice>) -> View<'a> {
    let mut bar = row![
        Icon::Island.draw(26., MINT),
        label("建造库", 24., WHITE),
        space().width(Fill)
    ]
    .align_y(Center)
    .spacing(12);
    if s.part.is_some() {
        let mut tabs = row![].spacing(6);
        for (p, key, name) in [
            (BuildItem::Voxel, "1", "体素"),
            (BuildItem::Part, "2", "部件"),
        ] {
            tabs = tabs.push(tile(
                Choice::Tab(p),
                menu.page() == p,
                over,
                hint(key, name),
                40.,
            ));
        }
        bar = bar.push(tabs.width(214)).push(space().width(Fill));
    }
    let leave = match menu {
        Library::Quick(_) => hint("Tab", "松开返回"),
        Library::Browser(_) => container(
            button(hint("Esc", "返回"))
                .padding([9, 12])
                .on_press(Message::CloseLibrary)
                .style(|_, st| control(st, false, false, MINT)),
        )
        .id("library/back")
        .into(),
    };
    bar.push(leave).into()
}

fn checked<'a>(selected: bool) -> View<'a> {
    if selected {
        Icon::Check.draw(16., MINT)
    } else {
        space().width(16).into()
    }
}

pub(super) fn warm_up(art: &art::Art) -> View<'static> {
    let mut parts = row![].align_y(Center);
    for kind in fittings::Kind::ALL {
        parts = parts
            .push(art.part(kind, 32.))
            .push(label(kind.name(), 19., WHITE));
    }
    column![material_cards(art, None, None), parts].into()
}

fn material_cards(art: &art::Art, selected: Option<usize>, over: Option<Choice>) -> View<'static> {
    let mut grid = column![label("材质", 16., MUTED)].spacing(10);
    for (group, materials) in MATERIALS.chunks(MATERIAL_COLUMNS).enumerate() {
        let mut cards = row![].spacing(10);
        for (column, (m, name)) in materials.iter().enumerate() {
            let i = group * MATERIAL_COLUMNS + column;
            let chosen = selected == Some(i);
            let cube = art.voxel(StateId::CUBE.geometry(), m.slot, 52.);
            let title = row![label(*name, 17., WHITE), checked(chosen)]
                .align_y(Center)
                .spacing(5);
            let detail = column![
                title,
                label(
                    format!("{:.0} kg/m³", density(MaterialId(m.slot))),
                    13.,
                    MUTED
                )
            ]
            .spacing(5);
            let content = row![cube, detail].spacing(6).align_y(Center);
            cards = cards.push(tile(Choice::Material(i), chosen, over, content.into(), 88.));
        }
        grid = grid.push(cards);
    }
    grid.into()
}

fn materials<'a>(s: &State, art: &'a art::Art, over: Option<Choice>) -> View<'a> {
    let selected = (s.equipped == BuildItem::Voxel).then_some(s.material);
    let grid = column![material_cards(art, selected, over)].spacing(10);
    let mut shapes = row![].spacing(10);
    for form in Form::ALL {
        let selected = s.form == form && s.equipped == BuildItem::Voxel;
        let icon = art.voxel(
            form.state(s.orientation).geometry(),
            MATERIALS[s.material].0.slot,
            72.,
        );
        let title = row![
            label(form_name(form), 16., if selected { MINT } else { WHITE }),
            checked(selected)
        ]
        .spacing(4)
        .align_y(Center);
        let body = column![icon, title].align_x(Center).spacing(6);
        shapes = shapes.push(tile(Choice::Shape(form), selected, over, body.into(), 120.));
    }
    let mut heading = row![label("形状", 16., MUTED), space().width(Fill)]
        .align_y(Center)
        .spacing(12);
    if s.form == Form::Cube {
        heading = heading.push(label("方块不区分朝向", 14., MUTED));
    } else {
        if s.equipped == BuildItem::Voxel && !s.removing && s.tool == Tool::Build {
            heading = heading
                .push(hint("R", "旋转"))
                .push(hint("X", "换底面"))
                .push(hint("G", "自动"));
        }
        heading = heading.push(label(pose_name(s.orientation), 14., MUTED));
    }
    grid.push(space().height(2))
        .push(heading.height(22))
        .push(shapes)
        .into()
}

fn parts<'a>(s: &State, art: &'a art::Art, over: Option<Choice>) -> View<'a> {
    let mut cards = column![].spacing(10);
    let (general, cabin) = fittings::Kind::ALL.split_at(CABIN_START);
    for group in [general, cabin] {
        let mut line = row![].spacing(10);
        for &k in group {
            let selected = s.equipped == BuildItem::Part && Some(k) == s.part;
            let body = column![
                art.part(k, 91.),
                row![label(k.name(), 17., WHITE), checked(selected)]
                    .spacing(4)
                    .align_y(Center),
                label(k.details().0, 13., MUTED)
            ]
            .spacing(4)
            .align_x(Center);
            line = line.push(tile(Choice::Part(k), selected, over, body.into(), 154.));
        }
        cards = cards.push(line);
    }
    column![
        label("选择部件", 16., MUTED),
        cards,
        label(
            "按 R 旋转贴面部件。旋转轴的转盘可继续搭建。种树需平整草地。",
            14.,
            MUTED
        )
    ]
    .spacing(10)
    .into()
}

fn preview<'a>(
    s: &State,
    art: &'a art::Art,
    page: BuildItem,
    over: Option<Choice>,
    wide: bool,
) -> View<'a> {
    let size = if wide { 164. } else { 72. };
    let mut details = column![].spacing(7);
    let (icon, title, current) = match page {
        BuildItem::Voxel => {
            let index = if let Some(Choice::Material(m)) = over {
                m
            } else {
                s.material
            };
            let form = if let Some(Choice::Shape(f)) = over {
                f
            } else {
                s.form
            };
            let (m, name) = &MATERIALS[index];
            let id = form.state(s.orientation);
            let symbol = Symbol::new(id, MaterialId(m.slot));
            details = details
                .push(pair(
                    "每格质量",
                    format!("{:.3} kg", mass_kg(symbol)),
                    WHITE,
                ))
                .push(pair(
                    "密度",
                    format!("{:.0} kg/m³", density(MaterialId(m.slot))),
                    WHITE,
                ));
            if wide {
                details = details.push(pair(
                    "体积占比",
                    format!("{:.1}%", 100. * id.kind().volume_fraction()),
                    WHITE,
                ));
            }
            (
                art.voxel(id.geometry(), m.slot, size),
                format!("{name} · {}", form_name(form)),
                s.equipped == page && index == s.material && form == s.form,
            )
        }
        BuildItem::Part => {
            let k = if let Some(Choice::Part(k)) = over {
                k
            } else {
                s.part.expect("part catalog")
            };
            details = details.push(label(k.description(), 14., WHITE));
            if k != fittings::Kind::Oak {
                let spin = if Some(k) == s.part {
                    s.spin
                } else {
                    Spin::Deg0
                };
                details = details.push(pair("转角", format!("{}°", angle(spin)), WHITE));
            }
            (
                art.part(k, size),
                k.name().to_owned(),
                s.equipped == page && s.part == Some(k),
            )
        }
    };
    let status = if current && !s.removing && s.tool == Tool::Build {
        tag("已装备", MINT)
    } else if current {
        tag("当前选择", MINT)
    } else {
        tag("预览", AMBER)
    };
    let icon = container(icon.interactive(true)).id("library/model");
    let name = label(title, 20., WHITE);
    let gesture = label("拖动旋转  ·  右键复位", 13., MUTED);
    let backdrop = |_: &iced::Theme| box_style(color!(0x162f40), EDGE, 12.);
    if wide {
        let body = column![
            status,
            container(icon).center_x(Fill),
            gesture,
            name,
            rule(),
            details
        ]
        .align_x(Center)
        .spacing(10);
        container(body)
            .width(254)
            .height(388)
            .padding(18)
            .style(backdrop)
            .into()
    } else {
        let body = row![
            icon,
            column![name, gesture].spacing(6),
            status,
            space().width(Fill),
            details.width(218)
        ]
        .align_y(Center)
        .spacing(12);
        container(body)
            .width(Fill)
            .padding([6, 14])
            .style(backdrop)
            .into()
    }
}

pub(super) fn view<'a>(
    s: &State,
    art: &'a art::Art,
    menu: Library,
    over: Option<Choice>,
    w: f32,
) -> View<'a> {
    let page = menu.page();
    let wide = w >= 970.;
    let catalog = match page {
        BuildItem::Voxel => materials(s, art, over),
        BuildItem::Part => parts(s, art, over),
    };
    let preview = preview(s, art, page, over, wide);
    let body: View<'_> = if wide {
        row![container(catalog).width(Fill), preview]
            .spacing(22)
            .into()
    } else {
        column![catalog, preview].spacing(12).into()
    };
    let mut footer = row![
        hint("方向键", "浏览"),
        hint("Enter", "选取"),
        space().width(Fill)
    ]
    .align_y(Center)
    .spacing(14);
    if matches!(menu, Library::Browser(_)) {
        if s.equipped == page {
            let target = match page {
                BuildItem::Voxel => format!("{}{}", MATERIALS[s.material].1, form_name(s.form)),
                BuildItem::Part => s.part.expect("part catalog").name().to_owned(),
            };
            let action = button(
                row![
                    key("空格"),
                    label(format!("开始建造 · {target}"), 16., DARK)
                ]
                .align_y(Center)
                .spacing(9),
            )
            .padding([9, 15])
            .on_press(Message::Build)
            .style(primary);
            footer = footer.push(container(action).id("library/build"));
        } else {
            let prompt = match page {
                BuildItem::Voxel => "请先选取材质或形状",
                BuildItem::Part => "请先选取部件",
            };
            footer = footer.push(container(label(prompt, 15., AMBER)).center_y(39));
        }
    }
    let layout = column![header(s, menu, over), rule(), body, rule(), footer].spacing(if wide {
        16
    } else {
        10
    });
    modal(layout, if wide { 936. } else { w.min(780.) - 28. })
}
