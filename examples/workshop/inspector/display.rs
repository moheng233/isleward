use super::{Depth, Geometry, Layer, Options, Preset, Scope};
use crate::workshop::panel::{Message, style::*};
use bootstarp_ui::iced::{
    Center, Color as Tint, Fill,
    widget::{button, column, container, row, space},
};

type Color = [f32; 4];
pub(super) const TEAL: Color = [0.08, 0.85, 0.79, 1.];
pub(super) const BRIGHT: Color = [0.91, 0.96, 1., 1.];
pub(super) const DIM: Color = [0.44, 0.61, 0.70, 1.];
pub(super) const GOLD: Color = [1., 0.68, 0.09, 1.];
pub(super) const CYAN: Color = [0.08, 0.81, 1., 1.];
pub(super) const VIOLET: Color = [0.79, 0.35, 1., 1.];
pub(super) const ORANGE: Color = [1., 0.38, 0.045, 1.];
pub(super) const RED: Color = [1., 0.16, 0.12, 1.];
pub(super) const LIME: Color = [0.38, 1., 0.36, 1.];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::workshop) enum Action {
    Toggle(Layer),
    Contacts,
    Master,
    Scope(Scope),
    Geometry(Geometry),
    Depth(Depth),
    Preset(Preset),
    Compact,
    Unpin,
    Close,
}

impl Action {
    pub(in crate::workshop) fn id(self) -> String {
        format!("inspect/{self:?}")
    }
}

pub(in crate::workshop) struct Display {
    pub(super) options: Options,
    pub(in crate::workshop) settings: bool,
    pub(super) pins: usize,
    pub(super) target: String,
    pub(super) details: Vec<(&'static str, String, Color)>,
    pub(super) colors: Vec<(u8, Color)>,
    pub(super) warning: Option<&'static str>,
}

use Action::{Preset as Use, Toggle as L};
type Entry = (Action, &'static str, Tint);
const PRESETS: &[Entry] = &[
    (Use(Preset::Structure), "结构检查", MINT),
    (Use(Preset::Balance), "平衡分析", MINT),
    (Use(Preset::Collision), "碰撞分析", MINT),
    (Use(Preset::Solver), "求解分组", MINT),
    (Use(Preset::Player), "角色调试", MINT),
];
const SCOPES: &[Entry] = &[
    (Action::Scope(Scope::Target), "当前目标", MINT),
    (Action::Scope(Scope::Neighbors), "接触邻域", MINT),
    (Action::Scope(Scope::Nearby), "附近 16 m", MINT),
    (Action::Scope(Scope::All), "全场", MINT),
    (Action::Unpin, "解除锁定", WHITE),
];
const BODIES: &[Entry] = &[
    (L(Layer::Center), "C  质心", AMBER),
    (
        L(Layer::Collider),
        "K  碰撞体",
        Tint::from_rgb8(168, 255, 168),
    ),
    (L(Layer::Character), "玩家胶囊", WHITE),
    (L(Layer::Group), "组合质心", AMBER),
    (L(Layer::Support), "支撑区域", MINT),
];
const CONTACTS: &[Entry] = &[
    (L(Layer::Points), "J  接触点", BEAM),
    (L(Layer::Normals), "J  法线", BEAM),
    (
        L(Layer::Pressure),
        "法向冲量",
        Tint::from_rgb8(255, 166, 88),
    ),
    (
        L(Layer::Friction),
        "摩擦冲量",
        Tint::from_rgb8(230, 164, 255),
    ),
    (L(Layer::Penetration), "穿透深度", CORAL),
];
const SOLVER: &[Entry] = &[
    (L(Layer::Merged), "聚合", MINT),
    (
        L(Layer::Coloring),
        "并行着色",
        Tint::from_rgb8(203, 163, 255),
    ),
];
const GEOMETRY: &[Entry] = &[
    (Action::Geometry(Geometry::Raw), "原始几何", MINT),
    (Action::Geometry(Geometry::Solved), "求解几何", MINT),
    (Action::Geometry(Geometry::Compare), "双层对照", MINT),
];
const DEPTH: &[Entry] = &[
    (Action::Depth(Depth::Visible), "正常深度", MINT),
    (Action::Depth(Depth::XRay), "遮挡虚线", MINT),
    (Action::Depth(Depth::Always), "完全透视", MINT),
    (Action::Compact, "精简读数", MINT),
];
const HEADER: &[Entry] = &[
    (Action::Master, "P   总开关", MINT),
    (Action::Close, "完成   Esc", WHITE),
];

pub(super) fn controls() -> Vec<(String, Message)> {
    [
        HEADER, PRESETS, SCOPES, BODIES, CONTACTS, SOLVER, GEOMETRY, DEPTH,
    ]
    .into_iter()
    .flatten()
    .map(|(action, _, _)| (action.id(), Message::Inspect(*action)))
    .collect()
}

impl Display {
    fn active(&self, action: Action) -> bool {
        let o = self.options;
        match action {
            Action::Toggle(layer) => o.has(layer),
            Action::Master => o.enabled,
            Action::Compact => o.compact,
            Action::Geometry(g) => o.geometry == g && o.has(Layer::Collider),
            Action::Depth(d) => o.depth == d,
            Action::Scope(s) => o.scope == s,
            Action::Preset(p) => o.layers == p.layers(),
            _ => false,
        }
    }

    fn controls(&self, entries: &[Entry]) -> View<'static> {
        let mut line = row![].spacing(8);
        for &(action, name, tint) in entries {
            let active = self.active(action);
            let title = label(name, 15., if active { tint } else { WHITE });
            let body: View<'_> = if matches!(action, Action::Toggle(_)) {
                let dot = container(space()).width(9).height(9).style(move |_| {
                    box_style(if active { tint } else { Tint::TRANSPARENT }, tint, 3.)
                });
                row![dot, title].align_y(Center).spacing(7).into()
            } else {
                title
            };
            let item = button(container(body).center(Fill))
                .width(Fill)
                .height(38)
                .padding(0)
                .style(move |_, status| control(status, active, false, tint))
                .on_press(Message::Inspect(action));
            line = line.push(container(item).width(Fill).id(action.id()));
        }
        line.into()
    }

    pub(in crate::workshop) fn menu(&self) -> View<'static> {
        let status = if self.options.enabled {
            tag("显示中", MINT)
        } else {
            tag("已隐藏", MUTED)
        };
        let header = row![
            label("物理观察器", 23., WHITE),
            status,
            space().width(Fill),
            container(self.controls(HEADER)).width(242)
        ]
        .spacing(12)
        .align_y(Center);
        let group = |title, description: String, entries: &[Entry]| {
            column![
                row![
                    label(title, 15., WHITE),
                    space().width(Fill),
                    label(description, 13., MUTED)
                ]
                .align_y(Center),
                self.controls(entries)
            ]
            .spacing(7)
        };
        let body = column![
            header,
            rule(),
            group("快速预设", String::new(), PRESETS),
            group("观察范围", format!("已锁定 {} 个实体", self.pins), SCOPES),
            column![
                group(
                    "独立图层",
                    "实心点受压，空心点为候选。冲量箭头采用非线性比例。".into(),
                    BODIES
                ),
                self.controls(CONTACTS),
                row![
                    container(self.controls(SOLVER)).width(296),
                    column![
                        label("同色轮廓为聚合组，箭头指向组内支撑体", 13., MUTED),
                        label(
                            "圆点为接触，菱形为关节。实线为并行批次，虚线串行，红色溢出。",
                            13.,
                            MUTED
                        )
                    ]
                ]
                .spacing(14)
                .align_y(Center)
            ]
            .spacing(7),
            group(
                "碰撞几何",
                "双层对照：淡色为原始分片，亮色为求解几何".into(),
                GEOMETRY
            ),
            group("显示方式", String::new(), DEPTH),
            rule(),
            row![
                hint("中键", "锁定或解除"),
                hint("Shift + 中键", "多选"),
                space().width(Fill),
                hint("Shift + P", "设置")
            ]
            .align_y(Center)
            .spacing(16),
            label(
                "支撑区域只分析目标组，准静态余量不代表摩擦与局部承压安全。",
                13.,
                MUTED
            ),
        ]
        .spacing(10);
        modal(body, 800.)
    }

    pub(in crate::workshop) fn readout(&self) -> View<'_> {
        let mut lines = column![
            row![
                label("物理观察", 16., WHITE),
                space().width(Fill),
                label("Shift + P   设置", 13., MUTED)
            ]
            .align_y(Center),
            label(&self.target, 15., MINT)
        ]
        .spacing(7);
        if !self.options.compact && !self.details.is_empty() {
            lines = lines.push(rule());
            for (name, value, tint) in &self.details {
                lines = lines.push(pair(
                    name,
                    value,
                    Tint::from_linear_rgba(tint[0], tint[1], tint[2], tint[3]),
                ));
            }
            if !self.colors.is_empty() {
                let mut legend = row![label("色号", 13., MUTED), space().width(Fill)]
                    .spacing(6)
                    .align_y(Center);
                for &(index, [r, g, b, a]) in self.colors.iter().take(3) {
                    legend =
                        legend.push(tag(format!("{index}"), Tint::from_linear_rgba(r, g, b, a)));
                }
                if self.colors.len() > 3 {
                    legend = legend.push(label(format!("+{}", self.colors.len() - 3), 13., MUTED));
                }
                lines = lines.push(legend);
            }
        }
        if let Some(warning) = self.warning {
            lines = lines.push(label(warning, 14., AMBER));
        }
        lines = lines
            .push(rule())
            .push(label("中键锁定    Shift 多选    P 隐藏", 13., MUTED));
        container(lines)
            .padding([12, 15])
            .width(278)
            .style(surface)
            .into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspector_controls_have_unique_actions() {
        let actions = controls()
            .into_iter()
            .map(|(id, _)| id)
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(actions.len(), 31);
    }
}
