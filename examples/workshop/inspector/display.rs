use super::{Depth, Geometry, Layer, Options, Preset, Scope};
use isleward::scenes::hud::{Canvas, Color, INK, MUTED, TEAL, TILE, Viewport, WHITE};

pub(super) const GOLD: Color = [1., 0.68, 0.09, 1.];
pub(super) const CYAN: Color = [0.08, 0.81, 1., 1.];
pub(super) const VIOLET: Color = [0.79, 0.35, 1., 1.];
pub(super) const ORANGE: Color = [1., 0.38, 0.045, 1.];
pub(super) const RED: Color = [1., 0.16, 0.12, 1.];
pub(super) const LIME: Color = [0.38, 1., 0.36, 1.];
const HOVER: Color = [0.063, 0.15, 0.21, 1.];
const ON: Color = [0.022, 0.19, 0.196, 1.];
const STEEL: Color = [0.12, 0.21, 0.27, 1.];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Action {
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

pub(in crate::workshop) struct Display {
    pub(super) options: Options,
    pub(in crate::workshop) settings: bool,
    pub(super) hover: Option<Action>,
    pub(super) pins: usize,
    pub(super) target: String,
    pub(super) details: Vec<(&'static str, String, Color)>,
    pub(super) warning: Option<&'static str>,
}

fn layout(view: Viewport, mut button: impl FnMut(Action, [f32; 4], &'static str, Color)) {
    use Action::{Preset as Use, Toggle as L};
    let x = (view.w - 666.) * 0.5 + 22.;
    let y = (view.h - 534.) * 0.5;
    button(
        Action::Master,
        [x + 345., y + 15., 143., 32.],
        "P    总开关",
        TEAL,
    );
    button(
        Action::Close,
        [x + 496., y + 15., 126., 32.],
        "完成   Esc",
        WHITE,
    );
    let mut row = |top: f32, entries: &[(Action, &'static str, Color)]| {
        let width = 630. / entries.len() as f32;
        for (i, &(action, label, color)) in entries.iter().enumerate() {
            button(
                action,
                [x + i as f32 * width, y + top, width - 8., 32.],
                label,
                color,
            );
        }
    };
    row(
        85.,
        &[
            (Use(Preset::Structure), "结构检查", TEAL),
            (Use(Preset::Balance), "平衡分析", TEAL),
            (Use(Preset::Collision), "碰撞分析", TEAL),
            (Use(Preset::Player), "角色调试", TEAL),
        ],
    );
    row(
        149.,
        &[
            (Action::Scope(Scope::Target), "当前目标", TEAL),
            (Action::Scope(Scope::Neighbors), "接触邻域", TEAL),
            (Action::Scope(Scope::Nearby), "附近 16 m", TEAL),
            (Action::Scope(Scope::All), "全场", TEAL),
            (Action::Unpin, "解除锁定", WHITE),
        ],
    );
    row(
        214.,
        &[
            (L(Layer::Center), "C  质心", GOLD),
            (L(Layer::Collider), "K  碰撞体", LIME),
            (L(Layer::Character), "玩家胶囊", WHITE),
            (L(Layer::Group), "组合质心", GOLD),
            (L(Layer::Support), "支撑区域", TEAL),
        ],
    );
    row(
        253.,
        &[
            (L(Layer::Points), "J  接触点", CYAN),
            (L(Layer::Normals), "J  法线", CYAN),
            (L(Layer::Pressure), "法向冲量", ORANGE),
            (L(Layer::Friction), "摩擦冲量", VIOLET),
            (L(Layer::Penetration), "穿透深度", RED),
        ],
    );
    row(
        318.,
        &[
            (Action::Geometry(Geometry::Raw), "原始几何", TEAL),
            (Action::Geometry(Geometry::Solved), "求解几何", TEAL),
            (Action::Geometry(Geometry::Compare), "双层对照", TEAL),
        ],
    );
    row(
        382.,
        &[
            (Action::Depth(Depth::Visible), "正常深度", TEAL),
            (Action::Depth(Depth::XRay), "遮挡虚线", TEAL),
            (Action::Depth(Depth::Always), "完全透视", TEAL),
            (Action::Compact, "精简读数", TEAL),
        ],
    );
}

pub(super) fn hover(view: Viewport, mouse: [f32; 2]) -> Option<Action> {
    let [x, y] = mouse.map(|p| p / view.scale);
    let mut over = None;
    layout(view, |action, [l, t, w, h], _, _| {
        if (l..l + w).contains(&x) && (t..t + h).contains(&y) {
            over = Some(action);
        }
    });
    over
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

    fn menu(&self, c: &mut Canvas) {
        let x = (c.view.w - 666.) * 0.5;
        let y = (c.view.h - 534.) * 0.5;
        c.rect([0., 0., c.view.w, c.view.h], [0., 0.004, 0.012, 0.48], 0.);
        c.rect([x, y, 666., 534.], INK, 14.);
        c.rect([x + 22., y + 20., 4., 22.], TEAL, 2.);
        let l = x + 22.;
        c.text(l + 15., y + 31., 21., WHITE, "物理观察器");
        c.text(
            l + 154.,
            y + 32.,
            14.,
            if self.options.enabled { TEAL } else { MUTED },
            if self.options.enabled {
                "显示中"
            } else {
                "已隐藏"
            },
        );
        for (top, label) in [
            (68., "快速预设"),
            (132., "观察范围"),
            (197., "独立图层"),
            (301., "碰撞几何"),
            (365., "显示方式"),
        ] {
            c.text(l, y + top, 14., MUTED, label);
        }
        c.right(
            x + 644.,
            y + 132.,
            14.,
            MUTED,
            &format!("已锁定 {} 个实体", self.pins),
        );
        c.right(
            x + 644.,
            y + 301.,
            14.,
            MUTED,
            "双层对照：淡色为原始分片，亮色为求解几何",
        );
        layout(c.view, |action, rect, text, color| {
            let [x, y, w, h] = rect;
            let active = self.active(action);
            let hover = self.hover == Some(action);
            c.rect(
                rect,
                if hover {
                    HOVER
                } else if active {
                    ON
                } else {
                    TILE
                },
                6.,
            );
            if active {
                c.rect([x + 6., y + 8., 3., 16.], color, 1.5);
            }
            if hover {
                c.rect([x + 9., y + h - 2., w - 18., 2.], color, 1.);
            }
            c.center(
                x + 0.5 * w,
                y + 0.5 * h,
                15.,
                if active { color } else { WHITE },
                text,
            );
        });
        c.rect([l, y + 431., 622., 1.], STEEL, 0.);
        c.text(
            l,
            y + 452.,
            14.,
            WHITE,
            "中键 锁定或解除    Shift + 中键 多选    Shift + P 设置    P 显示或隐藏",
        );
        c.text(
            l,
            y + 478.,
            14.,
            MUTED,
            "实心点受压，空心点为候选。青色法线、橙色法向冲量、紫色摩擦冲量（非线性）。",
        );
        c.text(
            l,
            y + 504.,
            14.,
            MUTED,
            "支撑区域只分析目标组。准静态余量不代表摩擦与局部承压安全。",
        );
    }

    pub(in crate::workshop) fn paint(&self, c: &mut Canvas, meter: bool) {
        if self.settings {
            self.menu(c);
            return;
        }
        let x = 22.;
        let y = if meter { 294. } else { 116. };
        let w = 255.;
        let count = if self.options.compact {
            0
        } else {
            self.details.len()
        };
        let fixed = 98. + if self.warning.is_some() { 24. } else { 0. };
        let spacing = ((c.view.h - 128. - y - fixed) / count.max(1) as f32).clamp(14., 22.);
        let size = (spacing - 2.).min(14.);
        let h = fixed + spacing * count as f32;
        c.rect([x, y, w, h], INK, 9.);
        c.rect([x + 12., y + 12., 3., 15.], TEAL, 1.5);
        c.text(x + 23., y + 20., 16., WHITE, "物理观察");
        c.right(x + w - 13., y + 20., 13., MUTED, "Shift + P  设置");
        c.text(x + 13., y + 45., 15., TEAL, &self.target);
        for (i, (label, value, color)) in self.details.iter().take(count).enumerate() {
            let cy = y + 58. + (i as f32 + 0.5) * spacing;
            c.text(x + 13., cy, size, MUTED, label);
            c.right(x + w - 13., cy, size, *color, value);
        }
        if let Some(warning) = self.warning {
            c.text(x + 13., y + h - 44., 14., GOLD, warning);
        }
        c.rect([x + 13., y + h - 33., w - 26., 1.], STEEL, 0.);
        c.text(
            x + 13.,
            y + h - 17.,
            13.,
            MUTED,
            "中键锁定   Shift 多选   P 隐藏",
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controls_pick_only_their_own_visible_rect_at_multiple_scales() {
        for (w, h, scale) in [(1120., 720., 0.6), (1280., 720., 2.), (1120., 1000., 1.5)] {
            let view = Viewport { w, h, scale };
            let mut count = 0;
            layout(view, |action, [x, y, w, h], _, _| {
                count += 1;
                assert_eq!(
                    hover(view, [(x + w * 0.5) * scale, (y + h * 0.5) * scale]),
                    Some(action)
                );
            });
            assert_eq!(count, 28);
            assert!(hover(view, [0., 0.]).is_none());
        }
    }
}
