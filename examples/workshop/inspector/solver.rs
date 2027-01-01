use super::{
    DebugDraw, Display, Layer, Options, Scope, SpatialId, Workshop,
    display::{CYAN, DIM, RED, TEAL, VIOLET},
};
use crate::logic::debug::{BodyState, ConstraintKind, SolverBackend, SolverLayout};
use glam::DVec3;
use isleward_render::debug::{Color, Marker};
use std::collections::{BTreeMap, BTreeSet};

type Layout = SolverLayout<SpatialId>;

fn tint(index: u64) -> Color {
    // 留出红色表示溢出，打散相邻编号的色相。
    let hue = 0.55 + 4.9 * ((index.wrapping_mul(1597) % 2584) as f32 / 2584.);
    let up = 0.08 + 0.92 * hue.fract();
    let down = 1.08 - up;
    match hue as u8 {
        0 => [1., up, 0.08, 1.],
        1 => [down, 1., 0.08, 1.],
        2 => [0.08, 1., up, 1.],
        3 => [0.08, down, 1., 1.],
        4 => [up, 0.08, 1., 1.],
        _ => [1., 0.08, down, 1.],
    }
}

pub(super) fn neighbors(
    layout: &Layout,
    o: Options,
    focus: &[SpatialId],
    ids: &mut BTreeSet<SpatialId>,
) {
    if o.has(Layer::Merged) {
        let roots: BTreeSet<_> = layout
            .merged
            .iter()
            .filter(|m| focus.contains(&m.body))
            .map(|m| m.root)
            .collect();
        ids.extend(
            layout
                .merged
                .iter()
                .filter(|m| roots.contains(&m.root))
                .map(|m| m.body),
        );
    }
    if o.has(Layer::Coloring) {
        for c in &layout.constraints {
            if c.bodies.iter().any(|id| focus.contains(id)) {
                ids.extend(c.bodies);
            }
        }
    }
}

struct View<'a> {
    bodies: BTreeMap<SpatialId, BodyState<'a>>,
    ids: &'a BTreeSet<SpatialId>,
    focus: &'a [SpatialId],
    eye: Option<DVec3>,
}

impl View<'_> {
    fn merged(
        &self,
        draw: &mut DebugDraw,
        d: &mut Display,
        layout: &Layout,
    ) -> BTreeMap<SpatialId, Color> {
        let mut outlines = BTreeMap::new();
        let mut roots = BTreeSet::new();
        let mut target = None;
        for m in &layout.merged {
            if !self.ids.contains(&m.body) {
                continue;
            }
            let Some(body) = self.bodies.get(&m.body) else {
                continue;
            };
            let center = body.center();
            let color = tint(m.root.get());
            roots.insert(m.root);
            outlines.insert(m.body, color);
            if self.focus == [m.body] {
                target = Some((m.root, color));
            }
            if let Some(support) = m.support
                && let Some(to) = self.bodies.get(&support)
            {
                draw.arrow(center, center.lerp(to.center(), 0.85), color, 2.6);
            }
            draw.marker(
                center,
                Marker::Ring,
                color,
                if m.root == m.body { 17. } else { 10. },
            );
        }
        d.details.push((
            "范围内聚合",
            format!("{} 组 / {} 体", roots.len(), outlines.len()),
            TEAL,
        ));
        if let Some((root, color)) = target {
            let count = layout.merged.iter().filter(|m| m.root == root).count();
            d.details.push((
                "目标所属组",
                format!("#{} / {} 体", root.get(), count),
                color,
            ));
        }
        outlines
    }

    fn coloring(&self, draw: &mut DebugDraw, d: &mut Display, layout: &Layout) {
        let status = match layout.backend {
            SolverBackend::Avbd => "AVBD 无 PGS 分色",
            SolverBackend::Idle if !layout.merged.is_empty() => "全部聚合",
            SolverBackend::Idle => "无活动约束",
            SolverBackend::Pgs { workers } => {
                d.details
                    .push(("末次常规子步", format!("PGS / {workers} 线程"), CYAN));
                self.constraints(draw, d, layout);
                return;
            }
        };
        d.details.push(("末次常规子步", status.into(), DIM));
    }

    fn constraints(&self, draw: &mut DebugDraw, d: &mut Display, layout: &Layout) {
        let mut colors = BTreeSet::new();
        let (mut parallel, mut serial, mut overflow) = (0, 0, 0);
        for c in &layout.constraints {
            if !c.bodies.iter().any(|id| self.ids.contains(id))
                || self
                    .eye
                    .is_some_and(|eye| eye.distance_squared(c.point) > 16. * 16.)
            {
                continue;
            }
            let [Some(a), Some(b)] = c.bodies.map(|id| self.bodies.get(&id)) else {
                continue;
            };
            let ink = match c.color {
                Some(index) => {
                    colors.insert(index);
                    tint(index.into())
                }
                None => {
                    overflow += 1;
                    RED
                }
            };
            if c.parallel_batch {
                parallel += 1
            } else {
                serial += 1
            }
            let active = c.bodies.iter().any(|id| self.focus.contains(id));
            let width = if active { 3. } else { 1.8 };
            for body in [a, b] {
                // 大片共享甲板上的接触无需全部连向同一个基座质心。
                if c.kind == ConstraintKind::Contact && body.prescribed() {
                    continue;
                }
                let end = c.point + (body.center() - c.point).clamp_length_max(2.);
                if c.parallel_batch {
                    draw.line(c.point, end, ink, width);
                } else {
                    draw.dashed(c.point, end, ink, width);
                }
            }
            let shape = match c.kind {
                ConstraintKind::Contact => Marker::Dot,
                ConstraintKind::Joint => Marker::Diamond,
            };
            draw.marker(c.point, shape, ink, if active { 15. } else { 11. });
        }
        d.details
            .push(("并行 / 串行约束", format!("{parallel} / {serial}"), VIOLET));
        if overflow != 0 {
            d.details.push(("其中色号溢出", overflow.to_string(), RED));
        }
        d.colors
            .extend(colors.into_iter().map(|i| (i, tint(i.into()))));
    }
}

pub(super) fn draw(
    draw: &mut DebugDraw,
    d: &mut Display,
    layout: &Layout,
    world: &Workshop,
    ids: &BTreeSet<SpatialId>,
    published: &BTreeSet<SpatialId>,
    focus: &[SpatialId],
) -> BTreeMap<SpatialId, Color> {
    let view = View {
        bodies: world
            .states
            .iter()
            .filter(|s| published.contains(&s.id))
            .filter_map(|s| Some((s.id, s.debug_body_state()?)))
            .collect(),
        ids,
        focus,
        eye: (d.options.scope == Scope::Nearby).then_some(world.camera.position),
    };
    if layout.truncated {
        d.warning = Some("求解分组记录已达上限");
    }
    if d.options.has(Layer::Coloring) {
        view.coloring(draw, d, layout);
    }
    if d.options.has(Layer::Merged) {
        view.merged(draw, d, layout)
    } else {
        BTreeMap::new()
    }
}
