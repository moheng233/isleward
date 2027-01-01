use super::{
    DebugDraw, Depth, Display, Frame, Geometry, Layer, Options, Scope, SpatialId, SpatialSnapshot,
    Workshop,
    display::{BRIGHT as WHITE, CYAN, DIM as MUTED, GOLD, LIME, ORANGE, RED, TEAL, VIOLET},
    solver,
    support::{self, Reason, Stability},
};
use crate::logic::debug::{self, Contact, ContactFrame};
use glam::DVec3;
use isleward_render::{
    Camera, RenderScene,
    debug::{Color, Marker},
};
use std::collections::BTreeSet;

fn ready(scene: &RenderScene, s: &SpatialSnapshot) -> bool {
    scene.published_structure(s.id) == Some(s.structure_revision)
        && scene.published_revision(s.id) == Some(s.voxels.version())
}

fn near(s: &SpatialSnapshot, position: DVec3) -> bool {
    let point = s.pose.local(position);
    s.debug_body_state()
        .is_some_and(|body| body.near_raw_bounds(point, 16.))
}

fn geometry(
    draw: &mut DebugDraw,
    s: &SpatialSnapshot,
    camera: &Camera,
    o: Options,
    selected: bool,
    group: Option<Color>,
) {
    let Some(body) = s.debug_body_state() else {
        return;
    };
    let Some(vp) = camera.view_projection() else {
        return;
    };
    let eye = s.pose.local(camera.position);
    let color = if body.prescribed() {
        CYAN
    } else if s.sleeping {
        [0.4, 0.63, 0.85, 1.]
    } else {
        LIME
    };
    let edges = |draw: &mut DebugDraw, c: &debug::Collider, part: bool, faint: bool| {
        let distance = eye.distance_squared(eye.clamp(c.min, c.max));
        if o.scope == Scope::Nearby && distance > 16. * 16. {
            return;
        }
        let center = s.pose.point((c.min + c.max) * 0.5);
        let radius = c.min.distance(c.max) * 0.5;
        let p = vp * (center - camera.position).extend(1.);
        let margin = radius
            * (1.
                + vp.y_axis
                    .truncate()
                    .length()
                    .max(vp.x_axis.truncate().length())
                    .max(vp.z_axis.truncate().length())
                    * 2.);
        if p.w < -radius || p.x.abs().max(p.y.abs()) > p.w + margin {
            return;
        }
        let mut ink = group.unwrap_or(if part { VIOLET } else { color });
        let width = if faint {
            ink = [0.75, 0.87, 1., 0.33];
            1.1
        } else if group.is_some() {
            if selected { 3.2 } else { 2. }
        } else if selected && !body.prescribed() {
            2.4
        } else {
            ink[3] = if selected { 0.82 } else { 0.58 };
            1.35
        };
        if let Some(hull) = &c.hull {
            for &(a, b) in &hull.edges {
                draw.line(
                    s.pose.point(hull.vertices[a]),
                    s.pose.point(hull.vertices[b]),
                    ink,
                    width,
                );
            }
        } else {
            draw.box_edges(
                c.min,
                c.max,
                s.pose.translation,
                s.pose.rotation,
                ink,
                width,
            );
        }
    };
    if o.geometry != Geometry::Solved {
        let body = body.with_raw();
        for (i, c) in body.raw.iter().enumerate() {
            if draw.is_full() {
                return;
            }
            edges(
                draw,
                c,
                i >= body.parts_start,
                o.geometry == Geometry::Compare,
            );
        }
    }
    if o.geometry != Geometry::Raw {
        for (c, part) in body.solved() {
            if draw.is_full() {
                return;
            }
            edges(draw, c, part, false);
        }
    }
}

fn character(
    draw: &mut DebugDraw,
    d: &mut Display,
    world: &Workshop,
    published: &BTreeSet<SpatialId>,
) {
    let snap = world.deck();
    let Some(player) = snap.player else { return };
    let foot = player.feet;
    let z = DVec3::Z;
    if world.debug_camera {
        draw.capsule(
            foot + z * debug::RADIUS,
            foot + z * (debug::HEIGHT - debug::RADIUS),
            debug::RADIUS,
            WHITE,
            1.8,
        );
        draw.marker(foot + z * debug::EYE_HEIGHT, Marker::Dot, GOLD, 10.);
        draw.ring(foot + z * debug::STEP_HEIGHT, z, debug::RADIUS, TEAL, 1.7);
    }
    draw.marker(foot, Marker::Ring, WHITE, 14.);
    let mut stand = "腾空".to_owned();
    let mut relative = None;
    if let Some((id, point, normal)) = snap.debug_player_support() {
        if published.contains(&id) {
            stand = format!("#{}", id.get());
            draw.marker(point, Marker::Dot, TEAL, 9.);
            draw.arrow(point, point + normal * 0.34, TEAL, 2.5);
            if let Some(s) = world.states.iter().find(|s| s.id == id)
                && let Some(body) = s.debug_body_state()
            {
                relative =
                    Some(player.velocity - s.linear - s.angular.cross(point - body.center()));
            }
        } else {
            stand = "等待发布".into();
        }
    }
    d.details.push(("脚下支撑", stand, TEAL));
    d.details.push((
        "玩家速度",
        format!("{:.2} m/s", player.velocity.length()),
        WHITE,
    ));
    if let Some(relative) = relative {
        d.details
            .push(("相对支撑", format!("{:.2} m/s", relative.length()), WHITE));
    }
    if !world.debug_camera {
        d.details
            .push(("F4 自由镜头", "查看完整胶囊".into(), MUTED));
    }
}

fn impulse_length(ns: f64) -> f64 {
    (ns.ln_1p() * 0.1).clamp(0.05, 1.4)
}

fn contact(draw: &mut DebugDraw, o: Options, c: &Contact, reverse: bool) {
    let sign = if reverse { -1. } else { 1. };
    let n = c.normal * sign;
    let p = c.point;
    let pressure = o.has(Layer::Pressure) && c.normal_impulse > 0.;
    if o.has(Layer::Normals) {
        draw.arrow(p, p + n * 0.24, CYAN, if pressure { 5. } else { 2.5 });
    }
    if pressure {
        draw.arrow(p, p + n * impulse_length(c.normal_impulse), ORANGE, 2.5);
    }
    if o.has(Layer::Friction)
        && let Some(tangent) = c.friction_impulse.try_normalize()
    {
        draw.arrow(
            p,
            p + tangent * sign * impulse_length(c.friction_impulse.length()),
            VIOLET,
            2.6,
        );
    }
    if o.has(Layer::Penetration) && c.penetration > 0. {
        draw.line(p, p - n * c.penetration, RED, 3.);
        draw.marker(p, Marker::Ring, RED, 16.);
    }
    if o.has(Layer::Points) {
        if c.normal_impulse > 0. {
            draw.marker(p, Marker::Dot, CYAN, 10.);
        } else {
            draw.marker(p, Marker::Ring, CYAN, 9.);
        }
    }
}

fn reason(why: Reason) -> &'static str {
    match why {
        Reason::NoGravity => "无重力",
        Reason::NoEffectiveSupport => "无有效支撑",
        Reason::DisconnectedGroup => "目标未相连",
        Reason::NonCoplanarSupports => "支撑不共面",
        Reason::DifferentMotion | Reason::Moving => "动态接触",
        Reason::Gripped => "牵引中",
        Reason::EmptyGroup | Reason::Prescribed => "未选自由刚体",
        Reason::NonUniformGravity => "重力不一致",
        Reason::DegenerateSupport => "点或线支撑",
        Reason::NonBottomPressure => "非单面承载",
        Reason::InvalidBody | Reason::InvalidContact => "数据不完整",
    }
}

fn balance(
    draw: &mut DebugDraw,
    d: &mut Display,
    states: &[SpatialSnapshot],
    focus: &[SpatialId],
    frame: Option<&ContactFrame>,
) {
    let o = d.options;
    let bodies: Vec<_> = states
        .iter()
        .filter_map(|s| {
            let b = s.debug_body_state()?;
            Some(support::Body {
                id: s.id.get(),
                mass: b.mass(),
                center: b.center(),
                linear: s.linear,
                angular: s.angular,
                gravity: b.gravity(),
                gripped: s.grip.is_some(),
                prescribed: b.prescribed(),
            })
        })
        .collect();
    let selected: Vec<_> = bodies
        .iter()
        .filter(|b| !b.prescribed && focus.iter().any(|id| id.get() == b.id))
        .map(|b| b.id)
        .collect();
    if selected.is_empty() {
        if o.has(Layer::Support) || o.has(Layer::Group) {
            d.details.push(("支撑分析", "请选择自由刚体".into(), MUTED));
        }
        return;
    }
    let contacts: Vec<_> = frame
        .into_iter()
        .filter(|f| !f.truncated)
        .flat_map(|f| &f.final_contacts)
        .filter(|c| c.supporting && (focus.contains(&c.first) || focus.contains(&c.second)))
        .map(|c| support::Contact {
            first: c.first.get(),
            second: c.second.get(),
            point: c.point,
            normal: c.normal,
            normal_impulse: c.normal_impulse,
        })
        .collect();
    let report = support::analyze(&bodies, &selected, &contacts);
    if o.has(Layer::Group) && (selected.len() > 1 || !o.has(Layer::Center)) {
        if let Some(mass) = report.total_mass {
            d.details.push(("组内质量", format!("{mass:.2} kg"), GOLD));
        }
        if let Some(center) = report.center_of_mass {
            draw.marker(center, Marker::Diamond, GOLD, 22.);
        }
    }
    if frame.is_none_or(|f| f.truncated) {
        return;
    }
    let (color, margin) = match report.stability {
        Stability::Stable { signed_margin } => (TEAL, format!("{:+.2} mm", signed_margin * 1000.)),
        Stability::Unstable { signed_margin } => (RED, format!("{:+.2} mm", signed_margin * 1000.)),
        Stability::Indeterminate(why) => {
            if o.has(Layer::Support) {
                d.details.push(("支撑分析", reason(why).into(), MUTED));
            }
            return;
        }
    };
    if o.has(Layer::Support) {
        d.details.push(("准静态余量", margin, color));
        let mut fill = color;
        fill[3] = 0.27;
        draw.polygon(&report.support_hull, fill);
        draw.polyline(&report.support_hull, true, color, 2.6);
        for p in report.support_hull {
            draw.marker(p, Marker::Ring, color, 15.);
        }
    }
    if (o.has(Layer::Support) || o.has(Layer::Group) || selected.len() == 1)
        && let (Some(com), Some(projected)) = (report.center_of_mass, report.gravity_projection)
    {
        draw.dashed(com, projected, GOLD, 2.2);
        draw.marker(projected, Marker::Ring, GOLD, 14.);
    }
}

fn records(frame: &ContactFrame) -> impl Iterator<Item = &Contact> {
    frame.events.iter().chain(&frame.final_contacts)
}

impl Workshop {
    pub(super) fn observation_focus(&self) -> Vec<SpatialId> {
        let inspector = &self.inspector;
        if inspector.lost || !inspector.pins.is_empty() {
            return inspector.pins.clone();
        }
        self.states
            .iter()
            .find(|s| s.grip.is_some())
            .map(|s| s.id)
            .or_else(|| self.hit().map(|(s, _)| s.id))
            .into_iter()
            .collect()
    }

    pub(in crate::workshop) fn inspection(&self, scene: &RenderScene) -> Frame {
        let i = &self.inspector;
        let o = i.options;
        if self.library.is_some() || (!o.enabled && !i.settings) {
            return Frame::default();
        }
        let tick = self.deck().tick;
        let mut draw = DebugDraw::default();
        let mut d = Display {
            options: o,
            settings: i.settings,
            pins: i.pins.len(),
            target: String::new(),
            details: Vec::new(),
            colors: Vec::new(),
            warning: i.alert.and_then(|(end, text)| (tick < end).then_some(text)),
        };
        if i.settings {
            return Frame {
                draw,
                display: Some(d),
            };
        }
        let focus = self.observation_focus();
        let published: BTreeSet<_> = self
            .states
            .iter()
            .filter(|s| s.tick == tick && ready(scene, s))
            .map(|s| s.id)
            .collect();
        let selected = |id| focus.contains(&id);
        let frame = self
            .deck()
            .debug_contacts()
            .filter(|f| o.sampling().enabled() && f.tick == tick);
        let mut ids: BTreeSet<_> = focus.iter().copied().collect();
        match o.scope {
            Scope::Target => (),
            Scope::Neighbors => {
                if let Some(f) = frame {
                    for c in records(f) {
                        if selected(c.first) || selected(c.second) {
                            ids.extend([c.first, c.second]);
                        }
                    }
                    if let Some(layout) = &f.layout {
                        solver::neighbors(layout, o, &focus, &mut ids);
                    }
                }
            }
            Scope::All => ids.extend(self.states.iter().map(|s| s.id)),
            Scope::Nearby => {
                ids.clear();
                ids.extend(
                    self.states
                        .iter()
                        .filter(|s| near(s, self.camera.position))
                        .map(|s| s.id),
                );
            }
        }
        let waiting = ids.iter().any(|id| !published.contains(id));
        ids.retain(|id| published.contains(id));
        let focus_ready = focus.iter().all(|id| ids.contains(id));
        if !focus_ready && !waiting && o.scope == Scope::Nearby {
            d.warning = Some("目标不在附近范围内");
        }
        let mut visible: Vec<_> = self.states.iter().filter(|s| ids.contains(&s.id)).collect();
        visible.sort_by_key(|s| (!selected(s.id), s.free_mass.is_none()));
        d.target = match focus.as_slice() {
            [] if i.lost => "原目标失效，中键重新锁定".into(),
            [] if o.scope == Scope::All || o.scope == Scope::Nearby => {
                format!("范围内 {} 个实体", visible.len())
            }
            [] => "瞄准 16 m 内的实体".into(),
            [id] => {
                let lock = if i.pins.is_empty() {
                    "跟随"
                } else {
                    "锁定"
                };
                let state = match self.states.iter().find(|s| s.id == *id) {
                    Some(s) if s.grip.is_some() => "牵引中",
                    Some(s) if s.position_locked => "原位锁定",
                    Some(s) if s.free_mass.is_none() => "基座",
                    Some(s) if s.sleeping => "休眠",
                    _ => "活动",
                };
                format!("{lock}  #{}    {state}", id.get())
            }
            ids => format!("已锁定 {} 个实体", ids.len()),
        };
        d.details.push(("物理刻", tick.to_string(), WHITE));
        draw.set_depth(o.depth);
        if o.has(Layer::Character) {
            character(&mut draw, &mut d, self, &published);
        }
        if focus_ready
            && !focus.is_empty()
            && (o.has(Layer::Center) || o.has(Layer::Support) || o.has(Layer::Group))
        {
            let valid = frame.filter(|f| {
                f.final_contacts.iter().all(|c| {
                    !selected(c.first) && !selected(c.second)
                        || published.contains(&c.first) && published.contains(&c.second)
                })
            });
            if frame.is_some() && valid.is_none() {
                d.warning = Some("支撑体等待发布");
            }
            balance(&mut draw, &mut d, &self.states, &focus, valid);
        }
        if let Some(f) = frame {
            let mut n = 0;
            let mut peaks = [0f64; 3];
            for c in records(f) {
                if !(ids.contains(&c.first) || ids.contains(&c.second))
                    || !published.contains(&c.first)
                    || !published.contains(&c.second)
                {
                    continue;
                }
                if o.scope == Scope::Nearby && c.point.distance(self.camera.position) > 16. {
                    continue;
                }
                let reverse = selected(c.first) && !selected(c.second) || !ids.contains(&c.second);
                contact(&mut draw, o, c, reverse);
                n += 1;
                peaks[0] = peaks[0].max(c.normal_impulse);
                peaks[1] = peaks[1].max(c.friction_impulse.length());
                peaks[2] = peaks[2].max(c.penetration * 1000.);
            }
            if f.source_tick != tick {
                d.details
                    .push(("缓存采样刻", f.source_tick.to_string(), GOLD));
            }
            if o.has(Layer::Points) || o.has(Layer::Normals) {
                d.details.push(("接触记录", n.to_string(), CYAN));
            }
            for (layer, label, value, unit, color) in [
                (Layer::Pressure, "法向峰值", peaks[0], "N·s", ORANGE),
                (Layer::Friction, "摩擦峰值", peaks[1], "N·s", VIOLET),
                (Layer::Penetration, "穿透峰值", peaks[2], "mm", RED),
            ] {
                if o.has(layer) {
                    d.details.push((label, format!("{value:.3} {unit}"), color));
                }
            }
            if f.truncated
                && (o.has(Layer::Support)
                    || o.scope == Scope::Neighbors
                    || o.sampling() == debug::Sampling::Contacts)
            {
                d.warning = Some("记录达上限，暂停余量分析");
            }
        } else if o.sampling().enabled() {
            d.warning = Some("等待有效接触采样");
        }
        let groups = if o.sampling() == debug::Sampling::Solver
            && let Some(f) = frame
        {
            if let Some(layout) = &f.layout {
                solver::draw(&mut draw, &mut d, layout, self, &ids, &published, &focus)
            } else {
                d.warning = Some("等待下一次求解分组");
                Default::default()
            }
        } else {
            Default::default()
        };
        if focus.len() == 1
            && focus_ready
            && let Some(b) = self
                .states
                .iter()
                .find(|s| selected(s.id))
                .and_then(|s| s.debug_body_state())
        {
            d.details
                .push(("实体质量", format!("{:.2} kg", b.mass()), GOLD));
        }
        for s in &visible {
            if o.has(Layer::Center)
                && let Some(b) = s.debug_body_state()
            {
                draw.marker(
                    b.center(),
                    Marker::Center,
                    GOLD,
                    if selected(s.id) { 22. } else { 15. },
                );
            }
        }
        if o.has(Layer::Collider) || !groups.is_empty() {
            let mode = match o.geometry {
                Geometry::Raw => "原始几何",
                Geometry::Solved => "求解几何",
                Geometry::Compare => "双层对照",
            };
            if o.has(Layer::Collider) {
                d.details.push(("碰撞体", mode.into(), LIME));
            }
            for s in &visible {
                let group = groups.get(&s.id).copied();
                if group.is_none() && !o.has(Layer::Collider) {
                    continue;
                }
                let active = selected(s.id);
                draw.set_depth(if !active && o.depth == Depth::XRay {
                    Depth::Visible
                } else {
                    o.depth
                });
                geometry(&mut draw, s, &self.camera, o, active, group);
                if draw.is_full() {
                    break;
                }
            }
        }
        if draw.is_full() {
            d.warning = Some("图元已满，请缩小观察范围");
        }
        if waiting {
            d.warning = Some("等待结构发布");
        }
        Frame {
            draw,
            display: Some(d),
        }
    }
}
