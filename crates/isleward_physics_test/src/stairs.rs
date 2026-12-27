use crate::{
    Case, Checks, Tier,
    world::{Frame, World},
};
use glam::{DQuat, DVec3, IVec3};
use isleward_physics::{Body, CELL, DT, Pose, geometry::Geometry};
use voxel::{MaterialId, Ramp, Shape, Spin, Symbol, VoxelModel};

const O: DVec3 = DVec3::ZERO;
const DEADLINE: usize = 600;
const WINDOW: usize = 3600;

pub(crate) fn register(cases: &mut Vec<Case>) {
    for yaw in [0, 3, 12, 24, 45, 76, 87, 90] {
        for y in [
            22.75, 23.25, 23.75, 24.25, 24.75, 25.25, 25.75, 26.25, 27.25, 28.25, 30.25, 32.25,
        ] {
            let tier = match (yaw, y) {
                (0, 23.25) => Tier::Quick,
                (0 | 12 | 45 | 90, 22.75 | 23.25 | 23.75 | 24.75)
                | (0, 24.25)
                | (45, 26.25)
                | (90, 25.25)
                | (87, 23.25) => Tier::Full,
                _ => Tier::Stress,
            };
            cases.push(Case::new(
                "PVS-STAIR-001",
                format!("yaw={yaw},y={y}"),
                tier,
                move |c| drop_box(c, yaw, y),
            ));
        }
    }
    for feature in [
        Feature::Slope,
        Feature::Crest,
        Feature::Outer,
        Feature::Inner,
    ] {
        for reverse in [false, true] {
            cases.push(Case::new(
                "PVS-STAIR-002",
                format!("support={feature:?},reverse={reverse}"),
                Tier::Full,
                move |c| remove(c, feature, reverse),
            ));
        }
    }
}

fn rigid(id: u64, model: VoxelModel, prescribed: bool) -> Body {
    let g = Geometry::compile(&model.snapshot(), None, |m| match m.0 {
        21 => 7850.,
        23 => 2700.,
        _ => 1000.,
    });
    Body {
        id,
        pose: Pose::IDENTITY,
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: g.mass(),
        colliders: g.colliders().into(),
        prescribed,
        sleeping: false,
        gravity: if prescribed {
            DVec3::ZERO
        } else {
            -9.81 * DVec3::Z
        },
    }
}

#[derive(Debug, Clone, Copy)]
enum Feature {
    Slope,
    Crest,
    Outer,
    Inner,
}

fn island(support: Option<Feature>) -> Body {
    let mut deck = VoxelModel::empty();
    let mut edit = deck.begin_edit();
    edit.fill(
        IVec3::new(-16, 8, -1),
        IVec3::new(15, 47, -1),
        Symbol::cube(27),
    )
    .unwrap();
    match support {
        Some(Feature::Slope | Feature::Crest) => {
            let ramp = Symbol::new(
                Ramp::builder().spin(Spin::Deg270).build().id(),
                MaterialId(27),
            );
            for j in 0..6 {
                let y = 25 + 2 * j;
                edit.fill(
                    IVec3::new(-13, y + 1, 0),
                    IVec3::new(12, y + 2, j),
                    Symbol::cube(if j % 2 == 0 { 21 } else { 23 }),
                )
                .unwrap();
                edit.fill(IVec3::new(-13, y, j), IVec3::new(12, y, j), ramp)
                    .unwrap();
            }
        }
        Some(kind) => {
            let shapes = if matches!(kind, Feature::Outer) {
                [Shape::OuterCornerUpXNegYNeg, Shape::OuterCornerUpXPosYNeg]
            } else {
                [Shape::InnerCornerUpXNegYNeg, Shape::InnerCornerUpXPosYNeg]
            };
            for (x, s) in [-3, 2].into_iter().zip(shapes) {
                edit.set(IVec3::new(x, 25, 0), Symbol::from_geometry(s as u8, 27))
                    .unwrap();
            }
        }
        None => (),
    }
    edit.publish();
    rigid(1, deck, true)
}

fn practice() -> Body {
    let mut case = VoxelModel::empty();
    let mut edit = case.begin_edit();
    for z in 0..6 {
        for y in -3..3 {
            for x in -4..4 {
                let slot = match (x, y, z) {
                    (-1 | 0, -3, 3) => 30,
                    (-1 | 0, -3, 2 | 4) => 23,
                    (-3 | 2, _, _) => 27,
                    (-4 | 3, _, _) | (_, _, 0 | 5) => 23,
                    _ => 31,
                };
                edit.set(IVec3::new(x, y, z), Symbol::cube(slot)).unwrap();
            }
        }
    }
    edit.publish();
    let b = rigid(2, case, false);
    assert_eq!(b.mass.kg, 974.21875);
    b
}

fn height(p: DVec3) -> f64 {
    if p.x.abs() > 16. * CELL || !(8. * CELL..=48. * CELL).contains(&p.y) {
        return f64::NEG_INFINITY;
    }
    if p.x.abs() > 13. * CELL || p.y > 38. * CELL {
        return 0.;
    }
    (0..6)
        .map(|j| (p.y - (25. + 2. * f64::from(j)) * CELL).clamp(0., CELL))
        .sum()
}

fn clipped_gap(face: [DVec3; 4], width: f64) -> f64 {
    let mut polygon = [O; 8];
    let mut count = 0;
    for i in 0..4 {
        let a = face[i];
        let b = face[(i + 1) % 4];
        if a.x.abs() <= width {
            polygon[count] = a;
            count += 1;
        }
        let end = width.copysign(b.x - a.x);
        for x in [-end, end] {
            if a.x.min(b.x) < x && x < a.x.max(b.x) {
                let mut p = a.lerp(b, (x - a.x) / (b.x - a.x));
                p.x = x;
                polygon[count] = p;
                count += 1;
            }
        }
    }
    let mut gap = f64::INFINITY;
    for i in 0..count {
        let a = polygon[i];
        let b = polygon[(i + 1) % count];
        gap = gap.min(a.z - height(a));
        for level in (25..=36).chain([8, 38, 48]) {
            let y = f64::from(level) * CELL;
            if a.y.min(b.y) < y && y < a.y.max(b.y) {
                let mut p = a.lerp(b, (y - a.y) / (b.y - a.y));
                p.x = p.x.clamp(-width, width);
                p.y = y;
                gap = gap.min(p.z - height(p));
            }
        }
    }
    gap
}

// 甲板与楼梯的宽度有限。裁剪箱面产生的新棱也可能在坡折线处达到最小间隙。
fn clearance(pose: Pose) -> f64 {
    let corners: [_; 8] = std::array::from_fn(|i| {
        pose.point(
            DVec3::new(
                if i & 1 == 0 { -4. } else { 4. },
                if i & 2 == 0 { -3. } else { 3. },
                if i & 4 == 0 { 0. } else { 6. },
            ) * CELL,
        )
    });
    let mut gap = f64::INFINITY;
    for face in [
        [0, 1, 3, 2],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 2, 6, 4],
        [1, 3, 7, 5],
    ] {
        let points = face.map(|i| corners[i]);
        gap = gap.min(clipped_gap(points, 16. * CELL));
        gap = gap.min(clipped_gap(points, 13. * CELL));
    }
    gap
}

fn distance(a: &[DVec3], b: &[DVec3]) -> f64 {
    a.iter()
        .map(|p| {
            b.iter()
                .map(|q| p.distance(*q))
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0., f64::max)
}

fn balance(c: &mut Checks, f: &Frame, b: &Body) -> Vec<DVec3> {
    c.vector("v[m/s]", 2, b.linear, O, 1e-8);
    c.vector("w[rad/s]", 2, b.angular, O, 1e-8);
    let mut force = O;
    let mut moment = O;
    let mut loaded = Vec::new();
    for r in &f.contacts {
        let j = if r.second == 2 { 1. } else { -1. }
            * (r.normal * r.normal_impulse + r.friction_impulse);
        force += j;
        moment += (r.point - b.center()).cross(j);
        if r.normal_impulse > 1e-10 {
            loaded.push(r.point);
        }
    }
    c.vector("reaction[Ns]", 2, force, -b.mass.kg * DT * b.gravity, 1e-6);
    c.vector("moment[Nms]", 2, moment, O, 1e-6);
    let supports: Vec<_> = f
        .final_contacts
        .iter()
        .filter(|s| s.supporting)
        .map(|s| s.point)
        .collect();
    c.require(
        "observed-support",
        2,
        !f.hud_truncated && !supports.is_empty(),
    );
    c.scalar(
        "support-handoff[m]",
        2,
        distance(&loaded, &supports).max(distance(&supports, &loaded)),
        0.,
        1e-8,
    );
    supports
}

fn drop_box(c: &mut Checks, yaw: i32, y: f64) {
    let mut bodies = [island(Some(Feature::Crest)), practice()];
    bodies[1].pose = Pose {
        translation: DVec3::new(0.5, y, 9.) * CELL,
        rotation: DQuat::from_rotation_z(f64::from(yaw).to_radians()),
    };
    let mut world = World::default();
    let mut hit = false;
    for _ in 0..DEADLINE {
        let f = world.step(c, &mut bodies);
        crate::reference::friction::check(c, &f);
        for s in f.audit.substeps.iter().skip(1) {
            for state in [&s.fit_from, &s.before] {
                if let Some(m) = state.get(1) {
                    c.scalar(
                        "stair-advance[m]",
                        s.time,
                        (-clearance(m.pose)).max(0.),
                        0.,
                        1e-5,
                    );
                }
            }
        }
        hit |= f
            .contacts
            .iter()
            .any(|e| e.point.z > 1e-8 && e.normal_impulse > 1e-10);
        if c.tick == DEADLINE {
            balance(c, &f, &bodies[1]);
        }
    }
    let origin = bodies[1].clone();
    c.require("stair-impact", 2, hit);
    c.require(
        "settled-deadline",
        2,
        origin.linear == O && origin.angular == O,
    );
    if yaw == 0 && y == 24.25 {
        c.require(
            "roll-off",
            2,
            (origin.pose.rotation * DVec3::Z).z.abs() < 1e-6 && origin.center().y < 25. * CELL,
        );
    }
    let mut min = origin.center().z;
    let mut max = min;
    let mut anchors = None;
    for _ in 0..WINDOW {
        let f = world.step(c, &mut bodies);
        let b = &bodies[1];
        // 第 600 刻的末态在下次积分之前计入休眠计时，不能等第 601 刻求解后再判定。
        c.require(
            "asleep-before-solve",
            2,
            f.audit.substeps[0].before[1].sleeping,
        );
        c.require("sleep", 2, b.sleeping);
        let points = balance(c, &f, b);
        for &p in &points {
            c.scalar("contact-height[m]", 2, p.z, height(p), 1e-8);
        }
        if matches!((yaw, y), (0 | 12 | 90, 22.75 | 23.25) | (0, 23.75 | 24.75)) {
            c.require(
                "split-support",
                2,
                points.iter().any(|p| p.z.abs() < 1e-8) && points.iter().any(|p| p.z > 1e-8),
            );
        }
        let start = anchors.get_or_insert_with(|| points.clone());
        c.scalar(
            "support-switch[m]",
            2,
            distance(&points, start).max(distance(start, &points)),
            0.,
            1e-5,
        );
        min = min.min(b.center().z);
        max = max.max(b.center().z);
        c.scalar("gap[m]", 2, clearance(b.pose), 0., 1e-8);
        c.scalar("vertical-range[m]", 2, max - min, 0., 1e-4);
        c.vector("drift[m]", 2, b.center(), origin.center(), 1e-3);
        c.scalar(
            "rotation[rad]",
            2,
            (b.pose.rotation * origin.pose.rotation.conjugate())
                .to_scaled_axis()
                .length(),
            0.,
            1e-4,
        );
    }
    c.require("complete", 2, c.tick == DEADLINE + WINDOW);
}

fn remove(c: &mut Checks, feature: Feature, reverse: bool) {
    let (tip, rise, run): (f64, f64, f64) = match feature {
        Feature::Slope => (25.75, 0.75, 6.),
        Feature::Crest | Feature::Outer => (26., 1., 5.),
        Feature::Inner => (25., 1., 5.),
    };
    let angle = (rise / run).asin();
    let mut bodies = [island(Some(feature)), practice()];
    bodies[1].pose = Pose {
        rotation: DQuat::from_rotation_x(angle),
        translation: DVec3::new(0., tip - (run - 3.) * angle.cos(), 3. * angle.sin()) * CELL,
    };
    if reverse {
        bodies.reverse();
    }
    let i = usize::from(!reverse);
    let origin = bodies[i].center();
    let mut world = World::default();
    for tick in 1..=60 {
        let f = world.step(c, &mut bodies);
        c.require(
            "sleep",
            2,
            bodies[i].sleeping == (f64::from(tick) * DT > 0.5),
        );
        let points = balance(c, &f, &bodies[i]);
        c.vector("held[m]", 2, bodies[i].center(), origin, 1e-8);
        c.require("lower-load", 2, points.iter().any(|p| p.z.abs() < 1e-8));
        c.require(
            "upper-load",
            2,
            points
                .iter()
                .any(|p| (p.z - rise * CELL).abs() < 1e-8 && (p.y - tip * CELL).abs() < 1e-8),
        );
    }
    bodies[1 - i] = island(None);
    for k in 0..DEADLINE {
        let f = world.step(c, &mut bodies);
        let b = &bodies[i];
        if k == 0 {
            c.require(
                "released",
                2,
                !b.sleeping && b.angular.x < 0. && b.center().z < origin.z,
            );
        }
        c.require(
            "no-ghost",
            2,
            f.contacts.iter().all(|r| r.point.z.abs() <= 1e-8),
        );
    }
    let b = &bodies[i];
    c.require("landed", 2, b.sleeping);
    c.scalar("flat-z[m]", 2, b.center().z, b.mass.center.z, 1e-8);
}

#[test]
fn clearance_includes_deck_edges_and_the_last_tread_corner() {
    for (point, axis) in [
        (DVec3::new(16., 16., 0.), DVec3::Y),
        (DVec3::new(13., 38., 6.), (DVec3::Y - DVec3::X).normalize()),
    ] {
        for z in [0., -1e-4] {
            let pose = Pose {
                translation: point * CELL + DVec3::Z * z,
                rotation: DQuat::from_axis_angle(axis, 0.2),
            };
            assert!((clearance(pose) - z).abs() < 1e-12);
        }
    }
}
