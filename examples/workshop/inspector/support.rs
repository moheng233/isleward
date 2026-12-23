use glam::DVec3;
use std::collections::{HashMap, HashSet};

const EPS: f64 = 1e-9;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Body {
    pub(super) id: u64,
    pub(super) mass: f64,
    pub(super) center: DVec3,
    pub(super) linear: DVec3,
    pub(super) angular: DVec3,
    pub(super) gravity: DVec3,
    pub(super) gripped: bool,
    pub(super) prescribed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Contact {
    pub(super) first: u64,
    pub(super) second: u64,
    pub(super) point: DVec3,
    pub(super) normal: DVec3,
    pub(super) normal_impulse: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Stability {
    Stable { signed_margin: f64 },
    Unstable { signed_margin: f64 },
    Indeterminate(Reason),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Reason {
    EmptyGroup,
    InvalidBody,
    InvalidContact,
    NoGravity,
    NoEffectiveSupport,
    DisconnectedGroup,
    NonCoplanarSupports,
    DifferentMotion,
    Moving,
    Gripped,
    Prescribed,
    NonUniformGravity,
    DegenerateSupport,
    NonBottomPressure,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Report {
    pub(super) total_mass: Option<f64>,
    pub(super) center_of_mass: Option<DVec3>,
    pub(super) gravity_force: Option<DVec3>,
    pub(super) gravity_projection: Option<DVec3>,
    pub(super) support_hull: Vec<DVec3>,
    pub(super) signed_margin: Option<f64>,
    pub(super) stability: Stability,
}

pub(super) fn analyze(bodies: &[Body], selected: &[u64], contacts: &[Contact]) -> Report {
    let invalid = |reason| Report {
        total_mass: None,
        center_of_mass: None,
        gravity_force: None,
        gravity_projection: None,
        support_hull: Vec::new(),
        signed_margin: None,
        stability: Stability::Indeterminate(reason),
    };
    if selected.is_empty() {
        return invalid(Reason::EmptyGroup);
    }
    let mut by_id = HashMap::with_capacity(bodies.len());
    for body in bodies {
        if by_id.insert(body.id, body).is_some() {
            return invalid(Reason::InvalidBody);
        }
    }
    let mut group = Vec::with_capacity(selected.len());
    let mut selected_ids = HashSet::with_capacity(selected.len());
    for id in selected {
        if !selected_ids.insert(*id) {
            return invalid(Reason::InvalidBody);
        }
        let Some(body) = by_id.get(id).copied() else {
            return invalid(Reason::InvalidBody);
        };
        group.push(body);
    }
    let mut total_mass = 0.0;
    let mut weighted_center = DVec3::ZERO;
    let mut force = DVec3::ZERO;
    for body in &group {
        if !body.mass.is_finite()
            || body.mass <= 0.0
            || !body.center.is_finite()
            || !body.linear.is_finite()
            || !body.angular.is_finite()
            || !body.gravity.is_finite()
        {
            return invalid(Reason::InvalidBody);
        }
        total_mass += body.mass;
        weighted_center += (body.center - group[0].center) * body.mass;
        force += body.gravity * body.mass;
    }
    if !total_mass.is_finite() || !force.is_finite() || !weighted_center.is_finite() {
        return invalid(Reason::InvalidBody);
    }
    let center = group[0].center + weighted_center / total_mass;
    let mut report = Report {
        total_mass: Some(total_mass),
        center_of_mass: Some(center),
        gravity_force: Some(force),
        ..invalid(Reason::NoEffectiveSupport)
    };
    if group
        .iter()
        .any(|body| (body.gravity - group[0].gravity).length_squared() > EPS * EPS)
    {
        report.stability = Stability::Indeterminate(Reason::NonUniformGravity);
        return report;
    }
    let Some(down) = force.try_normalize() else {
        report.stability = Stability::Indeterminate(Reason::NoGravity);
        return report;
    };
    let mut adjacency: HashMap<u64, Vec<u64>> = HashMap::new();
    let mut supports = Vec::new();
    let mut moving = false;
    for contact in contacts {
        let first_in = selected_ids.contains(&contact.first);
        let second_in = selected_ids.contains(&contact.second);
        if !first_in && !second_in {
            continue;
        }
        if !contact.point.is_finite()
            || !contact.normal.is_finite()
            || !contact.normal_impulse.is_finite()
            || contact.normal_impulse < 0.0
            || contact.normal.length_squared() <= EPS * EPS
            || contact.first == contact.second
            || !by_id.contains_key(&contact.first)
            || !by_id.contains_key(&contact.second)
        {
            report.stability = Stability::Indeterminate(Reason::InvalidContact);
            return report;
        }
        if contact.normal_impulse <= EPS {
            continue;
        }
        if first_in && second_in {
            adjacency
                .entry(contact.first)
                .or_default()
                .push(contact.second);
            adjacency
                .entry(contact.second)
                .or_default()
                .push(contact.first);
        } else {
            let reaction = if first_in {
                -contact.normal
            } else {
                contact.normal
            };
            let external_id = if first_in {
                contact.second
            } else {
                contact.first
            };
            let external = by_id[&external_id];
            let velocity =
                |body: &Body| body.linear + body.angular.cross(contact.point - body.center);
            moving |= external.gripped
                || external.angular.length() > EPS
                || !velocity(external).abs_diff_eq(velocity(group[0]), EPS);
            supports.push((contact.point, reaction.normalize()));
        }
    }
    let mut reached = HashSet::new();
    let mut stack = vec![selected[0]];
    while let Some(id) = stack.pop() {
        if reached.insert(id) {
            stack.extend(adjacency.get(&id).into_iter().flatten().copied());
        }
    }
    if reached.len() != selected.len() {
        report.stability = Stability::Indeterminate(Reason::DisconnectedGroup);
        return report;
    }
    let Some(&(origin, plane_normal)) = supports.iter().find(|(_, n)| n.dot(down) < -EPS) else {
        return report;
    };
    if supports
        .iter()
        .any(|&(p, _)| (p - origin).dot(plane_normal).abs() > 1e-7)
    {
        report.stability = Stability::Indeterminate(Reason::NonCoplanarSupports);
        return report;
    }
    if supports
        .iter()
        .any(|&(_, n)| n.dot(plane_normal) < 1. - 1e-6)
    {
        report.stability = Stability::Indeterminate(Reason::NonBottomPressure);
        return report;
    }
    let projected_com =
        center + down * ((origin - center).dot(plane_normal) / down.dot(plane_normal));
    report.gravity_projection = Some(projected_com);
    let seed = if plane_normal.x.abs() < 0.8 {
        DVec3::X
    } else {
        DVec3::Y
    };
    let axis_x = (seed - plane_normal * seed.dot(plane_normal)).normalize();
    let axis_y = plane_normal.cross(axis_x);
    let mut points: Vec<(f64, f64, DVec3)> = supports
        .iter()
        .map(|&(p, _)| {
            let relative = p - origin;
            (relative.dot(axis_x), relative.dot(axis_y), p)
        })
        .collect();
    points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    points.dedup_by(|a, b| (a.0 - b.0).abs() <= EPS && (a.1 - b.1).abs() <= EPS);
    let hull = convex_hull(points);
    report.support_hull = hull.iter().map(|point| point.2).collect();
    report.stability = if group.iter().any(|body| body.gripped) {
        Stability::Indeterminate(Reason::Gripped)
    } else if group.iter().any(|body| body.prescribed) {
        Stability::Indeterminate(Reason::Prescribed)
    } else if group
        .iter()
        .any(|b| !b.linear.abs_diff_eq(group[0].linear, EPS))
    {
        Stability::Indeterminate(Reason::DifferentMotion)
    } else if moving || group.iter().any(|b| b.angular.length() > EPS) {
        Stability::Indeterminate(Reason::Moving)
    } else if hull.len() < 3 {
        Stability::Indeterminate(Reason::DegenerateSupport)
    } else {
        let m = signed_margin(
            &hull,
            (projected_com - origin).dot(axis_x),
            (projected_com - origin).dot(axis_y),
        );
        report.signed_margin = Some(m);
        if m >= -EPS {
            Stability::Stable { signed_margin: m }
        } else {
            Stability::Unstable { signed_margin: m }
        }
    };
    report
}

fn convex_hull(points: Vec<(f64, f64, DVec3)>) -> Vec<(f64, f64, DVec3)> {
    if points.len() <= 2 {
        return points;
    }
    let cross = |o: (f64, f64, DVec3), a: (f64, f64, DVec3), b: (f64, f64, DVec3)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let mut lower = Vec::new();
    for p in points.iter().copied() {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= EPS {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::new();
    for p in points.iter().rev().copied() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= EPS {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn signed_margin(hull: &[(f64, f64, DVec3)], x: f64, y: f64) -> f64 {
    let mut margin = f64::INFINITY;
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        margin = margin.min((dx * (y - a.1) - dy * (x - a.0)) / dx.hypot(dy));
    }
    margin
}

#[cfg(test)]
mod tests {
    use super::*;
    fn body(id: u64, x: f64, velocity: DVec3) -> Body {
        Body {
            id,
            mass: 1.0,
            center: DVec3::new(x, 0., 1.),
            linear: velocity,
            angular: DVec3::ZERO,
            gravity: DVec3::NEG_Z,
            gripped: false,
            prescribed: false,
        }
    }
    fn base() -> Body {
        body(99, 0., DVec3::ZERO)
    }
    fn support(id: u64, p: DVec3) -> Contact {
        Contact {
            first: id,
            second: 99,
            point: p,
            normal: DVec3::NEG_Z,
            normal_impulse: 1.0,
        }
    }
    fn tilted_support(id: u64, p: DVec3) -> Contact {
        Contact {
            first: id,
            second: 99,
            point: p,
            normal: DVec3::new(0.5, 0., -1.).normalize(),
            normal_impulse: 1.,
        }
    }
    #[test]
    fn balanced_and_loaded_com() {
        let contacts = [
            support(1, DVec3::new(-1., -1., 0.)),
            support(1, DVec3::new(1., -1., 0.)),
            support(1, DVec3::new(1., 1., 0.)),
            support(1, DVec3::new(-1., 1., 0.)),
        ];
        let r = analyze(&[body(1, 0., DVec3::ZERO), base()], &[1], &contacts);
        assert!(
            matches!(r.stability,Stability::Stable{signed_margin} if (signed_margin-1.).abs()<1e-8)
        );
        let loaded = analyze(&[body(1, 2., DVec3::ZERO), base()], &[1], &contacts);
        assert!(matches!(loaded.stability, Stability::Unstable { .. }));
    }
    #[test]
    fn translation_is_dynamic_but_hull_is_available() {
        let cs = [support(1, DVec3::ZERO), support(1, DVec3::X)];
        let r = analyze(&[body(1, 0., DVec3::X), base()], &[1], &cs);
        assert_eq!(r.stability, Stability::Indeterminate(Reason::Moving));
        assert_eq!(r.support_hull.len(), 2);
    }
    #[test]
    fn swapping_contact_endpoints_and_reversing_normal_is_equivalent() {
        let forward = support(1, DVec3::ZERO);
        let reverse = Contact {
            first: forward.second,
            second: forward.first,
            normal: -forward.normal,
            ..forward
        };
        let bodies = [body(1, 0., DVec3::ZERO), base()];
        assert_eq!(
            analyze(&bodies, &[1], &[forward]),
            analyze(&bodies, &[1], &[reverse])
        );
    }
    #[test]
    fn tilted_plane_uses_real_projection_and_world_points() {
        let contacts = [
            tilted_support(1, DVec3::new(-1., -1., -0.5)),
            tilted_support(1, DVec3::new(1., -1., 0.5)),
            tilted_support(1, DVec3::new(1., 1., 0.5)),
            tilted_support(1, DVec3::new(-1., 1., -0.5)),
        ];
        let report = analyze(&[body(1, 0., DVec3::ZERO), base()], &[1], &contacts);
        assert_eq!(report.support_hull.len(), 4);
        assert!(
            report
                .support_hull
                .iter()
                .any(|point| *point == DVec3::new(1., 1., 0.5))
        );
        assert!(
            report
                .gravity_projection
                .unwrap()
                .abs_diff_eq(DVec3::ZERO, 1e-8)
        );
        assert!(matches!(report.stability, Stability::Stable { .. }));
    }
    #[test]
    fn one_or_two_support_points_are_degenerate() {
        let point = analyze(
            &[body(1, 0., DVec3::ZERO), base()],
            &[1],
            &[support(1, DVec3::ZERO)],
        );
        assert!(point.signed_margin.is_none());
        assert_eq!(
            point.stability,
            Stability::Indeterminate(Reason::DegenerateSupport)
        );
        let line = analyze(
            &[body(1, 0., DVec3::ZERO), base()],
            &[1],
            &[support(1, DVec3::ZERO), support(1, DVec3::X)],
        );
        assert!(line.signed_margin.is_none());
        assert_eq!(
            line.stability,
            Stability::Indeterminate(Reason::DegenerateSupport)
        );
    }
    #[test]
    fn disconnected_and_non_coplanar_are_not_stable() {
        let bs = [body(1, 0., DVec3::ZERO), body(2, 0., DVec3::ZERO), base()];
        let cs = [
            support(1, DVec3::ZERO),
            support(2, DVec3::new(1., 0., 1.)),
            support(1, DVec3::new(0., 1., 0.)),
        ];
        assert_eq!(
            analyze(&bs, &[1, 2], &cs).stability,
            Stability::Indeterminate(Reason::DisconnectedGroup)
        );
        let link = Contact {
            first: 1,
            second: 2,
            point: DVec3::ZERO,
            normal: DVec3::X,
            normal_impulse: 1.,
        };
        let third = Contact {
            first: 2,
            second: 99,
            point: DVec3::new(0., 1., 1.),
            normal: DVec3::new(0.5, 0., -1.).normalize(),
            normal_impulse: 1.,
        };
        let off_plane = support(1, DVec3::new(1., 1., 0.));
        assert_eq!(
            analyze(&bs, &[1, 2], &[cs[0], cs[1], third, off_plane, link]).stability,
            Stability::Indeterminate(Reason::NonCoplanarSupports)
        );
    }
    #[test]
    fn invalid_input_and_no_gravity_are_reported() {
        assert_eq!(
            analyze(&[], &[], &[]).stability,
            Stability::Indeterminate(Reason::EmptyGroup)
        );
        let mut no_gravity = body(1, 0., DVec3::ZERO);
        no_gravity.gravity = DVec3::ZERO;
        assert_eq!(
            analyze(&[no_gravity], &[1], &[]).stability,
            Stability::Indeterminate(Reason::NoGravity)
        );
        let bad = Body {
            mass: f64::NAN,
            ..body(1, 0., DVec3::ZERO)
        };
        assert_eq!(
            analyze(&[bad], &[1], &[]).stability,
            Stability::Indeterminate(Reason::InvalidBody)
        );
    }

    #[test]
    fn loaded_group_excludes_internal_support_and_keeps_moving_base_relative() {
        let v = DVec3::X * 80.;
        let mut bs = [
            body(1, 0., v),
            body(2, 0.8, v),
            body(99, 0., v),
            body(98, 0., v),
        ];
        bs[1].mass = 3.;
        let cs = [
            support(1, DVec3::new(-1., -1., 0.)),
            support(1, DVec3::new(1., -1., 0.)),
            Contact {
                second: 98,
                ..support(1, DVec3::new(1., 1., 0.))
            },
            support(1, DVec3::new(-1., 1., 0.)),
            Contact {
                second: 1,
                ..support(2, DVec3::new(0.8, 0., 1.5))
            },
        ];
        let group = analyze(&bs, &[1, 2], &cs);
        assert_eq!(group.total_mass, Some(4.));
        assert!((group.signed_margin.unwrap() - 0.4).abs() < EPS);
        assert!(analyze(&bs, &[1], &cs).signed_margin.is_none());
        bs[3].linear.y = 0.01;
        assert_eq!(
            analyze(&bs, &[1, 2], &cs).stability,
            Stability::Indeterminate(Reason::Moving)
        );
        bs[3].linear = v;
        bs[0].angular.z = 0.01;
        assert!(analyze(&bs, &[1, 2], &cs).signed_margin.is_none());
    }

    #[test]
    fn large_world_position_does_not_hide_a_step_or_opposing_pressure() {
        let mut bs = [body(1, 0., DVec3::ZERO), base()];
        let offset = 1e7 * DVec3::X;
        bs[0].center += offset;
        let mut cs = [
            support(1, offset),
            support(1, offset + DVec3::X),
            support(1, offset + DVec3::Y),
        ];
        cs[2].point.z = 0.001;
        assert_eq!(
            analyze(&bs, &[1], &cs).stability,
            Stability::Indeterminate(Reason::NonCoplanarSupports)
        );
        cs[2].point.z = 0.;
        cs[2].normal = DVec3::Z;
        assert_eq!(
            analyze(&bs, &[1], &cs).stability,
            Stability::Indeterminate(Reason::NonBottomPressure)
        );
    }
}
