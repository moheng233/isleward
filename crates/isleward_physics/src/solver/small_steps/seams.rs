use crate::solver::{
    Body, Constraint, DVec3, LocalTree, PENETRATION_M, Pair, SEAM_PROBE_M, Shape, collect_patch,
    contact, internal_face, manifold, support,
};

fn exposed_normal(
    body: &Body,
    tree: &LocalTree,
    leaf: usize,
    c: &Constraint,
    sign: f64,
) -> Option<DVec3> {
    let shape = &tree.colliders()[leaf];
    if shape.hull.is_some() || tree.colliders().len() == 1 {
        return None;
    }
    let outward = sign * c.normal;
    let p = body.pose.local(c.point + 0.5 * c.depth * outward);
    let n = body.pose.rotation.conjugate() * outward;
    if !internal_face(tree, leaf, p, n) {
        return None;
    }
    let mut best = None;
    let mut alignment = 0.;
    for (i, axis) in DVec3::AXES.into_iter().enumerate() {
        let edge = if n[i] > 0. {
            shape.max[i]
        } else {
            shape.min[i]
        };
        if (p[i] - edge).abs() > SEAM_PROBE_M || n[i].abs() <= alignment {
            continue;
        }
        let face = axis * n[i].signum();
        if !internal_face(tree, leaf, p, face) {
            best = Some(body.pose.rotation * (sign * face));
            alignment = n[i].abs();
        }
    }
    best
}

pub(super) fn collect(
    bodies: &[Body],
    pair: Pair,
    left: &LocalTree,
    right: &LocalTree,
    initial: Option<f64>,
    rows: &mut Vec<Constraint>,
) {
    let Some(c) = collect_patch(bodies, pair, left, right, initial, rows, manifold) else {
        return;
    };
    // 倾斜棱的全部见证点可能落在内缝。仅在外露面和对面实际相交的部分恢复承压。
    if c.depth <= PENETRATION_M {
        return;
    }
    let (a, b) = (&bodies[pair.a], &bodies[pair.b]);
    let sa = Shape::new(a.pose, &left.colliders()[pair.ca]);
    let sb = Shape::new(b.pose, &right.colliders()[pair.cb]);
    // 跨缝的棱可以几乎平行于支面。换面前排除已经越过任一盒中面的投影，避免把浅侧碰换算成槽深。
    let facing = |&n: &DVec3| {
        let (amin, amax) = sa.project(n, a.pose.translation);
        let (bmin, bmax) = sb.project(n, a.pose.translation);
        amax - bmin <= 0.5 * (amax - amin).min(bmax - bmin)
    };
    let normal = exposed_normal(a, left, pair.ca, &c, 1.)
        .filter(facing)
        .or_else(|| exposed_normal(b, right, pair.cb, &c, -1.).filter(facing))
        .unwrap_or(c.normal);
    let mut patch = contact::face_gaps(&sa, &sb, normal, c.depth);
    patch.retain(|p| p.depth >= 0.);
    let make = |point, depth| Constraint {
        normal,
        point,
        depth,
        steady: initial.is_some_and(|dt| support::was_still(a, b, point, dt)),
        ..c
    };
    let visible = |row: &Constraint| !row.internal(bodies, left, right);
    let start = rows.len();
    rows.extend(patch.iter().map(|p| make(p.point, p.depth)).filter(visible));
    if rows.len() > start
        || patch.len() < 3
        || sa.nearest_axis(normal).dot(normal) < 0.999
        || sb.nearest_axis(normal).dot(normal) < 0.999
        || left.colliders()[pair.ca].hull.is_some()
        || right.colliders()[pair.cb].hull.is_some()
    {
        return;
    }
    // 凹槽的边沿能同时遮住四角。平面交片内的两侧见证点和深度均可线性插值。
    let n = patch.len() as f64;
    let center = patch.iter().map(|p| p.point).sum::<DVec3>() / n;
    let depth = patch.iter().map(|p| p.depth).sum::<f64>() / n;
    rows.extend(
        patch
            .iter()
            .map(|p| make(0.5 * (p.point + center), 0.5 * (p.depth + depth)))
            .filter(visible),
    );
}
