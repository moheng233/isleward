// Adapted by Isleward from Rapier b0f27467, src/geometry/manifold_reduction.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::geometry::{Contact, ContactManifold};
use crate::solver::kernel::math::Real;

pub(super) fn distinct_contacts(
    manifold: &ContactManifold,
    selected: &mut [usize; 4],
    eligible: impl Fn(&Contact) -> bool,
) -> Option<usize> {
    let mut len = 0;
    for (i, p) in manifold.points.iter().enumerate() {
        if !eligible(p) {
            continue;
        }
        if selected[..len].iter().any(|&j| {
            let q = &manifold.points[j];
            p.local_p1 == q.local_p1 && p.local_p2 == q.local_p2 && p.dist == q.dist
        }) {
            continue;
        }
        *selected.get_mut(len)? = i;
        len += 1;
    }
    Some(len)
}

pub(crate) fn reduce_manifold_naive(
    manifold: &ContactManifold,
    selected: &mut [usize; 4],
    num_selected: &mut usize,
    eligible: impl Fn(&Contact) -> bool,
) {
    if let Some(count) = distinct_contacts(manifold, selected, &eligible) {
        *num_selected = count;
        return;
    }
    *num_selected = selected.len();
    let candidates = || {
        manifold
            .points
            .iter()
            .enumerate()
            .filter(|(_, p)| eligible(p))
    };
    // 1. Find the deepest contact.
    *selected = [usize::MAX; 4];

    let mut deepest_dist = Real::MAX;
    for (i, pt) in candidates() {
        if pt.dist < deepest_dist {
            deepest_dist = pt.dist;
            selected[0] = i;
        }
    }

    if selected[0] == usize::MAX {
        *num_selected = 0;
        return;
    }

    // 2. Find the point that is the furthest from the deepest point.
    let selected_a = manifold.points[selected[0]].local_p1;
    let mut furthest_dist = -Real::MAX;
    for (i, pt) in candidates() {
        let dist = (pt.local_p1 - selected_a).length_squared();
        if i != selected[0] && dist > furthest_dist {
            furthest_dist = dist;
            selected[1] = i;
        }
    }

    if selected[1] == usize::MAX {
        *num_selected = 1;
        return;
    }

    // 3. Now find the two points furthest from the segment we built so far.
    let selected_b = manifold.points[selected[1]].local_p1;

    if selected_a == selected_b {
        *num_selected = 1;
        return;
    }

    let selected_ab = selected_b - selected_a;
    let tangent = selected_ab.cross(manifold.local_n1);

    // Find the points that minimize and maximize the dot product with the tangent.
    let mut min_dot = Real::MAX;
    let mut max_dot = -Real::MAX;
    for (i, pt) in candidates() {
        if i == selected[0] || i == selected[1] {
            continue;
        }

        let dot = (pt.local_p1 - selected_a).dot(tangent);
        if dot < min_dot {
            min_dot = dot;
            selected[2] = i;
        }

        if dot > max_dot {
            max_dot = dot;
            selected[3] = i;
        }
    }

    if selected[2] == usize::MAX {
        *num_selected = 2;
    } else if selected[2] == selected[3] {
        *num_selected = 3;
    } else {
        *num_selected = 4;
    }
}
