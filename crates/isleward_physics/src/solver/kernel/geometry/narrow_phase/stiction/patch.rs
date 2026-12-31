use super::*;

fn arm(m: &ContactManifold, row: &SolverContact) -> Vector {
    m.points[row.contact_indices()[0] as usize].data.solver_dp2
}

pub(in super::super) fn update(
    manifolds: &mut [ContactManifold],
    bodies: [Option<&RigidBody>; 2],
    [first, second]: [Pose; 2],
    pose12: Pose,
    previous: Option<Box<FrictionAnchor>>,
    changed: bool,
) -> Option<Box<FrictionAnchor>> {
    let [Some(a), Some(b)] = bodies else {
        return None;
    };
    if changed || !a.is_dynamic() || !b.is_dynamic() {
        return None;
    }
    let seed = manifolds
        .iter()
        .find(|m| !m.data.solver_contacts.is_empty())?;
    let n = seed.data.normal;
    if supports_load(n, b) == supports_load(-n, a) {
        return None;
    }
    let local_normal = first.rotation.inverse() * n;
    let previous = previous.filter(|old| old.local_normal.dot(local_normal) > SAME_FACE_COS);
    let tangent = |v: Vector| v - n * n.dot(v);
    let slip = |p, anchor: &FrictionAnchor| {
        let initial = anchor
            .pose12
            .transform_point(second.inverse_transform_point(p));
        tangent(first.transform_point(initial) - p)
    };
    let mut origin = None;
    let mut side = Vector::ZERO;
    let mut footprint = [(Vector::ZERO, 0.); 3];
    let mut count = 0;
    for m in manifolds
        .iter()
        .filter(|m| !m.data.solver_contacts.is_empty())
    {
        if m.data.relative_dominance != 0
            || m.data.restitution != 0.
            || m.data.friction <= 0.
            || m.data.normal.dot(n) <= SAME_FACE_COS
        {
            return None;
        }
        for row in &m.data.solver_contacts {
            if row.dist > CONTACT_BAND_M {
                continue;
            }
            let r = arm(m, row);
            let p = b.center_of_mass() + r;
            let d = r - *origin.get_or_insert(r);
            if d.dot(n).abs() > CONTACT_BAND_M {
                return None;
            }
            let distinct = match count {
                0 => true,
                1 => {
                    side = n.cross(d);
                    side.length_squared() > RIGID_CONTACT_M.powi(2)
                }
                2 => side.dot(d).powi(2) > side.length_squared() * RIGID_CONTACT_M.powi(2),
                _ => false,
            };
            if distinct {
                footprint[count] = (second.inverse_transform_point(p), row.dist);
                count += 1;
            }
            if let Some(anchor) = &previous {
                if slip(p, anchor).length_squared() > MAX_SLIP.powi(2) {
                    return None;
                }
            } else if tangent(a.velocity_at_point(p) - b.velocity_at_point(p)).length_squared()
                > STICK_SPEED_MPS.powi(2)
            {
                return None;
            }
        }
    }
    let Some(anchor) = previous else {
        // 近邻面可先记下材料位置，切向纠偏仍须本次求解有正压力。
        return (count == 3).then(|| {
            Box::new(FrictionAnchor {
                pose12,
                local_normal,
                footprint,
            })
        });
    };
    if count == 0 {
        return None;
    }
    if count < 3 {
        let mut near = Real::INFINITY;
        let mut far: Real = 0.;
        for (local, gap) in anchor.footprint {
            let delta = pose12.transform_point(local) - anchor.pose12.transform_point(local);
            let lift = delta.dot(local_normal);
            if (delta - local_normal * lift).length_squared() > MAX_SLIP.powi(2) {
                return None;
            }
            near = near.min(gap + lift);
            far = far.max(gap + lift);
        }
        // 两点留存要求最近顶点到另两点的中点仍在带内，保证至少四分之一的原承载面积。
        // 单点不能验证支撑方向，须整面留存。穿入不抵扣远端抬升。
        let opening = if count == 1 {
            far
        } else {
            (near.max(0.) + far) * 0.5
        };
        if opening > CONTACT_BAND_M {
            return None;
        }
    }
    for m in manifolds {
        for row in &m.data.solver_contacts {
            if row.dist > CONTACT_BAND_M {
                continue;
            }
            let p = b.center_of_mass() + arm(m, row);
            m.points[row.contact_indices()[0] as usize]
                .data
                .stick_offset = slip(p, &anchor) * CORRECTION;
            m.data.solver_flags.insert(SolverFlags::STICKING);
        }
    }
    Some(anchor)
}
