use super::{Body, BroadPhase, DVec3, PENETRATION_M, SmallSteps, block, seams};
use crate::{
    precision::{HULL_MERGE_M, SUPPORT_IMPULSE_NS},
    solver::{CONTACT_DEBUG_LIMIT, ContactDiagnostic, ContactSample, ContactStep, Pair, contact},
};
use std::collections::{BTreeMap, BTreeSet};

impl SmallSteps {
    pub fn translate_impulses(&mut self, delta: DVec3) {
        for impulse in &mut self.impulses {
            impulse.point += delta;
        }
    }

    pub fn contact_frame(&self, broad: &mut BroadPhase, bodies: &[Body], dt: f64) -> ContactStep {
        if dt == 0. || bodies.iter().all(|b| b.prescribed) {
            return ContactStep::default();
        }
        let mut rows = Vec::new();
        broad.for_each_contact_pair(bodies, 0., |p, left, right| {
            seams::collect(bodies, p, left, right, None, &mut rows);
        });
        contact::merge_supports(&mut rows, bodies, |i| broad.local(i).surface(), None);

        let mut frame = ContactStep {
            truncated: rows.len() > CONTACT_DEBUG_LIMIT,
            ..ContactStep::default()
        };
        // 冻结岛保留入睡时的几何误差；冻结姿态上重算的载荷不是新的碰撞。
        let sustained = |p: Pair, depth: f64| {
            depth <= PENETRATION_M
                || [p.a, p.b]
                    .into_iter()
                    .all(|i| bodies[i].prescribed || self.activation.asleep(i))
        };
        let mut anchors = self.steady_patches(bodies, sustained);
        for (i, row) in rows.iter().enumerate() {
            let p = row.pair;
            if let Some(indices) = anchors.get_mut(&p)
                && sustained(p, row.depth)
            {
                indices.push(i);
            }
        }

        for (impulse, pair) in self.impulses.iter().zip(&self.steady_pairs) {
            if let Some(p) = pair
                && let Some(indices) = anchors.get(p)
                && sustained(*p, impulse.penetration)
                && impulse.normal_impulse > SUPPORT_IMPULSE_NS
            {
                let point = impulse.point + (dt - impulse.time) * bodies[p.a].linear;
                let index = indices.iter().copied().find(|&i| {
                    let c = &rows[i];
                    c.normal.dot(impulse.normal) >= 1. - 8. * f64::EPSILON
                        && c.point.abs_diff_eq(point, HULL_MERGE_M)
                });
                if let Some(i) = index {
                    let c = &mut rows[i];
                    c.j += impulse.normal_impulse;
                    c.friction += impulse.friction_impulse;
                    continue;
                }
            }
            if frame.events.len() < CONTACT_DEBUG_LIMIT {
                frame.events.push(sample(impulse));
            } else {
                frame.truncated = true;
            }
        }
        frame.final_contacts = rows
            .iter()
            .take(CONTACT_DEBUG_LIMIT)
            .map(|row| {
                let mut c = sample(&row.diagnostic(bodies, dt));
                c.supporting = row.j > SUPPORT_IMPULSE_NS;
                c
            })
            .collect();
        frame
    }

    fn steady_patches(
        &self,
        bodies: &[Body],
        sustained: impl Fn(Pair, f64) -> bool,
    ) -> BTreeMap<Pair, Vec<usize>> {
        let still = |b: &Body| {
            b.angular == DVec3::ZERO && (b.prescribed || b.sleeping || b.linear == DVec3::ZERO)
        };
        let mut patches = BTreeMap::new();
        let mut hit = BTreeSet::new();
        for (c, pair) in self.impulses.iter().zip(&self.steady_pairs) {
            let Some(p) = pair else {
                hit.extend([c.first, c.second]);
                continue;
            };
            // 同一面内的负载可在角点间重分配，支撑面必须从刻初就已存在。
            if c.time == 0.
                && let (Some(a), Some(b)) = (bodies.get(p.a), bodies.get(p.b))
                && (a.id, b.id) == (c.first, c.second)
                && sustained(*p, c.penetration)
                && still(a)
                && still(b)
                && a.linear == b.linear
            {
                patches.entry(*p).or_default();
            }
        }
        if hit.is_empty() {
            return patches;
        }
        // 同速下落的上层也会传递撞击，规定基座则不把冲击传给其他支撑链。
        let pairs: Vec<_> = patches.keys().copied().collect();
        for group in block::groups(pairs.iter().copied(), bodies) {
            let mut members = group
                .iter()
                .flat_map(|&i| [pairs[i].a, pairs[i].b])
                .filter(|&i| !bodies[i].prescribed);
            if members.any(|i| hit.contains(&bodies[i].id)) {
                for i in group {
                    patches.remove(&pairs[i]);
                }
            }
        }
        patches
    }
}

fn sample(c: &ContactDiagnostic) -> ContactSample {
    ContactSample {
        first: c.first,
        second: c.second,
        time: c.time,
        point: c.point,
        normal: c.normal,
        penetration: c.penetration,
        normal_impulse: c.normal_impulse,
        friction_impulse: c.friction_impulse,
        supporting: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Collider, DT, Mass, Pose};

    fn cube(id: u64, translation: DVec3) -> Body {
        let half = DVec3::splat(0.5);
        Body {
            id,
            pose: Pose {
                translation,
                ..Pose::IDENTITY
            },
            linear: DVec3::ZERO,
            angular: DVec3::ZERO,
            mass: Mass::cuboid(-half, half, 100.),
            colliders: [Collider::cuboid(-half, half)].into(),
            prescribed: id == 1,
            sleeping: false,
            gravity: -9.81 * DVec3::Z,
        }
    }

    #[test]
    fn a_new_contact_in_the_snapshot_cannot_inherit_an_old_sleeping_load() {
        let mut solver = SmallSteps::default();
        let mut broad = BroadPhase::default();
        let mut world = vec![cube(1, -DVec3::Z), cube(2, DVec3::ZERO)];
        for _ in 0..35 {
            solver.step(&mut broad, &mut world, DT).unwrap();
        }
        assert!(world[1].sleeping);
        world.push(cube(3, (1. - 11e-6) * DVec3::Z));
        let frame = solver.contact_frame(&mut broad, &world, DT);
        assert!(frame.events.is_empty());
        assert_eq!(frame.final_contacts.len(), 8);
        for sample in frame.final_contacts {
            assert_eq!(sample.supporting, sample.second == 2);
            assert_eq!(sample.normal_impulse > 0., sample.second == 2);
        }
    }

    #[test]
    fn moving_stack_reports_full_load_once_after_cached_translation() {
        let mut world = [cube(1, -DVec3::Z), cube(2, DVec3::ZERO), cube(3, DVec3::Z)];
        let velocity = DVec3::new(0.75, -0.25, 0.);
        for b in &mut world {
            b.linear = velocity;
        }
        let mut broad = BroadPhase::default();
        let mut solver = SmallSteps::default();
        for _ in 0..2 {
            solver.step(&mut broad, &mut world, DT).unwrap();
            for _ in 0..2 {
                let initial = solver.impulses().to_vec();
                let frame = solver.contact_frame(&mut broad, &world, DT);
                assert_eq!(solver.impulses(), initial);
                assert!(!frame.truncated && frame.events.is_empty());
                assert_eq!(frame.final_contacts.len(), 8);
                for id in [2, 3] {
                    let mut load = DVec3::ZERO;
                    for c in frame.final_contacts.iter().filter(|c| c.second == id) {
                        assert!(c.supporting && c.time == DT);
                        let p = world[id as usize - 1].pose.local(c.point);
                        assert!(p.abs().abs_diff_eq(DVec3::splat(0.5), HULL_MERGE_M));
                        load += c.normal * c.normal_impulse + c.friction_impulse;
                    }
                    let expected = (4 - id) as f64 * 100. * 9.81 * DT;
                    assert!(load.distance(expected * DVec3::Z) < 1e-9);
                }
                for b in &mut world {
                    b.pose.translation += velocity * DT;
                }
                solver.translate_impulses(velocity * DT);
            }
        }
        let empty = solver.contact_frame(&mut broad, &[], DT);
        assert!(empty.final_contacts.is_empty() && empty.events.is_empty() && !empty.truncated);
    }

    #[test]
    fn a_falling_stack_does_not_report_impact_as_support() {
        for gap in [0., 0.08] {
            let mut world = [
                cube(1, -DVec3::Z),
                cube(2, gap * DVec3::Z),
                cube(3, (1. + gap) * DVec3::Z),
            ];
            for b in &mut world[1..] {
                b.linear = -12. * DVec3::Z;
            }
            let mut solver = SmallSteps::default();
            let mut broad = BroadPhase::default();
            solver.step(&mut broad, &mut world, DT).unwrap();
            let frame = solver.contact_frame(&mut broad, &world, DT);
            assert!(!frame.truncated && !frame.events.is_empty());
            assert!(
                frame.final_contacts.iter().all(|c| !c.supporting),
                "gap={gap}"
            );
            let total = frame.events.iter().map(|c| c.normal_impulse).sum::<f64>();
            assert!((total - 300. * (12. + 9.81 * DT)).abs() < 1e-8);
        }
    }

    #[test]
    fn truncation_does_not_turn_omitted_supports_into_impacts() {
        let mut floor = cube(1, -DVec3::Z);
        floor.colliders = [Collider::cuboid(
            DVec3::new(-1., -1., -0.5),
            DVec3::new(1024., 1., 0.5),
        )]
        .into();
        let mut world = vec![floor];
        world.extend(
            (0..CONTACT_DEBUG_LIMIT / 4 + 2).map(|i| cube(2 + i as u64, (2 * i) as f64 * DVec3::X)),
        );
        let mut solver = SmallSteps::default();
        let mut broad = BroadPhase::default();
        solver.step(&mut broad, &mut world, DT).unwrap();
        let frame = solver.contact_frame(&mut broad, &world, DT);
        assert!(frame.truncated && frame.events.is_empty());
        assert_eq!(frame.final_contacts.len(), CONTACT_DEBUG_LIMIT);

        for b in &mut world[2..] {
            b.linear = -12. * DVec3::Z;
        }
        solver.step(&mut broad, &mut world, DT).unwrap();
        let frame = solver.contact_frame(&mut broad, &world, DT);
        assert!(frame.truncated);
        assert_eq!(frame.events.len(), CONTACT_DEBUG_LIMIT);
        assert!(frame.events.iter().all(|c| c.second != 2 && !c.supporting));
        let pressure: f64 = frame
            .final_contacts
            .iter()
            .filter(|c| c.supporting)
            .map(|c| {
                assert_eq!(c.second, 2);
                c.normal_impulse
            })
            .sum();
        assert!((pressure - 100. * 9.81 * DT).abs() < 1e-9);
    }
}
