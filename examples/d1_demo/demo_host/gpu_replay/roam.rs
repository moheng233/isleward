//! T6: motion samples are input to the policy. Only the replay driver knows the route.
use super::{
    Camera, DVec3, DemoWorld, GameResult, LogicalEntityId, RigidPose, SHIP_INDEX, fail, island,
    tour,
};
use crate::demo::TICK_SECONDS;

pub(super) const END: u64 = 4232;
pub(super) const CAPTURES: &[u64] = &[185, 1189, 1199, 1201, 1500, 2976, 4111, 4113];
pub(super) const EDIT_CAPTURES: &[u64] = &[120, 165, 210, 1189, 1190, 1200, 4111, 4112];
pub(super) const LIMIT: u64 = 4 * 1024 * 1024 * 1024;
const NEAR: f64 = 375.;
const RELEASE: f64 = 600.;
const DWELL: u8 = 36;
const CONFIRM: u8 = 6;
const WITHDRAW: u8 = 12;

#[derive(Default, Clone, Copy)]
pub(crate) struct Demand {
    pub velocity: [f64; 3],
    pub wanted: u8,
    pub keep: u8,
    pub exit: u8,
    pub reserved: u64,
    pub source: u64,
    pub target: Option<u64>,
    pub cancelled_gpu_done: Option<u64>,
}

pub(super) struct Policy {
    previous: Option<DVec3>,
    outside: [u8; 3],
    approaching: [u8; 3],
    receding: [u8; 3],
    pub costs: [u64; 3],
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            previous: None,
            outside: [0; 3],
            approaching: [0; 3],
            receding: [0; 3],
            costs: tour::IDS.map(|id| island::source_reservation(tour::location(id).1)),
        }
    }
}

pub(super) fn index(id: LogicalEntityId) -> usize {
    tour::IDS
        .iter()
        .position(|&v| v == id)
        .expect("catalogue island")
}

pub(super) fn fits(costs: [u64; 3], resident: u8, id: LogicalEntityId, limit: u64) -> bool {
    let bit = 1 << index(id);
    resident & bit == 0
        && costs
            .iter()
            .enumerate()
            .filter(|(j, _)| (resident | bit) & (1 << j) != 0)
            .try_fold(0_u64, |n, (_, cost)| n.checked_add(*cost))
            .is_some_and(|n| n <= limit)
}

impl Policy {
    pub fn observe(&mut self, pos: DVec3, visible: u8, resident: u8) -> Demand {
        let has_velocity = self.previous.is_some();
        let velocity = self
            .previous
            .replace(pos)
            .map_or(DVec3::ZERO, |p| (pos - p) / TICK_SECONDS);
        let mut d = Demand {
            velocity: velocity.to_array(),
            ..Default::default()
        };
        let mut best = (u8::MAX, f64::INFINITY);
        for (j, id) in tour::IDS.into_iter().enumerate() {
            let bit = 1 << j;
            let offset = tour::location(id).0 - pos;
            let distance = offset.length();
            let t = (offset.dot(velocity) / velocity.length_squared().max(1e-9)).clamp(0., 12.);
            let closest = (offset - velocity * t).length();
            let seen = visible & bit != 0;
            let near = distance <= NEAR;
            // Short velocity reversals must not create a stream of cancelled jobs.
            let predicted = closest <= 330.;
            let retain = seen || distance <= 480. || closest <= 410.;
            let streak = |n: u8, condition| if condition { n.saturating_add(1) } else { 0 };
            self.approaching[j] = streak(self.approaching[j], predicted);
            self.receding[j] = streak(self.receding[j], !retain);
            // A horizon view may contain the entire catalogue. Wait for a velocity
            // sample before spending the only worker on a distant, lateral island.
            if (seen && has_velocity) || near || self.approaching[j] >= CONFIRM {
                d.wanted |= bit;
                let rank = (
                    if seen && near {
                        0
                    } else if near {
                        1
                    } else if closest <= 410. {
                        2
                    } else {
                        3
                    },
                    closest,
                );
                if resident & bit == 0 && rank < best {
                    best = rank;
                    d.target = Some(id.0);
                }
            }
            if self.receding[j] < WITHDRAW {
                d.keep |= bit;
            }
            self.outside[j] = streak(
                self.outside[j],
                resident & bit != 0 && distance > RELEASE && !retain,
            );
            if self.outside[j] >= DWELL {
                d.exit |= bit;
            }
        }
        d
    }
}

// Travel towards B, reverse, head for C, cross the release boundary seven times,
// then approach A from the south. No request, cancellation or exit is scripted.
fn position(tick: u64) -> DVec3 {
    let a = tour::A.with_z(0.);
    let b = tour::location(tour::IDS[1]).0.with_z(0.);
    let c = tour::location(tour::IDS[2]).0.with_z(0.);
    let south = a - DVec3::Y * 120.;
    match tick {
        0..=1260 => a * (tick as f64 / 1260.),
        1261..=1740 => a.lerp(b, (240 - tick.abs_diff(1500)) as f64 / 1092.),
        1741..=2976 => {
            let progress = match tick {
                ..=2652 => tick - 1740,
                2653..=2796 => 888 + ((tick - 2652) % 48).abs_diff(24),
                _ => tick - 1740 - 144,
            };
            a.lerp(c, progress as f64 / 1092.)
        }
        2977..=3992 => c.lerp(south, (tick - 2976) as f64 / 1016.),
        _ => south + DVec3::Y * ((tick - 3992) as f64 * 40. * TICK_SECONDS),
    }
}

pub(super) fn fly(world: &mut DemoWorld, camera: &mut Camera, tick: u64) -> GameResult {
    if tick <= 1260 {
        return tour::fly(world, camera, tick);
    }
    // The ship strafes with fixed attitude, so reversals never cut the camera.
    let pos = world.origin + position(tick);
    world.entities[SHIP_INDEX].pose = RigidPose::new(pos, glam::DQuat::IDENTITY)
        .map_err(|e| fail(format_args!("roam: {e:?}")))?;
    camera.position = pos + DVec3::new(-6., -9., 18.);
    camera.yaw = 14_f64.atan2(6.);
    camera.pitch = -1.12;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_position_opposite_velocity_and_visible_priority() {
        let mut policy = Policy::default();
        for i in 0..=6 {
            let p = tour::A - DVec3::Y * (704. - i as f64 * 2. / 3.);
            let d = policy.observe(p, 0, 0);
            assert_eq!(d.target, (i == 6).then_some(tour::IDS[0].0));
        }
        let p = tour::A - DVec3::Y * 700.;
        assert_eq!(
            policy.observe(p + DVec3::Y * 0.66, 5, 0).target,
            Some(tour::IDS[0].0)
        );
        assert_eq!(policy.observe(p, 0, 0).target, None);
        for i in 0..100 {
            let d = policy.observe(p + DVec3::Y * (i % 2) as f64 * 0.66, 0, 0);
            assert_eq!(d.target, None);
            assert_ne!(d.keep & 1, 0);
        }
        for _ in 0..WITHDRAW {
            policy.observe(p, 0, 0);
        }
        assert_eq!(policy.observe(p, 0, 0).keep & 1, 0);
        assert_eq!(policy.observe(tour::A, 0, 0).target, Some(tour::IDS[0].0));
    }

    #[test]
    fn harbor_horizon_prioritizes_intercept_over_closer_lateral_island() {
        let mut policy = Policy::default();
        let origin = DVec3::ZERO;
        assert!(tour::location(tour::THIRD).0.length() < tour::A.length());
        assert_eq!(policy.observe(origin, 7, 0).target, None);
        assert_eq!(
            policy.observe(DVec3::Y * (40. * TICK_SECONDS), 7, 0).target,
            Some(tour::IDS[0].0)
        );
        let mut still = Policy::default();
        still.observe(origin, 0, 0);
        assert_eq!(still.observe(origin, 4, 0).target, Some(tour::THIRD.0));
        assert_eq!(still.observe(tour::A, 7, 0).target, Some(tour::IDS[0].0));
    }

    #[test]
    fn only_sustained_unseen_departure_can_evict() {
        let mut p = Policy::default();
        let pos = tour::A - DVec3::Y * 601.;
        for _ in 0..3 {
            for _ in 1..DWELL {
                assert_eq!(p.observe(pos, 0, 1).exit, 0);
            }
            assert_eq!(p.observe(pos, 1, 1).exit, 0);
        }
        for _ in 1..DWELL {
            assert_eq!(p.observe(pos, 0, 1).exit, 0);
        }
        assert_eq!(p.observe(pos, 0, 1).exit, 1);
        assert_eq!(p.observe(pos, 0, 0).exit, 0);
    }

    #[test]
    fn admission_counts_bytes_and_rejects_overflow_or_duplicate() {
        let b = tour::IDS[1];
        assert!(fits([10, 20, 30], 1, b, 30));
        assert!(!fits([10, 20, 30], 1, b, 29));
        assert!(!fits([10, 20, 30], 2, b, 30));
        assert!(!fits([u64::MAX, 20, 30], 1, b, u64::MAX));
        let costs = Policy::default().costs;
        for id in &tour::IDS[1..] {
            assert!(fits(costs, 1, *id, LIMIT), "{costs:?}");
        }
        assert!(!fits(costs, 3, tour::THIRD, LIMIT), "{costs:?}");
    }

    #[test]
    fn route_does_not_teleport_or_evict_on_boundary_reversals() {
        let mut p = Policy::default();
        let mut crossed = 0;
        for tick in 1..=END {
            let (last, now) = (position(tick - 1), position(tick));
            assert!(last.distance(now) <= 40. * TICK_SECONDS + 1e-9, "{tick}");
            let d = p.observe(now, 0, 1);
            if (1740..=2976).contains(&tick) {
                crossed += usize::from(
                    (last.distance(tour::A) > RELEASE) != (now.distance(tour::A) > RELEASE),
                );
                if tick <= 2796 {
                    assert_eq!(d.exit & 1, 0);
                }
                if tick == 2976 {
                    assert_eq!(d.exit & 1, 1);
                }
            }
        }
        assert_eq!(crossed, 7);
    }
}
