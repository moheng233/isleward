use super::{ContactWithCoulombFriction, SIMD_WIDTH, SharedCtx, SimdReal, SolverBodies, claimed};
use crate::solver::kernel::math::MAX_MANIFOLD_POINTS;
use core::sync::atomic::Ordering;

type Chunk = ContactWithCoulombFriction<SimdReal>;
type Wide = [u64; SIMD_WIDTH];
type Motion = [[u64; 3]; 2];

pub(super) const INTERVAL: usize = 8;

#[derive(Clone, Copy)]
pub(super) struct Sweeps {
    pub limit: usize,
    pub track: bool,
}

impl Sweeps {
    pub fn new(configured: usize, advance: bool, single: bool, blocks: usize) -> Self {
        // 无时间增量时没有后续积分来分摊残差，保留连锁传播的精度上限。
        let limit = if advance {
            configured
        } else {
            configured.max(128)
        };
        Self {
            limit,
            track: single && blocks != 0 && limit >= INTERVAL * 3,
        }
    }
}

pub(super) fn omitted(repeat_at: usize, budget: usize) -> usize {
    if repeat_at == 0 {
        return 0;
    }
    // 只省去完整周期，保留真正的末轮投影和末轮前后的观测。
    (budget - repeat_at - 1) / INTERVAL * INTERVAL
}

fn bits(value: SimdReal) -> Wide {
    let lanes: [f64; SIMD_WIDTH] = value.into();
    lanes.map(f64::to_bits)
}

fn motion(bodies: &SolverBodies, slot: u32) -> Motion {
    let v = bodies.get_vel(slot);
    [v.linear, v.angular].map(|axis| axis.to_array().map(f64::to_bits))
}

fn impulses(c: &Chunk, i: usize) -> [Wide; 3] {
    let tangent = c.tangent_part[i].impulse;
    [c.normal_part[i].impulse, tangent.x, tangent.y].map(bits)
}

#[derive(Default)]
pub(super) struct ContactDelta {
    motion: [[Motion; SIMD_WIDTH]; 2],
    impulses: [[Wide; 3]; MAX_MANIFOLD_POINTS],
    fixed: bool,
    pub(super) reused: usize,
}

impl ContactDelta {
    pub(super) fn capture(&mut self, c: &Chunk, bodies: &SolverBodies) {
        self.fixed = false;
        self.motion = [c.solver_vel1, c.solver_vel2].map(|ids| ids.map(|id| motion(bodies, id)));
        for i in 0..c.num_contacts as usize {
            self.impulses[i] = impulses(c, i);
        }
    }

    fn unchanged(&self, c: &Chunk, bodies: &SolverBodies) -> bool {
        for (side, slots) in [c.solver_vel1, c.solver_vel2].iter().enumerate() {
            for (lane, &id) in slots.iter().enumerate() {
                if id != u32::MAX && self.motion[side][lane] != motion(bodies, id) {
                    return false;
                }
            }
        }
        // 重载支撑块也能在常规投影之后单独改写法向冲量。
        (0..c.num_contacts as usize).all(|i| self.impulses[i] == impulses(c, i))
    }

    pub(super) fn project(&mut self, c: &mut Chunk, bodies: &SolverBodies, probe: bool) -> bool {
        if !self.fixed && !probe {
            c.solve(bodies, true, true);
            return true;
        }
        let same = self.unchanged(c, bodies);
        if self.fixed && same {
            self.reused += 1;
            return false;
        }
        c.solve(bodies, true, true);
        self.fixed = same && self.unchanged(c, bodies);
        true
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct JointDelta {
    motion: [Motion; 2],
    impulse: u64,
}

impl SharedCtx<'_> {
    // 单组无偏迭代的检查点必须在所有颜色、溢出行和重载块写回之后。
    pub(super) unsafe fn checkpoint(&self, chunks: &[Chunk], round: usize) {
        let bodies = &self.solver_bodies;
        let first = round + 1 == INTERVAL;
        let mut repeated = !first;
        let deltas = unsafe { claimed(self.deltas) };
        debug_assert_eq!(deltas.len(), chunks.len());
        for (delta, c) in deltas.iter_mut().zip(chunks) {
            if first {
                delta.reused = 0;
            }
            repeated = repeated && delta.unchanged(c, bodies);
            delta.capture(c, bodies);
        }

        let mut joints = self.joint_deltas.iter();
        let mut visit = |a, b, impulse: f64| {
            let state = JointDelta {
                motion: [motion(bodies, a), motion(bodies, b)],
                impulse: impulse.to_bits(),
            };
            let previous = joints.next().unwrap().replace(state);
            repeated &= previous == state;
        };
        for row in self.joint_constraints {
            let joint = row.get();
            visit(joint.solver_vel1[0], joint.solver_vel2[0], joint.impulse);
        }
        for row in self.simd_constraints {
            let joint = row.get();
            let impulses: [f64; SIMD_WIDTH] = joint.impulse.into();
            for (lane, j) in impulses.into_iter().enumerate() {
                visit(joint.solver_vel1[lane], joint.solver_vel2[lane], j);
            }
        }
        debug_assert!(joints.next().is_none());
        if repeated {
            // 迟到的工人可能还在经过更早的屏障，不能只发布一个布尔值。
            self.repeat_at.store(round, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::kernel::dynamics::solver::reset_buffer;
    use core::cell::Cell;
    use simba::simd::SimdValue;

    #[test]
    fn only_complete_periods_before_the_last_sweep_are_omitted() {
        for budget in 128..=145 {
            assert_eq!(omitted(0, budget), 0);
            for at in (2 * INTERVAL - 1..budget).step_by(INTERVAL) {
                let skip = omitted(at, budget);
                assert!(skip.is_multiple_of(INTERVAL));
                assert!((1..=INTERVAL).contains(&(budget - at - skip)));
            }
        }
    }

    fn contact() -> Chunk {
        let mut rows: Vec<Chunk> = Vec::new();
        // 与正式装配相同，所有字段均为数值或索引，允许全零初值。
        unsafe { reset_buffer(&mut rows, 1) };
        let mut c = rows.pop().unwrap();
        c.num_contacts = 1;
        c.solver_vel1 = [u32::MAX; SIMD_WIDTH];
        c.solver_vel2 = [u32::MAX; SIMD_WIDTH];
        c.solver_vel1[0] = 0;
        c.solver_vel2[0] = 1;
        let one = SimdReal::splat(1.);
        c.dir1.x = one;
        c.im1.x = one;
        c.im2.x = one;
        c.normal_part[0].r = SimdReal::splat(0.5);
        c.normal_part[0].cfm_factor = one;
        c
    }

    #[test]
    fn neighbor_reactivates_a_fixed_contact_without_replaying_its_impulse() {
        let bodies = SolverBodies {
            vels: &[Cell::default(), Cell::default()],
            poses: &[],
            flags: &[],
        };
        let mut c = contact();
        c.normal_part[0].impulse = SimdReal::splat(2.);
        let mut delta = ContactDelta::default();
        delta.capture(&c, &bodies);
        assert!(delta.project(&mut c, &bodies, true));
        assert!(!delta.project(&mut c, &bodies, false));
        let mut v = bodies.get_vel(1);
        v.linear.x = 3.;
        bodies.set_vel(1, v);
        assert!(delta.project(&mut c, &bodies, false));
        assert_eq!(bodies.get_vel(0).linear.x, 1.5);
        assert_eq!(bodies.get_vel(1).linear.x, 1.5);
        assert_eq!(c.normal_part[0].impulse.extract(0), 3.5);
        assert!(!delta.fixed);
    }

    #[test]
    fn every_impulse_and_velocity_bit_invalidates_the_fixed_point() {
        let bodies = SolverBodies {
            vels: &[Cell::default(), Cell::default()],
            poses: &[],
            flags: &[],
        };
        let c = contact();
        let mut delta = ContactDelta::default();
        delta.capture(&c, &bodies);
        assert!(delta.unchanged(&c, &bodies));
        for change in 0..3 {
            let mut edited = c;
            match change {
                0 => edited.normal_part[0].impulse.replace(0, 1.),
                1 => edited.tangent_part[0].impulse.x.replace(0, 1.),
                _ => edited.tangent_part[0].impulse.y.replace(0, 1.),
            }
            assert!(!delta.unchanged(&edited, &bodies));
        }
        let mut v = bodies.get_vel(0);
        v.angular.z = -0.;
        bodies.set_vel(0, v);
        assert!(!delta.unchanged(&c, &bodies));
    }
}
