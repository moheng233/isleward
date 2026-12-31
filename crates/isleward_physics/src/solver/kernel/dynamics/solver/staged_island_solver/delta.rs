use super::{ContactWithCoulombFriction, SIMD_WIDTH, SimdReal, SolverBodies};
use crate::solver::kernel::math::MAX_MANIFOLD_POINTS;

type Chunk = ContactWithCoulombFriction<SimdReal>;
type Wide = [u64; SIMD_WIDTH];
type Motion = [[u64; 3]; 2];

pub(super) const INTERVAL: usize = 8;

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
            return false;
        }
        c.solve(bodies, true, true);
        self.fixed = same && self.unchanged(c, bodies);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::kernel::dynamics::solver::reset_buffer;
    use core::cell::Cell;
    use simba::simd::SimdValue;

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
