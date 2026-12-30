use super::{ContactRef, ManifoldStore, SolverVel, diagnostics::Diagnostics};
use crate::solver::kernel::State;
use crate::solver::kernel::dynamics::ccd::ccd_solver::SweepHit;
use crate::solver::kernel::dynamics::solver::contact_constraint::ContactConstraintNormalPart;
use crate::solver::kernel::dynamics::{RigidBody, RigidBodyHandle, RigidBodySet};
use crate::solver::kernel::math::{Real, Vector};
use crate::solver::kernel::pipeline::toi::SolvedPass;
use crate::solver::simulation::vector;

const ROUNDS: usize = 2;
const ROUND_OFF: Real = 128. * Real::EPSILON;

#[derive(Clone, Copy, PartialEq)]
struct Translation {
    velocity: Vector,
    inv_mass: Real,
}

impl Translation {
    fn read(body: &RigidBody) -> Option<Self> {
        if body.angvel() != Vector::ZERO || body.colliders().len() != 1 {
            return None;
        }
        let inv_mass = if body.is_dynamic() {
            let im = body.mprops.effective_inv_mass;
            if body.is_sleeping()
                || body.ccd_vels != body.vels
                || im.x <= 0.
                || im != Vector::splat(im.x)
            {
                return None;
            }
            im.x
        } else if body.is_fixed() && body.linvel() == Vector::ZERO {
            0.
        } else {
            return None;
        };
        Some(Self {
            velocity: body.linvel(),
            inv_mass,
        })
    }
}

pub(crate) struct SweepProjection {
    time: Real,
    bodies: [RigidBodyHandle; 2],
    input: [Translation; 2],
    normal: Vector,
    impulse: Real,
    velocity: [Vector; 2],
    last_delta: [Vector; 2],
}

impl SweepProjection {
    pub(crate) fn predict(hits: &[SweepHit], state: &State) -> Option<Self> {
        let hit = hits.first()?;
        if hits.iter().skip(1).any(|other| {
            other.colliders != hit.colliders || other.site.point.n_a != hit.site.point.n_a
        }) {
            return None;
        }
        for co in hit.colliders.map(|id| &state.colliders[id]) {
            if co.material.restitution != 0. || co.contact_skin() != 0. {
                return None;
            }
            co.geometry.as_ref()?.single_box()?;
        }
        let [a, b] = hit.bodies.map(|h| &state.bodies[h]);
        if !a.is_dynamic() && !b.is_dynamic() {
            return None;
        }
        let input = [Translation::read(a)?, Translation::read(b)?];
        let normal = a.position().rotation * vector(hit.site.point.n_a);
        let relative = input[0].velocity - input[1].velocity;
        let speed = relative.dot(normal);
        if speed <= 0. || (relative - normal * speed).length() > ROUND_OFF * speed {
            return None;
        }

        // 通过质心的合力没有角分量。到达后必须在真实流形上找到等效的支撑点。
        let mut row = ContactConstraintNormalPart::<Real> {
            torque_dir1: Vector::ZERO,
            torque_dir2: Vector::ZERO,
            ii_torque_dir1: Vector::ZERO,
            ii_torque_dir2: Vector::ZERO,
            rhs: 0.,
            rhs_wo_bias: 0.,
            impulse: 0.,
            impulse_accumulator: 0.,
            r: (input[0].inv_mass + input[1].inv_mass).recip(),
            cfm_factor: 1.,
            r_mat_elts: [0.; 2],
        };
        let [im1, im2] = input.map(|s| Vector::splat(s.inv_mass));
        let mut velocities = input.map(|s| {
            let mut v = SolverVel::<Real>::default();
            v.linear = s.velocity;
            v
        });
        let mut before = [Vector::ZERO; 2];
        for _ in 0..ROUNDS {
            let [v1, v2] = &mut velocities;
            before = [v1.linear, v2.linear];
            row.solve(&-normal, &im1, &im2, v1, v2);
        }
        let velocity = velocities.map(|v| v.linear);
        let max_speed = state.integration_parameters.max_linear_velocity();
        if !row.impulse.is_finite()
            || row.impulse <= 0.
            || (velocity[0] - velocity[1]).length() > ROUND_OFF * speed
            || velocity
                .iter()
                .any(|v| !v.is_finite() || v.length() > max_speed)
        {
            return None;
        }
        Some(Self {
            time: hit.at,
            bodies: hit.bodies,
            input,
            normal,
            impulse: row.impulse,
            velocity,
            last_delta: std::array::from_fn(|i| velocity[i] - before[i]),
        })
    }

    pub(super) fn commit(
        &self,
        pass: &SolvedPass,
        bodies: &mut RigidBodySet,
        store: &ManifoldStore,
        diagnostics: &mut Diagnostics,
    ) -> bool {
        let [first, second, _, fourth] = pass.rows.as_slice() else {
            return false;
        };
        if self.time != pass.window.time
            || (first.edge, first.ordinal) != (fourth.edge, fourth.ordinal)
            || pass.affected.iter().any(|h| !self.bodies.contains(h))
        {
            return false;
        }
        let id = ContactRef {
            edge: first.edge as u32,
            manifold: first.ordinal as u32,
        };
        let m = store.get(id);
        let data = &m.data;
        let [Some(a), Some(b)] = [data.rigid_body1, data.rigid_body2] else {
            return false;
        };
        let (order, normal) = if [a, b] == self.bodies {
            ([0, 1], self.normal)
        } else if [b, a] == self.bodies {
            ([1, 0], -self.normal)
        } else {
            return false;
        };
        if data.restitution != 0.
            || (normal - data.normal).length() > ROUND_OFF
            || data.solver_contacts.iter().any(|sc| {
                sc.tangent_velocity != Vector::ZERO
                    || sc.dist.abs() > crate::precision::RIGID_CONTACT_M
            })
        {
            return false;
        }
        let arms = [first, second].map(|r| {
            let p = m.points[r.point as usize].data;
            [p.solver_dp1, p.solver_dp2]
        });
        for (side, i) in order.into_iter().enumerate() {
            let body = &bodies[self.bodies[i]];
            if Translation::read(body) != Some(self.input[i]) {
                return false;
            }
            if !body.is_dynamic() {
                continue;
            }
            if data.solver_body_ids[side] != body.ids.active_set_id
                || (if side == 0 {
                    data.relative_dominance > 0
                } else {
                    data.relative_dominance < 0
                })
            {
                return false;
            }
            let sum = arms[0][side] + arms[1][side];
            if sum.cross(normal).length() > ROUND_OFF * arms[0][side].length().max(1.) {
                return false;
            }
        }
        diagnostics.projected(
            &pass.rows,
            std::array::from_fn(|side| (data.solver_body_ids[side], self.last_delta[order[side]])),
            ROUNDS,
        );
        // 此时尚未启动并行求解，且闭包中只有这一个流形。
        let m = unsafe { store.get_mut(id) };
        for r in &pass.rows {
            let p = &mut m.points[r.point as usize].data;
            let impulse = if r.row < 2 { self.impulse * 0.5 } else { 0. };
            *p = crate::solver::kernel::geometry::ContactData {
                solver_dp1: p.solver_dp1,
                solver_dp2: p.solver_dp2,
                loaded: impulse > 0.,
                impulse,
                ..Default::default()
            };
        }
        for &h in &pass.affected {
            let body = bodies.index_mut_internal(h);
            body.vels.linvel = self.velocity[usize::from(h == self.bodies[1])];
            body.ccd_vels = body.vels;
            body.drift_supported = false;
        }
        true
    }
}
