use super::{ContactRef, ManifoldStore, SolverVel, diagnostics::Diagnostics};
use crate::solver::kernel::State;
use crate::solver::kernel::dynamics::ccd::ccd_solver::SweepHit;
use crate::solver::kernel::dynamics::solver::contact_constraint::ContactConstraintNormalPart;
use crate::solver::kernel::dynamics::{RigidBody, RigidBodyHandle, RigidBodySet, RigidBodyType};
use crate::solver::kernel::geometry::ColliderHandle;
use crate::solver::kernel::math::{Real, Vector};
use crate::solver::kernel::pipeline::toi::{SolvedPass, SolvedRow};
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
        } else if (body.is_fixed() && body.linvel() == Vector::ZERO)
            || (body.body_type() == RigidBodyType::KinematicVelocityBased && !body.is_sleeping())
        {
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

#[derive(Default)]
pub(crate) struct SweepProjection {
    pairs: Vec<NormalProjection>,
}

impl SweepProjection {
    pub(crate) fn clear(&mut self) {
        self.pairs.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    pub(crate) fn predict(&mut self, hits: &[SweepHit], state: &State) {
        self.clear();
        if cfg!(feature = "avbd") {
            return;
        }
        for group in hits.chunk_by(|a, b| a.colliders == b.colliders) {
            let Some(pair) = NormalProjection::predict(group, state) else {
                self.clear();
                return;
            };
            self.pairs.push(pair);
        }
    }

    pub(crate) fn bind(&mut self, state: &State) {
        // 扫掠时接触边可能尚未建立，必须在到达姿态更新窄相后取号。
        for p in &mut self.pairs {
            let Some(edge) = p.independent_edge(state) else {
                self.clear();
                return;
            };
            p.edge = edge;
        }
        self.pairs.sort_unstable_by_key(|p| p.edge);
    }

    pub(super) fn commit(
        pass: &mut SolvedPass,
        bodies: &mut RigidBodySet,
        store: &ManifoldStore,
        diagnostics: &mut Diagnostics,
    ) -> bool {
        let (groups, remainder) = pass.rows.as_chunks::<4>();
        let pairs = &mut pass.projection.pairs;
        if pairs.is_empty() || !remainder.is_empty() || groups.len() != pairs.len() {
            return false;
        }
        let mut dynamic_ends = 0;
        for (p, rows) in pairs.iter_mut().zip(groups) {
            if p.time != pass.window.time || !p.bind_diagonal(rows, bodies, store) {
                return false;
            }
            dynamic_ends += p.input.iter().filter(|s| s.inv_mass > 0.).count();
        }
        // 此时无关节且所有接触行均已匹配，闭包中的动态体去重后必须和端点数一致。
        if dynamic_ends != pass.affected.len() {
            return false;
        }
        for (p, rows) in pairs.iter().zip(groups) {
            p.write_back(rows, bodies, store, diagnostics);
        }
        true
    }
}

struct NormalProjection {
    colliders: [ColliderHandle; 2],
    edge: u32,
    opposite: usize,
    time: Real,
    bodies: [RigidBodyHandle; 2],
    input: [Translation; 2],
    normal: Vector,
    impulse: Real,
    velocity: [Vector; 2],
    last_delta: [Vector; 2],
}

impl NormalProjection {
    fn predict(hits: &[SweepHit], state: &State) -> Option<Self> {
        let hit = hits.first()?;
        if hits
            .iter()
            .skip(1)
            .any(|other| other.at != hit.at || other.site.point.n_a != hit.site.point.n_a)
        {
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
            colliders: hit.colliders,
            edge: u32::MAX,
            opposite: 0,
            time: hit.at,
            bodies: hit.bodies,
            input,
            normal,
            impulse: row.impulse,
            velocity,
            last_delta: std::array::from_fn(|i| velocity[i] - before[i]),
        })
    }

    fn independent_edge(&self, state: &State) -> Option<u32> {
        let [a, b] = self.colliders;
        let edge = state.narrow_phase.contact_edge(a, b)?;
        if self.input.iter().any(|s| s.inv_mass == 0.) {
            return Some(edge);
        }
        // 另一条尚未闭合的动态边也可能在余程接管载荷，保留整条链的逐点冲量分配。
        for h in self.colliders {
            for other in state.narrow_phase.contact_candidates_with(h) {
                if !self.colliders.contains(&other)
                    && state.bodies[state.colliders[other].parent()?].is_dynamic()
                {
                    return None;
                }
            }
        }
        Some(edge)
    }

    fn bind_diagonal(
        &mut self,
        rows: &[SolvedRow; 4],
        bodies: &RigidBodySet,
        store: &ManifoldStore,
    ) -> bool {
        let [first, _, _, fourth] = rows;
        if self.edge as usize != first.edge
            || (first.edge, first.ordinal) != (fourth.edge, fourth.ordinal)
        {
            return false;
        }
        let id = ContactRef {
            edge: first.edge as u32,
            manifold: first.ordinal as u32,
        };
        let m = store.get(id);
        let data = &m.data;
        if data.solver_contacts.len() != 4 {
            return false;
        }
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
        }
        // 规定速度的平台有自己的质心，窄相按双方质心排序时前两点未必是动态端的对角。
        let arms = rows.map(|r| {
            let p = &m.points[r.point as usize].data;
            [p.solver_dp1, p.solver_dp2]
        });
        let balanced = |j: usize, k: usize| {
            order.into_iter().enumerate().all(|(side, i)| {
                self.input[i].inv_mass == 0.
                    || (arms[j][side] + arms[k][side]).cross(normal).length()
                        <= ROUND_OFF * arms[j][side].length().max(1.)
            })
        };
        let Some([opposite, _, _]) = [[1, 2, 3], [2, 1, 3], [3, 1, 2]]
            .into_iter()
            .find(|&[j, k, l]| balanced(0, j) && balanced(k, l))
        else {
            return false;
        };
        self.opposite = opposite;
        true
    }

    fn write_back(
        &self,
        rows: &[SolvedRow; 4],
        bodies: &mut RigidBodySet,
        store: &ManifoldStore,
        diagnostics: &mut Diagnostics,
    ) {
        let id = ContactRef {
            edge: self.edge,
            manifold: rows[0].ordinal as u32,
        };
        // 整批验证完成且并行求解尚未启动，每条边只有一个流形写入者。
        let m = unsafe { store.get_mut(id) };
        let first = usize::from(m.data.rigid_body1 != Some(self.bodies[0]));
        diagnostics.projected(
            rows,
            std::array::from_fn(|side| {
                (m.data.solver_body_ids[side], self.last_delta[first ^ side])
            }),
            ROUNDS,
        );
        for r in rows {
            let p = &mut m.points[r.point as usize].data;
            let impulse = if r.row == 0 || r.row == self.opposite {
                self.impulse * 0.5
            } else {
                0.
            };
            *p = crate::solver::kernel::geometry::ContactData {
                solver_dp1: p.solver_dp1,
                solver_dp2: p.solver_dp2,
                loaded: impulse > 0.,
                impulse,
                ..Default::default()
            };
        }
        for (i, h) in self.bodies.into_iter().enumerate() {
            if self.input[i].inv_mass == 0. {
                continue;
            }
            let body = bodies.index_mut_internal(h);
            body.vels.linvel = self.velocity[i];
            body.ccd_vels = body.vels;
            body.drift_supported = false;
        }
    }
}
