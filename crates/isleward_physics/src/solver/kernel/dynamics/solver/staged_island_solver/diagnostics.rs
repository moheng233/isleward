use super::{BODY_BATCH, ContactWithCoulombFriction, GroupLayout, SharedCtx, SolverVel, slots};
use crate::solver::kernel::dynamics::RigidBodyHandle;
use crate::solver::kernel::math::{MAX_MANIFOLD_POINTS, Real, SIMD_WIDTH, SimdReal, Vector};
use crate::solver::kernel::utils::CrossProduct;
use core::cell::Cell;
use simba::simd::SimdValue;

type FreeMotion = (RigidBodyHandle, Vector, Vector, Vector);
type Constraint = ContactWithCoulombFriction<SimdReal>;
const CHUNK_ROWS: usize = SIMD_WIDTH * MAX_MANIFOLD_POINTS;

#[derive(Clone, Copy)]
struct Seed {
    edge: u32,
    manifold: u32,
    row: u8,
    point: u8,
    normal: Real,
    friction: Vector,
}

#[derive(Clone, Copy, Default)]
enum Sweep {
    #[default]
    Missing,
    Before(SolverVel<Real>),
    Delta(Vector, Vector),
}

#[derive(Clone, Copy)]
pub(super) enum Rounds {
    NoContacts,
    Missing,
    Observed(usize, usize),
}

#[derive(Default)]
pub(crate) struct Diagnostics {
    convergence: bool,
    pub(crate) audit: bool,
    warm_rows: Vec<usize>,
    free: Vec<Option<FreeMotion>>,
    seeds: Vec<Option<Seed>>,
    sweep: Vec<Sweep>,
    rounds: Vec<Rounds>,
}

pub(super) struct ObservationSlots<'a> {
    free: &'a [Cell<Option<FreeMotion>>],
    seeds: &'a [Cell<Option<Seed>>],
    sweep: &'a [Cell<Sweep>],
    pub(super) rounds: &'a [Cell<Rounds>],
}

impl Diagnostics {
    #[cfg(feature = "avbd")]
    pub(super) fn block_body(
        &mut self,
        slot: usize,
        delta: super::avbd::Twist,
        free: Option<FreeMotion>,
    ) {
        if self.audit
            && let Some(motion) = free
        {
            self.free.push(Some(motion));
        }
        if self.convergence {
            if self.sweep.len() <= slot {
                self.sweep.resize(slot + 1, Sweep::Missing);
            }
            self.sweep[slot] = Sweep::Delta(delta.linvel, delta.angvel);
        }
    }

    #[cfg(feature = "adaptive-merge")]
    pub(super) fn balanced_free(
        &mut self,
        active: &[RigidBodyHandle],
        bodies: &crate::solver::kernel::dynamics::RigidBodySet,
        dt: Real,
    ) {
        if self.audit {
            self.free.extend(active.iter().map(|&id| {
                let rb = &bodies[id];
                let increment = rb.forces.force * rb.mprops.effective_inv_mass * dt;
                Some((
                    id,
                    increment,
                    rb.linvel() + increment,
                    super::merging::free_spin(rb, dt),
                ))
            }));
        }
        if self.convergence {
            self.sweep
                .resize(active.len(), Sweep::Delta(Vector::ZERO, Vector::ZERO));
        }
    }

    #[cfg(feature = "adaptive-merge")]
    pub(super) fn balanced(&mut self, slot: usize, count: usize) {
        if self.convergence {
            self.sweep.resize(count, Sweep::Missing);
            self.sweep[slot] = Sweep::Delta(Vector::ZERO, Vector::ZERO);
            if self.rounds.iter().all(|r| matches!(r, Rounds::NoContacts)) {
                self.rounds.push(Rounds::Observed(0, 1));
            }
        }
    }

    #[cfg(feature = "adaptive-merge")]
    pub(super) fn balanced_seeds(&mut self, warm: usize) {
        if let Some(first) = self.warm_rows.first_mut() {
            *first += warm;
        } else {
            self.warm_rows.push(warm);
        }
    }

    #[cfg(any(feature = "avbd", feature = "adaptive-merge"))]
    pub(super) fn block_seed(
        &mut self,
        r: crate::solver::kernel::pipeline::toi::SolvedRow,
        normal: Real,
        friction: Vector,
    ) {
        if self.audit {
            self.seeds.push(Some(Seed {
                edge: r.edge as u32,
                manifold: r.ordinal as u32,
                row: r.row as u8,
                point: r.point,
                normal,
                friction,
            }));
        }
    }

    #[cfg(feature = "avbd")]
    pub(super) fn block_rounds(&mut self, warm: usize, correction: usize, rounds: usize) {
        self.warm_rows.push(warm);
        if self.convergence && rounds > 0 {
            self.rounds.push(Rounds::Observed(correction, rounds));
        }
    }

    pub(crate) fn configure(&mut self, convergence: bool, audit: bool) {
        self.convergence = convergence;
        self.audit = audit;
    }

    pub(crate) fn clear(&mut self) {
        self.warm_rows.clear();
        self.free.clear();
        self.seeds.clear();
        self.sweep.clear();
        self.rounds.clear();
    }

    pub(super) fn projected(
        &mut self,
        rows: &[crate::solver::kernel::pipeline::toi::SolvedRow],
        deltas: [(u32, Vector); 2],
        rounds: usize,
    ) {
        if self.audit {
            self.seeds.extend(rows.iter().map(|r| {
                Some(Seed {
                    edge: r.edge as u32,
                    manifold: r.ordinal as u32,
                    row: r.row as u8,
                    point: r.point,
                    normal: 0.,
                    friction: Vector::ZERO,
                })
            }));
        }
        if self.convergence {
            self.rounds.push(Rounds::Observed(0, rounds));
            for (slot, delta) in deltas {
                if slot != u32::MAX {
                    let index = slot as usize;
                    if self.sweep.len() <= index {
                        self.sweep.resize(index + 1, Sweep::Missing);
                    }
                    self.sweep[index] = Sweep::Delta(delta, Vector::ZERO);
                }
            }
        }
    }

    pub(super) fn prepare(
        &mut self,
        workers: usize,
        bodies: usize,
        chunks: usize,
        groups: &[GroupLayout],
        record_free: bool,
    ) -> (ObservationSlots<'_>, &mut [usize]) {
        self.warm_rows.resize(workers, 0);
        if self.audit || self.convergence {
            // Simulation 逐片调用；不能把多次自由推进折成一次接触前状态。
            assert!(
                groups.iter().all(|g| g.num_substeps == 1),
                "diagnostics require one solver substep"
            );
        }
        if self.audit {
            self.free.resize(if record_free { bodies } else { 0 }, None);
            self.seeds.resize(chunks * CHUNK_ROWS, None);
        }
        if self.convergence && chunks != 0 {
            self.sweep.resize(bodies, Sweep::Missing);
            self.rounds.extend(groups.iter().map(|g| {
                if g.chunks.is_empty() {
                    Rounds::NoContacts
                } else {
                    Rounds::Missing
                }
            }));
        }
        (
            ObservationSlots {
                free: slots(&mut self.free),
                seeds: slots(&mut self.seeds),
                sweep: slots(&mut self.sweep),
                rounds: slots(&mut self.rounds),
            },
            &mut self.warm_rows,
        )
    }

    pub(super) fn finish(&mut self) {
        if self.audit {
            self.seeds.retain(Option::is_some);
            self.seeds.sort_unstable_by_key(|seed| {
                let s = seed.as_ref().unwrap();
                (s.edge, s.manifold, s.row)
            });
        }
    }

    pub(crate) fn free_motion(&self) -> impl Iterator<Item = Result<FreeMotion, usize>> + '_ {
        self.free.iter().enumerate().map(|(slot, m)| m.ok_or(slot))
    }

    pub(crate) fn warm_rows(&self) -> usize {
        self.warm_rows.iter().sum()
    }

    #[cfg(test)]
    pub(crate) fn workers(&self) -> usize {
        self.warm_rows.len()
    }

    pub(crate) fn iterations(&self) -> Result<Option<(usize, usize)>, String> {
        let mut observed = None;
        for (i, &group) in self.rounds.iter().enumerate() {
            match group {
                Rounds::NoContacts => continue,
                Rounds::Missing | Rounds::Observed(0, 0) => {
                    return Err(format!("unobserved iterations in contact group {i}"));
                }
                Rounds::Observed(biased, stabilization) => {
                    let rounds = (biased, stabilization);
                    if *observed.get_or_insert(rounds) != rounds {
                        return Err(format!(
                            "heterogeneous iterations in contact group {i}: {rounds:?} vs {observed:?}"
                        ));
                    }
                }
            }
        }
        Ok(observed)
    }

    pub(crate) fn seeds(&self) -> impl Iterator<Item = (usize, usize, u8, Real, Vector)> + '_ {
        self.seeds.iter().flatten().map(|s| {
            (
                s.edge as usize,
                s.manifold as usize,
                s.point,
                s.normal,
                s.friction,
            )
        })
    }

    pub(crate) fn point_delta(&self, slot: u32, arm: Vector) -> Result<Vector, String> {
        if slot == u32::MAX {
            return Ok(Vector::ZERO);
        }
        let Some(&Sweep::Delta(linear, angular)) = self.sweep.get(slot as usize) else {
            return Err(format!("missing final sweep for solver body {slot}"));
        };
        Ok(linear + angular.cross(arm))
    }
}

impl ObservationSlots<'_> {
    #[inline]
    pub(super) fn free_motion(&self, slot: usize, motion: FreeMotion) {
        if let Some(out) = self.free.get(slot) {
            out.set(Some(motion));
        }
    }

    #[inline]
    pub(super) fn observe_seeds(&self, chunk: usize, constraint: &Constraint) {
        if self.seeds.is_empty() {
            return;
        }
        let tangent = constraint.tangent1;
        let bitangent = constraint.dir1.gcross(tangent);
        for row in 0..constraint.num_contacts as usize {
            let impulse = constraint.tangent_part[row].impulse;
            let world = tangent * impulse.x + bitangent * impulse.y;
            for lane in 0..SIMD_WIDTH {
                let id = constraint.manifold_id[lane];
                let point = constraint.manifold_contact_id[row][lane];
                if id.is_padding() || point == u8::MAX {
                    continue;
                }
                self.seeds[chunk * CHUNK_ROWS + row * SIMD_WIDTH + lane].set(Some(Seed {
                    edge: id.edge,
                    manifold: id.manifold,
                    row: row as u8,
                    point,
                    normal: constraint.normal_part[row].impulse.extract(lane),
                    friction: Vector::new(
                        world.x.extract(lane),
                        world.y.extract(lane),
                        world.z.extract(lane),
                    ),
                }));
            }
        }
    }
}

#[inline]
pub(super) fn warm_rows(constraint: &Constraint) -> usize {
    let mut count = 0;
    for row in 0..constraint.num_contacts as usize {
        let normal = constraint.normal_part[row].impulse;
        let tangent = constraint.tangent_part[row].impulse;
        for lane in 0..SIMD_WIDTH {
            let active = !constraint.manifold_id[lane].is_padding()
                && constraint.manifold_contact_id[row][lane] != u8::MAX;
            count += usize::from(
                active
                    && (normal.extract(lane) != 0.
                        || tangent.x.extract(lane) != 0.
                        || tangent.y.extract(lane) != 0.),
            );
        }
    }
    count
}

impl SharedCtx<'_> {
    pub(super) fn sample_sweep(&self, stage: usize, worker: usize, group: &GroupLayout) -> usize {
        let mut done = 0;
        let domain = self
            .update
            .map_or_else(|| group.bodies.clone(), |u| 0..u.inputs().len());
        while let Some(claim) = self.sync.claim(stage, &domain, BODY_BATCH, worker) {
            done += claim.len();
            for i in claim {
                let i = self.update.map_or(i, |u| u.inputs()[i] as usize);
                let velocity = self.solver_bodies.vels[i].get();
                let out = &self.observations.sweep[i];
                out.set(match out.get() {
                    Sweep::Before(before) => Sweep::Delta(
                        velocity.linear - before.linear,
                        velocity.angular - before.angular,
                    ),
                    Sweep::Missing => Sweep::Before(velocity),
                    Sweep::Delta(..) => panic!("duplicate final sweep for solver body {i}"),
                });
            }
        }
        self.sync.complete(stage, done, domain.len());
        self.sync.sync(stage, domain.len())
    }
}

#[cfg(test)]
#[test]
fn observation_tests_preserve_missing_free_slot_indices() {
    let motion = (RigidBodyHandle::default(), Vector::X, Vector::Y, Vector::Z);
    let d = Diagnostics {
        free: vec![Some(motion), None, Some(motion)],
        ..Default::default()
    };
    assert_eq!(
        d.free_motion().collect::<Vec<_>>(),
        [Ok(motion), Err(1), Ok(motion)]
    );
}

#[cfg(test)]
#[test]
fn observation_tests_require_complete_uniform_contact_groups() {
    use Rounds::*;
    let mut d = Diagnostics {
        rounds: vec![NoContacts, Observed(3, 2), Missing],
        ..Default::default()
    };
    assert_eq!(
        d.iterations().unwrap_err(),
        "unobserved iterations in contact group 2"
    );
    d.rounds[2] = Observed(1, 5);
    assert!(
        d.iterations()
            .unwrap_err()
            .contains("heterogeneous iterations in contact group 2")
    );
    d.rounds[2] = Observed(3, 2);
    assert_eq!(d.iterations().unwrap(), Some((3, 2)));
    assert!(
        d.point_delta(1, Vector::ZERO)
            .unwrap_err()
            .contains("solver body 1")
    );
    d.clear();
    assert_eq!(d.iterations().unwrap(), None);
}
