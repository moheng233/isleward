use super::{Simulation, quat, slot, vec3, vector};
use crate::solver::kernel::{self as r, OrthonormalBasis, pipeline::toi::SolvedPass};
use crate::{
    Pose,
    geometry::{
        boundary::candidates,
        contact::{Decision, Exclusion, PairView, Patches, Response, RowKey},
        convex, patch,
    },
    precision::{CONTACT_BAND_M, REPORT_IMPULSE_NS, RIGID_CONTACT_M, SUPPORT_IMPULSE_NS},
    solver::{
        CONTACT_DEBUG_LIMIT, ContactDiagnostic, ContactSample, ContactStep, Report,
        SolveDiagnostic, SolvePass, SolveStop,
        audit::{Attempt, AttemptKind, ContactRow},
        small_steps::SmallStepStats,
    },
};
use glam::DVec3;
use std::{collections::BTreeMap, ops::Range};

#[derive(Clone, Copy, Default)]
struct Start {
    center: r::Vector,
    linear: r::Vector,
    angular: r::Vector,
}

impl Start {
    fn velocity(self, point: r::Vector) -> r::Vector {
        self.linear + self.angular.cross(point - self.center)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Patch {
    bodies: [usize; 2],
    leaves: [usize; 2],
}

#[derive(Clone, Copy)]
struct Source {
    patch: Patch,
    key: Option<RowKey>,
    impact: bool,
}

struct Row {
    source: Source,
    net: ContactDiagnostic,
    end: DVec3,
    gap: f64,
    solved: bool,
    seed_index: u32,
}

fn update_patch_order(rows: &[Row], order: &mut Vec<usize>) {
    // 同一接触面内的采集顺序决定等距匹配和冲量累加顺序。
    let key = |&i: &usize| (rows[i].source.patch, i);
    if order.len() != rows.len() {
        order.clear();
        order.extend(0..rows.len());
    } else if order.is_sorted_by_key(key) {
        return;
    }
    order.sort_unstable_by_key(key);
}

struct Observation<'a> {
    time: f64,
    dt: f64,
    pass: Option<&'a SolvedPass>,
}

#[derive(Default)]
pub(super) struct Contacts {
    starts: Vec<Start>,
    rows: Vec<Row>,
    // 仅复用完整排列。末态按本次间隙筛选，不能删减下次待验证的行号。
    order: Vec<usize>,
    retained: Vec<usize>,
    audit_seeds: Vec<(f64, DVec3)>,
    impulses: Vec<ContactDiagnostic>,
    sources: Vec<Source>,
    retention_m: f64,
    frame_offset: DVec3,
}

impl Contacts {
    pub(super) fn new(retention_m: f64) -> Self {
        Self {
            retention_m,
            ..Default::default()
        }
    }

    pub(super) fn clear(&mut self) {
        self.rows.clear();
        self.retained.clear();
        self.impulses.clear();
        self.sources.clear();
        self.frame_offset = DVec3::ZERO;
    }

    pub(super) fn begin(&mut self, world: &r::State) {
        if world.colliders.len() < 2 {
            return;
        }
        for (_, body) in world.bodies.iter() {
            let index = slot(body);
            if self.starts.len() <= index {
                self.starts.resize(index + 1, Start::default());
            }
            self.starts[index] = Start {
                center: body.center_of_mass(),
                linear: body.linvel(),
                angular: body.angvel(),
            };
        }
    }

    #[cfg(test)]
    fn collect(
        &mut self,
        world: &r::State,
        time: f64,
        dt: f64,
        stats: &mut SmallStepStats,
        report: &mut Report<'_>,
    ) {
        assert!(matches!(report, Report::Off));
        self.collect_observed(world, &r::PhysicsPipeline::new(), time, dt, stats, report)
            .unwrap();
    }

    #[cfg(test)]
    fn collect_observed(
        &mut self,
        world: &r::State,
        pipeline: &r::PhysicsPipeline,
        time: f64,
        dt: f64,
        stats: &mut SmallStepStats,
        report: &mut Report<'_>,
    ) -> Result<(), String> {
        self.observe(
            world,
            pipeline,
            Observation {
                time,
                dt,
                pass: None,
            },
            stats,
            report,
        )
    }

    pub(super) fn collect_pass(
        &mut self,
        world: &r::State,
        pipeline: &r::PhysicsPipeline,
        pass: &SolvedPass,
        stats: &mut SmallStepStats,
        report: &mut Report<'_>,
    ) -> Result<(), String> {
        let observation = Observation {
            time: pass.window.time,
            dt: world.integration_parameters.dt,
            pass: Some(pass),
        };
        self.observe(world, pipeline, observation, stats, report)
    }

    fn observe(
        &mut self,
        world: &r::State,
        pipeline: &r::PhysicsPipeline,
        Observation { time, dt, pass }: Observation<'_>,
        stats: &mut SmallStepStats,
        report: &mut Report<'_>,
    ) -> Result<(), String> {
        self.rows.clear();
        self.retained.clear();
        self.audit_seeds.clear();
        let mut frozen = pass.map(|p| p.rows.as_slice()).unwrap_or_default();
        let mut seeds = pipeline.seeds();
        let mut sample = report.sample();
        let iterations = pipeline.iterations()?;
        let mut last_delta_mps = 0_f64;
        let tolerance = world
            .integration_parameters
            .allowed_linear_error()
            .max(RIGID_CONTACT_M);
        let mut error = 0_f64;
        for (edge, pair) in world.narrow_phase.contact_pairs().enumerate() {
            let left = &world.colliders[pair.collider1];
            let right = &world.colliders[pair.collider2];
            let (Some(a), Some(b)) = (left.parent(), right.parent()) else {
                continue;
            };
            let (a, b) = (&world.bodies[a], &world.bodies[b]);
            let (i, j) = (slot(a), slot(b));
            let (sa, sb) = (self.starts[i], self.starts[j]);
            let (first, second, sign) = if i < j { (a, b, 1.) } else { (b, a, -1.) };
            let sides = left
                .geometry
                .as_ref()
                .zip(right.geometry.as_ref())
                .map(|(a, b)| [a.view(), b.view()]);
            for (ordinal, m) in pair.solver_manifolds().iter().enumerate() {
                let data = &m.data;
                // 休眠和局部重解范围外的流形都可能保留上次冲量。
                let solved = match pass {
                    Some(_) => frozen
                        .first()
                        .is_some_and(|r| (r.edge, r.ordinal) == (edge, ordinal)),
                    None => data.graph_pos.is_some(),
                };
                if data.solver_contacts.is_empty()
                    || !data
                        .solver_flags
                        .contains(r::SolverFlags::COMPUTE_RIGID_IMPULSES)
                {
                    continue;
                }
                let pos1 = m
                    .subshape_pos1()
                    .map_or(*left.position(), |p| *left.position() * *p);
                let pos2 = m
                    .subshape_pos2()
                    .map_or(*right.position(), |p| *right.position() * *p);
                // Rapier 的两个切向系数作用于原始第一体，基底也由该侧受力方向生成。
                let tangent = (-data.normal).orthonormal_vector();
                let bitangent = (-data.normal).cross(tangent);
                let mut impact = false;
                for (row, contact) in data.solver_contacts.iter().enumerate() {
                    let point_id = contact.contact_indices()[0];
                    if solved && pass.is_some() {
                        let Some((next, rest)) = frozen.split_first() else {
                            return Err(format!(
                                "missing solved row at {time}: {edge}/{ordinal}/{row}"
                            ));
                        };
                        if (next.edge, next.ordinal, next.row, u64::from(next.point))
                            != (edge, ordinal, row, point_id)
                        {
                            return Err(format!(
                                "wrong solved row at {time}: {next:?} vs {edge}/{ordinal}/{row}/{point_id}"
                            ));
                        }
                        frozen = rest;
                    }
                    let key = match sides {
                        Some(views) => match pair.current_row(views, ordinal, point_id as usize) {
                            Some(key) => Some(key),
                            None if !solved => continue,
                            None => {
                                return Err(format!(
                                    "missing solved site at {time}: {edge}/{ordinal}/{point_id}"
                                ));
                            }
                        },
                        None => None,
                    };
                    let mut leaves = key.map_or_else(
                        || pair.raw_leaves(ordinal, point_id as usize),
                        |k| k.site.raw.map(|r| r.0),
                    );
                    if i > j {
                        leaves.swap(0, 1);
                    }
                    let patch = Patch {
                        bodies: [slot(first), slot(second)],
                        leaves,
                    };
                    let p = &m.points[point_id as usize];
                    let point = if data.relative_dominance > 0 {
                        sb.center + p.data.solver_dp2
                    } else {
                        sa.center + p.data.solver_dp1
                    };
                    let (p1, p2) = match key {
                        Some(k) => (
                            *a.position() * vector(k.site.point.local[0]),
                            *b.position() * vector(k.site.point.local[1]),
                        ),
                        None => (pos1 * p.local_p1, pos2 * p.local_p2),
                    };
                    let end = (p1 + p2) * 0.5;
                    let gap = (p2 - p1).dot(data.normal);
                    let t = p.data.tangent_impulse;
                    let net = ContactDiagnostic {
                        first: first.id,
                        second: second.id,
                        time,
                        point: vec3(point),
                        normal: vec3(data.normal) * sign,
                        penetration: (-contact.dist).max(0.),
                        normal_impulse: if solved { p.data.impulse } else { 0. },
                        friction_impulse: if solved {
                            vec3(tangent * t.x + bitangent * t.y) * -sign
                        } else {
                            DVec3::ZERO
                        },
                    };
                    let closing = (sa.velocity(point) - sb.velocity(point)).dot(data.normal);
                    let source = Source {
                        patch,
                        key: key.map(|key| {
                            if i < j {
                                key
                            } else {
                                r::SolvedSite {
                                    key,
                                    seed: Default::default(),
                                }
                                .flipped()
                                .key
                            }
                        }),
                        impact: closing * dt > tolerance,
                    };
                    let mut seed_index = 0;
                    if solved {
                        if sample.is_some() {
                            let Some((e, m, id, normal, friction)) = seeds.next() else {
                                return Err(format!(
                                    "missing contact seed at {time}: {edge}/{ordinal}/{point_id}"
                                ));
                            };
                            if (e, m, u64::from(id)) != (edge, ordinal, point_id) {
                                return Err(format!(
                                    "wrong contact seed at {time}: {e}/{m}/{id} vs {edge}/{ordinal}/{point_id}"
                                ));
                            }
                            seed_index = u32::try_from(self.audit_seeds.len())
                                .map_err(|_| "too many audited rows")?;
                            self.audit_seeds.push((normal, vec3(friction) * -sign));
                        }
                        if iterations.is_some() {
                            let [a, b] = data.solver_body_ids;
                            let dv1 = if data.relative_dominance <= 0 {
                                pipeline.point_delta(a, p.data.solver_dp1)?
                            } else {
                                r::Vector::ZERO
                            };
                            let dv2 = if data.relative_dominance >= 0 {
                                pipeline.point_delta(b, p.data.solver_dp2)?
                            } else {
                                r::Vector::ZERO
                            };
                            let change = (dv2 - dv1).length();
                            if !change.is_finite() {
                                return Err(format!(
                                    "non-finite final sweep at {time}: {edge}/{ordinal}/{point_id}"
                                ));
                            }
                            last_delta_mps = last_delta_mps.max(change);
                        }
                        let speed =
                            (b.velocity_at_point(end) - a.velocity_at_point(end)).dot(data.normal);
                        let loaded = net.normal_impulse > REPORT_IMPULSE_NS;
                        error = error.max(if loaded {
                            speed.abs()
                        } else {
                            (-speed).max(0.)
                        });
                        impact |= loaded && source.impact;
                        stats.max_penetration_m = stats.max_penetration_m.max(net.penetration);
                    }
                    self.rows.push(Row {
                        source,
                        net,
                        end: vec3(end),
                        gap,
                        solved,
                        seed_index,
                    });
                }
                stats.impacts += usize::from(impact);
            }
        }
        if let Some(next) = frozen.first() {
            return Err(format!("unmatched solved row at {time}: {next:?}"));
        }
        update_patch_order(&self.rows, &mut self.order);
        let mut constraints = 0;
        if let Some((e, m, id, ..)) = seeds.next() {
            return Err(format!("unmatched contact seed at {time}: {e}/{m}/{id}"));
        }
        let mut warm = Vec::new();
        for &i in &self.order {
            let row = &self.rows[i];
            if row.gap <= tolerance
                || (row.net.normal_impulse > SUPPORT_IMPULSE_NS && row.gap <= self.retention_m)
            {
                self.retained.push(i);
            }
            if !row.solved {
                continue;
            }
            constraints += 1;
            if let Some(s) = &mut sample {
                let patch = row.source.patch;
                let (seed_normal, seed_friction) = self.audit_seeds[row.seed_index as usize];
                if seed_normal != 0. || seed_friction != DVec3::ZERO {
                    warm.push(s.rows.len());
                }
                s.rows.push(ContactRow {
                    leaves: patch.leaves,
                    // 固定体在 Rapier 中没有质量矩，账本的力臂仍相对实体自身质心。
                    centers: patch.bodies.map(|i| s.before[i].center),
                    seed_normal,
                    seed_friction,
                    net: row.net,
                });
            }
            if row.net.normal_impulse > REPORT_IMPULSE_NS {
                self.impulses.push(row.net);
                self.sources.push(row.source);
            }
        }
        let warm_rows = pipeline.warm_rows();
        stats.warm_rows += warm_rows;
        if let Some(s) = sample {
            if warm.len() != warm_rows {
                return Err(format!(
                    "incomplete warmstart audit at {time}: {} vs {warm_rows}",
                    warm.len()
                ));
            }
            if !warm.is_empty() {
                s.attempts.push(Attempt {
                    kind: AttemptKind::Warm,
                    accepted: true,
                    rows: warm,
                });
            }
        }
        if constraints > 0 {
            stats.solves += 1;
            stats.contacts += constraints;
            stats.max_normal_error_mps = stats.max_normal_error_mps.max(error);
            if let Some(pass) = pass {
                let work = stats.phase_stats(pass);
                work.max_normal_error_mps = work.max_normal_error_mps.max(error);
            }
            if !matches!(report, Report::Convergence(_)) {
                return Ok(());
            }
            let (iterations, stabilization_iterations) = iterations
                .ok_or_else(|| format!("unobserved contact solve at {time}: {constraints} rows"))?;
            let stop = match pass.map_or(0, |p| p.skipped_iterations) {
                0 => SolveStop::FixedBudget,
                skipped => SolveStop::RepeatedState { skipped },
            };
            let pass = match pass.map(|p| p.phase) {
                Some(r::pipeline::toi::Phase::Kick) => SolvePass::Kick,
                Some(r::pipeline::toi::Phase::Impact) => SolvePass::Impact,
                #[cfg(test)]
                None => SolvePass::Untimed,
                #[cfg(not(test))]
                None => return Err(format!("unidentified solver pass at {time}")),
            };
            report.convergence(SolveDiagnostic {
                time,
                pass,
                constraints,
                warm_rows,
                iterations,
                stabilization_iterations,
                stop,
                stopped_by_delta: stop == SolveStop::Delta,
                last_delta_mps,
                max_normal_error_mps: error,
            });
        } else if iterations.is_some() {
            return Err(format!("contact solve without contact rows at {time}"));
        }
        Ok(())
    }

    pub(super) fn impulses(&self) -> &[ContactDiagnostic] {
        &self.impulses
    }

    fn geometry(
        sim: &Simulation,
        ids: [u64; 2],
        response: Response,
    ) -> (PairView<'_>, [Pose; 2], Option<Exclusion>) {
        let bindings = ids.map(|id| &sim.bindings[&id]);
        let poses = bindings.map(|binding| {
            let p = sim.world.bodies[binding.handle].position();
            Pose {
                translation: vec3(p.translation),
                rotation: quat(p.rotation),
            }
        });
        let pair = PairView::new(bindings.map(|b| b.geometry.view()), poses, response);
        let mask = (0..2).find_map(|parent| {
            let filter = bindings[1 - parent].filtered?;
            (filter.parent == ids[parent]).then_some(Exclusion {
                parent,
                housing: filter.housing,
                head_local: filter.head,
            })
        });
        (pair, poses, mask)
    }

    fn retained_row(&self, i: usize) -> &Row {
        &self.rows[self.retained[i]]
    }

    fn target(
        &self,
        simulation: Option<&Simulation>,
        c: &ContactDiagnostic,
        old: &Source,
        mut indices: Range<usize>,
    ) -> Option<usize> {
        let Some(key) = &old.key else {
            return indices.find(|&i| self.retained_row(i).net == *c);
        };
        let (pair, _, mask) = Self::geometry(simulation?, [c.first, c.second], key.response);
        let mut distance = f64::INFINITY;
        let mut nearest = None;
        for i in indices {
            let Some(next) = &self.retained_row(i).source.key else {
                continue;
            };
            let [a, b] = key.site.point.local;
            let [x, y] = next.site.point.local;
            let d = a.distance_squared(x) + b.distance_squared(y);
            if d < distance && (key == next || patch::compatible(&pair, mask.as_ref(), key, next)) {
                nearest = Some(i);
                distance = d;
            }
        }
        nearest
    }

    #[cfg(test)]
    fn frame(&self, dt: f64) -> ContactStep {
        self.frame_with(dt, None)
    }

    pub(super) fn frame_with(&self, dt: f64, simulation: Option<&Simulation>) -> ContactStep {
        if dt == 0. {
            return ContactStep::default();
        }
        let mut frame = ContactStep {
            truncated: self.retained.len() > CONTACT_DEBUG_LIMIT,
            ..ContactStep::default()
        };
        let mut patches = BTreeMap::<Patch, Range<usize>>::new();
        for (i, &index) in self.retained.iter().enumerate() {
            let row = &self.rows[index];
            patches.entry(row.source.patch).or_insert(i..i).end = i + 1;
            if i < CONTACT_DEBUG_LIMIT {
                frame.final_contacts.push(ContactSample {
                    time: dt,
                    point: row.end,
                    penetration: (-row.gap).max(0.),
                    normal_impulse: 0.,
                    friction_impulse: DVec3::ZERO,
                    ..sample(&row.net)
                });
            }
        }
        let mut steady = BTreeMap::new();
        for (c, source) in self.impulses.iter().zip(&self.sources) {
            let supported = steady.entry(source.patch).or_insert(c.time == 0.);
            *supported &= !source.impact;
        }
        for (c, source) in self.impulses.iter().zip(&self.sources) {
            if steady[&source.patch]
                && let Some(indices) = patches.get(&source.patch)
                && let Some(index) = self.target(simulation, c, source, indices.clone())
            {
                if let Some(end) = frame.final_contacts.get_mut(index) {
                    end.normal_impulse += c.normal_impulse;
                    end.friction_impulse += c.friction_impulse;
                    end.supporting = end.normal_impulse > SUPPORT_IMPULSE_NS;
                }
                continue;
            }
            if frame.events.len() < CONTACT_DEBUG_LIMIT {
                frame.events.push(sample(c));
            } else {
                frame.truncated = true;
            }
        }
        if let Some(sim) = simulation {
            self.unloaded_contacts(sim, dt, &mut frame);
        }
        frame
    }

    // 几何近邻不占用求解行，也不能接收本刻较早的冲量。只在请求接触帧时取末态外表面。
    fn unloaded_contacts(&self, sim: &Simulation, dt: f64, frame: &mut ContactStep) {
        let world = &sim.world;
        let mut points = Vec::new();
        let mut patches = Patches::default();
        for edge in world.narrow_phase.contact_pairs() {
            if frame.truncated {
                break;
            }
            if edge.candidates().is_empty() || edge.has_any_active_contact() {
                continue;
            }
            let [Some(a), Some(b)] = [edge.collider1, edge.collider2]
                .map(|h| world.colliders[h].parent().map(|h| &world.bodies[h]))
            else {
                continue;
            };
            let [first, second] = if slot(a) < slot(b) {
                [a.id, b.id]
            } else {
                [b.id, a.id]
            };
            let (pair, poses, mask) = Self::geometry(sim, [first, second], Response(0));
            patches.pieces.clear();
            patches.vertices.clear();
            candidates(&pair, CONTACT_BAND_M, |ids| {
                let leaves = std::array::from_fn(|i| pair.sides[i].leaf(ids[i]));
                if convex::verify(leaves, pair.b_in_a, CONTACT_BAND_M, &[], &mut points)
                    == Decision::Replace
                {
                    patch::exposed(&pair, ids, &points, mask.as_ref(), &mut patches);
                }
            });
            patch::group(
                &pair,
                &patches,
                |s| s.point.gap <= CONTACT_BAND_M,
                |rows| {
                    for row in rows {
                        if frame.final_contacts.len() == CONTACT_DEBUG_LIMIT {
                            frame.truncated = true;
                            break;
                        }
                        let p = row.site.point;
                        let [x, y] = p.local;
                        frame.final_contacts.push(ContactSample {
                            first,
                            second,
                            time: dt,
                            point: (poses[0].point(x) + poses[1].point(y)) * 0.5
                                + self.frame_offset,
                            normal: poses[0].rotation * p.n_a,
                            penetration: (-p.gap).max(0.),
                            normal_impulse: 0.,
                            friction_impulse: DVec3::ZERO,
                            supporting: false,
                        });
                    }
                },
            );
        }
    }

    pub(super) fn translate(&mut self, delta: DVec3) {
        self.frame_offset += delta;
        for c in &mut self.impulses {
            c.point += delta;
        }
        for &index in &self.retained {
            self.rows[index].end += delta;
        }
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
mod observation_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, Collider, DT, Mass, Pose, broad_phase::BroadPhase, solver::SmallSteps};

    const H: f64 = 1. / 240.;

    fn world() -> r::State {
        let mut w = super::super::Simulation::new(Default::default()).world;
        w.integration_parameters.dt = H;
        w
    }

    #[test]
    fn sliding_pair_has_one_world_point_for_both_angular_impulses() {
        let half = DVec3::splat(0.5);
        let mut bodies = [-1., 1.].map(|sign| Body {
            id: if sign < 0. { 5 } else { 2 },
            pose: Pose {
                translation: DVec3::Z * (0.5 * sign),
                ..Pose::IDENTITY
            },
            linear: DVec3::X * (0.06 * sign),
            angular: DVec3::ZERO,
            mass: Mass::cuboid(-half, half, 1.),
            colliders: [Collider::cuboid(-half, half)].into(),
            prescribed: false,
            sleeping: false,
            gravity: DVec3::Z * (-9.81 * sign),
        });
        let mut broad = BroadPhase::default();
        for _ in 0..2 {
            let audit = broad.step_with_audit(&mut bodies, DT).unwrap();
            let (boundary, steps) = audit.substeps.split_last().unwrap();
            assert_eq!(boundary.time, DT);
            assert_eq!(boundary.external_dt, 0.);
            assert!(boundary.rows.is_empty());
            assert_eq!(steps.len(), 4);
            for s in steps {
                assert_eq!(s.external_dt, H);
                assert!(!s.rows.is_empty());
                let mut moments = [DVec3::ZERO; 2];
                for row in &s.rows {
                    let c = row.net;
                    assert_eq!((c.first, c.second), (5, 2));
                    let j = c.normal * c.normal_impulse + c.friction_impulse;
                    for (i, load) in [-j, j].into_iter().enumerate() {
                        assert_eq!(row.centers[i], s.before[i].center);
                        moments[i] += (c.point - row.centers[i]).cross(load);
                    }
                }
                for (i, moment) in moments.into_iter().enumerate() {
                    let measured = (s.solved[i].angular - s.before[i].angular) / 6.;
                    assert!(
                        moment.abs_diff_eq(measured, 1e-10),
                        "{moment} vs {measured}"
                    );
                }
            }
        }
    }

    #[test]
    fn inclined_contact_recovers_the_impulse_and_moment_on_either_side() {
        for reverse in [false, true] {
            let mut w = world();
            let axis = r::Vector::new(0.4, -0.25, 0.7);
            let rotation = r::Rotation::from_scaled_axis(axis);
            let normal = rotation * r::Vector::Z;
            let v = rotation * r::Vector::new(1., -2., -3.);
            let rb = r::RigidBodyBuilder::dynamic()
                .translation(normal)
                .rotation(axis)
                .linvel(v)
                .binding(2, usize::from(!reverse));
            let (cargo, _) = w.insert(rb, r::ColliderBuilder::cuboid(0.5, 0.5, 0.5));
            w.insert(
                r::RigidBodyBuilder::fixed()
                    .rotation(axis)
                    .binding(5, usize::from(reverse)),
                r::ColliderBuilder::cuboid(3., 3., 0.5),
            );
            let mut contacts = Contacts::default();
            contacts.begin(&w);
            r::PhysicsPipeline::new().step(&mut w, &());
            contacts.collect(&w, 0., H, &mut SmallStepStats::default(), &mut Report::Off);
            let mut load = DVec3::ZERO;
            let mut torque = DVec3::ZERO;
            for c in contacts.impulses() {
                assert_eq!((c.first, c.second), if reverse { (2, 5) } else { (5, 2) });
                let sign = if reverse { -1. } else { 1. };
                assert!(c.normal.abs_diff_eq(vec3(normal) * sign, 1e-12));
                assert!(c.normal.dot(c.friction_impulse).abs() < 1e-12);
                let j = (c.normal * c.normal_impulse + c.friction_impulse) * sign;
                load += j;
                torque += (c.point - vec3(normal)).cross(j);
            }
            let b = &w.bodies[cargo];
            assert!(load.length() > 1. && torque.length() > 0.01);
            assert!(load.abs_diff_eq(vec3(b.linvel() - v) * b.mass(), 1e-10));
            assert!(torque.abs_diff_eq(vec3(b.angvel()) * (b.mass() / 6.), 1e-10));
            let frame = contacts.frame(H);
            assert_eq!(frame.events.len(), contacts.impulses().len());
            assert!(frame.final_contacts.iter().all(|c| !c.supporting));
        }
    }

    #[test]
    fn compound_support_keeps_leaf_order_and_counts_each_substep_once() {
        let half = DVec3::new(2., 1., 0.5);
        let cargo = Body {
            id: 2,
            pose: Pose {
                translation: DVec3::Z,
                ..Pose::IDENTITY
            },
            linear: DVec3::ZERO,
            angular: DVec3::ZERO,
            mass: Mass::cuboid(-half, half, 8.),
            colliders: [Collider::cuboid(-half, half)].into(),
            prescribed: false,
            sleeping: false,
            gravity: -9.81 * DVec3::Z,
        };
        let feet = [-1., 1.].map(|x| {
            let center = DVec3::X * x;
            Collider::cuboid(center - DVec3::splat(0.5), center + DVec3::splat(0.5))
        });
        let support = Body {
            id: 5,
            pose: Pose::IDENTITY,
            prescribed: true,
            mass: Mass::cuboid(-half, half + DVec3::X, 10.),
            colliders: feet.into(),
            ..cargo.clone()
        };
        let mut bodies = [support, cargo];
        let mut solver = SmallSteps::default();
        let mut broad = BroadPhase::default();
        for _ in 0..2 {
            let mut audit = Default::default();
            let initial = bodies[1].linear;
            solver
                .step_tracking(&mut broad, &mut bodies, DT, &mut Report::Audit(&mut audit))
                .unwrap();
            assert_eq!(solver.stats().solves, 4);
            assert_eq!(audit.substeps.len(), 5);
            for s in &audit.substeps[..4] {
                assert_eq!(s.rows.len(), 8);
                for (i, r) in s.rows.iter().enumerate() {
                    assert_eq!(r.centers, [bodies[0].center(), s.before[1].center]);
                    assert_eq!(r.leaves, [i / 4, 0]);
                    assert_eq!(r.net.point.x > 0., i >= 4);
                }
            }
            let delta = DVec3::new(10., 20., 30.);
            let impulse = solver.impulses()[0];
            solver.translate_impulses(delta);
            let frame = solver.contact_frame(&mut broad, &bodies, DT);
            assert_eq!(solver.impulses()[0].point, impulse.point + delta);
            assert!(frame.events.is_empty() && !frame.truncated);
            assert_eq!(frame.final_contacts.len(), 8);
            assert!(
                frame
                    .final_contacts
                    .iter()
                    .all(|c| c.point.z > 30. && c.time == 4. * H)
            );
            let load: f64 = frame.final_contacts.iter().map(|c| c.normal_impulse).sum();
            let b = &bodies[1];
            let measured = (b.linear.z - initial.z - b.gravity.z * DT) * b.mass.kg;
            assert!((load - measured).abs() < 1e-10, "{load} vs {measured}");
        }
    }

    #[test]
    fn capped_hud_does_not_convert_support_to_impacts_or_rebill_sleeping_pairs() {
        let mut w = world();
        w.gravity = r::Vector::NEG_Z * 9.81;
        w.insert(
            r::RigidBodyBuilder::fixed(),
            r::ColliderBuilder::cuboid(1024., 1., 0.5),
        );
        let mut cargo = Vec::new();
        for i in 1..=CONTACT_DEBUG_LIMIT / 4 + 1 {
            let (id, _) = w.insert(
                r::RigidBodyBuilder::dynamic()
                    .translation(r::Vector::new(i as f64 * 2., 0., 1.))
                    .binding(i as u64, i),
                r::ColliderBuilder::cuboid(0.5, 0.5, 0.5),
            );
            cargo.push(id);
        }
        let mut contacts = Contacts::default();
        contacts.begin(&w);
        let mut pipeline = r::PhysicsPipeline::new();
        pipeline.step(&mut w, &());
        contacts.collect(&w, 0., H, &mut SmallStepStats::default(), &mut Report::Off);
        let frame = contacts.frame(H);
        assert!(frame.truncated && frame.events.is_empty());
        assert_eq!(frame.final_contacts.len(), CONTACT_DEBUG_LIMIT);
        assert!(contacts.impulses().len() > CONTACT_DEBUG_LIMIT);

        for id in cargo {
            w.bodies[id].sleep();
        }
        contacts.clear();
        contacts.begin(&w);
        pipeline.step(&mut w, &());
        contacts.collect(&w, 0., H, &mut SmallStepStats::default(), &mut Report::Off);
        assert!(contacts.impulses().is_empty());
        assert!(contacts.frame(H).events.is_empty());
    }
}
